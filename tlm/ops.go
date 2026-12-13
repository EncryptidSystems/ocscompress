package tlm

import (
	"math"
	"runtime"
)

// rows runs f over [0, n) in contiguous chunks on all cores.
func rows(n int, f func(i0, i1 int)) {
	w := runtime.GOMAXPROCS(0) * 4
	if w > n {
		w = n
	}
	if w < 1 {
		return
	}
	parallel(w, func(c int) {
		f(c*n/w, (c+1)*n/w)
	})
}

// quantWeights writes s·clip(round(w/s), −1, 1) to q, s = mean|w|, and
// returns s. With quant off it copies w.
func quantWeights(w, q []float32, quant bool) float32 {
	if !quant {
		copy(q, w)
		return 1
	}
	s := absMean(w)
	if s == 0 {
		clear(q)
		return 0
	}
	parts := 64
	parallel(parts, func(c int) {
		i0, i1 := c*len(w)/parts, (c+1)*len(w)/parts
		for i := i0; i < i1; i++ {
			v := w[i] / s
			switch {
			case v >= 0.5:
				q[i] = s
			case v <= -0.5:
				q[i] = -s
			default:
				q[i] = 0
			}
		}
	})
	return s
}

func absMean(w []float32) float32 {
	parts := 64
	sums := make([]float64, parts)
	parallel(parts, func(c int) {
		var s float64
		for _, v := range w[c*len(w)/parts : (c+1)*len(w)/parts] {
			s += math.Abs(float64(v))
		}
		sums[c] = s
	})
	var s float64
	for _, v := range sums {
		s += v
	}
	return float32(s / float64(len(w)))
}

// actQuant rounds each row of x (n×d) to int8 levels of its absmax, in place.
func actQuant(x []float32, n, d int) {
	rows(n, func(i0, i1 int) {
		for i := i0; i < i1; i++ {
			r := x[i*d : i*d+d]
			var m float32
			for _, v := range r {
				if v < 0 {
					v = -v
				}
				if v > m {
					m = v
				}
			}
			if m == 0 {
				continue
			}
			sc := 127 / m
			inv := m / 127
			for j, v := range r {
				r[j] = float32(math.Round(float64(v*sc))) * inv
			}
		}
	})
}

// rmsNorm writes y = x·r·w per row (r = 1/sqrt(mean(x²)+eps)) and r.
func rmsNorm(y, rstd, x, w []float32, n, d int, eps float64) {
	rows(n, func(i0, i1 int) {
		for i := i0; i < i1; i++ {
			xr := x[i*d : i*d+d]
			ss := float64(dot(xr, xr))
			r := float32(1 / math.Sqrt(ss/float64(d)+eps))
			rstd[i] = r
			yr := y[i*d : i*d+d]
			for j, v := range xr {
				yr[j] = v * r * w[j]
			}
		}
	})
}

// rmsBack adds to dx the gradient through y = x·r·w given dy, and adds the
// gain gradient to dw. acc false overwrites dx instead.
func rmsBack(dx, dw, dy, x, rstd, w []float32, n, d int, acc bool) {
	chunks := runtime.GOMAXPROCS(0) * 4
	if chunks > n {
		chunks = n
	}
	partial := make([]float32, chunks*d)
	parallel(chunks, func(c int) {
		pw := partial[c*d : c*d+d]
		for i := c * n / chunks; i < (c+1)*n/chunks; i++ {
			xr, dyr := x[i*d:i*d+d], dy[i*d:i*d+d]
			r := rstd[i]
			// ŷ = x·r, dŷ = dy·w; dx = r·(dŷ − ŷ·mean(dŷ·ŷ)).
			var m float32
			for j := range xr {
				yh := xr[j] * r
				pw[j] += dyr[j] * yh
				m += dyr[j] * w[j] * yh
			}
			m /= float32(d)
			dxr := dx[i*d : i*d+d]
			for j := range xr {
				g := r * (dyr[j]*w[j] - xr[j]*r*m)
				if acc {
					dxr[j] += g
				} else {
					dxr[j] = g
				}
			}
		}
	})
	for c := 0; c < chunks; c++ {
		axpy(1, partial[c*d:c*d+d], dw)
	}
}

// ropeTables is cos and sin of pos·θ^(−2i/hd), [ctx × hd/2].
func ropeTables(ctx, hd int, theta float64) (cos, sin []float32) {
	h := hd / 2
	cos, sin = make([]float32, ctx*h), make([]float32, ctx*h)
	for t := 0; t < ctx; t++ {
		for i := 0; i < h; i++ {
			f := math.Pow(theta, -2*float64(i)/float64(hd))
			a := float64(t) * f
			cos[t*h+i], sin[t*h+i] = float32(math.Cos(a)), float32(math.Sin(a))
		}
	}
	return
}

// rope rotates each head of x (n rows of heads·hd, position = row mod T) by
// the rotate-half convention; back rotates by the inverse (for gradients).
func rope(x []float32, n, T, heads, hd int, cos, sin []float32, back bool) {
	h := hd / 2
	stride := heads * hd
	rows(n, func(i0, i1 int) {
		for i := i0; i < i1; i++ {
			t := i % T
			c, s := cos[t*h:t*h+h], sin[t*h:t*h+h]
			for hh := 0; hh < heads; hh++ {
				v := x[i*stride+hh*hd : i*stride+hh*hd+hd]
				for j := 0; j < h; j++ {
					a, b := v[j], v[j+h]
					if back {
						v[j], v[j+h] = a*c[j]+b*s[j], b*c[j]-a*s[j]
					} else {
						v[j], v[j+h] = a*c[j]-b*s[j], b*c[j]+a*s[j]
					}
				}
			}
		}
	})
}
