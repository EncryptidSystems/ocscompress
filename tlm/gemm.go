package tlm

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// Mat is a row-major view: element (i, j) is D[i*Stride+j]. T marks a view
// read as its transpose, so (i, j) is D[j*Stride+i].
type Mat struct {
	D      []float32
	Rows   int // logical rows (after T)
	Cols   int // logical cols (after T)
	Stride int
	T      bool
}

// M is a dense row-major rows×cols view of d.
func M(d []float32, rows, cols int) Mat { return Mat{D: d, Rows: rows, Cols: cols, Stride: cols} }

// Tr is the transpose of m (no copy).
func (m Mat) Tr() Mat {
	return Mat{D: m.D, Rows: m.Cols, Cols: m.Rows, Stride: m.Stride, T: !m.T}
}

func (m Mat) at(i, j int) float32 {
	if m.T {
		return m.D[j*m.Stride+i]
	}
	return m.D[i*m.Stride+j]
}

// Blocking. MR×NR is the register tile of the micro-kernel; a task packs an
// MC×KC block of A and runs it against an NC-wide stripe of packed B.
const (
	mr = 6
	nr = 16
	kc = 256
	mc = 96
	nc = 256
)

// pool runs tasks on GOMAXPROCS goroutines.
func parallel(n int, f func(i int)) {
	w := runtime.GOMAXPROCS(0)
	if w > n {
		w = n
	}
	if w <= 1 {
		for i := 0; i < n; i++ {
			f(i)
		}
		return
	}
	var next atomic.Int64
	var wg sync.WaitGroup
	wg.Add(w)
	for t := 0; t < w; t++ {
		go func() {
			defer wg.Done()
			for {
				i := int(next.Add(1) - 1)
				if i >= n {
					return
				}
				f(i)
			}
		}()
	}
	wg.Wait()
}

var packPool = sync.Pool{New: func() any { s := make([]float32, mc*kc); return &s }}

// packA writes rows [i0, i0+m) × cols [p0, p0+k) of a into mr-row panels:
// panel r holds, for each p, the mr values a[i0+r*mr+0..mr-1][p], zero
// padded past m.
func packA(dst []float32, a Mat, i0, m, p0, k int) {
	o := 0
	for r := 0; r < m; r += mr {
		for p := 0; p < k; p++ {
			for ii := 0; ii < mr; ii++ {
				if r+ii < m {
					dst[o] = a.at(i0+r+ii, p0+p)
				} else {
					dst[o] = 0
				}
				o++
			}
		}
	}
}

// packB writes rows [p0, p0+k) × cols [j0, j0+n) of b into nr-col panels.
func packB(dst []float32, b Mat, p0, k, j0, n int) {
	o := 0
	for c := 0; c < n; c += nr {
		w := min(nr, n-c)
		if !b.T && w == nr {
			for p := 0; p < k; p++ {
				row := b.D[(p0+p)*b.Stride+j0+c:]
				copy(dst[o:o+nr], row[:nr])
				o += nr
			}
			continue
		}
		for p := 0; p < k; p++ {
			for jj := 0; jj < nr; jj++ {
				if jj < w {
					dst[o] = b.at(p0+p, j0+c+jj)
				} else {
					dst[o] = 0
				}
				o++
			}
		}
	}
}

// Gemm computes C = A·B (acc false) or C += A·B (acc true) on all cores.
// C must be a plain (non-transposed) view; A and B may be transposed views.
func Gemm(c Mat, a Mat, b Mat, acc bool) { gemm(c, a, b, acc, parallel) }

// GemmSerial is Gemm on the calling goroutine, for callers that already
// spread independent products over the cores.
func GemmSerial(c Mat, a Mat, b Mat, acc bool) { gemm(c, a, b, acc, serial) }

func serial(n int, f func(i int)) {
	for i := 0; i < n; i++ {
		f(i)
	}
}

var bpPool sync.Pool

func gemm(c Mat, a Mat, b Mat, acc bool, run func(int, func(int))) {
	m, n, k := a.Rows, b.Cols, a.Cols
	if b.Rows != k || c.Rows != m || c.Cols != n || c.T {
		panic("tlm: gemm shape mismatch")
	}
	if m == 0 || n == 0 {
		return
	}
	if k == 0 {
		if !acc {
			for i := 0; i < m; i++ {
				clear(c.D[i*c.Stride : i*c.Stride+n])
			}
		}
		return
	}
	nB := (n + nc - 1) / nc
	nA := (m + mc - 1) / mc
	need := ((n + nr - 1) / nr) * nr * kc
	var bp []float32
	if v, ok := bpPool.Get().(*[]float32); ok && cap(*v) >= need {
		bp = (*v)[:need]
	} else {
		bp = make([]float32, need)
	}
	defer func() { bpPool.Put(&bp) }()
	for p0 := 0; p0 < k; p0 += kc {
		kk := min(kc, k-p0)
		// Pack B for this K block, stripes in parallel.
		run(nB, func(s int) {
			j0 := s * nc
			nn := min(nc, n-j0)
			packB(bp[j0*kk:], b, p0, kk, j0, nn)
		})
		first := !acc && p0 == 0
		run(nA*nB, func(t int) {
			ia, jb := t/nB, t%nB
			i0, j0 := ia*mc, jb*nc
			mm, nn := min(mc, m-i0), min(nc, n-j0)
			app := packPool.Get().(*[]float32)
			ap := *app
			packA(ap, a, i0, mm, p0, kk)
			var tile [mr * nr]float32
			for jr := 0; jr < nn; jr += nr {
				bpan := bp[(j0+jr)*kk : (j0+jr)*kk+kk*nr]
				w := min(nr, nn-jr)
				for ir := 0; ir < mm; ir += mr {
					h := min(mr, mm-ir)
					apan := ap[ir*kk : ir*kk+kk*mr]
					off := (i0+ir)*c.Stride + j0 + jr
					if h == mr && w == nr {
						kern(kk, apan, bpan, c.D[off:], c.Stride, !first)
						continue
					}
					kern(kk, apan, bpan, tile[:], nr, false)
					for ii := 0; ii < h; ii++ {
						row := c.D[off+ii*c.Stride : off+ii*c.Stride+w]
						t := tile[ii*nr : ii*nr+w]
						if first {
							copy(row, t)
						} else {
							for jj := range row {
								row[jj] += t[jj]
							}
						}
					}
				}
			}
			packPool.Put(app)
		})
	}
}

// gemmRef is the plain triple loop, for tests.
func gemmRef(c Mat, a Mat, b Mat, acc bool) {
	for i := 0; i < a.Rows; i++ {
		for j := 0; j < b.Cols; j++ {
			var s float64
			for p := 0; p < a.Cols; p++ {
				s += float64(a.at(i, p)) * float64(b.at(p, j))
			}
			if acc {
				c.D[i*c.Stride+j] += float32(s)
			} else {
				c.D[i*c.Stride+j] = float32(s)
			}
		}
	}
}
