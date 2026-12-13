package tlm

import (
	"math"
)

// Adam is AdamW over the flat parameter vector. Decoupled weight decay
// applies to the ternary projections only.
type Adam struct {
	M, V   []float32
	T      int // updates applied
	B1, B2 float64
	Eps    float64
}

// NewAdam returns zeroed moments for n parameters.
func NewAdam(n int) *Adam {
	return &Adam{M: make([]float32, n), V: make([]float32, n), B1: 0.9, B2: 0.95, Eps: 1e-8}
}

// Update applies one step with learning rate lr and decay wd.
func (a *Adam) Update(m *Model, g []float32, lr, wd float64) {
	a.T++
	bc1 := 1 - math.Pow(a.B1, float64(a.T))
	bc2 := 1 - math.Pow(a.B2, float64(a.T))
	b1, b2 := float32(a.B1), float32(a.B2)
	step := float32(lr / bc1)
	ib2 := float32(1 / math.Sqrt(bc2))
	eps := float32(a.Eps)
	for _, t := range m.Tensors {
		decay := float32(1)
		if t.Linear {
			decay = float32(1 - lr*wd)
		}
		w := m.W[t.Off : t.Off+t.Size()]
		gg := g[t.Off : t.Off+t.Size()]
		mm := a.M[t.Off : t.Off+t.Size()]
		vv := a.V[t.Off : t.Off+t.Size()]
		parts := max(1, min(64, len(w)/4096))
		parallel(parts, func(c int) {
			i0, i1 := c*len(w)/parts, (c+1)*len(w)/parts
			for i := i0; i < i1; i++ {
				gi := gg[i]
				mi := b1*mm[i] + (1-b1)*gi
				vi := b2*vv[i] + (1-b2)*gi*gi
				mm[i], vv[i] = mi, vi
				w[i] = w[i]*decay - step*mi/(float32(math.Sqrt(float64(vi)))*ib2+eps)
			}
		})
	}
}

// norm2 is the L2 norm of v.
func norm2(v []float32) float64 {
	parts := 64
	s := make([]float64, parts)
	parallel(parts, func(c int) {
		var acc float64
		for _, x := range v[c*len(v)/parts : (c+1)*len(v)/parts] {
			acc += float64(x) * float64(x)
		}
		s[c] = acc
	})
	var t float64
	for _, x := range s {
		t += x
	}
	return math.Sqrt(t)
}

func scaleVec(v []float32, k float32) {
	parts := 64
	parallel(parts, func(c int) {
		for i := c * len(v) / parts; i < (c+1)*len(v)/parts; i++ {
			v[i] *= k
		}
	})
}
