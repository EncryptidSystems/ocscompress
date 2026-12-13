package tlm

import (
	"math"
	"sync"
)

// StepSoft is Step with soft targets: row i (of B×T) is taught the whole
// distribution fill(i, dst) writes (V entries summing to 1), with weight
// w[i] (0 = no target). The loss is the weighted mean cross-entropy
// −Σ p ln q; with grad it adds scale × its gradient (q − p per row). It
// returns the weighted mean cross-entropy and the targets' weighted mean
// entropy, so ce − ent is the mean KL from the teacher.
func (p *Pass) StepSoft(tokens []int32, w []float32, fill func(i int, dst []float32), grad []float32, scale float32) (ce, ent float64) {
	p.forward(tokens)
	m, c := p.m, p.m.Cfg
	D, V := c.D, c.Vocab
	emb := M(m.T(m.Tensors[m.Emb]), V, D)
	var wsum float64
	for _, x := range w[:p.N] {
		wsum += float64(x)
	}
	if wsum == 0 {
		clear(p.dhf)
		return 0, 0
	}
	var mu sync.Mutex
	for r0 := 0; r0 < p.N; r0 += headChunk {
		r1 := min(p.N, r0+headChunk)
		n := r1 - r0
		lg := p.logits[:n*V]
		hc := M(p.hf[r0*D:r1*D], n, D)
		Gemm(M(lg, n, V), hc, emb.Tr(), false)
		rows(n, func(i0, i1 int) {
			var pce, pent float64
			tgt := make([]float32, V)
			for i := i0; i < i1; i++ {
				z := lg[i*V : i*V+V]
				wi := w[r0+i]
				if wi == 0 {
					clear(z)
					continue
				}
				fill(r0+i, tgt)
				mx := z[0]
				for _, v := range z {
					if v > mx {
						mx = v
					}
				}
				var s float64
				for _, v := range z {
					s += math.Exp(float64(v - mx))
				}
				lse := float64(mx) + math.Log(s)
				var rce, rent float64
				for j, pj := range tgt {
					if pj > 0 {
						rce += float64(pj) * (lse - float64(z[j]))
						rent -= float64(pj) * math.Log(float64(pj))
					}
				}
				pce += float64(wi) * rce
				pent += float64(wi) * rent
				k := scale * wi / float32(wsum)
				for j := range z {
					z[j] = k * (float32(math.Exp(float64(z[j])-lse)) - tgt[j])
				}
			}
			mu.Lock()
			ce += pce
			ent += pent
			mu.Unlock()
		})
		if grad != nil {
			Gemm(M(p.dhf[r0*D:r1*D], n, D), M(lg, n, V), emb, false)
			Gemm(M(m.Of(grad, m.Emb), V, D), M(lg, n, V).Tr(), hc, true)
		}
	}
	if grad != nil {
		p.backward(grad)
	}
	return ce / wsum, ent / wsum
}
