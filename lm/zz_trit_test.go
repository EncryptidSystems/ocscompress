package lm

import (
	"math"
	"os"
	"testing"
)

// tritQuant replaces e (one context's per-follower values) by a + Σ_l s_l q_l,
// q_l ∈ {−1,0,1}, each limb coding the residual of the ones before it; a is
// the mean, s_l the least-squares scale for its codes (Lloyd iterations).
func tritQuant(e []float64, limbs int, out []float64) {
	n := len(e)
	if n == 0 {
		return
	}
	var a float64
	for _, x := range e {
		a += x
	}
	a /= float64(n)
	for i := range out[:n] {
		out[i] = a
	}
	if limbs < 0 { // exact
		copy(out, e)
		return
	}
	res := make([]float64, n)
	q := make([]float64, n)
	for l := 0; l < limbs; l++ {
		var m float64
		for i := range res {
			res[i] = e[i] - out[i]
			m += math.Abs(res[i])
		}
		m /= float64(n)
		if m == 0 {
			break
		}
		s := m
		for it := 0; it < 6; it++ {
			var num, den float64
			for i, r := range res {
				q[i] = math.Max(-1, math.Min(1, math.Round(r/s)))
				num += r * q[i]
				den += q[i] * q[i]
			}
			if den == 0 {
				break
			}
			s = num / den
		}
		for i := range res {
			out[i] += s * q[i]
		}
	}
}

func TestZZTrit(t *testing.T) {
	path := os.Getenv("OCS_PROBE")
	if path == "" {
		t.Skip()
	}
	raws, _, _ := LoadCorpus([]string{path}, LoadOptions{})
	c := NewCorpus(raws)
	cfg := DefaultConfig()
	g, _ := BuildNGram(c.Train, cfg.Order)
	g.Cont = true
	g.buildCont()
	g.countSchema(c.Train, 256)
	g.countLong(c.Train, cfg.Long, cfg.MinLong)
	g.countWords(c.Train, cfg.Words, cfg.MinLong)
	xt := newIndex(c.Train)
	nf := min(int64(1<<20), xt.total())
	fp := make([]position, nf)
	for i := range fp {
		fp[i] = xt.at(int64(i) * xt.total() / nf)
	}
	fs := make([]snap, nf)
	fillSnaps(c.Train, fp, 256, fs)
	es := g.escStats(c.Train, fp, fs)
	g.Escape, _, _ = es.fit(g.layers())

	docs := c.Gate
	x := newIndex(docs)
	n := min(int64(100000), x.total())
	pos := make([]position, n)
	for i := range pos {
		pos[i] = x.at(int64(i) * x.total() / n)
	}
	sn := make([]snap, n)
	fillSnaps(docs, pos, 256, sn)
	settings := []int{-1, 1, 2, 3}
	var parts [nChunks][5]float64
	parallel(int(n), func(ch, lo, hi int) {
		p := make([]float64, V)
		ref := make([]float64, V)
		acc := make([][]float64, len(settings))
		for i := range acc {
			acc[i] = make([]float64, V)
		}
		e := make([]float64, V)
		qo := make([]float64, V)
		var mask [V]bool
		for i := lo; i < hi; i++ {
			d := docs[pos[i].d]
			tt := int(pos[i].t)
			w := d[tt]
			sn[i].legal(&mask)
			g.Dist(d, tt, false, &mask, sn[i].schema, ref)
			parts[ch][0] -= math.Log2(ref[w])
			for v := range p {
				p[v] = 1.0 / V
			}
			for _, a := range acc {
				clear(a)
			}
			g.chain(d, tt, false, sn[i].schema, func(l *layer) {
				beta := g.escape(l.i, l.total, l.distinct)
				bt := beta * l.distinct
				for j, s := range l.n.sym {
					e[j] = math.Log1p(l.cnt(j) / (bt * p[s]))
				}
				k := len(l.n.sym)
				for si, lim := range settings {
					tritQuant(e[:k], lim, qo)
					for j, s := range l.n.sym {
						acc[si][s] += qo[j]
					}
				}
				inv := 1 / (l.total + bt)
				for v := range p {
					p[v] *= bt * inv
				}
				for j, s := range l.n.sym {
					p[s] += l.cnt(j) * inv
				}
			})
			for si := range settings {
				a := acc[si]
				mx := math.Inf(-1)
				for v := range a {
					if mask[v] {
						mx = math.Max(mx, a[v])
					}
				}
				var z float64
				for v := range a {
					if mask[v] {
						z += math.Exp(a[v] - mx)
					}
				}
				parts[ch][si+1] += -(a[w] - mx - math.Log(z)) / math.Ln2
			}
		}
	})
	var tot [5]float64
	for _, pp := range parts {
		for k := range tot {
			tot[k] += pp[k]
		}
	}
	t.Logf("anchor %.4f bits", tot[0]/float64(n))
	for si, lim := range settings {
		t.Logf("limbs %2d: %.4f bits", lim, tot[si+1]/float64(n))
	}
}
