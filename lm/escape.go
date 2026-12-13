package lm

import "math"

// Witten–Bell's escape weight T/(c+T) is a guess, and on repetitive text
// the long contexts it trusts are overconfident. FitEscape scales each
// layer's T by its own factor, fitted to leave-one-out training positions,
// so the gate split stays held out.
//
// Each layer is linear in what it receives from below. With the grammar
// mask S and w the true symbol,
//
//	p_k(w) = (c_k(w) + βT_k·p_{k−1}(w)) / (c_k + βT_k)
//	p_k(S) = (c_k(S) + βT_k·p_{k−1}(S)) / (c_k + βT_k),
//
// starting from 1/V and |S|/V, and the masked probability is p(w)/p(S). So
// four numbers per layer and position give the exact loss for any factors,
// without the full distribution: a fit over hundreds of thousands of
// positions costs milliseconds per try.

// escStat is one layer at one position, net of leave-one-out.
type escStat struct {
	layer                 uint8
	idx                   uint16  // escape factor index
	total, distinct, w, s float32 // c_k, T_k, c_k(w), c_k(S)
}

// escPos is a position's layers, as a range of stats, and |S|.
type escPos struct {
	lo, hi int32
	legal  float32
}

type escSet struct {
	pos   []escPos
	stats []escStat
}

// escStats collects the stats of the positions pos of docs, whose grammar
// states are sn, under leave-one-out.
func (g *NGram) escStats(docs []Doc, pos []position, sn []snap) escSet {
	var parts [nChunks]escSet
	parallel(len(pos), func(c, lo, hi int) {
		var es escSet
		var mask [V]bool
		for i := lo; i < hi; i++ {
			d := docs[pos[i].d]
			t := int(pos[i].t)
			sn[i].legal(&mask)
			legal := 0
			for _, m := range mask {
				if m {
					legal++
				}
			}
			p := escPos{lo: int32(len(es.stats)), legal: float32(legal)}
			g.chain(d, t, true, sn[i].schema, func(l *layer) {
				st := escStat{layer: uint8(l.i), idx: uint16(escIndex(l.i, l.total, l.distinct)),
					total: float32(l.total), distinct: float32(l.distinct)}
				for j, s := range l.n.sym {
					c := float32(l.cnt(j))
					if mask[s] {
						st.s += c
					}
					if s == l.w {
						st.w = c
					}
				}
				es.stats = append(es.stats, st)
			})
			p.hi = int32(len(es.stats))
			es.pos = append(es.pos, p)
		}
		parts[c] = es
	})
	var out escSet
	for _, p := range parts {
		off := int32(len(out.stats))
		for _, q := range p.pos {
			q.lo += off
			q.hi += off
			out.pos = append(out.pos, q)
		}
		out.stats = append(out.stats, p.stats...)
	}
	return out
}

// loss is the mean loss in nats at escape factors beta.
func (es *escSet) loss(beta []float64) float64 {
	var parts [nChunks]float64
	parallel(len(es.pos), func(c, lo, hi int) {
		var sum float64
		for _, p := range es.pos[lo:hi] {
			pw, ps := 1.0/V, float64(p.legal)/V
			for _, st := range es.stats[p.lo:p.hi] {
				bt := beta[st.idx] * float64(st.distinct)
				inv := 1 / (float64(st.total) + bt)
				pw = (float64(st.w) + bt*pw) * inv
				ps = (float64(st.s) + bt*ps) * inv
			}
			sum -= math.Log(pw / ps)
		}
		parts[c] = sum
	})
	var sum float64
	for _, p := range parts {
		sum += p
	}
	return sum / float64(max(len(es.pos), 1))
}

// grad is the mean loss in nats at beta and its gradient in log β, by
// reverse mode through each position's layers: with D = c_k + βT_k,
// ∂p_k/∂β = T_k(p_{k−1} − p_k)/D and ∂p_k/∂p_{k−1} = βT_k/D.
func (es *escSet) grad(beta, g []float64) float64 {
	var parts [nChunks][]float64
	var losses [nChunks]float64
	parallel(len(es.pos), func(c, lo, hi int) {
		gc := make([]float64, len(beta))
		var pw, ps [MaxOrder + MaxLong + 2]float64
		var sum float64
		for _, p := range es.pos[lo:hi] {
			st := es.stats[p.lo:p.hi]
			pw[0], ps[0] = 1.0/V, float64(p.legal)/V
			for k, x := range st {
				bt := beta[x.idx] * float64(x.distinct)
				inv := 1 / (float64(x.total) + bt)
				pw[k+1] = (float64(x.w) + bt*pw[k]) * inv
				ps[k+1] = (float64(x.s) + bt*ps[k]) * inv
			}
			K := len(st)
			sum -= math.Log(pw[K] / ps[K])
			gw, gs := -1/pw[K], 1/ps[K]
			for k := K - 1; k >= 0; k-- {
				x := st[k]
				b := beta[x.idx]
				bt := b * float64(x.distinct)
				inv := 1 / (float64(x.total) + bt)
				// derivative in log β is β·∂/∂β
				gc[x.idx] += b * float64(x.distinct) * inv * (gw*(pw[k]-pw[k+1]) + gs*(ps[k]-ps[k+1]))
				gw *= bt * inv
				gs *= bt * inv
			}
		}
		parts[c], losses[c] = gc, sum
	})
	clear(g)
	var loss float64
	for c := range parts {
		loss += losses[c]
		for i, x := range parts[c] {
			g[i] += x
		}
	}
	n := float64(max(len(es.pos), 1))
	for i := range g {
		g[i] /= n
	}
	return loss / n
}

// fit minimises the loss over the factors, in log β within [2⁻¹², 2¹²].
// First one factor per layer, by coordinate descent with a golden-section
// search per layer; then every bucket on its own, from there, by iRprop−
// on the exact gradient, keeping the best point seen. It returns the
// factors and the loss at 1 and at the fit.
func (es *escSet) fit(layers int) (beta []float64, before, after float64) {
	beta = make([]float64, layers*escBuckets)
	for i := range beta {
		beta[i] = 1
	}
	before = es.loss(beta)
	best := before
	const lo, hi = -12 * math.Ln2, 12 * math.Ln2
	gr := (math.Sqrt(5) - 1) / 2
	set := func(i int, x float64) {
		for j := i * escBuckets; j < (i+1)*escBuckets; j++ {
			beta[j] = x
		}
	}
	for sweep := 0; sweep < 6; sweep++ {
		start := best
		for i := 0; i < layers; i++ {
			old := beta[i*escBuckets]
			at := func(x float64) float64 {
				set(i, math.Exp(x))
				l := es.loss(beta)
				set(i, old)
				return l
			}
			a, b := lo, hi
			x1, x2 := b-gr*(b-a), a+gr*(b-a)
			f1, f2 := at(x1), at(x2)
			for b-a > 0.01 {
				if f1 < f2 {
					b, x2, f2 = x2, x1, f1
					x1 = b - gr*(b-a)
					f1 = at(x1)
				} else {
					a, x1, f1 = x1, x2, f2
					x2 = a + gr*(b-a)
					f2 = at(x2)
				}
			}
			x, f := x1, f1
			if f2 < f1 {
				x, f = x2, f2
			}
			if f < best { // never accept a worse value: the search is local
				set(i, math.Exp(x))
				best = f
			}
		}
		if start-best < 1e-6 {
			break
		}
	}

	n := len(beta)
	x := make([]float64, n)
	for i, b := range beta {
		x[i] = math.Log(b)
	}
	step := make([]float64, n)
	for i := range step {
		step[i] = 0.05
	}
	g, prev := make([]float64, n), make([]float64, n)
	bestX := append([]float64(nil), x...)
	cur := beta
	for it := 0; it < 200; it++ {
		for i := range x {
			cur[i] = math.Exp(x[i])
		}
		l := es.grad(cur, g)
		if l < best {
			best = l
			copy(bestX, x)
		}
		for i := range x {
			switch s := g[i] * prev[i]; {
			case s > 0:
				step[i] = math.Min(step[i]*1.2, 1)
			case s < 0:
				step[i] = math.Max(step[i]*0.5, 1e-4)
				g[i] = 0 // iRprop−: no move after a sign change
			}
			if g[i] > 0 {
				x[i] -= step[i]
			} else if g[i] < 0 {
				x[i] += step[i]
			}
			x[i] = math.Max(lo, math.Min(hi, x[i]))
		}
		copy(prev, g)
	}
	for i := range x {
		cur[i] = math.Exp(x[i])
	}
	if l := es.loss(cur); l < best {
		best = l
		copy(bestX, x)
	}
	for i := range beta {
		beta[i] = math.Exp(bestX[i])
	}
	return beta, before, best
}
