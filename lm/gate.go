package lm

import (
	"math"
	"sync"
)

// nChunks is the number of pieces a batch is split into. Each piece is
// summed on its own and the pieces are added in order, so results do not
// depend on the number of cores.
const nChunks = 16

// parallel runs f on nChunks contiguous pieces of 0..n.
func parallel(n int, f func(c, lo, hi int)) {
	var wg sync.WaitGroup
	for c := 0; c < nChunks; c++ {
		lo, hi := c*n/nChunks, (c+1)*n/nChunks
		if lo == hi {
			continue
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			f(c, lo, hi)
		}()
	}
	wg.Wait()
}

// position is symbol t of document d.
type position struct{ d, t int32 }

// gateSet caches the gate split: the anchor's log-probabilities (fixed)
// and the network's δ (refreshed at each checkpoint), in float32. The
// network's per-layer inputs are recomputed at each refresh rather than
// stored.
type gateSet struct {
	g     *NGram
	docs  []Doc
	pos   []position
	sn    []snap
	w     []uint16
	logA  []float32
	delta []float32
	bufs  [nChunks]*anchorBuf
}

// newGateSet takes every position of docs, or an even spread of max of
// them. docs must be checked; their grammar has keyBuckets key buckets.
func newGateSet(g *NGram, docs []Doc, keyBuckets, max int) *gateSet {
	x := newIndex(docs)
	total := x.total()
	n := int(total)
	if max > 0 && total > int64(max) {
		n = max
	}
	all := make([]position, n)
	for i := range all {
		all[i] = x.at(int64(i) * total / int64(n))
	}
	gs := &gateSet{g: g, docs: docs, pos: all, sn: make([]snap, n), w: make([]uint16, n),
		logA: make([]float32, n*V), delta: make([]float32, n*V)}
	for c := range gs.bufs {
		gs.bufs[c] = newAnchorBuf(g.layers())
	}
	fillSnaps(docs, all, keyBuckets, gs.sn)
	parallel(n, func(c, lo, hi int) {
		b := gs.bufs[c]
		for i := lo; i < hi; i++ {
			ps := all[i]
			d := docs[ps.d]
			b.fill(g, d, int(ps.t), false, gs.sn[i])
			gs.w[i] = d[ps.t]
			for v, l := range b.logA {
				gs.logA[i*V+v] = float32(l)
			}
		}
	})
	return gs
}

// refresh recomputes δ with the current weights.
func (gs *gateSet) refresh(n *Net, sc []*scratch) {
	parallel(len(gs.pos), func(c, lo, hi int) {
		s, b := sc[c], gs.bufs[c]
		for i := lo; i < hi; i++ {
			ps := gs.pos[i]
			d := gs.docs[ps.d]
			b.fill(gs.g, d, int(ps.t), false, gs.sn[i])
			n.forward(d, int(ps.t), b, gs.sn[i], s)
			for v, x := range s.delta {
				gs.delta[i*V+v] = float32(x)
			}
		}
	})
}

// at is the mean loss of the mix at λ and its first two derivatives in λ.
// With l_v = log p_anchor(v) + λδ_v and p = softmax(l), the loss at a
// position is logsumexp(l) − l_w, its derivative E_p[δ] − δ_w, and its
// second derivative Var_p[δ] ≥ 0, so the loss is convex in λ.
func (gs *gateSet) at(lambda float64) (loss, d1, d2 float64) {
	n := len(gs.pos)
	if n == 0 {
		return 0, 0, 0
	}
	var parts [nChunks][3]float64
	parallel(n, func(c, lo, hi int) {
		l := make([]float64, V)
		var s0, s1, s2 float64
		for i := lo; i < hi; i++ {
			a := gs.logA[i*V : (i+1)*V]
			dl := gs.delta[i*V : (i+1)*V]
			max := math.Inf(-1)
			for v := range l {
				l[v] = float64(a[v]) + lambda*float64(dl[v])
				if l[v] > max {
					max = l[v]
				}
			}
			var z, m1, m2 float64
			for v := range l {
				e := math.Exp(l[v] - max)
				z += e
				x := float64(dl[v])
				m1 += e * x
				m2 += e * x * x
			}
			m1 /= z
			m2 /= z
			w := gs.w[i]
			s0 += max + math.Log(z) - l[w]
			s1 += m1 - float64(dl[w])
			s2 += m2 - m1*m1
		}
		parts[c] = [3]float64{s0, s1, s2}
	})
	for _, p := range parts {
		loss += p[0]
		d1 += p[1]
		d2 += p[2]
	}
	inv := 1 / float64(n)
	return loss * inv, d1 * inv, d2 * inv
}

// fitLambda minimises the gate loss over λ in [0, 1], hodgemix's gate: it
// never amplifies the network, and it is 0 when any use of the network
// raises the loss. It returns λ, the loss there, and the anchor's loss (λ = 0).
func (gs *gateSet) fitLambda() (lambda, loss, anchor float64) {
	l0, g0, h0 := gs.at(0)
	if !(g0 < 0) {
		return 0, l0, l0
	}
	l1, g1, _ := gs.at(1)
	if !(g1 > 0) {
		if l1 <= l0 {
			return 1, l1, l0
		}
		return 0, l0, l0
	}
	lo, hi := 0.0, 1.0
	bestL, best := l0, 0.0
	if l1 < bestL {
		bestL, best = l1, 1
	}
	x := 0.5
	if h0 > 0 {
		if nx := -g0 / h0; nx > lo && nx < hi {
			x = nx
		}
	}
	for it := 0; it < 50; it++ {
		l, g, h := gs.at(x)
		if l < bestL {
			bestL, best = l, x
		}
		if g > 0 {
			hi = x
		} else {
			lo = x
		}
		if math.Abs(g) < 1e-12 || hi-lo < 1e-9 {
			break
		}
		nx := x - g/h
		if !(h > 0) || !(nx > lo && nx < hi) {
			nx = 0.5 * (lo + hi)
		}
		x = nx
	}
	return best, bestL, l0
}
