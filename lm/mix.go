package lm

import "math"

// The network reads, besides the anchor's summary features, three numbers
// per anchor layer: whether the layer was used and its total and distinct
// counts (net of leave-one-out). A network that also reweighted the
// layers' distributions was tried and removed: on the 431 MB corpus the
// best convex reweighting of the layers, fitted directly, gains under
// 0.002 bits per byte over the fitted escape factors, and the trained one
// gained nothing while slowing scoring by 70%.

// layerFeats is the number of network inputs per anchor layer.
const layerFeats = 3

// anchorBuf is the anchor at one position, as the network and the mix
// read it.
type anchorBuf struct {
	mask [V]bool
	p    []float64 // the masked anchor
	logA []float64 // its logarithm; −Inf where masked
	lf   []float64 // layers()·layerFeats
	feat [nFeat]float64
}

func newAnchorBuf(layers int) *anchorBuf {
	return &anchorBuf{p: make([]float64, V), logA: make([]float64, V), lf: make([]float64, layers*layerFeats)}
}

// fill computes the anchor at position t of d in grammar state st; loo
// removes the position's own count.
func (b *anchorBuf) fill(g *NGram, d Doc, t int, loo bool, st snap) {
	st.legal(&b.mask)
	b.feat = g.dist(d, t, loo, &b.mask, st.schema, b.p, b.lf)
	for v, q := range b.p {
		b.logA[v] = math.Log(q)
	}
}
