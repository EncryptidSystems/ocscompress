package lm

import (
	"fmt"
	"math"
	"math/rand/v2"
)

// MaxSpan is the longest embedding span. It covers a Hodge context of 4096
// and the system prompt this corpus writes in front of the question.
const MaxSpan = 8192

// Net is the bounded displacement. Its input is the embeddings of the last
// Ctx symbols, the embedding of the enclosing JSON key's bucket, the anchor
// features and the structure features. When Span is positive, a learned
// query pools the embeddings of the last Span symbols — the same table —
// and that vector is one more input. A byte older than Ctx still moves δ.
// It applies one SiLU layer and outputs δ = Bound·tanh(W2·h + B2), one
// entry per symbol.
type Net struct {
	Ctx, Dim, Hidden int
	KeyBuckets       int // key buckets; bucket 0 is "no key"
	Layers           int // anchor layers it reads features of (mix.go)
	Span             int // bytes pooled through E; 0 keeps the Ctx window only
	Bound            float64
	E                []float64 // V×Dim symbol embedding
	W1               []float64 // Hidden×inWidth
	B1               []float64 // Hidden
	W2               []float64 // V×Hidden
	B2               []float64 // V
	K                []float64 // KeyBuckets×Dim key embedding
	Q                []float64 // Dim query; nil when Span is 0
}

// NewNet builds a network whose output layer is zero, so δ = 0 and the
// mix is the anchor until it trains.
func NewNet(ctx, dim, hidden, keyBuckets, layers, span int, bound float64, rng *rand.Rand) (*Net, error) {
	if ctx < 1 || dim < 1 || hidden < 1 || keyBuckets < 1 || keyBuckets > 1<<16 || layers < 1 || span < 0 || span > MaxSpan {
		return nil, fmt.Errorf("lm: net ctx=%d dim=%d hidden=%d key buckets=%d layers=%d span=%d", ctx, dim, hidden, keyBuckets, layers, span)
	}
	if !(bound > 0) || math.IsInf(bound, 0) {
		return nil, fmt.Errorf("lm: bound %g must be positive and finite", bound)
	}
	n := &Net{Ctx: ctx, Dim: dim, Hidden: hidden, KeyBuckets: keyBuckets, Layers: layers, Span: span, Bound: bound}
	in := n.inWidth()
	n.E = make([]float64, V*dim)
	for i := range n.E {
		n.E[i] = rng.NormFloat64()
	}
	n.W1 = make([]float64, hidden*in)
	s := math.Sqrt(2 / float64(in))
	for i := range n.W1 {
		n.W1[i] = (rng.Float64()*2 - 1) * s
	}
	n.B1 = make([]float64, hidden)
	n.W2 = make([]float64, V*hidden)
	n.B2 = make([]float64, V)
	n.K = make([]float64, keyBuckets*dim)
	for i := range n.K {
		n.K[i] = rng.NormFloat64()
	}
	if span > 0 {
		n.Q = make([]float64, dim)
		for i := range n.Q {
			n.Q[i] = rng.NormFloat64()
		}
	}
	return n, nil
}

// inWidth is Ctx·Dim symbol inputs, Dim key inputs, then the features:
// the anchor's, the automaton's, and layerFeats per anchor layer. A span
// adds one more Dim, the pooled embedding.
func (n *Net) inWidth() int {
	w := (n.Ctx+1)*n.Dim + nFeat + nStruct + n.Layers*layerFeats
	if n.Span > 0 {
		w += n.Dim
	}
	return w
}

// params lists the parameter slices in a fixed order.
func (n *Net) params() [][]float64 {
	p := [][]float64{n.E, n.W1, n.B1, n.W2, n.B2, n.K}
	if n.Span > 0 {
		p = append(p, n.Q)
	}
	return p
}

func (n *Net) zeroLike() [][]float64 {
	ps := n.params()
	out := make([][]float64, len(ps))
	for i, p := range ps {
		out[i] = make([]float64, len(p))
	}
	return out
}

// scratch is one worker's buffers. g holds its accumulated gradient in the
// order of params.
type scratch struct {
	x, a1, h, dh, dx []float64
	z, delta, p, dz  []float64
	ctx              []uint16
	key              int
	spanSym          []uint16
	spanA            []float64 // attention over the span, after forward
	g                [][]float64
}

func (n *Net) newScratch() *scratch {
	in := n.inWidth()
	s := &scratch{
		x: make([]float64, in), a1: make([]float64, n.Hidden), h: make([]float64, n.Hidden),
		dh: make([]float64, n.Hidden), dx: make([]float64, in),
		z: make([]float64, V), delta: make([]float64, V), p: make([]float64, V), dz: make([]float64, V),
		ctx: make([]uint16, n.Ctx),
		g:   n.zeroLike(),
	}
	if n.Span > 0 {
		s.spanSym = make([]uint16, n.Span)
		s.spanA = make([]float64, n.Span)
	}
	return s
}

// forward writes δ for the position t of d, in grammar state sn, with the
// anchor b, into s.delta.
func (n *Net) forward(d Doc, t int, b *anchorBuf, sn snap, s *scratch) {
	dim, in := n.Dim, n.inWidth()
	for i := 0; i < n.Ctx; i++ {
		c := d.sym(t - 1 - i)
		s.ctx[i] = c
		copy(s.x[i*dim:(i+1)*dim], n.E[int(c)*dim:(int(c)+1)*dim])
	}
	s.key = int(sn.key)
	if s.key >= n.KeyBuckets {
		s.key = 0
	}
	off := n.Ctx * dim
	copy(s.x[off:off+dim], n.K[s.key*dim:(s.key+1)*dim])
	off += dim
	copy(s.x[off:], b.feat[:])
	sf := sn.features()
	copy(s.x[off+nFeat:], sf[:])
	copy(s.x[off+nFeat+nStruct:], b.lf)
	if n.Span > 0 {
		n.attend(d, t, s, s.x[in-dim:in])
	}
	for j := 0; j < n.Hidden; j++ {
		a := n.B1[j]
		row := n.W1[j*in : (j+1)*in]
		for i, x := range s.x {
			a += row[i] * x
		}
		s.a1[j] = a
		s.h[j] = silu(a)
	}
	for v := 0; v < V; v++ {
		z := n.B2[v]
		row := n.W2[v*n.Hidden : (v+1)*n.Hidden]
		for j, h := range s.h {
			z += row[j] * h
		}
		s.z[v] = z
	}
	for v, z := range s.z {
		s.delta[v] = n.Bound * math.Tanh(z)
	}
}

// backward adds the gradient of the loss into s.g, given dδ in s.dz.
// It must follow forward on the same position.
func (n *Net) backward(s *scratch) {
	dim, in, H := n.Dim, n.inWidth(), n.Hidden
	gE, gW1, gB1, gW2, gB2, gK := s.g[0], s.g[1], s.g[2], s.g[3], s.g[4], s.g[5]
	for j := range s.dh {
		s.dh[j] = 0
	}
	// dδ/dz = Bound·(1 − tanh²) = Bound − δ²/Bound; s.z now holds dL/dz.
	for v := range s.z {
		s.z[v] = s.dz[v] * (n.Bound - s.delta[v]*s.delta[v]/n.Bound)
	}
	for v := 0; v < V; v++ {
		dz := s.z[v]
		if dz == 0 {
			continue
		}
		gB2[v] += dz
		row := n.W2[v*H : (v+1)*H]
		grow := gW2[v*H : (v+1)*H]
		for j, h := range s.h {
			grow[j] += dz * h
			s.dh[j] += dz * row[j]
		}
	}
	for i := range s.dx {
		s.dx[i] = 0
	}
	for j := 0; j < H; j++ {
		da := s.dh[j] * siluD(s.a1[j])
		if da == 0 {
			continue
		}
		gB1[j] += da
		row := n.W1[j*in : (j+1)*in]
		grow := gW1[j*in : (j+1)*in]
		for i, x := range s.x {
			grow[i] += da * x
			s.dx[i] += da * row[i]
		}
	}
	for i := 0; i < n.Ctx; i++ {
		c := int(s.ctx[i])
		dst := gE[c*dim : (c+1)*dim]
		for k, v := range s.dx[i*dim : (i+1)*dim] {
			dst[k] += v
		}
	}
	dst := gK[s.key*dim : (s.key+1)*dim]
	for k, v := range s.dx[n.Ctx*dim : (n.Ctx+1)*dim] {
		dst[k] += v
	}
	if n.Span == 0 {
		return
	}
	n.attendBack(s, s.dx[in-dim:in], s.g[len(s.g)-1], gE)
}

// attend writes the pooled embedding of the last Span symbols into dst.
// The score of a byte is the dot of Q with its row of E, then softmax.
func (n *Net) attend(d Doc, t int, s *scratch, dst []float64) {
	dim := n.Dim
	max := math.Inf(-1)
	for i := 0; i < n.Span; i++ {
		c := d.sym(t - 1 - i)
		s.spanSym[i] = c
		e := n.E[int(c)*dim : (int(c)+1)*dim]
		dot := 0.0
		for k := 0; k < dim; k++ {
			dot += n.Q[k] * e[k]
		}
		s.spanA[i] = dot
		if dot > max {
			max = dot
		}
	}
	var sum float64
	for i, z := range s.spanA {
		e := math.Exp(z - max)
		s.spanA[i] = e
		sum += e
	}
	inv := 1 / sum
	for i := range dst {
		dst[i] = 0
	}
	for i := 0; i < n.Span; i++ {
		a := s.spanA[i] * inv
		s.spanA[i] = a
		e := n.E[int(s.spanSym[i])*dim : (int(s.spanSym[i])+1)*dim]
		for k := 0; k < dim; k++ {
			dst[k] += a * e[k]
		}
	}
}

// attendBack adds the gradient of the pooled embedding. dpool is ∂L/∂pool.
// a is the attention forward left in s.spanA.
func (n *Net) attendBack(s *scratch, dpool, gQ, gE []float64) {
	dim := n.Dim
	var mean float64
	for i := 0; i < n.Span; i++ {
		e := n.E[int(s.spanSym[i])*dim : (int(s.spanSym[i])+1)*dim]
		dot := 0.0
		for k := 0; k < dim; k++ {
			dot += dpool[k] * e[k]
		}
		mean += s.spanA[i] * dot
	}
	for i := 0; i < n.Span; i++ {
		c := int(s.spanSym[i])
		e := n.E[c*dim : (c+1)*dim]
		dot := 0.0
		for k := 0; k < dim; k++ {
			dot += dpool[k] * e[k]
		}
		ds := s.spanA[i] * (dot - mean)
		row := gE[c*dim : (c+1)*dim]
		a := s.spanA[i]
		for k := 0; k < dim; k++ {
			gQ[k] += ds * e[k]
			row[k] += a*dpool[k] + ds*n.Q[k]
		}
	}
}

// mixLoss writes the mixed distribution softmax(log anchor + λδ) into s.p
// and returns −log s.p[w]. anchor holds log-probabilities.
func mixLoss(logA, delta []float64, lambda float64, w uint16, p []float64) float64 {
	max := math.Inf(-1)
	for v := 0; v < V; v++ {
		l := logA[v] + lambda*delta[v]
		p[v] = l
		if l > max {
			max = l
		}
	}
	var sum float64
	for v := 0; v < V; v++ {
		p[v] = math.Exp(p[v] - max)
		sum += p[v]
	}
	inv := 1 / sum
	for v := 0; v < V; v++ {
		p[v] *= inv
	}
	return max + math.Log(sum) - logA[w] - lambda*delta[w]
}

func silu(z float64) float64 {
	if z > 20 {
		return z
	}
	if z < -20 {
		return z * math.Exp(z)
	}
	return z / (1 + math.Exp(-z))
}

func siluD(z float64) float64 {
	var s float64
	if z >= 0 {
		s = 1 / (1 + math.Exp(-z))
	} else {
		e := math.Exp(z)
		s = e / (1 + e)
	}
	return s * (1 + z*(1-s))
}
