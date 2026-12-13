package tlm

import (
	"fmt"
	"math"
	"slices"
	"sort"
	"sync"
)

// NGram is an interpolated absolute-discounting token n-gram model of
// order 2..4, counted from a token sample. It is the teacher that FitNGram
// writes into a model's weights: Prob gives the whole next-token
// distribution after a context, which the model learns as a soft target.
//
// Every n-gram is a uint64 key with 15 bits per token, the first token
// highest, so the n-grams that share a context are one contiguous run of
// the sorted keys.
type NGram struct {
	Order int
	V     int
	Total int64
	Uni   []float32  // smoothed unigram distribution
	Keys  [][]uint64 // Keys[n], n = 2..Order: distinct n-grams, sorted
	Cnts  [][]uint32 // their counts
	D     []float64  // D[n]: the absolute discount of order n
}

const ngBits = 15

// CountNGram counts the n-grams of tokens up to order (2..4). The vocabulary
// must fit 15 bits.
func CountNGram(tokens []uint16, order, vocab int) (*NGram, error) {
	if order < 2 || order > 4 {
		return nil, fmt.Errorf("tlm: n-gram order %d (have 2..4)", order)
	}
	if vocab > 1<<ngBits {
		return nil, fmt.Errorf("tlm: vocabulary %d does not fit %d bits", vocab, ngBits)
	}
	n := len(tokens) - order + 1
	if n < 1 {
		return nil, fmt.Errorf("tlm: %d tokens", len(tokens))
	}
	g := &NGram{Order: order, V: vocab, Total: int64(len(tokens)),
		Keys: make([][]uint64, order+1), Cnts: make([][]uint32, order+1), D: make([]float64, order+1)}
	uc := make([]int64, vocab)
	for _, t := range tokens {
		uc[t]++
	}
	g.Uni = make([]float32, vocab)
	den := float64(len(tokens)) + 0.5*float64(vocab)
	for i, c := range uc {
		g.Uni[i] = float32((float64(c) + 0.5) / den)
	}
	// Keys of the top order, bucketed by the first token's high bits, then
	// sorted bucket by bucket on all cores: the result is sorted.
	const nb = 256
	shift := uint(ngBits*order - 8)
	key := func(i int) uint64 {
		var k uint64
		for j := 0; j < order; j++ {
			k = k<<ngBits | uint64(tokens[i+j])
		}
		return k
	}
	keys := make([]uint64, n)
	// Scatter in parallel: each worker owns a range of positions and its
	// own write cursors, sized by a counting pass over the same range.
	const parts = 24
	var pc [parts][nb]int
	parallel(parts, func(w int) {
		i0, i1 := w*n/parts, (w+1)*n/parts
		for i := i0; i < i1; i++ {
			pc[w][uint64(tokens[i])>>(ngBits-8)]++
		}
	})
	var start [nb + 1]int
	for b := 0; b < nb; b++ {
		start[b+1] = start[b]
		for w := 0; w < parts; w++ {
			start[b+1] += pc[w][b]
		}
	}
	var cur [parts][nb]int
	for b := 0; b < nb; b++ {
		at := start[b]
		for w := 0; w < parts; w++ {
			cur[w][b] = at
			at += pc[w][b]
		}
	}
	parallel(parts, func(w int) {
		i0, i1 := w*n/parts, (w+1)*n/parts
		c := &cur[w]
		for i := i0; i < i1; i++ {
			k := key(i)
			b := k >> shift
			keys[c[b]] = k
			c[b]++
		}
	})
	parallel(nb, func(b int) { slices.Sort(keys[start[b]:start[b+1]]) })
	for o := order; o >= 2; o-- {
		s := uint(ngBits * (order - o))
		var ks []uint64
		var cs []uint32
		for i := 0; i < len(keys); {
			k := keys[i] >> s
			j := i + 1
			for j < len(keys) && keys[j]>>s == k {
				j++
			}
			ks = append(ks, k)
			cs = append(cs, uint32(j-i))
			i = j
		}
		g.Keys[o], g.Cnts[o] = slices.Clip(ks), slices.Clip(cs)
		var n1, n2 float64
		for _, c := range cs {
			switch c {
			case 1:
				n1++
			case 2:
				n2++
			}
		}
		g.D[o] = 0.75
		if n1 > 0 {
			g.D[o] = n1 / (n1 + 2*n2)
		}
	}
	return g, nil
}

// Distinct is the number of distinct n-grams of order o.
func (g *NGram) Distinct(o int) int { return len(g.Keys[o]) }

// run is the range of order-o n-grams whose context is ctx (o−1 tokens).
func (g *NGram) run(o int, ctx []int32) (lo, hi int) {
	var c uint64
	for _, t := range ctx {
		c = c<<ngBits | uint64(t)
	}
	ks := g.Keys[o]
	a, b := c<<ngBits, (c+1)<<ngBits
	lo = sort.Search(len(ks), func(i int) bool { return ks[i] >= a })
	hi = lo + sort.Search(len(ks)-lo, func(i int) bool { return ks[lo+i] >= b })
	return lo, hi
}

// Prob writes the next-token distribution after ctx (most recent token
// last; only the last Order−1 tokens count) into p, which has V entries.
func (g *NGram) Prob(ctx []int32, p []float32) {
	copy(p, g.Uni)
	if len(ctx) > g.Order-1 {
		ctx = ctx[len(ctx)-(g.Order-1):]
	}
	for k := 1; k <= len(ctx); k++ {
		o := k + 1
		lo, hi := g.run(o, ctx[len(ctx)-k:])
		if lo == hi {
			return // a longer context has not been seen either
		}
		var tot float64
		for _, c := range g.Cnts[o][lo:hi] {
			tot += float64(c)
		}
		d := g.D[o]
		gamma := float32(d * float64(hi-lo) / tot)
		for i := range p {
			p[i] *= gamma
		}
		mask := uint64(1)<<ngBits - 1
		for i := lo; i < hi; i++ {
			p[g.Keys[o][i]&mask] += float32((float64(g.Cnts[o][i]) - d) / tot)
		}
	}
}

// ProbOf is Prob for one next token y.
func (g *NGram) ProbOf(ctx []int32, y int32) float64 {
	p := float64(g.Uni[y])
	if len(ctx) > g.Order-1 {
		ctx = ctx[len(ctx)-(g.Order-1):]
	}
	for k := 1; k <= len(ctx); k++ {
		o := k + 1
		lo, hi := g.run(o, ctx[len(ctx)-k:])
		if lo == hi {
			break
		}
		var tot, cy float64
		mask := uint64(1)<<ngBits - 1
		for i := lo; i < hi; i++ {
			c := float64(g.Cnts[o][i])
			tot += c
			if int32(g.Keys[o][i]&mask) == y {
				cy = c
			}
		}
		d := g.D[o]
		p = math.Max(cy-d, 0)/tot + d*float64(hi-lo)/tot*p
	}
	return p
}

// CrossEntropy is the teacher's mean −ln p over tokens (each predicted from
// the tokens before it), in nats per token.
func (g *NGram) CrossEntropy(tokens []int32) float64 {
	n := len(tokens) - 1
	var mu sync.Mutex
	var sum float64
	rows(n, func(i0, i1 int) {
		var s float64
		for i := i0; i < i1; i++ {
			c := tokens[max(0, i+2-g.Order) : i+1]
			s -= math.Log(g.ProbOf(c, tokens[i+1]))
		}
		mu.Lock()
		sum += s
		mu.Unlock()
	})
	return sum / float64(n)
}
