package lm

import (
	"fmt"
	"math"
	"math/bits"
	"slices"
	"sync"
	"sync/atomic"
)

// MaxOrder is the largest n-gram order: a context of up to 7 symbols packs
// into a uint64 key at 9 bits per symbol.
const MaxOrder = 8

// NGram is an interpolated Witten–Bell model. With context h of length k
// and h' its last k−1 symbols,
//
//	p(v | h) = (c(h, v) + T(h)·p(v | h')) / (c(h) + T(h)),
//
// where c counts training events and T(h) is the number of distinct
// symbols seen after h. Below the empty context is the uniform 1/V, so
// every symbol has positive probability. A context never seen falls back
// to the shorter one.
//
// Context holds the exact byte contexts of length 0..Order−1, keyed as
// ctxStep packs them. Long continues the chain with longer contexts, of
// the lengths in Long, each keyed by a 55-bit hash of its bytes
// (longKey). Most long contexts occur once, so a long table is stored only
// when its context occurs at least MinLong times, and it is used only
// when its count, net of the position being predicted under leave-one-out,
// is at least MinLong. That is the same rule at training and at test, so
// leave-one-out stays exact. The chain stops at the first length whose
// table is missing or not used.
//
// Schema holds the key-schema counts, keyed by snap.schema: which key, ','
// or '}' follows in that object context. Where a position has a schema
// context, it is one more Witten–Bell layer, above the longest byte
// context: it backs off to the byte n-gram exactly as each byte context
// backs off to the shorter one.
type NGram struct {
	Order      int
	Context    *Counts
	Long       []int
	MinLong    int
	LongCounts []*Counts
	Cont       bool      // exact layers below the top use continuation counts
	Words      int       // word-context layers (word.go), 0..MaxWords
	WordCounts []*Counts // one per word layer
	Schema     *Counts
	// Escape scales each layer's escape weight: Witten–Bell's T becomes
	// β·T, with β chosen by the layer (the exact contexts by length, then
	// the long ones, then the schema) and by escBucket of the table's
	// total and distinct count, as PPM's secondary escape estimation does.
	// Nil is 1 everywhere.
	Escape []float64

	cont []uint32 // continuation counts aligned with Context.Cnt (buildCont)
}

// Escape buckets: a table's total in log₂ steps and its number of distinct
// followers in log₂ steps.
const (
	escTotals   = 12
	escDistinct = 6
	escBuckets  = escTotals * escDistinct
)

func escBucket(total, distinct float64) int {
	tb := min(bits.Len(uint(total)), escTotals-1)
	db := min(bits.Len(uint(distinct)-1), escDistinct-1)
	return tb*escDistinct + db
}

// escape is the escape factor of layer i with that table.
func (g *NGram) escape(i int, total, distinct float64) float64 {
	if g.Escape == nil {
		return 1
	}
	return g.Escape[escIndex(i, total, distinct)]
}

// escIndex is the escape factor's index for layer i with that table.
func escIndex(i int, total, distinct float64) int { return i*escBuckets + escBucket(total, distinct) }

// MaxLong is the longest long context.
const MaxLong = 64

const longSeed = 0x6a09e667f3bcc909

// longStep extends a long-context hash by the next symbol back.
func longStep(h uint64, s uint16) uint64 { return slotHash(h ^ (uint64(s)+1)*0x9e3779b97f4a7c15) }

// longKey is the key of the k symbols before t.
func longKey(d Doc, t, k int) uint64 {
	h := uint64(longSeed)
	for j := 0; j < k; j++ {
		h = longStep(h, d.sym(t-j-1))
	}
	return h >> 9
}

// checkLong reports whether long context lengths suit an n-gram of order.
func checkLong(order int, long []int, minLong int) error {
	for i, k := range long {
		if k < order || k > MaxLong || (i > 0 && k <= long[i-1]) {
			return fmt.Errorf("lm: long context lengths %v must increase, from at least the order %d, to at most %d", long, order, MaxLong)
		}
	}
	if len(long) > 0 && minLong < 1 {
		return fmt.Errorf("lm: long contexts need a minimum count of at least 1, not %d", minLong)
	}
	return nil
}

// check validates an n-gram read from a file and indexes its tables.
func (g *NGram) check() error {
	if err := g.checkTables(); err != nil {
		return err
	}
	g.buildCont()
	return nil
}

func (g *NGram) checkTables() error {
	if g.Order < 1 || g.Order > MaxOrder {
		return fmt.Errorf("lm: n-gram order %d outside 1..%d", g.Order, MaxOrder)
	}
	if err := checkLong(g.Order, g.Long, g.MinLong); err != nil {
		return err
	}
	if g.Escape != nil {
		if len(g.Escape) != g.layers()*escBuckets {
			return fmt.Errorf("lm: %d escape factors for %d layers", len(g.Escape), g.layers())
		}
		for _, b := range g.Escape {
			if !(b > 0) || math.IsInf(b, 0) {
				return fmt.Errorf("lm: escape factor %g", b)
			}
		}
	}
	if g.Words < 0 || g.Words > MaxWords || len(g.WordCounts) != g.Words {
		return fmt.Errorf("lm: %d word layers with %d tables", g.Words, len(g.WordCounts))
	}
	if g.Words > 0 && g.MinLong < 1 {
		return fmt.Errorf("lm: word contexts need a minimum count of at least 1")
	}
	if len(g.LongCounts) != len(g.Long) {
		return fmt.Errorf("lm: %d long tables for %d lengths", len(g.LongCounts), len(g.Long))
	}
	ptrs := []**Counts{&g.Context, &g.Schema}
	for i := range g.LongCounts {
		ptrs = append(ptrs, &g.LongCounts[i])
	}
	for i := range g.WordCounts {
		ptrs = append(ptrs, &g.WordCounts[i])
	}
	for _, c := range ptrs {
		if *c == nil {
			*c = &Counts{}
		}
		if err := (*c).index(); err != nil {
			return err
		}
	}
	return nil
}

// countLong adds long contexts of the lengths in long to g, keeping the
// tables of contexts that occur at least minLong times.
func (g *NGram) countLong(docs []Doc, long []int, minLong int) error {
	if err := checkLong(g.Order, long, minLong); err != nil {
		return err
	}
	g.Long, g.MinLong, g.LongCounts = append([]int(nil), long...), minLong, nil
	for _, k := range long {
		c, err := countSorted(docs, minLong, func(d Doc, t int) (uint64, bool) { return longKey(d, t, k), true })
		if err != nil {
			return err
		}
		g.LongCounts = append(g.LongCounts, c)
	}
	return nil
}

// countWords adds words word-context layers to g, keeping the tables of
// contexts that occur at least minCount times. It sets MinLong, which the
// long contexts share; call it after countLong.
func (g *NGram) countWords(docs []Doc, words, minCount int) error {
	if words < 0 || words > MaxWords || (words > 0 && minCount < 1) {
		return fmt.Errorf("lm: %d word layers, minimum count %d", words, minCount)
	}
	if len(g.Long) > 0 && minCount != g.MinLong {
		return fmt.Errorf("lm: word and long contexts share one minimum count")
	}
	g.Words, g.WordCounts = words, nil
	if words > 0 {
		g.MinLong = minCount
	}
	for j := 0; j < words; j++ {
		c, err := countSorted(docs, minCount, func(d Doc, t int) (uint64, bool) {
			var keys [MaxWords]uint64
			var have [MaxWords]bool
			wordKeys(d, t, keys[:j+1], have[:j+1])
			return keys[j], have[j]
		})
		if err != nil {
			return err
		}
		g.WordCounts = append(g.WordCounts, c)
	}
	return nil
}

// countSorted counts the positions of docs whose key returns ok, keeping
// the tables of keys that occur at least min times, by sorting: every
// position's 55-bit key and symbol pack into one uint64. A first pass
// counts how many fall in each shard from each piece of the corpus, so a
// second pass writes them straight into one exactly sized array per shard;
// each shard is then sorted in place and run-length counted, in parallel.
// The peak is 8 bytes per position.
func countSorted(docs []Doc, min int, key func(d Doc, t int) (uint64, bool)) (*Counts, error) {
	const shards = 1 << shardBits
	var sizes [nChunks][shards]int
	parallel(len(docs), func(c, lo, hi int) {
		for _, d := range docs[lo:hi] {
			for t := 1; t < len(d); t++ {
				if k, ok := key(d, t); ok {
					sizes[c][shardOf(k)]++
				}
			}
		}
	})
	var bufs [shards][]uint64
	var off [nChunks][shards]int
	for s := range shards {
		n := 0
		for c := range sizes {
			off[c][s] = n
			n += sizes[c][s]
		}
		bufs[s] = make([]uint64, n)
	}
	parallel(len(docs), func(c, lo, hi int) {
		at := off[c]
		for _, d := range docs[lo:hi] {
			for t := 1; t < len(d); t++ {
				if k, ok := key(d, t); ok {
					s := shardOf(k)
					bufs[s][at[s]] = k<<9 | uint64(d[t])
					at[s]++
				}
			}
		}
	})
	parts := make([][]pairEntry, shards)
	var wg sync.WaitGroup
	for s := range shards {
		wg.Add(1)
		go func() {
			defer wg.Done()
			all := bufs[s]
			slices.Sort(all)
			var out []pairEntry
			for i := 0; i < len(all); {
				key := all[i] >> 9
				j := i
				for j < len(all) && all[j]>>9 == key {
					j++
				}
				if j-i >= min {
					for a := i; a < j; {
						b := a
						for b < j && all[b] == all[a] {
							b++
						}
						out = append(out, pairEntry{key, uint16(all[a] & 511), uint32(b - a)})
						a = b
					}
				}
				i = j
			}
			parts[s] = out
			bufs[s] = nil
		}()
	}
	wg.Wait()
	return fromEntries(parts...)
}

// ctxStep extends the key of the last k symbols before t to k+1 symbols.
// The nearest symbol sits in the low bits. Symbols are stored as s+1, so
// keys of different lengths never collide.
func ctxStep(key uint64, d Doc, t, k int) uint64 {
	return key | uint64(d.sym(t-k-1)+1)<<(9*k)
}

// BuildNGram counts every position of docs at every context length below
// order. It counts in parallel, in shards, and its result does not depend
// on the number of cores.
func BuildNGram(docs []Doc, order int) (*NGram, error) {
	if order < 1 || order > MaxOrder {
		return nil, fmt.Errorf("lm: n-gram order %d outside 1..%d", order, MaxOrder)
	}
	var n int64
	for _, d := range docs {
		n += int64(len(d) - 1)
	}
	if n >= 1<<32 {
		return nil, fmt.Errorf("lm: %d symbols is more than the counts hold", n)
	}
	c, err := countShards(func(s int, pc *pairCounter) {
		for _, d := range docs {
			for t := 1; t < len(d); t++ {
				w := d[t]
				var key uint64
				for k := 0; k < order; k++ {
					if k > 0 {
						key = ctxStep(key, d, t, k-1)
					}
					if shardOf(key) == s {
						pc.add(key, w, 1)
					}
				}
			}
		}
	})
	if err != nil {
		return nil, err
	}
	empty, _ := fromEntries()
	return &NGram{Order: order, Context: c, Schema: empty}, nil
}

// countSchema sets the schema counts from docs, whose grammar states it
// computes with keyBuckets buckets. Each piece of the corpus is counted on
// its own and the pieces are summed, which does not depend on the order.
func (g *NGram) countSchema(docs []Doc, keyBuckets int) error {
	var pcs [nChunks]*pairCounter
	var errs [nChunks]error
	parallel(len(docs), func(c, lo, hi int) {
		pc := newPairCounter()
		for i := lo; i < hi && errs[c] == nil; i++ {
			d := docs[i]
			errs[c] = walk(d, keyBuckets, func(t int, st *snap) {
				if st.schema != 0 {
					pc.add(st.schema, d[t], 1)
				}
			})
			if errs[c] != nil {
				errs[c] = fmt.Errorf("lm: document %d is not compact JSON: %v", i, errs[c])
			}
		}
		pcs[c] = pc
	})
	all := newPairCounter()
	for c, pc := range pcs {
		if errs[c] != nil {
			return errs[c]
		}
		if pc == nil {
			continue
		}
		for i, n := range pc.cnt {
			if n != 0 {
				all.add(pc.key[i], pc.sym[i], n)
			}
		}
	}
	s, err := fromEntries(all.entries())
	if err != nil {
		return err
	}
	g.Schema = s
	return nil
}

// layer is one Witten–Bell layer in use at a position: escape index i,
// its table, and its total and number of distinct followers, net of the
// predicted symbol w's own count under leave-one-out.
type layer struct {
	i               int
	n               node
	c               []uint32 // the counts, aligned with n.sym
	total, distinct float64  // of c, net of leave-one-out
	loo             bool
	drop            bool // leave-one-out removes one from w's count in c
	w               uint16
}

// set makes l layer i with table n's own counts.
func (l *layer) set(i int, n node, total, distinct float64) {
	l.i, l.n, l.c, l.drop, l.total, l.distinct = i, n, n.cnt, l.loo, total, distinct
}

// net is n's total and distinct count, less w's own event with loo set,
// and whether that total reaches min.
func net(n node, loo bool, w uint16, min float64) (total, distinct float64, ok bool) {
	total, distinct = float64(n.total), float64(len(n.sym))
	if loo {
		cw := n.count(w)
		if cw == 0 {
			panic("lm: leave-one-out on an uncounted position")
		}
		total--
		if cw == 1 {
			distinct--
		}
	}
	return total, distinct, total >= min
}

// cnt is the layer's count of symbol index j, net of leave-one-out.
func (l *layer) cnt(j int) float64 {
	c := float64(l.c[j])
	if l.drop && l.n.sym[j] == l.w {
		c--
	}
	return c
}

// chain calls f with each layer Dist uses at position t, from the empty
// context up: the exact contexts until one is missing or empty, then, if
// all of those were used, the long contexts until one is missing or below
// MinLong, then the schema context. It returns the number of byte layers
// used, the total of the last, and the schema layer's total.
func (g *NGram) chain(d Doc, t int, loo bool, schema uint64, f func(l *layer)) (matched int, used, schemaUsed float64) {
	w := d[t]
	l := layer{loo: loo, w: w}
	var key uint64
	n, ok := g.Context.lookup(0)
	for k := 0; k < g.Order && ok; k++ {
		total, distinct, ok := net(n, loo, w, 1)
		if !ok {
			break
		}
		var next node
		var nextOK bool
		if k+1 < g.Order {
			key = ctxStep(key, d, t, k)
			next, nextOK = g.Context.lookup(key)
		}
		l.set(k, n, total, distinct)
		if g.cont != nil && k+1 < g.Order {
			// Continuation counts: how many distinct one-byte-longer
			// contexts each follower was seen in. Leave-one-out removes
			// this position's longer context from w's count when that
			// context saw w only here; the followers stay the same set.
			l.c = g.cont[n.off : int(n.off)+len(n.sym)]
			l.drop = loo && nextOK && next.count(w) == 1
			var sum uint32
			for _, x := range l.c {
				sum += x
			}
			l.total = float64(sum)
			if l.drop {
				l.total--
			}
		}
		f(&l)
		matched, used = k+1, total
		n, ok = next, nextOK
	}
	if g.Words > 0 {
		var keys [MaxWords]uint64
		var have [MaxWords]bool
		wordKeys(d, t, keys[:g.Words], have[:g.Words])
		for j := 0; j < g.Words; j++ {
			if !have[j] {
				break
			}
			n, ok := g.WordCounts[j].lookup(keys[j])
			if !ok {
				break
			}
			total, distinct, ok := net(n, loo, w, float64(g.MinLong))
			if !ok {
				break
			}
			l.set(g.Order+j, n, total, distinct)
			f(&l)
		}
	}
	if matched == g.Order {
		h, j := uint64(longSeed), 0
		for li, k := range g.Long {
			for ; j < k; j++ {
				h = longStep(h, d.sym(t-j-1))
			}
			n, ok := g.LongCounts[li].lookup(h >> 9)
			if !ok {
				break
			}
			total, distinct, ok := net(n, loo, w, float64(g.MinLong))
			if !ok {
				break
			}
			l.set(g.Order+g.Words+li, n, total, distinct)
			f(&l)
			matched, used = g.Order+li+1, total
		}
	}
	if schema != 0 {
		if n, ok := g.Schema.lookup(schema); ok {
			if total, distinct, ok := net(n, loo, w, 1); ok {
				l.set(g.Order+g.Words+len(g.Long), n, total, distinct)
				f(&l)
				schemaUsed = total
			}
		}
	}
	return matched, used, schemaUsed
}

// layers is the number of escape scales: one per layer chain can use.
// The layer indices are the exact contexts by length, the word contexts,
// the long contexts, then the schema.
func (g *NGram) layers() int { return g.Order + g.Words + len(g.Long) + 1 }

// nFeat is the number of anchor features the network reads.
const nFeat = 4

// Dist writes p(· | the symbols of d before t) into p, which has length V,
// and returns the anchor features. With loo set, d[t] must be a counted
// training event, and its own count is removed at every context length
// and from the schema: the probability the anchor would give the position
// had it not been seen.
//
// schema is the position's snap.schema; 0 uses no schema layer. With mask
// set, symbols outside it get probability 0 and the rest are renormalized:
// the anchor restricted to what the grammar allows.
//
// The features are log(1+c(h))/8 for the longest byte context h in use,
// that context's length over the order, the entropy of p over log V, and
// log(1+c)/8 for the schema context's count c (0 when none applies).
func (g *NGram) Dist(d Doc, t int, loo bool, mask *[V]bool, schema uint64, p []float64) [nFeat]float64 {
	return g.dist(d, t, loo, mask, schema, p, nil)
}

// dist is Dist. With lf set it also writes three numbers per layer: 1 if
// in use, log(1+total)/8 and log(1+distinct)/6, net of leave-one-out.
func (g *NGram) dist(d Doc, t int, loo bool, mask *[V]bool, schema uint64, p, lf []float64) [nFeat]float64 {
	// p is kept as scale·q: a layer multiplies every entry by its mix, so
	// it multiplies the scale instead and adds its counts to q, and each
	// layer costs its followers, not V.
	for v := range p[:V] {
		p[v] = 1.0 / V
	}
	scale := 1.0
	if lf != nil {
		clear(lf)
	}
	matched, used, schemaUsed := g.chain(d, t, loo, schema, func(l *layer) {
		beta := g.escape(l.i, l.total, l.distinct)
		inv := 1 / (l.total + beta*l.distinct)
		scale *= beta * l.distinct * inv
		add := inv / scale
		for j, s := range l.n.sym {
			p[s] += l.cnt(j) * add
		}
		if lf != nil {
			lf[3*l.i] = 1
			lf[3*l.i+1] = math.Log1p(l.total) / 8
			lf[3*l.i+2] = math.Log1p(l.distinct) / 6
		}
	})
	for v := range p[:V] {
		p[v] *= scale
	}
	if mask != nil {
		var z float64
		for v := range p[:V] {
			if mask[v] {
				z += p[v]
			} else {
				p[v] = 0
			}
		}
		inv := 1 / z
		for v := range p[:V] {
			p[v] *= inv
		}
	}
	var h float64
	for _, q := range p[:V] {
		if q > 0 {
			h -= q * math.Log(q)
		}
	}
	return [nFeat]float64{math.Log1p(used) / 8, float64(matched) / float64(g.Order+len(g.Long)), h / math.Log(V), math.Log1p(schemaUsed) / 8}
}

// buildCont derives the continuation counts from the exact contexts, or
// drops them when Cont is off. The count of follower w after context c is
// the number of distinct one-byte-longer contexts bc that saw w, which for
// an exact table is the number of entries (bc, w): each entry of length
// k+1 adds one to the entry of its suffix, which is its key cut to 9k
// bits. Every occurrence of c has a longer context (Boundary before the
// document's start), so the followers are the same as the raw counts'.
// The top exact length has no longer table and keeps its raw counts.
func (g *NGram) buildCont() {
	g.cont = nil
	if !g.Cont {
		return
	}
	c := g.Context
	cont := make([]uint32, len(c.Cnt))
	parallel(len(c.Keys), func(_, lo, hi int) {
		for i := lo; i < hi; i++ {
			key := c.Keys[i]
			if key == 0 {
				continue
			}
			k := (bits.Len64(key) + 8) / 9 // the context's length
			pn, ok := c.lookup(key & (1<<(9*(k-1)) - 1))
			if !ok {
				panic("lm: an exact context without its suffix")
			}
			for _, s := range c.Sym[c.Off[i]:c.Off[i+1]] {
				j, ok := slices.BinarySearch(pn.sym, s)
				if !ok {
					panic("lm: a follower missing from its suffix's table")
				}
				atomic.AddUint32(&cont[int(pn.off)+j], 1)
			}
		}
	})
	g.cont = cont
}
