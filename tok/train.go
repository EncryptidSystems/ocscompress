package tok

import (
	"container/heap"
	"hash/maphash"
	"runtime"
	"slices"
	"sort"
	"sync"
)

// Counter counts pre-tokens over many documents, concurrently. Memory is
// one entry per distinct pre-token (pieces over 64 bytes are dropped).
type Counter struct {
	seed   maphash.Seed
	shards [256]struct {
		sync.Mutex
		m map[string]int64
	}
}

// NewCounter returns an empty counter.
func NewCounter() *Counter {
	c := &Counter{seed: maphash.MakeSeed()}
	for i := range c.shards {
		c.shards[i].m = map[string]int64{}
	}
	return c
}

// Local counts on one goroutine; Flush adds it to the Counter.
type Local struct {
	c *Counter
	m map[string]int64
}

// Local returns a goroutine-local counter.
func (c *Counter) Local() *Local { return &Local{c: c, m: map[string]int64{}} }

// Add counts the pre-tokens of doc.
func (l *Local) Add(doc []byte) {
	Split(doc, func(p []byte) {
		if len(p) <= 64 {
			l.m[string(p)]++
		}
	})
	if len(l.m) > 1<<18 {
		l.Flush()
	}
}

// Flush moves the local counts into the shared counter.
func (l *Local) Flush() {
	var by [256][]string
	for k := range l.m {
		h := maphash.String(l.c.seed, k)
		by[h&255] = append(by[h&255], k)
	}
	for i, ks := range by {
		if len(ks) == 0 {
			continue
		}
		s := &l.c.shards[i]
		s.Lock()
		for _, k := range ks {
			s.m[k] += l.m[k]
		}
		s.Unlock()
	}
	clear(l.m)
}

// Words is every counted pre-token with a count of at least min, sorted by
// bytes so that training does not depend on map order.
func (c *Counter) Words(min int64) ([]string, []int64) {
	var ws []string
	for i := range c.shards {
		for k, n := range c.shards[i].m {
			if n >= min {
				ws = append(ws, k)
			}
		}
	}
	sort.Strings(ws)
	ns := make([]int64, len(ws))
	for i, w := range ws {
		ns[i] = c.shards[maphash.String(c.seed, w)&255].m[w]
	}
	return ws, ns
}

// ---- BPE ----

type pairEnt struct {
	n int64
	k uint64
}

type pairHeap []pairEnt

func (h pairHeap) Len() int { return len(h) }
func (h pairHeap) Less(i, j int) bool {
	if h[i].n != h[j].n {
		return h[i].n > h[j].n
	}
	return h[i].k < h[j].k
}
func (h pairHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *pairHeap) Push(x any)   { *h = append(*h, x.(pairEnt)) }
func (h *pairHeap) Pop() any {
	old := *h
	x := old[len(old)-1]
	*h = old[:len(old)-1]
	return x
}

// Train learns merges until the vocabulary (bytes + merges + specials) has
// size ids, from words with counts. The highest-count pair is merged first;
// ties go to the smaller pair of ids. progress, if set, is called every
// 1000 merges.
func Train(words []string, counts []int64, size int, progress func(merges int, last []byte, n int64)) (*Tokenizer, error) {
	want := size - 256 - len(Specials)
	sym := make([][]int32, len(words))
	for i, w := range words {
		s := make([]int32, len(w))
		for j := 0; j < len(w); j++ {
			s[j] = int32(w[j])
		}
		sym[i] = s
	}
	// Initial pair counts and the words each pair occurs in, in parallel.
	type part struct {
		cnt   map[uint64]int64
		where map[uint64][]int32
	}
	nw := runtime.GOMAXPROCS(0)
	parts := make([]part, nw)
	var wg sync.WaitGroup
	for t := 0; t < nw; t++ {
		wg.Add(1)
		go func(t int) {
			defer wg.Done()
			p := part{map[uint64]int64{}, map[uint64][]int32{}}
			for i := t; i < len(sym); i += nw {
				s := sym[i]
				for j := 0; j+1 < len(s); j++ {
					k := pairKey(s[j], s[j+1])
					p.cnt[k] += counts[i]
					if w := p.where[k]; len(w) == 0 || w[len(w)-1] != int32(i) {
						p.where[k] = append(w, int32(i))
					}
				}
			}
			parts[t] = p
		}(t)
	}
	wg.Wait()
	cnt := parts[0].cnt
	where := parts[0].where
	for _, p := range parts[1:] {
		for k, n := range p.cnt {
			cnt[k] += n
		}
		for k, w := range p.where {
			where[k] = append(where[k], w...)
		}
	}
	parts = nil
	h := make(pairHeap, 0, len(cnt))
	for k, n := range cnt {
		h = append(h, pairEnt{n, k})
	}
	heap.Init(&h)

	merges := make([]Merge, 0, want)
	tokBytes := make([][]byte, 256, 256+want)
	for b := range tokBytes {
		tokBytes[b] = []byte{byte(b)}
	}
	stamp := make([]int32, len(sym))
	for i := range stamp {
		stamp[i] = -1
	}
	touched := map[uint64]struct{}{}
	for len(merges) < want && h.Len() > 0 {
		e := heap.Pop(&h).(pairEnt)
		if cur := cnt[e.k]; cur != e.n {
			if cur > 0 {
				heap.Push(&h, pairEnt{cur, e.k})
			}
			continue
		}
		if e.n <= 0 {
			break
		}
		a, b := int32(e.k>>32), int32(uint32(e.k))
		id := int32(256 + len(merges))
		merges = append(merges, Merge{a, b})
		tokBytes = append(tokBytes, append(slices.Clone(tokBytes[a]), tokBytes[b]...))
		r := int32(len(merges) - 1)
		ws := where[e.k]
		delete(where, e.k)
		clear(touched)
		for _, wi := range ws {
			if stamp[wi] == r {
				continue
			}
			stamp[wi] = r
			s := sym[wi]
			hit := false
			for j := 0; j+1 < len(s); j++ {
				if s[j] == a && s[j+1] == b {
					hit = true
					break
				}
			}
			if !hit {
				continue
			}
			n := counts[wi]
			for j := 0; j+1 < len(s); j++ {
				cnt[pairKey(s[j], s[j+1])] -= n
			}
			o := 0
			for j := 0; j < len(s); j++ {
				if j+1 < len(s) && s[j] == a && s[j+1] == b {
					s[o] = id
					j++
				} else {
					s[o] = s[j]
				}
				o++
			}
			s = s[:o]
			sym[wi] = s
			for j := 0; j+1 < len(s); j++ {
				k := pairKey(s[j], s[j+1])
				cnt[k] += n
				if s[j] == id || s[j+1] == id {
					touched[k] = struct{}{}
					if w := where[k]; len(w) == 0 || w[len(w)-1] != wi {
						where[k] = append(w, wi)
					}
				}
			}
		}
		delete(cnt, e.k)
		for k := range touched {
			if n := cnt[k]; n > 0 {
				heap.Push(&h, pairEnt{n, k})
			}
		}
		if progress != nil && len(merges)%1000 == 0 {
			progress(len(merges), tokBytes[id], e.n)
		}
	}
	return New(merges)
}
