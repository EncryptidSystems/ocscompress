package lm

import (
	"slices"
	"strings"
	"testing"
)

// key is the word context key with j+1 words back, for the position just
// after prefix in raw (raw must start with prefix's text).
func wordKeyAt(t *testing.T, raw string, j int) (uint64, bool) {
	t.Helper()
	i := strings.Index(raw, "|")
	if i < 0 {
		t.Fatalf("no | in %q", raw)
	}
	d := NewDoc([]byte(raw[:i] + raw[i+1:]))
	var keys [MaxWords]uint64
	var ok [MaxWords]bool
	wordKeys(d, i+1, keys[:], ok[:])
	return keys[j], ok[j]
}

func TestWordKeys(t *testing.T) {
	same := func(a, b string, j int) {
		ka, oa := wordKeyAt(t, a, j)
		kb, ob := wordKeyAt(t, b, j)
		if !oa || !ob || ka != kb {
			t.Fatalf("%q and %q (%d words back): keys differ or missing", a, b, j+1)
		}
	}
	differ := func(a, b string, j int) {
		ka, _ := wordKeyAt(t, a, j)
		kb, _ := wordKeyAt(t, b, j)
		if ka == kb {
			t.Fatalf("%q and %q (%d words back): same key", a, b, j+1)
		}
	}
	// What lies before the words in use does not matter.
	same(`"zzz the attack ve|ctor"`, `"the attack ve|"`, 0)
	same(`"a b attack ve|"`, `"x y attack ve|"`, 0)
	same(`"one two attack ve|"`, `"zero one two attack ve|"`, 1)
	// Earlier words are lowercased; the current word keeps its case.
	same(`"The Attack ve|"`, `"the attack ve|"`, 1)
	differ(`"attack Ve|"`, `"attack ve|"`, 0)
	// The words, the separator and the current prefix all count.
	differ(`"attack ve|"`, `"defense ve|"`, 0)
	differ(`"attack, ve|"`, `"attack ve|"`, 0)
	differ(`"attack ve|"`, `"attack vec|"`, 0)
	differ(`"the attack ve|"`, `"an attack ve|"`, 1)
	// At a word boundary the current word is empty.
	same(`"x attack |"`, `"y attack |"`, 0)
	// Too few words before t.
	if _, ok := wordKeyAt(t, `"ve|"`, 0); ok {
		t.Fatal("a context with no word before it")
	}
	if _, ok := wordKeyAt(t, `"attack ve|"`, 1); ok {
		t.Fatal("a two-word context with one word before it")
	}
}

// TestWordCountsMatchNaive checks the pruned word tables against counting
// every event into maps.
func TestWordCountsMatchNaive(t *testing.T) {
	var raws [][]byte
	for i := range 300 {
		raws = append(raws, []byte(`{"text":"the attack vector `+[]string{"is", "was", "uses"}[i%3]+` a phishing email, then the attack vector spreads"}`))
	}
	c := NewCorpus(raws)
	g, err := BuildNGram(c.Train, 3)
	if err != nil {
		t.Fatal(err)
	}
	if err := g.countWords(c.Train, 2, 3); err != nil {
		t.Fatal(err)
	}
	for j := 0; j < 2; j++ {
		naive := map[uint64]map[uint16]uint32{}
		for _, d := range c.Train {
			for tt := 1; tt < len(d); tt++ {
				var keys [MaxWords]uint64
				var ok [MaxWords]bool
				wordKeys(d, tt, keys[:], ok[:])
				if !ok[j] {
					continue
				}
				if naive[keys[j]] == nil {
					naive[keys[j]] = map[uint16]uint32{}
				}
				naive[keys[j]][d[tt]]++
			}
		}
		for key, f := range naive {
			var total uint32
			for _, n := range f {
				total += n
			}
			if total < 3 {
				delete(naive, key)
			}
		}
		got := countsMap(g.WordCounts[j])
		if len(got) != len(naive) || len(naive) < 20 {
			t.Fatalf("%d words back: %d tables, want %d (≥ 20)", j+1, len(got), len(naive))
		}
		for key, f := range naive {
			if len(got[key]) != len(f) {
				t.Fatalf("%d words back key %x: %v, want %v", j+1, key, got[key], f)
			}
			for s, n := range f {
				if got[key][s] != n {
					t.Fatalf("%d words back key %x: %v, want %v", j+1, key, got[key], f)
				}
			}
		}
	}
}

// TestContCounts checks the continuation counts against their definition:
// the number of distinct bytes (or Boundary) seen just before the context
// when w followed it.
func TestContCounts(t *testing.T) {
	c := NewCorpus(records(80, 5))
	const order = 5
	g, err := BuildNGram(c.Train, order)
	if err != nil {
		t.Fatal(err)
	}
	g.Cont = true
	g.buildCont()
	type ev struct {
		key uint64
		w   uint16
	}
	seen := map[ev]map[uint16]bool{}
	for _, d := range c.Train {
		for tt := 1; tt < len(d); tt++ {
			var key uint64
			for k := 0; k+1 < order; k++ {
				e := ev{key, d[tt]}
				if seen[e] == nil {
					seen[e] = map[uint16]bool{}
				}
				seen[e][d.sym(tt-k-1)] = true
				key = ctxStep(key, d, tt, k)
			}
		}
	}
	checked, differ := 0, 0
	for e, before := range seen {
		n, ok := g.Context.lookup(e.key)
		if !ok {
			t.Fatalf("context %x missing", e.key)
		}
		j, ok := slices.BinarySearch(n.sym, e.w)
		if !ok {
			t.Fatalf("context %x: follower %d missing", e.key, e.w)
		}
		if got := g.cont[int(n.off)+j]; got != uint32(len(before)) {
			t.Fatalf("context %x follower %d: continuation count %d, want %d", e.key, e.w, got, len(before))
		}
		checked++
		if n.cnt[j] != uint32(len(before)) {
			differ++
		}
	}
	if checked < 500 || differ < 100 {
		t.Fatalf("%d counts checked, %d differ from the raw counts: too weak", checked, differ)
	}
	g.Cont = false
	g.buildCont()
	if g.cont != nil {
		t.Fatal("continuation counts kept with Cont off")
	}
}
