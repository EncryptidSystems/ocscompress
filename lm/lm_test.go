package lm

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func testRng(seed uint64) *rand.Rand { return rand.New(rand.NewPCG(seed, seed+1)) }

// records is a JSONL corpus with structure an n-gram of low order cannot
// see: a user's role and team are fixed by the user's name, which sits
// more than ten bytes before them.
func records(n int, seed uint64) [][]byte {
	type user struct{ name, role, team string }
	users := []user{
		{"ada", "admin", "core"}, {"bo", "viewer", "sales"}, {"cy", "editor", "core"},
		{"di", "viewer", "ops"}, {"ed", "admin", "ops"}, {"flo", "editor", "sales"},
		{"gus", "viewer", "core"}, {"hal", "editor", "ops"},
	}
	rng := testRng(seed)
	out := make([][]byte, n)
	for i := range out {
		u := users[rng.IntN(len(users))]
		out[i] = fmt.Appendf(nil, `{"id":%d,"user":"%s","role":"%s","team":"%s","active":%t}`,
			i, u.name, u.role, u.team, rng.IntN(2) == 0)
	}
	return out
}

func TestNGramNormalized(t *testing.T) {
	c := NewCorpus(records(200, 1))
	for _, order := range []int{1, 3, MaxOrder} {
		g, err := BuildNGram(c.Train, order)
		if err != nil {
			t.Fatal(err)
		}
		p := make([]float64, V)
		for _, d := range c.Train[:20] {
			for tt := 1; tt < len(d); tt++ {
				for _, loo := range []bool{false, true} {
					f := g.Dist(d, tt, loo, nil, 0, p)
					var s float64
					for _, q := range p {
						if !(q > 0) {
							t.Fatalf("order %d: probability %g", order, q)
						}
						s += q
					}
					if math.Abs(s-1) > 1e-12 {
						t.Fatalf("order %d loo %v: sum %g", order, loo, s)
					}
					for _, x := range f {
						if math.IsNaN(x) || x < 0 || x > 2 {
							t.Fatalf("feature %v", f)
						}
					}
				}
			}
		}
	}
}

// countsMap is c as nested maps.
func countsMap(c *Counts) map[uint64]map[uint16]uint32 {
	out := map[uint64]map[uint16]uint32{}
	for i, key := range c.Keys {
		m := map[uint16]uint32{}
		for j := c.Off[i]; j < c.Off[i+1]; j++ {
			m[c.Sym[j]] = c.Cnt[j]
		}
		out[key] = m
	}
	return out
}

// mapCounts is the Counts of nested maps.
func mapCounts(t *testing.T, m map[uint64]map[uint16]uint32) *Counts {
	pc := newPairCounter()
	for key, f := range m {
		for s, n := range f {
			pc.add(key, s, n)
		}
	}
	c, err := fromEntries(pc.entries())
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// without is g with the event at (d, t) removed from every context length
// and from the schema context sc. It is the leave-one-out definition, done
// on the counts themselves.
func without(t *testing.T, g *NGram, d Doc, tt int, sc uint64) *NGram {
	ctx, sch := countsMap(g.Context), countsMap(g.Schema)
	remove := func(m map[uint64]map[uint16]uint32, key uint64) {
		f := m[key]
		if f[d[tt]] == 0 {
			t.Fatalf("removing an uncounted event")
		}
		if f[d[tt]]--; f[d[tt]] == 0 {
			delete(f, d[tt])
		}
		if len(f) == 0 {
			delete(m, key)
		}
	}
	var key uint64
	for k := 0; k < g.Order; k++ {
		if k > 0 {
			key = ctxStep(key, d, tt, k-1)
		}
		remove(ctx, key)
	}
	if sc != 0 {
		remove(sch, sc)
	}
	h := &NGram{Order: g.Order, Context: mapCounts(t, ctx), Schema: mapCounts(t, sch), Long: g.Long, MinLong: g.MinLong, Words: g.Words}
	var keys [MaxWords]uint64
	var have [MaxWords]bool
	wordKeys(d, tt, keys[:g.Words], have[:g.Words])
	for j := 0; j < g.Words; j++ {
		wc := countsMap(g.WordCounts[j])
		if have[j] && wc[keys[j]] != nil {
			remove(wc, keys[j])
		}
		h.WordCounts = append(h.WordCounts, mapCounts(t, wc))
	}
	for i, k := range g.Long {
		lc := countsMap(g.LongCounts[i])
		if key := longKey(d, tt, k); lc[key] != nil { // stored: it occurs at least MinLong times
			remove(lc, key)
		}
		h.LongCounts = append(h.LongCounts, mapCounts(t, lc))
	}
	h.Cont = g.Cont
	h.buildCont()
	return h
}

func TestLeaveOneOut(t *testing.T) {
	c := NewCorpus(records(60, 2))
	docs := append(c.Train[:8:8], NewDoc([]byte(`{"once":1}`)), NewDoc([]byte(`{"once":2,"x":{"y":[1]}}`)))
	sn, err := docSnaps(docs, 16, "test")
	if err != nil {
		t.Fatal(err)
	}
	g, err := BuildNGram(docs, 4)
	if err != nil {
		t.Fatal(err)
	}
	g.Cont = true // continuation counts, whose leave-one-out is the subtle part
	g.buildCont()
	if err := g.countSchema(docs, 16); err != nil {
		t.Fatal(err)
	}
	// Long contexts used only at 3+ occurrences: under leave-one-out a
	// table of exactly 3 drops out, which the recount must agree with.
	if err := g.countLong(docs, []int{5, 9, 14}, 3); err != nil {
		t.Fatal(err)
	}
	if err := g.countWords(docs, 2, 3); err != nil {
		t.Fatal(err)
	}
	p, q := make([]float64, V), make([]float64, V)
	var mask [V]bool
	schemaPositions, longPositions, edgePositions, wordPositions := 0, 0, 0, 0
	contDrop, contKeep := 0, 0 // continuation layers where leave-one-out does and does not cut w's count
	for i, d := range docs {
		for tt := 1; tt < len(d); tt++ {
			st := sn[i][tt]
			if st.schema != 0 {
				schemaPositions++
			}
			st.legal(&mask)
			fp := g.Dist(d, tt, true, &mask, st.schema, p)
			fq := without(t, g, d, tt, st.schema).Dist(d, tt, false, &mask, st.schema, q)
			if fp[1] > float64(g.Order)/float64(g.Order+len(g.Long))+1e-9 {
				longPositions++
			}
			if n, ok := g.LongCounts[0].lookup(longKey(d, tt, 5)); ok && n.total == 3 {
				edgePositions++
			}
			var wk [MaxWords]uint64
			var wh [MaxWords]bool
			wordKeys(d, tt, wk[:], wh[:])
			if n, ok := g.WordCounts[0].lookup(wk[0]); wh[0] && ok && n.total > 3 {
				wordPositions++
			}
			g.chain(d, tt, true, st.schema, func(l *layer) {
				if l.i+1 < g.Order && l.n.count(l.w) > 1 { // raw leave-one-out keeps w
					if l.drop {
						contDrop++
					} else {
						contKeep++
					}
				}
			})
			for v := range p {
				if math.Abs(p[v]-q[v]) > 1e-14 {
					t.Fatalf("doc %d t=%d v=%d: loo %g, recount %g", i, tt, v, p[v], q[v])
				}
			}
			if fp != fq {
				t.Fatalf("doc %d t=%d features %v vs %v", i, tt, fp, fq)
			}
		}
	}
	t.Logf("%d positions used a long context; %d sat at a 3-count table; %d had a usable word context; continuation layers %d cut, %d kept", longPositions, edgePositions, wordPositions, contDrop, contKeep)
	if schemaPositions < 50 || longPositions < 50 || edgePositions < 5 || wordPositions < 50 || contDrop < 50 || contKeep < 50 {
		t.Fatalf("schema %d, long %d, edge %d positions: the test does not reach every case", schemaPositions, longPositions, edgePositions)
	}
}

// bigNet is a network with output weights large enough that tanh saturates.
func bigNet(t *testing.T, g *NGram, ctx, dim, hidden int, bound, scale float64, seed uint64) *Net {
	n, err := NewNet(ctx, dim, hidden, 16, g.layers(), 0, bound, testRng(seed))
	if err != nil {
		t.Fatal(err)
	}
	r := testRng(seed + 7)
	for i := range n.W2 {
		n.W2[i] = r.NormFloat64() * scale
	}
	for i := range n.B2 {
		n.B2[i] = r.NormFloat64() * scale
	}
	return n
}

func TestNetGrad(t *testing.T) {
	c := NewCorpus(records(80, 3))
	g, err := BuildNGram(c.Train, 3)
	if err != nil {
		t.Fatal(err)
	}
	if err := g.countLong(c.Train, []int{5, 8}, 2); err != nil {
		t.Fatal(err)
	}
	if err := g.countSchema(c.Train, 16); err != nil {
		t.Fatal(err)
	}
	n := bigNet(t, g, 4, 3, 5, 1.5, 0.3, 3)
	d := c.Train[0]
	sn, err := snaps(d, n.KeyBuckets)
	if err != nil {
		t.Fatal(err)
	}
	// A position inside a value, under a key, so every input is live.
	tt := 0
	for i := 12; i < len(d); i++ {
		if sn[i].key != 0 && sn[i].mode == jStr && !sn[i].isKey {
			tt = i
			break
		}
	}
	if tt == 0 {
		t.Fatal("no position inside a keyed string value")
	}
	s := n.newScratch()
	b := newAnchorBuf(g.layers())
	b.fill(g, d, tt, true, sn[tt])
	live := 0
	for _, x := range b.lf {
		if x != 0 {
			live++
		}
	}
	if live < 9 {
		t.Fatalf("only %d nonzero layer features", live)
	}
	loss := func() float64 {
		n.forward(d, tt, b, sn[tt], s)
		return mixLoss(b.logA, s.delta, 1, d[tt], s.p)
	}
	loss()
	copy(s.dz, s.p)
	s.dz[d[tt]]--
	n.backward(s)
	names := []string{"E", "W1", "B1", "W2", "B2", "K"}
	r := testRng(11)
	for k, p := range n.params() {
		checked := 0
		for try := 0; try < 400 && checked < 25; try++ {
			i := r.IntN(len(p))
			if k == 0 {
				// Only the rows of symbols in the context carry gradient.
				sym := d.sym(tt - 1 - r.IntN(n.Ctx))
				i = int(sym)*n.Dim + r.IntN(n.Dim)
			}
			if k == 5 {
				i = int(sn[tt].key)*n.Dim + r.IntN(n.Dim)
			}
			const h = 1e-6
			old := p[i]
			p[i] = old + h
			up := loss()
			p[i] = old - h
			dn := loss()
			p[i] = old
			num := (up - dn) / (2 * h)
			got := s.g[k][i]
			if math.Abs(num-got) > 1e-6*math.Max(1, math.Abs(num)) {
				t.Fatalf("%s[%d]: analytic %g numeric %g", names[k], i, got, num)
			}
			checked++
		}
	}
}

func TestShiftBound(t *testing.T) {
	c := NewCorpus(records(300, 4))
	g, err := BuildNGram(c.Train, 3)
	if err != nil {
		t.Fatal(err)
	}
	sc := make([]*scratch, nChunks)
	for _, bound := range []float64{0.5, 3} {
		n := bigNet(t, g, 6, 4, 8, bound, 50, 4)
		for i := range sc {
			sc[i] = n.newScratch()
		}
		for _, lambda := range []float64{0, 0.4, 1} {
			m := &Model{Anchor: g, Net: n, Lambda: lambda}
			model, anchor, shift, _ := m.evaluate(c.Test, sc)
			if shift > m.ShiftBound()+1e-9 {
				t.Fatalf("bound %g λ %g: shift %g > %g", bound, lambda, shift, m.ShiftBound())
			}
			if math.Abs(model-anchor) > m.ShiftBound()/math.Ln2+1e-9 {
				t.Fatalf("mean loss moved %g bits, bound %g nats", model-anchor, m.ShiftBound())
			}
			if lambda == 0 && shift > 1e-12 {
				t.Fatalf("λ=0 shift %g", shift)
			}
		}
	}
	// An untrained network is the anchor, up to rounding in the renormalization.
	n, err := NewNet(6, 4, 8, 16, g.layers(), 0, 3, testRng(5))
	if err != nil {
		t.Fatal(err)
	}
	for i := range sc {
		sc[i] = n.newScratch()
	}
	m := &Model{Anchor: g, Net: n, Lambda: 1}
	if _, _, shift, _ := m.evaluate(c.Test, sc); shift > 1e-12 {
		t.Fatalf("untrained shift %g", shift)
	}
}

func TestFitLambda(t *testing.T) {
	r := testRng(6)
	for trial := 0; trial < 30; trial++ {
		n := 40
		gs := &gateSet{pos: make([]position, n), w: make([]uint16, n),
			logA: make([]float32, n*V), delta: make([]float32, n*V)}
		// A few trials point δ at the target, a few away from it, the rest at random.
		bias := r.NormFloat64() * 2
		for i := 0; i < n; i++ {
			gs.w[i] = uint16(r.IntN(V))
			var z float64
			row := make([]float64, V)
			for v := range row {
				row[v] = math.Exp(r.NormFloat64())
				z += row[v]
			}
			for v := range row {
				gs.logA[i*V+v] = float32(math.Log(row[v] / z))
				gs.delta[i*V+v] = float32(r.NormFloat64())
			}
			gs.delta[i*V+int(gs.w[i])] += float32(bias)
		}
		lambda, loss, anchor := gs.fitLambda()
		if lambda < 0 || lambda > 1 {
			t.Fatalf("λ=%g", lambda)
		}
		l0, _, _ := gs.at(0)
		if anchor != l0 || loss > l0+1e-12 {
			t.Fatalf("loss %g anchor %g at(0) %g", loss, anchor, l0)
		}
		for x := 0.0; x <= 1; x += 1.0 / 256 {
			if l, _, _ := gs.at(x); l < loss-1e-9 {
				t.Fatalf("trial %d: grid λ=%g loss %g beats fit λ=%g loss %g", trial, x, l, lambda, loss)
			}
		}
	}
}

func TestLoadCorpus(t *testing.T) {
	dir := t.TempDir()
	write := func(name, s string) {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("a.jsonl", "{\"a\": 1}\n\n  [1, 2,  3]\r\n\"s p\"")
	write("b.json", "{\n  \"b\" : { \"c\" : null }\n}\n")
	write("skip.txt", "not json")
	docs, st, err := LoadCorpus([]string{dir}, LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{`{"a":1}`, `[1,2,3]`, `"s p"`, `{"b":{"c":null}}`}
	if st.Files != 2 || st.Docs != 4 || len(docs) != 4 {
		t.Fatalf("stats %+v docs %d", st, len(docs))
	}
	for i, w := range want {
		if string(docs[i]) != w {
			t.Fatalf("doc %d = %q, want %q", i, docs[i], w)
		}
	}
	write("c.jsonl", "{\"ok\":1}\n{bad\n")
	if _, _, err := LoadCorpus([]string{dir}, LoadOptions{}); err == nil || !strings.Contains(err.Error(), "c.jsonl:2") {
		t.Fatalf("want an error naming c.jsonl:2, got %v", err)
	}
	if _, st, err := LoadCorpus([]string{dir}, LoadOptions{SkipInvalid: true}); err != nil || st.Skipped != 1 || st.Docs != 5 {
		t.Fatalf("skip: %+v %v", st, err)
	}
}

func TestSplitStable(t *testing.T) {
	raws := records(2000, 7)
	c := NewCorpus(raws)
	if len(c.Gate) < 60 || len(c.Test) < 60 || len(c.Gate) > 140 || len(c.Test) > 140 {
		t.Fatalf("split train %d gate %d test %d", len(c.Train), len(c.Gate), len(c.Test))
	}
	// A document's split does not depend on the others.
	c2 := NewCorpus(append(raws[1000:], raws[:1000]...))
	if len(c2.Test) != len(c.Test) || len(c2.Gate) != len(c.Gate) {
		t.Fatal("split depends on order")
	}
}

func smallConfig() Config {
	cfg := DefaultConfig()
	cfg.Order, cfg.Ctx, cfg.Dim, cfg.Hidden = 4, 24, 8, 48
	cfg.Long, cfg.Words = nil, 0 // the tests need dependencies the anchor cannot see
	cfg.Batch, cfg.Steps, cfg.EvalEvery, cfg.LR = 256, 300, 50, 0.01
	return cfg
}

func TestTrainJSONL(t *testing.T) {
	c := NewCorpus(records(1500, 8))
	cfg := smallConfig()
	m, rep, err := Train(c, cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%+v", rep)
	if rep.GateModel > rep.GateAnchor+1e-12 {
		t.Fatalf("the gate kept a model worse than the anchor on the gate split: %g > %g", rep.GateModel, rep.GateAnchor)
	}
	if rep.MaxShift > rep.ShiftBound+1e-9 {
		t.Fatalf("shift %g over bound %g", rep.MaxShift, rep.ShiftBound)
	}
	// Over every byte the model is well ahead. Across 24 seeds the gain is
	// 0.091–0.105 bits; with twice the steps and width it plateaus near
	// 0.105, so this margin is the property, not the ceiling.
	if rep.TestModel > rep.TestAnchor-0.08 {
		t.Fatalf("test: model %.4f bits, anchor %.4f bits; want at least 0.08 bits better", rep.TestModel, rep.TestAnchor)
	}
	// The dependency itself: the anchor sees 3 bytes back, and the first
	// byte of the role and of the team is fixed by the name 10+ bytes
	// before. There the model must have learned most of what the anchor
	// cannot know.
	var lm, la float64
	var nl int
	for _, d := range c.Test {
		raw := d.Bytes()
		for _, key := range []string{`"role":"`, `"team":"`} {
			i := bytes.Index(raw, []byte(key))
			a, b := lossAt(t, m, raw, i+len(key)+1)
			lm, la, nl = lm+a, la+b, nl+1
		}
	}
	lm, la = lm/float64(nl)/math.Ln2, la/float64(nl)/math.Ln2
	t.Logf("first role/team byte: model %.3f bits, anchor %.3f bits", lm, la)
	if lm > la/3 {
		t.Fatalf("first role/team byte: model %.3f bits, anchor %.3f bits; want under a third", lm, la)
	}
	if rep.Lambda <= 0 || rep.KeptStep == 0 {
		t.Fatalf("network not kept: λ=%g step %d", rep.Lambda, rep.KeptStep)
	}

	// Score, document by document, reproduces the report's test numbers.
	var sm, sa float64
	var sn int
	for _, d := range c.Test {
		a, b, k, err := m.Score(d.Bytes())
		if err != nil {
			t.Fatal(err)
		}
		sm, sa, sn = sm+a, sa+b, sn+k
	}
	if sn != rep.TestSymbols ||
		math.Abs(sm/float64(sn)/math.Ln2-rep.TestModel) > 1e-9 ||
		math.Abs(sa/float64(sn)/math.Ln2-rep.TestAnchor) > 1e-9 {
		t.Fatalf("Score gives model %.6f anchor %.6f over %d symbols; report %.6f %.6f over %d",
			sm/float64(sn)/math.Ln2, sa/float64(sn)/math.Ln2, sn, rep.TestModel, rep.TestAnchor, rep.TestSymbols)
	}

	raws := make([][]byte, len(c.Test))
	for i, d := range c.Test {
		raws[i] = d.Bytes()
	}
	if am, aa, an, err := m.ScoreAll(raws); err != nil || an != rep.TestSymbols ||
		math.Abs(am-rep.TestModel) > 1e-12 || math.Abs(aa-rep.TestAnchor) > 1e-12 {
		t.Fatalf("ScoreAll %g %g %d %v; report %g %g %d", am, aa, an, err, rep.TestModel, rep.TestAnchor, rep.TestSymbols)
	}

	// Save and load reproduce every score.
	var buf bytes.Buffer
	if err := m.Save(&buf); err != nil {
		t.Fatal(err)
	}
	m2, err := Load(&buf)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range c.Test[:5] {
		a1, b1, n1, _ := m.Score(d.Bytes())
		a2, b2, n2, _ := m2.Score(d.Bytes())
		if a1 != a2 || b1 != b2 || n1 != n2 {
			t.Fatalf("reloaded model scores differ: %g/%g vs %g/%g", a1, b1, a2, b2)
		}
	}

	// The reloaded model knows each user's role from the name.
	_, st := m2.Sample(testRng(9), 50, 200, 1)
	t.Logf("samples: %+v", st)
	if st.ValidJSON != st.Closed || st.Closed < st.N*9/10 {
		t.Fatalf("%d of %d samples closed and %d are valid JSON; every closed sample must be valid", st.Closed, st.N, st.ValidJSON)
	}
	roles := map[string]string{"ada": "admin", "bo": "viewer", "cy": "editor", "di": "viewer",
		"ed": "admin", "flo": "editor", "gus": "viewer", "hal": "editor"}
	docs, _ := m2.Sample(testRng(10), 50, 200, 1)
	right, seen := 0, 0
	for _, d := range docs {
		var rec struct{ User, Role string }
		if json.Unmarshal(d, &rec) != nil || roles[rec.User] == "" {
			continue
		}
		seen++
		if roles[rec.User] == rec.Role {
			right++
		}
	}
	t.Logf("role matches user in %d of %d parsed samples", right, seen)
	if seen < 20 || right*10 < seen*8 {
		t.Fatalf("role matches user in %d of %d samples", right, seen)
	}
}

// lossAt is the loss in nats of symbol t of raw's document, under the
// model and under the anchor.
func lossAt(t *testing.T, m *Model, raw []byte, tt int) (model, anchor float64) {
	d := NewDoc(raw)
	sn, err := snaps(d, m.Net.KeyBuckets)
	if err != nil {
		t.Fatal(err)
	}
	s := m.Net.newScratch()
	b := newAnchorBuf(m.Anchor.layers())
	b.fill(m.Anchor, d, tt, false, sn[tt])
	m.Net.forward(d, tt, b, sn[tt], s)
	return mixLoss(b.logA, s.delta, m.Lambda, d[tt], s.p), -b.logA[d[tt]]
}

func TestTrainRejectsEmptySplit(t *testing.T) {
	if _, _, err := Train(Corpus{Train: []Doc{NewDoc([]byte("1"))}}, smallConfig()); err == nil {
		t.Fatal("want an error for empty gate and test splits")
	}
}

func TestLoadRejectsMalformed(t *testing.T) {
	c := NewCorpus(records(100, 12))
	g, err := BuildNGram(c.Train, 3)
	if err != nil {
		t.Fatal(err)
	}
	if err := g.countSchema(c.Train, 16); err != nil {
		t.Fatal(err)
	}
	if err := g.countLong(c.Train, []int{4, 9}, 2); err != nil {
		t.Fatal(err)
	}
	if err := g.countWords(c.Train, 2, 2); err != nil {
		t.Fatal(err)
	}
	g.Escape = make([]float64, g.layers()*escBuckets)
	for i := range g.Escape {
		g.Escape[i] = 1 + float64(i%7)/3
	}
	n, err := NewNet(4, 2, 3, 16, g.layers(), 0, 1, testRng(12))
	if err != nil {
		t.Fatal(err)
	}
	m := &Model{Anchor: g, Net: n, Lambda: 0.5}
	var buf bytes.Buffer
	if err := m.Save(&buf); err != nil {
		t.Fatal(err)
	}
	m2, err := Load(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatalf("a good file: %v", err)
	}
	// Every table and factor survives the round trip.
	t1, t2 := g.tables(), m2.Anchor.tables()
	if len(t1) != len(t2) || len(t1) != 6 {
		t.Fatalf("%d tables, reloaded %d", len(t1), len(t2))
	}
	for i := range t1 {
		a, b := *t1[i], *t2[i]
		if !slices.Equal(a.Keys, b.Keys) || !slices.Equal(a.Off, b.Off) || !slices.Equal(a.Sym, b.Sym) || !slices.Equal(a.Cnt, b.Cnt) {
			t.Fatalf("table %d differs after reloading", i)
		}
	}
	if !slices.Equal(g.Escape, m2.Anchor.Escape) || !slices.Equal(g.Long, m2.Anchor.Long) || m2.Anchor.Words != 2 || m2.Anchor.MinLong != 2 {
		t.Fatal("anchor settings differ after reloading")
	}
	for cut := 1; cut < 8; cut++ {
		if _, err := Load(bytes.NewReader(buf.Bytes()[:buf.Len()*cut/8])); err == nil {
			t.Fatalf("a file cut to %d/8 loaded", cut)
		}
	}
	g.Context.Cnt[0] = 0
	buf.Reset()
	if err := m.Save(&buf); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(&buf); err == nil || !strings.Contains(err.Error(), "count table") {
		t.Fatalf("a zero count: want a count-table error, got %v", err)
	}
	if _, err := Load(strings.NewReader("not a model")); err == nil {
		t.Fatal("want an error for a file that is not a model")
	}
}

// TestCountsMatchNaive checks the sharded flat counts against counting
// every event into nested maps, for the byte contexts and the schema.
func TestCountsMatchNaive(t *testing.T) {
	c := NewCorpus(append(records(300, 13), []byte(`{"a":[1,{"b":"x"}],"c":{"d":-2.5e3}}`), []byte(`"s"`)))
	docs := c.Train
	sn, err := docSnaps(docs, 16, "train")
	if err != nil {
		t.Fatal(err)
	}
	for _, order := range []int{1, 4, MaxOrder} {
		g, err := BuildNGram(docs, order)
		if err != nil {
			t.Fatal(err)
		}
		if err := g.countSchema(docs, 16); err != nil {
			t.Fatal(err)
		}
		ctx, sch := map[uint64]map[uint16]uint32{}, map[uint64]map[uint16]uint32{}
		inc := func(m map[uint64]map[uint16]uint32, key uint64, s uint16) {
			if m[key] == nil {
				m[key] = map[uint16]uint32{}
			}
			m[key][s]++
		}
		for i, d := range docs {
			for tt := 1; tt < len(d); tt++ {
				var key uint64
				for k := 0; k < order; k++ {
					if k > 0 {
						key = ctxStep(key, d, tt, k-1)
					}
					inc(ctx, key, d[tt])
				}
				if s := sn[i][tt].schema; s != 0 {
					inc(sch, s, d[tt])
				}
			}
		}
		for name, pair := range map[string][2]map[uint64]map[uint16]uint32{
			"context": {countsMap(g.Context), ctx}, "schema": {countsMap(g.Schema), sch},
		} {
			got, want := pair[0], pair[1]
			if len(got) != len(want) {
				t.Fatalf("order %d %s: %d tables, want %d", order, name, len(got), len(want))
			}
			for key, f := range want {
				for s, n := range f {
					if got[key][s] != n {
						t.Fatalf("order %d %s key %x sym %d: %d, want %d", order, name, key, s, got[key][s], n)
					}
				}
				if len(got[key]) != len(f) {
					t.Fatalf("order %d %s key %x: %d followers, want %d", order, name, key, len(got[key]), len(f))
				}
			}
		}
		for key, f := range ctx {
			n, ok := g.Context.lookup(key)
			var total uint32
			for _, x := range f {
				total += x
			}
			if !ok || n.total != total {
				t.Fatalf("lookup %x: %v total %d, want %d", key, ok, n.total, total)
			}
		}
		long := []int{order, order + 3, order + 9}
		if err := g.countLong(docs, long, 2); err != nil {
			t.Fatal(err)
		}
		for li, k := range long {
			naive := map[uint64]map[uint16]uint32{}
			for _, d := range docs {
				for tt := 1; tt < len(d); tt++ {
					inc(naive, longKey(d, tt, k), d[tt])
				}
			}
			for key, f := range naive {
				var total uint32
				for _, x := range f {
					total += x
				}
				if total < 2 {
					delete(naive, key)
				}
			}
			got := countsMap(g.LongCounts[li])
			if len(got) != len(naive) || len(naive) < 30 {
				t.Fatalf("long %d: %d tables, want %d (≥ 30)", k, len(got), len(naive))
			}
			for key, f := range naive {
				for s, n := range f {
					if got[key][s] != n || len(got[key]) != len(f) {
						t.Fatalf("long %d key %x: %v, want %v", k, key, got[key], f)
					}
				}
			}
		}
		if _, ok := g.Context.lookup(1 << 62); ok {
			t.Fatal("lookup found a key never counted")
		}
	}
}

// TestPermutation checks the epoch order is a bijection for awkward sizes.
func TestPermutation(t *testing.T) {
	for _, n := range []uint64{1, 2, 3, 5, 17, 1000, 4097} {
		p := newPermutation(n, testRng(n))
		seen := make([]bool, n)
		for i := uint64(0); i < n; i++ {
			j := p.at(i)
			if j >= n || seen[j] {
				t.Fatalf("n=%d: at(%d)=%d repeats or is out of range", n, i, j)
			}
			seen[j] = true
		}
	}
}

// TestEscapeMirrorsDist checks the escape fit's per-layer recursion against
// Dist itself, at random factors, and that the fit lowers its loss.
func TestEscapeMirrorsDist(t *testing.T) {
	c := NewCorpus(append(records(400, 14), records(50, 15)...))
	docs := c.Train
	g, err := BuildNGram(docs, 5)
	if err != nil {
		t.Fatal(err)
	}
	if err := g.countSchema(docs, 16); err != nil {
		t.Fatal(err)
	}
	if err := g.countLong(docs, []int{7, 12}, 2); err != nil {
		t.Fatal(err)
	}
	if err := g.countWords(docs, 2, 2); err != nil {
		t.Fatal(err)
	}
	x := newIndex(docs)
	pos := make([]position, 3000)
	for i := range pos {
		pos[i] = x.at(int64(i) * x.total() / int64(len(pos)))
	}
	sn := make([]snap, len(pos))
	fillSnaps(docs, pos, 16, sn)
	es := g.escStats(docs, pos, sn)
	r := testRng(16)
	p := make([]float64, V)
	var mask [V]bool
	for trial := 0; trial < 4; trial++ {
		beta := make([]float64, g.layers()*escBuckets)
		for i := range beta {
			beta[i] = math.Exp(r.NormFloat64())
		}
		g.Escape = beta
		var want float64
		for i, ps := range pos {
			sn[i].legal(&mask)
			g.Dist(docs[ps.d], int(ps.t), true, &mask, sn[i].schema, p)
			want -= math.Log(p[docs[ps.d][ps.t]])
		}
		want /= float64(len(pos))
		if got := es.loss(beta); math.Abs(got-want) > 1e-5*want {
			t.Fatalf("factors %.3g: recursion %g, Dist %g", beta, got, want)
		}
	}
	// The gradient in log β against central differences.
	beta := make([]float64, g.layers()*escBuckets)
	for i := range beta {
		beta[i] = math.Exp(0.5 * r.NormFloat64())
	}
	grad := make([]float64, len(beta))
	es.grad(beta, grad)
	checked := 0
	for i := range beta {
		if grad[i] == 0 {
			continue
		}
		b := beta[i]
		const h = 1e-5
		beta[i] = b * math.Exp(h)
		up := es.loss(beta)
		beta[i] = b * math.Exp(-h)
		down := es.loss(beta)
		beta[i] = b
		if num := (up - down) / (2 * h); math.Abs(num-grad[i]) > 1e-6*math.Max(1e-3, math.Abs(num)) {
			t.Fatalf("factor %d: gradient %g, numeric %g", i, grad[i], num)
		}
		checked++
	}
	if checked < 20 {
		t.Fatalf("only %d factors have data", checked)
	}
	beta, before, after := es.fit(g.layers())
	t.Logf("%d factors: %.4f → %.4f nats", checked, before, after)
	if !(after < before) || after != es.loss(beta) {
		t.Fatalf("fit %g → %g (loss at the fit %g)", before, after, es.loss(beta))
	}
}

// TestLoadRejectsBadUTF8 checks that a document whose strings are not
// UTF-8 is invalid, as RFC 8259 has it, though encoding/json accepts it.
func TestLoadRejectsBadUTF8(t *testing.T) {
	path := filepath.Join(t.TempDir(), "u.jsonl")
	if err := os.WriteFile(path, []byte("{\"a\":\"ok\"}\n{\"a\":\"\xff\"}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := LoadCorpus([]string{path}, LoadOptions{}); err == nil || !strings.Contains(err.Error(), "UTF-8") {
		t.Fatalf("want a UTF-8 error, got %v", err)
	}
	docs, st, err := LoadCorpus([]string{path}, LoadOptions{SkipInvalid: true})
	if err != nil || len(docs) != 1 || st.Skipped != 1 {
		t.Fatalf("skip: %d docs %+v %v", len(docs), st, err)
	}
}
