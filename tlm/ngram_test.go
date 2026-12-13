package tlm

import (
	"math"
	"math/rand"
	"path/filepath"
	"testing"
)

// zipfTokens is a token stream with Markov structure: each token is drawn
// from a Zipf-like distribution shifted by the previous two.
func zipfTokens(n, v int, seed int64) []uint16 {
	rng := rand.New(rand.NewSource(seed))
	out := make([]uint16, n)
	for i := range out {
		r := int(math.Floor(math.Exp(rng.Float64() * math.Log(float64(v)))))
		if i >= 2 {
			r += int(out[i-1])*3 + int(out[i-2])
		}
		out[i] = uint16(r % v)
	}
	return out
}

// TestNGramProb: Prob is a distribution, ProbOf agrees with it, and counts
// match a direct count.
func TestNGramProb(t *testing.T) {
	const v = 37
	toks := zipfTokens(20000, v, 1)
	g, err := CountNGram(toks, 4, v)
	if err != nil {
		t.Fatal(err)
	}
	// Direct trigram count of one context.
	want := map[uint16]uint32{}
	for i := 0; i+3 < len(toks); i++ { // the top order is 4: trigrams that have a 4th token
		if toks[i] == toks[100] && toks[i+1] == toks[101] {
			want[toks[i+2]]++
		}
	}
	lo, hi := g.run(3, []int32{int32(toks[100]), int32(toks[101])})
	if hi-lo != len(want) {
		t.Fatalf("run has %d next tokens, direct count %d", hi-lo, len(want))
	}
	for i := lo; i < hi; i++ {
		y := uint16(g.Keys[3][i] & (1<<ngBits - 1))
		if g.Cnts[3][i] != want[y] {
			t.Fatalf("count of next %d: %d, direct %d", y, g.Cnts[3][i], want[y])
		}
	}
	p := make([]float32, v)
	rng := rand.New(rand.NewSource(2))
	for trial := 0; trial < 50; trial++ {
		k := rng.Intn(5)
		ctx := make([]int32, k)
		for i := range ctx {
			if trial%2 == 0 {
				ctx[i] = int32(toks[200+trial+i]) // seen context
			} else {
				ctx[i] = int32(rng.Intn(v))
			}
		}
		g.Prob(ctx, p)
		var s float64
		for y := range p {
			s += float64(p[y])
			if q := g.ProbOf(ctx, int32(y)); math.Abs(q-float64(p[y])) > 1e-5 {
				t.Fatalf("ctx %v: ProbOf(%d) = %g, Prob %g", ctx, y, q, p[y])
			}
		}
		if math.Abs(s-1) > 1e-4 {
			t.Fatalf("ctx %v: Prob sums to %g", ctx, s)
		}
	}
	// The 4-gram teacher beats the unigram on its own kind of text.
	held := zipfTokens(5000, v, 3)
	h := make([]int32, len(held))
	for i, x := range held {
		h[i] = int32(x)
	}
	g1, _ := CountNGram(toks, 2, v)
	if c4, c2 := g.CrossEntropy(h), g1.CrossEntropy(h); !(c4 < c2) {
		t.Fatalf("held-out: order 4 %.4f, order 2 %.4f", c4, c2)
	}
}

// TestSoftGradient checks StepSoft's gradient against central differences.
func TestSoftGradient(t *testing.T) {
	m := tinyModel(t, false)
	B, T := 3, 5
	rng := rand.New(rand.NewSource(4))
	tok, _ := batch(rng, m, B, T)
	V := m.Cfg.Vocab
	tg := make([]float32, B*T*V)
	for i := 0; i < B*T; i++ {
		var s float32
		for j := 0; j < V; j++ {
			x := float32(rng.ExpFloat64())
			if rng.Intn(3) == 0 {
				x = 0
			}
			tg[i*V+j] = x
			s += x
		}
		for j := 0; j < V; j++ {
			tg[i*V+j] /= s
		}
	}
	w := make([]float32, B*T)
	for i := range w {
		w[i] = float32(0.5 + rng.Float64())
	}
	w[4] = 0
	fill := func(i int, dst []float32) { copy(dst, tg[i*V:i*V+V]) }
	p := NewPass(m, B, T)
	grad := make([]float32, len(m.W))
	p.StepSoft(tok, w, fill, grad, 1)
	loss := func() float64 {
		p.Prepare()
		ce, _ := p.StepSoft(tok, w, fill, nil, 1)
		return ce
	}
	for _, tn := range m.Tensors {
		wv := m.T(tn)
		gv := m.Of(grad, indexOf(m, tn.Name))
		for k := 0; k < 3; k++ {
			j := rng.Intn(len(wv))
			const h = 1e-2
			old := wv[j]
			wv[j] = old + h
			lp := loss()
			wv[j] = old - h
			lm := loss()
			wv[j] = old
			num := (lp - lm) / (2 * h)
			if d := math.Abs(num - float64(gv[j])); d > 2e-3+0.05*math.Abs(num) {
				t.Errorf("%s[%d]: backward %g, numeric %g", tn.Name, j, gv[j], num)
			}
		}
	}
	p.Prepare()
}

func indexOf(m *Model, name string) int {
	for i, t := range m.Tensors {
		if t.Name == name {
			return i
		}
	}
	return -1
}

// TestSTRoundTrip: SaveST then LoadST gives back the same weights.
func TestSTRoundTrip(t *testing.T) {
	m := tinyModel(t, true)
	path := filepath.Join(t.TempDir(), "m.safetensors")
	if err := SaveST(path, m, map[string]string{"source": "test"}); err != nil {
		t.Fatal(err)
	}
	r, md, err := LoadST(path)
	if err != nil {
		t.Fatal(err)
	}
	if md["source"] != "test" || r.Cfg != m.Cfg {
		t.Fatalf("metadata %v, config %+v", md, r.Cfg)
	}
	for i := range m.W {
		if r.W[i] != m.W[i] {
			t.Fatalf("W[%d] = %g, want %g", i, r.W[i], m.W[i])
		}
	}
}
