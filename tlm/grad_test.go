package tlm

import (
	"math"
	"math/rand"
	"testing"
)

func tinyModel(t *testing.T, quant bool) *Model {
	t.Helper()
	cfg := Config{Vocab: 37, D: 24, L: 2, H: 4, KVH: 2, HD: 6, F: 40, Ctx: 70, Quant: quant}
	if wedgeTest {
		cfg.Wedge = true
	}
	m, err := New(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	// Larger weights than the training init, so every path carries signal.
	rng := rand.New(rand.NewSource(9))
	for _, tn := range m.Tensors {
		w := m.T(tn)
		for i := range w {
			if tn.Norm {
				w[i] = float32(1 + 0.3*rng.NormFloat64())
			} else {
				w[i] = float32(0.3 * rng.NormFloat64())
			}
		}
	}
	return m
}

func batch(rng *rand.Rand, m *Model, b, t int) (tok, tgt []int32) {
	tok, tgt = make([]int32, b*t), make([]int32, b*t)
	for i := range tok {
		tok[i] = int32(rng.Intn(m.Cfg.Vocab))
		tgt[i] = int32(rng.Intn(m.Cfg.Vocab))
	}
	tgt[3] = -1
	return
}

var wedgeTest bool

// TestGradientWedge repeats TestGradient with hodgemix's residual gate on.
func TestGradientWedge(t *testing.T) {
	wedgeTest = true
	defer func() { wedgeTest = false }()
	TestGradient(t)
}

// TestGradient checks the backward pass against central differences on
// random coordinates of every tensor.
func TestGradient(t *testing.T) {
	m := tinyModel(t, false)
	rng := rand.New(rand.NewSource(1))
	// T = 70 spans two attention blocks (64) with a ragged tail.
	B, T := 2, 70
	tok, tgt := batch(rng, m, B, T)
	p := NewPass(m, B, T)
	grad := make([]float32, len(m.W))
	loss, cnt := p.Step(tok, tgt, grad, 1)
	if cnt != B*T-1 || math.IsNaN(loss) {
		t.Fatalf("loss %v count %d", loss, cnt)
	}
	gates := func() string {
		var b []byte
		for _, a := range p.ls {
			for i := range a.keepA {
				b = append(b, byte('0'+btoi(a.keepA[i])), byte('0'+btoi(a.keepF[i])))
			}
		}
		return string(b)
	}
	base := gates()
	flipped := false
	lossAt := func() float64 {
		p.Prepare()
		l, n := p.Step(tok, tgt, nil, 1)
		if gates() != base {
			flipped = true // the loss jumps across a wedge gate: no derivative there
		}
		return l / float64(n)
	}
	skipped := 0
	for ti, tn := range m.Tensors {
		w := m.T(tn)
		g := m.Of(grad, ti)
		for k := 0; k < 6; k++ {
			i := rng.Intn(len(w))
			const eps = 3e-3
			o := w[i]
			w[i] = o + eps
			lp := lossAt()
			w[i] = o - eps
			lm := lossAt()
			w[i] = o
			if flipped {
				flipped = false
				skipped++
				continue
			}
			num, an := (lp-lm)/(2*eps), float64(g[i])
			if math.Abs(num-an) > 2e-2*math.Max(math.Abs(num), math.Abs(an))+3e-4 {
				t.Errorf("%s[%d]: numeric %g analytic %g", tn.Name, i, num, an)
			}
		}
	}
	if skipped > 0 {
		t.Logf("%d coordinates skipped: a perturbation flipped a wedge gate", skipped)
	}
	p.Prepare()
}

func btoi(b bool) int {
	if b {
		return 1
	}
	return 0
}

// TestQuantForward runs the quantized model: weights take three values per
// tensor, the loss is finite and STE gradients reach every tensor.
func TestQuantForward(t *testing.T) {
	m := tinyModel(t, true)
	rng := rand.New(rand.NewSource(2))
	B, T := 3, 20
	tok, tgt := batch(rng, m, B, T)
	p := NewPass(m, B, T)
	for i, tn := range m.Tensors {
		if !tn.Linear {
			continue
		}
		s := p.Scale[i]
		for _, v := range m.Of(p.Wq, i) {
			if v != 0 && v != s && v != -s {
				t.Fatalf("%s: %g is not in {0, ±%g}", tn.Name, v, s)
			}
		}
	}
	grad := make([]float32, len(m.W))
	loss, n := p.Step(tok, tgt, grad, 1)
	if math.IsNaN(loss) || math.IsInf(loss, 0) || n != B*T-1 {
		t.Fatalf("loss %v n %d", loss, n)
	}
	for ti, tn := range m.Tensors {
		var s float64
		for _, g := range m.Of(grad, ti) {
			s += float64(g * g)
		}
		if s == 0 || math.IsNaN(s) {
			t.Errorf("%s: gradient norm² %g", tn.Name, s)
		}
	}
}
