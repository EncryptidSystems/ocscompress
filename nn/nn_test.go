package nn

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/EncryptidSystems/ocscompress"
	"github.com/EncryptidSystems/ocscompress/radix"
)

func TestMLPGrad(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	m, err := NewMLP([]int{2, 3, 2}, rng, 0.01, 0)
	if err != nil {
		t.Fatal(err)
	}
	// Away from the ReLU kink so the finite difference matches the mask.
	m.w[0] = []float64{
		1, 0,
		0, 1,
		0.5, -0.5,
	}
	m.b[0] = []float64{0.4, -1.2, 0.2}
	m.w[1] = []float64{
		0.3, -0.2, 0.5,
		-0.4, 0.7, 0.1,
	}
	m.b[1] = []float64{-0.3, 0.6}

	in := []float64{0.8, -0.4}
	dy := []float64{0.5, -0.25}
	y, err := m.Forward(in)
	if err != nil {
		t.Fatal(err)
	}
	if y[0] == 0 && y[1] == 0 {
		t.Fatal("zero output")
	}
	gIn, err := m.Backward(dy)
	if err != nil {
		t.Fatal(err)
	}
	gw := clone2(m.gw)
	gb := clone2(m.gb)
	gIn0 := append([]float64(nil), gIn...)

	loss := func() float64 {
		t.Helper()
		y, err := m.Forward(in)
		if err != nil {
			t.Fatal(err)
		}
		s := 0.0
		for i := range dy {
			s += y[i] * dy[i]
		}
		return s
	}
	const eps = 1e-5
	check := func(name string, got, orig float64, set func(float64)) {
		t.Helper()
		set(orig + eps)
		lp := loss()
		set(orig - eps)
		lm := loss()
		set(orig)
		num := (lp - lm) / (2 * eps)
		if math.Abs(num-got) > 1e-5 {
			t.Fatalf("%s num %g back %g", name, num, got)
		}
	}
	for l := range m.w {
		for i := range m.w[l] {
			i := i
			orig := m.w[l][i]
			check("w", gw[l][i], orig, func(v float64) { m.w[l][i] = v })
		}
		for i := range m.b[l] {
			i := i
			orig := m.b[l][i]
			check("b", gb[l][i], orig, func(v float64) { m.b[l][i] = v })
		}
	}
	for j := range in {
		j := j
		orig := in[j]
		check("in", gIn0[j], orig, func(v float64) { in[j] = v })
	}
}

func TestCEGrad(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 5))
	m, err := NewMLP([]int{2, 3}, rng, 0.01, 0)
	if err != nil {
		t.Fatal(err)
	}
	for i := range m.w[0] {
		m.w[0][i] = 0
	}
	logits, err := m.Forward([]float64{1, -1})
	if err != nil {
		t.Fatal(err)
	}
	p := softmax(logits, 2)
	dy := []float64{p[0], p[1], 0}
	dy[1] -= 1
	if _, err := m.Backward(dy); err != nil {
		t.Fatal(err)
	}
	// Equal logits: p = 1/2, class 1, dL/dz = (1/2, -1/2, 0).
	if math.Abs(dy[0]-0.5) > 1e-12 || math.Abs(dy[1]+0.5) > 1e-12 || dy[2] != 0 {
		t.Fatalf("dy %v", dy)
	}
	loss := func() float64 {
		t.Helper()
		z, err := m.Forward([]float64{1, -1})
		if err != nil {
			t.Fatal(err)
		}
		return -math.Log(math.Max(softmax(z, 2)[1], 1e-12))
	}
	const eps = 1e-5
	for i, g := range m.gw[0] {
		orig := m.w[0][i]
		m.w[0][i] = orig + eps
		lp := loss()
		m.w[0][i] = orig - eps
		lm := loss()
		m.w[0][i] = orig
		num := (lp - lm) / (2 * eps)
		if math.Abs(num-g) > 1e-5 {
			t.Fatalf("w%d num %g back %g", i, num, g)
		}
	}
	class, err := m.PredictCE([]float64{1, -1}, 2)
	if err != nil {
		t.Fatal(err)
	}
	m.b[0][0] = 2
	got, err := m.PredictCE([]float64{1, -1}, 2)
	if err != nil || got != 0 || class != 0 && class != 1 {
		t.Fatalf("class zero-weight %d biased %d err %v", class, got, err)
	}
}

func TestLinearFit(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 9))
	m, err := NewMLP([]int{1, 1}, rng, 0.05, 0)
	if err != nil {
		t.Fatal(err)
	}
	xs := []float64{-1, 0, 0.5, 1, 2}
	for epoch := 0; epoch < 400; epoch++ {
		for _, x := range xs {
			if _, err := m.FitMSE([]float64{x}, []float64{3*x + 1}); err != nil {
				t.Fatal(err)
			}
		}
	}
	for _, x := range []float64{-2, 0.3, 4} {
		y, err := m.Forward([]float64{x})
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(y[0]-(3*x+1)) > 1e-3 {
			t.Fatalf("x=%g y=%g", x, y[0])
		}
	}
}

func TestFalloffStep(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	net, err := NewRatioNet(8, rng, 0.5, 0)
	if err != nil {
		t.Fatal(err)
	}
	// An untrained network is the anchor.
	a, err := net.Predict(4, 4)
	if err != nil || a != Anchor(4, 4) {
		t.Fatalf("untrained %g anchor %g %v", a, Anchor(4, 4), err)
	}
	// e = −0.6 is inside the Lemma 4.5 band.
	want := Anchor(4, 4) * (1 + 0.6/15)
	scale := want / EqualityRatio(4)
	var last float64
	for i := 0; i < 300; i++ {
		last, err = net.Fit(4, 4, scale)
		if err != nil {
			t.Fatal(err)
		}
	}
	if last > 1e-6 {
		t.Fatalf("loss %g", last)
	}
	got, err := net.Predict(4, 4)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(got-want) > 1e-3 {
		t.Fatalf("pred %g want %g", got, want)
	}
	// r = 0.4 · equality ratio needs e = 3: no prediction reaches it.
	if _, err := net.Fit(4, 4, 0.4); err == nil {
		t.Fatal("scale outside the Lemma 4.5 band accepted")
	}
	eq, err := net.Predict(6, 1)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(eq-EqualityRatio(6)) > 1e-12 {
		t.Fatalf("k=1 %g", eq)
	}
	loss, err := net.Fit(5, 1, 1)
	if err != nil || loss != 0 {
		t.Fatalf("k=1 fit %g %v", loss, err)
	}
	if _, err := net.Fit(1, 1, 1); err == nil {
		t.Fatal("mu=1 accepted")
	}
}

// TestAnchorIdentities checks, in exact integers on every census, the three
// facts Anchor rests on: N₁ = (2^μ−1)², N₁ − K₁(k) = 2^{2μ} − 2^{2μ−k}, and
// Lemma 4.5, |K_μ(k)|(2^μ−1) ≤ N_μ with equality at k = 1.
func TestAnchorIdentities(t *testing.T) {
	for mu := 2; mu <= 5; mu++ {
		p := mustCensus(t, mu)
		q := int64(1) << uint(mu)
		n1, nmu := int64(p.N[1]), int64(p.N[mu])
		if n1 != (q-1)*(q-1) {
			t.Fatalf("μ=%d N₁=%d", mu, n1)
		}
		for k := 1; k <= mu; k++ {
			if got, want := n1-p.K[1][k], q*q-(q*q>>uint(k)); got != want {
				t.Fatalf("μ=%d k=%d N₁−K₁=%d want %d", mu, k, got, want)
			}
			b := p.K[mu][k] * (q - 1)
			if b < 0 {
				b = -b
			}
			if b > nmu || (k == 1 && b != nmu) {
				t.Fatalf("μ=%d k=%d |K_μ|(2^μ−1)=%d N_μ=%d", mu, k, b, nmu)
			}
			r, err := ProfileRatio(p, k)
			if err != nil {
				t.Fatal(err)
			}
			exact := Anchor(mu, k) * (1 - float64(p.K[mu][k])/float64(nmu))
			if math.Abs(r-exact) > 1e-12 {
				t.Fatalf("μ=%d k=%d ratio %g factored %g", mu, k, r, exact)
			}
		}
	}
}

func TestDemoSystemRatio(t *testing.T) {
	ints := func(rows [][]int64) ocs.Mat {
		t.Helper()
		m, err := ocs.Ints(rows)
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	s, err := ocs.Check(ocs.Data{
		P: ints([][]int64{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 0}}),
		Z: ints([][]int64{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}),
		B: ints([][]int64{{0, 0}, {0, 0}, {1, 0}, {0, 1}}),
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := SystemRatio(s)
	if err != nil || r != 2 {
		t.Fatalf("ratio %g %v", r, err)
	}

	z, err := ocs.New(2, 0)
	if err != nil {
		t.Fatal(err)
	}
	p, err := DiagonalProjection(2, 0)
	if err != nil {
		t.Fatal(err)
	}
	empty, err := ocs.Check(ocs.Data{P: p, Z: z, B: z})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := SystemRatio(empty); err == nil {
		t.Fatal("rank 0 observable")
	}
}

func TestSandwich(t *testing.T) {
	key := uint64(0)
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			if (i+j)%2 == 0 {
				key |= 1 << uint(i*3+j)
			}
		}
	}
	a, err := MatrixOfKey(3, key)
	if err != nil {
		t.Fatal(err)
	}
	for k := 0; k <= 3; k++ {
		got, err := Sandwich(a, k)
		if err != nil {
			t.Fatal(err)
		}
		rows := make([][]int64, 3)
		for i := 0; i < 3; i++ {
			rows[i] = make([]int64, 3)
			for j := 0; j < 3; j++ {
				e, err := a.Entry(i, j)
				if err != nil {
					t.Fatal(err)
				}
				if i < k && j < k {
					rows[i][j] = e.Num().Int64()
				}
			}
		}
		want, err := ocs.Ints(rows)
		if err != nil {
			t.Fatal(err)
		}
		if !got.Equal(want) {
			t.Fatalf("k=%d got %s want %s", k, got, want)
		}
	}
	id, err := MatrixOfKey(2, 9)
	if err != nil || !id.Equal(mustInts(t, [][]int64{{1, 0}, {0, 1}})) {
		t.Fatalf("diag %s %v", id, err)
	}
	wide, err := ocs.Ints([][]int64{{1, 2, 3}, {4, 5, 6}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Sandwich(wide, 1); err == nil {
		t.Fatal("non-square sandwich")
	}
	if _, err := DiagonalProjection(2, 3); err == nil {
		t.Fatal("k > n")
	}
}

func TestCompressExactRank(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	net, err := NewRatioNet(4, rng, 0.01, 0)
	if err != nil {
		t.Fatal(err)
	}
	z, err := Compress(net, 2, 0)
	if err != nil || z.Rank != 0 || z.Ratio != 0 {
		t.Fatalf("zero %+v %v", z, err)
	}
	if !z.Compressed.Equal(mustInts(t, [][]int64{{0, 0}, {0, 0}})) {
		t.Fatalf("zero sandwich %s", z.Compressed)
	}
	for _, key := range []uint64{1, 9, 15} {
		got, err := Compress(net, 2, key)
		if err != nil {
			t.Fatal(err)
		}
		rk, err := radix.Rank(2, key)
		if err != nil || got.Rank != rk {
			t.Fatalf("key %d rank %d exact %d", key, got.Rank, rk)
		}
		a, err := MatrixOfKey(2, key)
		if err != nil {
			t.Fatal(err)
		}
		want, err := Sandwich(a, rk)
		if err != nil || !got.Compressed.Equal(want) {
			t.Fatalf("key %d sandwich", key)
		}
		pred, err := net.Predict(2, rk)
		if err != nil || got.Ratio != pred {
			t.Fatalf("key %d ratio %g pred %g", key, got.Ratio, pred)
		}
	}
}

func TestProfileRatioKnown(t *testing.T) {
	p2 := mustCensus(t, 2)
	checkRatio(t, p2, 1, 3, 2)
	checkRatio(t, p2, 2, 1, 2)
	p3 := mustCensus(t, 3)
	checkRatio(t, p3, 1, 7, 4)
	checkRatio(t, p3, 2, 35, 36)
	checkRatio(t, p3, 3, 11, 12)
	p4 := mustCensus(t, 4)
	checkRatio(t, p4, 1, 15, 8)
	checkRatio(t, p4, 2, 65, 56)
	checkRatio(t, p4, 3, 395, 392)
	checkRatio(t, p4, 4, 157, 168)
	for _, mu := range []int{2, 3, 4, 5, 6} {
		want := (math.Exp2(float64(mu)) - 1) / math.Exp2(float64(mu-1))
		if EqualityRatio(mu) != want {
			t.Fatalf("bound μ=%d", mu)
		}
	}
	if _, err := ProfileRatio(p2, 0); err == nil {
		t.Fatal("k=0")
	}
}

func TestRatioHeldOut(t *testing.T) {
	net, err := TrainRatio([]int{2, 3, 4}, 16, 20000, 20261204, 0.05, 0)
	if err != nil {
		t.Fatal(err)
	}
	for mu := 2; mu <= 6; mu++ {
		got, err := net.Predict(mu, 1)
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(got-EqualityRatio(mu)) > 1e-12 {
			t.Fatalf("μ=%d k=1 got %g want %g", mu, got, EqualityRatio(mu))
		}
		if mu > 2 {
			hi, err := net.Predict(mu, mu)
			if err != nil || hi >= EqualityRatio(mu) {
				t.Fatalf("μ=%d falloff %g", mu, hi)
			}
		}
	}
	if _, err := radix.Census(6); err == nil {
		t.Fatal("census μ=6")
	}

	var trainR []float64
	var trainAbs float64
	for _, mu := range []int{2, 3, 4} {
		p := mustCensus(t, mu)
		for k := 1; k <= mu; k++ {
			want, err := ProfileRatio(p, k)
			if err != nil {
				t.Fatal(err)
			}
			got, err := net.Predict(mu, k)
			if err != nil {
				t.Fatal(err)
			}
			trainR = append(trainR, want)
			trainAbs += math.Abs(got - want)
		}
	}
	trainMAE := trainAbs / float64(len(trainR))

	p5 := mustCensus(t, 5)
	fracs := [][2]int64{{31, 16}, {899, 720}, {12617, 11760}, {75671, 75600}, {4883, 5040}}
	var mean float64
	for _, r := range trainR {
		mean += r
	}
	mean /= float64(len(trainR))

	var absSum, baseSum, maxAbs float64
	var lo, hi float64
	for k := 1; k <= 5; k++ {
		want, err := ProfileRatio(p5, k)
		if err != nil {
			t.Fatal(err)
		}
		checkRatio(t, p5, k, fracs[k-1][0], fracs[k-1][1])
		got, err := net.Predict(5, k)
		if err != nil {
			t.Fatal(err)
		}
		e := math.Abs(got - want)
		absSum += e
		baseSum += math.Abs(mean - want)
		if e > maxAbs {
			maxAbs = e
		}
		if k == 1 {
			lo, hi = got, got
		} else if got < lo {
			lo = got
		} else if got > hi {
			hi = got
		}
		t.Logf("μ=5 k=%d pred=%.6f census=%.6f", k, got, want)
	}
	mae := absSum / 5
	base := baseSum / 5
	t.Logf("train MAE %.6f  μ=5 MAE %.6f  baseline %.6f  max %.6f", trainMAE, mae, base, maxAbs)
	if hi == lo {
		t.Fatal("μ=5 predictions are constant in k")
	}
	if mae >= base {
		t.Fatalf("μ=5 MAE %.6f does not beat baseline %.6f", mae, base)
	}
	if trainMAE > 0.02 {
		t.Fatalf("train MAE %.6f", trainMAE)
	}
	if maxAbs >= 0.05 {
		t.Fatalf("μ=5 max abs %.6f", maxAbs)
	}
}

func TestRankMemorize(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 5))
	net, err := NewRankNet(2, 16, rng, 0.05, 0)
	if err != nil {
		t.Fatal(err)
	}
	keys := []uint64{0, 1, 9}
	for epoch := 0; epoch < 200; epoch++ {
		for _, key := range keys {
			if _, err := net.Fit(2, key); err != nil {
				t.Fatal(err)
			}
		}
	}
	for _, key := range keys {
		got, err := net.Predict(2, key)
		if err != nil {
			t.Fatal(err)
		}
		want, err := radix.Rank(2, key)
		if err != nil || got != want {
			t.Fatalf("key %d pred %d rank %d", key, got, want)
		}
	}
}

func TestTrainRank(t *testing.T) {
	net, err := TrainRank([]int{2, 3}, 48, 600, 20261204, 0.01, 1e-5, 3)
	if err != nil {
		t.Fatal(err)
	}
	acc2 := rankAcc(t, net, 2)
	acc3 := rankAcc(t, net, 3)
	t.Logf("rank acc μ=2 %.3f μ=3 %.3f", acc2, acc3)
	if acc2 != 1 {
		t.Fatalf("μ=2 accuracy %g", acc2)
	}
	if acc3 < 0.9 {
		t.Fatalf("μ=3 accuracy %g", acc3)
	}
	if _, err := TrainRank([]int{4}, 8, 1, 1, 0.01, 0, 3); err == nil {
		t.Fatal("μ above max")
	}
	if _, err := TrainRatio([]int{6}, 4, 1, 1, 0.01, 0); err == nil {
		t.Fatal("census μ=6")
	}
	if _, err := NewMLP([]int{2}, rand.New(rand.NewPCG(1, 1)), 0.1, 0); err == nil {
		t.Fatal("short mlp")
	}
	if _, err := NewMLP([]int{2, 2}, rand.New(rand.NewPCG(1, 1)), 0, 0); err == nil {
		t.Fatal("zero lr")
	}
}

func rankAcc(t *testing.T, net *RankNet, mu int) float64 {
	t.Helper()
	bags, err := KeysByRank(mu)
	if err != nil {
		t.Fatal(err)
	}
	var hit, n int
	for k, bag := range bags {
		for _, key := range bag {
			got, err := net.Predict(mu, key)
			if err != nil {
				t.Fatal(err)
			}
			n++
			if got == k {
				hit++
			}
		}
	}
	return float64(hit) / float64(n)
}

func mustInts(t *testing.T, rows [][]int64) ocs.Mat {
	t.Helper()
	m, err := ocs.Ints(rows)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func mustCensus(t *testing.T, mu int) radix.Profile {
	t.Helper()
	p, err := radix.Census(mu)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func checkRatio(t *testing.T, p radix.Profile, k int, num, den int64) {
	t.Helper()
	got, err := ProfileRatio(p, k)
	if err != nil {
		t.Fatal(err)
	}
	want := float64(num) / float64(den)
	if math.Abs(got-want) > 1e-9 {
		t.Fatalf("μ=%d k=%d got %g want %d/%d", p.Mu, k, got, num, den)
	}
}

func clone2(a [][]float64) [][]float64 {
	out := make([][]float64, len(a))
	for i := range a {
		out[i] = append([]float64(nil), a[i]...)
	}
	return out
}
