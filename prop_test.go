package ocs

import (
	"math/rand"
	"strings"
	"testing"
)

func assertSplit(t *testing.T, rep Report) {
	t.Helper()
	diff, err := Sub(rep.Compressed, rep.Split)
	mustOK(t, err)
	sum, err := Add(diff, rep.Term)
	mustOK(t, err)
	if !sum.Equal(zero(rep.Compressed.r, rep.Compressed.c)) {
		t.Fatalf("identity (1) failed: compressed - split + term = %s", sum)
	}
}

func TestNonadmissibleClassGap(t *testing.T) {
	p := must(t)(Ints([][]int64{{1, 0}, {0, 0}}))
	s, err := Reynolds(p)
	mustOK(t, err)
	swap := must(t)(Ints([][]int64{{0, 1}, {1, 0}}))
	zeroC := zero(2, 2)
	rep, err := CompressRelation(s, s, s, swap, swap, zeroC)
	mustOK(t, err)
	assertSplit(t, rep)
	if rep.AOK || rep.EOK || !rep.COK {
		t.Fatalf("admissible A=%v E=%v C=%v", rep.AOK, rep.EOK, rep.COK)
	}
	gap, err := Sub(rep.Compressed, rep.Raw)
	mustOK(t, err)
	e1 := must(t)(Vec(1, 0))
	img, err := Mul(gap, e1)
	mustOK(t, err)
	in, err := s.InB(img)
	mustOK(t, err)
	if in {
		t.Fatalf("class gap landed in B without admissibility: %s", img)
	}
}

func TestRandomReynolds(t *testing.T) {
	rng := rand.New(rand.NewSource(20261204))
	for trial := 0; trial < 20; trial++ {
		n1 := 1 + rng.Intn(3)
		n2 := 1 + rng.Intn(3)
		n3 := 1 + rng.Intn(3)
		s1 := mustSystem(t, rng, n1)
		s2 := mustSystem(t, rng, n2)
		s3 := mustSystem(t, rng, n3)

		mA := must(t)(randMat(rng, n1, n2))
		mE := must(t)(randMat(rng, n2, n3))
		mC := must(t)(randMat(rng, n1, n3))
		a := must(t)(Mul(mA, s2.Data.P))
		e := must(t)(Mul(mE, s3.Data.P))
		c := must(t)(Mul(mC, s3.Data.P))
		rep, err := CompressRelation(s1, s2, s3, a, e, c)
		mustOK(t, err)
		assertSplit(t, rep)
		if !rep.AOK || !rep.EOK || !rep.COK {
			t.Fatalf("trial %d admissible A=%v E=%v C=%v", trial, rep.AOK, rep.EOK, rep.COK)
		}
		gap, err := Sub(rep.Compressed, rep.Raw)
		mustOK(t, err)
		pg, err := Mul(s1.Data.P, gap)
		mustOK(t, err)
		if !pg.Equal(zero(n1, n3)) {
			t.Fatalf("trial %d class gap not in ker P1: %s", trial, pg)
		}

		coeffs := must(t)(randMat(rng, s1.Data.Z.c, 1))
		cz, err := CompressVec(s1, coeffs)
		mustOK(t, err)
		z, err := Mul(s1.Data.Z, coeffs)
		mustOK(t, err)
		diff, err := Sub(z, cz)
		mustOK(t, err)
		in, err := s1.InB(diff)
		mustOK(t, err)
		if !in {
			t.Fatalf("trial %d z-Pz not in B", trial)
		}

		// Corollary 3.10: E lands in im P2, so the compression term is 0.
		eVan := must(t)(Mul(s2.Data.P, mE))
		repV, err := CompressRelation(s1, s2, s3, mA, eVan, mC)
		mustOK(t, err)
		assertSplit(t, repV)
		if !repV.Term.Equal(zero(n1, n3)) || !repV.Compressed.Equal(repV.Split) {
			t.Fatalf("trial %d cor 3.10 term %s", trial, repV.Term)
		}
	}
}

func mustSystem(t *testing.T, rng *rand.Rand, n int) Checked {
	t.Helper()
	s := must(t)(Eye(n))
	for step := 0; step < 3*n+2; step++ {
		i := rng.Intn(n)
		j := rng.Intn(n)
		if i == j {
			continue
		}
		e := must(t)(Eye(n))
		e.a[i*n+j].SetInt64(int64(rng.Intn(5) - 2))
		s = must(t)(Mul(e, s))
	}
	inv := must(t)(Inverse(s))
	k := rng.Intn(n + 1)
	d := zero(n, n)
	for i := 0; i < k; i++ {
		d.a[i*n+i].SetInt64(1)
	}
	p := must(t)(mulAll(s, d, inv))
	pp := must(t)(Mul(p, p))
	if !pp.Equal(p) {
		t.Fatalf("constructed P is not idempotent: %s", p)
	}
	checked, err := Reynolds(p)
	mustOK(t, err)
	obs, err := checked.ObservableRank()
	mustOK(t, err)
	if obs != k {
		t.Fatalf("obs %d, want %d", obs, k)
	}
	return checked
}

func TestWhitneyAndCohomology(t *testing.T) {
	dA := must(t)(Ints([][]int64{{0, 1, 0}, {0, 0, 0}, {0, 0, 0}}))
	dC := must(t)(Ints([][]int64{{0}}))
	r := must(t)(Ints([][]int64{{0, 0, 1}}))
	w := must(t)(Ints([][]int64{{0}, {0}, {1}}))
	s, err := Whitney(dA, dC, r, w)
	mustOK(t, err)
	obs, err := s.ObservableRank()
	mustOK(t, err)
	if obs != 1 {
		t.Fatalf("whitney obs %d", obs)
	}
	coh, err := Cohomological(dA, s.Data.P)
	mustOK(t, err)
	if !coh.Data.P.Equal(s.Data.P) {
		t.Fatal("whitney P disagrees with the cohomological system")
	}

	_, err = Cohomological(must(t)(Eye(2)), must(t)(Eye(2)))
	if err == nil {
		t.Fatal("d = I accepted")
	}

	rBad := must(t)(Ints([][]int64{{1, -1}}))
	wTry := must(t)(Ints([][]int64{{1}, {0}}))
	_, err = Whitney(zero(2, 2), zero(1, 1), rBad, wTry)
	if err == nil || !strings.Contains(err.Error(), "H(R)") {
		t.Fatalf("non-injective H(R): %v", err)
	}
}

func TestTensor(t *testing.T) {
	p := must(t)(Ints([][]int64{{1, 0}, {0, 0}}))
	s, err := Reynolds(p)
	mustOK(t, err)
	ts, err := Tensor(s, s)
	mustOK(t, err)
	obs, err := ts.ObservableRank()
	mustOK(t, err)
	if obs != 1 {
		t.Fatalf("tensor obs %d", obs)
	}

	raw, err := osReadDemo()
	mustOK(t, err)
	var spec RelationSpec
	mustOK(t, jsonUnmarshal(raw, &spec))
	demo, err := Check(spec.S1.data())
	mustOK(t, err)
	both, err := Tensor(demo, demo)
	mustOK(t, err)
	obs, err = both.ObservableRank()
	mustOK(t, err)
	if obs != 4 {
		t.Fatalf("demo tensor obs %d", obs)
	}

	rng := rand.New(rand.NewSource(7))
	a1 := must(t)(randMat(rng, 2, 2))
	a2 := must(t)(randMat(rng, 2, 2))
	pp := must(t)(Kronecker(p, p))
	aa := must(t)(Kronecker(a1, a2))
	left := must(t)(mulAll(pp, aa, pp))
	r1 := must(t)(mulAll(p, a1, p))
	r2 := must(t)(mulAll(p, a2, p))
	right := must(t)(Kronecker(r1, r2))
	if !left.Equal(right) {
		t.Fatalf("kronecker compression\n%s\n%s", left, right)
	}
}
