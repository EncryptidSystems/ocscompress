package ocs

import (
	"math/rand"
	"testing"
)

func TestArithmetic(t *testing.T) {
	a := must(t)(Ints([][]int64{{1, 2, 3}, {0, -1, 4}}))
	b := must(t)(Ints([][]int64{{1, 0}, {0, 1}, {2, -1}}))
	prod := must(t)(Mul(a, b))
	eq(t, prod, [][]int64{{7, -1}, {8, -5}})

	p := must(t)(Rats([][]string{{"1/2", "1/2"}, {"1/2", "1/2"}}))
	pp := must(t)(Mul(p, p))
	if !pp.Equal(p) {
		t.Fatalf("P² = %s", pp)
	}

	s := must(t)(Ints([][]int64{{1, 1}, {0, 1}}))
	inv := must(t)(Inverse(s))
	eq(t, inv, [][]int64{{1, -1}, {0, 1}})
	if _, err := Inverse(p); err == nil {
		t.Fatal("singular inverse succeeded")
	}
}

func TestSolvePlanted(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	shapes := [][3]int{{3, 5, 2}, {5, 3, 4}, {4, 4, 4}, {1, 1, 1}, {3, 0, 2}, {0, 3, 2}, {2, 3, 0}, {0, 0, 0}}
	for _, sh := range shapes {
		n := must(t)(randMat(rng, sh[0], sh[1]))
		x := must(t)(randMat(rng, sh[1], sh[2]))
		m := must(t)(Mul(n, x))
		got := must(t)(Solve(n, m))
		prod := must(t)(Mul(n, got))
		if !prod.Equal(m) {
			t.Fatalf("shape %v: N X = %s, want %s", sh, prod, m)
		}
	}
}

func TestRankNullity(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	for n := 0; n < 30; n++ {
		r := rng.Intn(5)
		c := rng.Intn(5)
		a := must(t)(randMat(rng, r, c))
		rk, err := Rank(a)
		mustOK(t, err)
		ker := must(t)(KernelBasis(a))
		if ker.c != c-rk {
			t.Fatalf("nullity %d, want %d", ker.c, c-rk)
		}
		prod := must(t)(Mul(a, ker))
		if !prod.Equal(zero(r, ker.c)) {
			t.Fatalf("A ker = %s", prod)
		}
		kr, err := Rank(ker)
		mustOK(t, err)
		if kr != ker.c {
			t.Fatalf("kernel rank %d, columns %d", kr, ker.c)
		}
		im := must(t)(ImageBasis(a))
		if im.c != rk {
			t.Fatalf("image columns %d, rank %d", im.c, rk)
		}
		in, err := InColumnSpan(im, a)
		mustOK(t, err)
		if !in {
			t.Fatalf("columns not in image basis of %s", a)
		}
	}
}

func randMat(rng *rand.Rand, r, c int) (Mat, error) {
	m, err := New(r, c)
	if err != nil {
		return Mat{}, err
	}
	for i := range m.a {
		m.a[i].SetInt64(int64(rng.Intn(5) - 2))
	}
	return m, nil
}
