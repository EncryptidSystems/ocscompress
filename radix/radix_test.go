package radix

import (
	"bytes"
	"math/big"
	"os"
	"testing"
)

func TestRankSamples(t *testing.T) {
	id, err := DiagI(2, 2)
	if err != nil || id != 9 {
		t.Fatalf("diag I2 key %d err %v", id, err)
	}
	rk, err := Rank(2, id)
	if err != nil || rk != 2 {
		t.Fatalf("rank I = %d err %v", rk, err)
	}
	rk, err = Rank(2, 0)
	if err != nil || rk != 0 {
		t.Fatalf("rank 0 = %d", rk)
	}
	rk, err = Rank(2, 1)
	if err != nil || rk != 1 {
		t.Fatalf("rank e00 = %d", rk)
	}
	rk, err = Rank(2, 15)
	if err != nil || rk != 1 {
		t.Fatalf("rank all-ones = %d", rk)
	}
}

func TestProvedProfiles(t *testing.T) {
	lab, err := os.ReadFile(`../lab/RadixReynolds.lean`)
	if err != nil {
		t.Fatal(err)
	}
	for _, frag := range []string{
		"(1, 9, 6)",
		"(1, 49, 294, 168)",
		"[1, 1, 1], [9, 1, -3], [6, -2, 2]",
		"17, 1, -7",
		"-10, 14",
		"-24, 8, -8",
	} {
		if !bytes.Contains(lab, []byte(frag)) {
			t.Errorf("lab file missing %s", frag)
		}
	}

	p2 := mustCensus(t, 2)
	if p2.N[0] != 1 || p2.N[1] != 9 || p2.N[2] != 6 {
		t.Fatalf("census2 %v", p2.N)
	}
	want2 := [][]int64{{1, 1, 1}, {9, 1, -3}, {6, -2, 2}}
	for r := 0; r <= 2; r++ {
		for k := 0; k <= 2; k++ {
			if p2.K[r][k] != want2[r][k] {
				t.Fatalf("K2(%d,%d)=%d", r, k, p2.K[r][k])
			}
		}
	}

	p3 := mustCensus(t, 3)
	if p3.N[0] != 1 || p3.N[1] != 49 || p3.N[2] != 294 || p3.N[3] != 168 {
		t.Fatalf("census3 %v", p3.N)
	}
	want3 := [][]int64{{17, 1, -7}, {6, -10, 14}, {-24, 8, -8}}
	for i, r := range []int{1, 2, 3} {
		for j, k := range []int{1, 2, 3} {
			if p3.K[r][k] != want3[i][j] {
				t.Fatalf("K3(%d,%d)=%d", r, k, p3.K[r][k])
			}
		}
	}

	for _, p := range []Profile{p2, p3} {
		if !digitLaw(p, 1) || !kappa(p) || !rho(p) {
			t.Fatalf("μ=%d formulas failed", p.Mu)
		}
		var sum uint64
		for _, n := range p.N {
			sum += n
		}
		if sum != 1<<uint(p.Mu*p.Mu) {
			t.Fatalf("μ=%d census sum %d", p.Mu, sum)
		}
		for r := 0; r <= p.Mu; r++ {
			if int64(p.N[r]) != p.K[r][0] {
				t.Fatalf("μ=%d K_%d(0)=%d N=%d", p.Mu, r, p.K[r][0], p.N[r])
			}
		}
	}

	ok, err := OrbitInvariant(2)
	if err != nil || !ok {
		t.Fatalf("orbit2 %v %v", ok, err)
	}
	ok, err = OrbitInvariant(3)
	if err != nil || !ok {
		t.Fatalf("orbit3 %v %v", ok, err)
	}
}

func TestProfileMu4(t *testing.T) {
	p := mustCensus(t, 4)
	var sum uint64
	for _, n := range p.N {
		sum += n
	}
	if sum != 1<<16 {
		t.Fatalf("sum %d", sum)
	}
	if !digitLaw(p, 1) || !kappa(p) || !rho(p) {
		t.Fatalf("μ=4 digit/kappa/rho failed N=%v", p.N)
	}
}

func TestProfileMu5(t *testing.T) {
	p := mustCensus(t, 5)
	var sum uint64
	for _, n := range p.N {
		sum += n
	}
	if sum != 1<<25 {
		t.Fatalf("sum %d", sum)
	}
	if !digitLaw(p, 1) || !kappa(p) || !rho(p) {
		t.Fatalf("μ=5 digit/kappa/rho failed N=%v", p.N)
	}
}

func TestLevel(t *testing.T) {
	const n = 64
	for a := uint64(0); a < n; a++ {
		for b := uint64(0); b < n; b++ {
			for c := uint64(0); c < n; c++ {
				if Level(a, c) > max(Level(a, b), Level(b, c)) {
					t.Fatalf("ultra %d %d %d", a, b, c)
				}
				if Level(a^c, b^c) != Level(a, b) {
					t.Fatalf("transl %d %d %d", a, b, c)
				}
			}
		}
	}
	if Level(0, 0) != 0 || Level(1, 0) != 1 || Level(8, 0) != 4 {
		t.Fatalf("levels %d %d %d", Level(0, 0), Level(1, 0), Level(8, 0))
	}
}

func TestRatioStep(t *testing.T) {
	for _, q := range []int64{0, 1, 2, 5, 8} {
		for _, r := range []int64{2, 3, 4, 9} {
			left := new(big.Int).Mul(big.NewInt(q), big.NewInt(r))
			right := new(big.Int).Mul(big.NewInt(2*q), big.NewInt(r-1))
			cmp := left.Cmp(right)
			if cmp > 0 {
				t.Fatalf("q=%d r=%d", q, r)
			}
			if r == 2 && cmp != 0 {
				t.Fatalf("equality at r=2 q=%d", q)
			}
			if r >= 3 && q >= 1 && cmp == 0 {
				t.Fatalf("strictness q=%d r=%d", q, r)
			}
		}
	}
}

func mustCensus(t *testing.T, mu int) Profile {
	t.Helper()
	p, err := Census(mu)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func digitLaw(p Profile, rMin int) bool {
	mu := p.Mu
	q := new(big.Int).Lsh(big.NewInt(1), uint(mu))
	qm1 := new(big.Int).Sub(new(big.Int).Set(q), big.NewInt(1))
	qm1sq := new(big.Int).Mul(qm1, qm1)
	half := new(big.Int).Lsh(big.NewInt(1), uint(mu-1))
	for r := rMin; r <= mu; r++ {
		gap := new(big.Int).Sub(new(big.Int).Set(q), new(big.Int).Lsh(big.NewInt(1), uint(mu-r)))
		for j := 0; j < mu*mu; j++ {
			left := new(big.Int).Mul(new(big.Int).SetUint64(p.C[r][j]), qm1sq)
			right := new(big.Int).Mul(new(big.Int).SetUint64(p.N[r]), gap)
			right.Mul(right, half)
			if left.Cmp(right) != 0 {
				return false
			}
		}
	}
	return true
}

func kappa(p Profile) bool {
	mu := p.Mu
	qm1 := new(big.Int).Sub(new(big.Int).Lsh(big.NewInt(1), uint(mu)), big.NewInt(1))
	n := new(big.Int).SetUint64(p.N[mu])
	for k := 1; k <= mu; k++ {
		abs := p.K[mu][k]
		if abs < 0 {
			abs = -abs
		}
		left := new(big.Int).Mul(big.NewInt(abs), qm1)
		if left.Cmp(n) > 0 {
			return false
		}
	}
	return true
}

func rho(p Profile) bool {
	mu := p.Mu
	for k := 1; k <= mu; k++ {
		left, right := rhoSides(p, k)
		cmp := left.Cmp(right)
		if cmp > 0 {
			return false
		}
		if k == 1 && cmp != 0 {
			return false
		}
		if k > 1 && cmp == 0 {
			return false
		}
	}
	return true
}

func rhoSides(p Profile, k int) (*big.Int, *big.Int) {
	mu := p.Mu
	half := new(big.Int).Lsh(big.NewInt(1), uint(mu-1))
	qm1 := new(big.Int).Sub(new(big.Int).Lsh(big.NewInt(1), uint(mu)), big.NewInt(1))
	n1 := new(big.Int).SetUint64(p.N[1])
	nmu := new(big.Int).SetUint64(p.N[mu])
	dmu := new(big.Int).Sub(new(big.Int).Set(nmu), big.NewInt(p.K[mu][k]))
	d1 := new(big.Int).Sub(new(big.Int).Set(n1), big.NewInt(p.K[1][k]))
	left := new(big.Int).Mul(half, n1)
	left.Mul(left, dmu)
	right := new(big.Int).Mul(qm1, nmu)
	right.Mul(right, d1)
	return left, right
}
