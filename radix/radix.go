package radix

import (
	"errors"
	"fmt"
	"math/bits"
)

// ErrSize reports a μ that this exact enumerator will not run.
var ErrSize = errors.New("radix: size")

func checkKey(mu int) error {
	if mu < 1 || mu > 8 {
		return fmt.Errorf("%w: μ=%d is outside 1..8", ErrSize, mu)
	}
	return nil
}

func checkCensus(mu int) error {
	if err := checkKey(mu); err != nil {
		return err
	}
	if mu*mu > 25 {
		return fmt.Errorf("%w: census of μ=%d enumerates 2^%d keys", ErrSize, mu, mu*mu)
	}
	return nil
}

func mask(mu int) uint64 { return uint64(1)<<uint(mu) - 1 }

func row(mu int, key uint64, i int) uint64 {
	shift := i * mu
	if shift >= 64 {
		return 0
	}
	return (key >> uint(shift)) & mask(mu)
}

func insAux(fuel int, b []uint64, x uint64) ([]uint64, bool) {
	if fuel == 0 || x == 0 {
		return b, false
	}
	h := bits.Len64(x) - 1
	var s uint64
	if h < len(b) {
		s = b[h]
	}
	if s == 0 {
		if h < len(b) {
			b[h] = x
		}
		return b, true
	}
	return insAux(fuel-1, b, x^s)
}

func rankAux(mu, n int, b []uint64, key uint64, r int) int {
	if n == 0 {
		return r
	}
	var grew bool
	b, grew = insAux(mu+1, b, row(mu, key, mu-n))
	if grew {
		r++
	}
	return rankAux(mu, n-1, b, key, r)
}

// Rank is the F₂-rank of the μ×μ matrix encoded by key.
func Rank(mu int, key uint64) (int, error) {
	if err := checkKey(mu); err != nil {
		return 0, err
	}
	b := make([]uint64, mu)
	return rankAux(mu, mu, b, key, 0), nil
}

// DiagI is the key of diag(I_k, 0).
func DiagI(mu, k int) (uint64, error) {
	if err := checkKey(mu); err != nil {
		return 0, err
	}
	if k < 0 || k > mu {
		return 0, fmt.Errorf("%w: k=%d for μ=%d", ErrSize, k, mu)
	}
	var acc uint64
	for i := 0; i < k; i++ {
		acc += 1 << uint(i*mu+i)
	}
	return acc, nil
}

func popc(n int, x uint64) int {
	if n <= 0 {
		return 0
	}
	if n < 64 {
		x &= uint64(1)<<uint(n) - 1
	}
	return bits.OnesCount64(x)
}

// Pair is the mod-2 trace pairing on the low n digits.
func Pair(n int, lambda, w uint64) bool {
	return popc(n, lambda&w)%2 == 1
}

// Level is the multi-radix-heap level: 0 when the keys agree, otherwise
// one more than the index of the highest differing digit.
func Level(a, b uint64) int {
	return bits.Len64(a ^ b)
}

// Profile is one pass over Mat_μ(F₂).
// N[r] counts rank r. K[r][k] is the character sum at diag(I_k, 0).
// C[r][j] counts rank-r matrices whose digit j is 1.
type Profile struct {
	Mu int
	N  []uint64
	K  [][]int64
	C  [][]uint64
}

// Census enumerates every key. μ² ≤ 25.
func Census(mu int) (Profile, error) {
	if err := checkCensus(mu); err != nil {
		return Profile{}, err
	}
	return census(mu)
}

func census(mu int) (Profile, error) {
	bitsN := mu * mu
	total := uint64(1) << uint(bitsN)
	p := Profile{Mu: mu, N: make([]uint64, mu+1), K: make([][]int64, mu+1), C: make([][]uint64, mu+1)}
	diag := make([]uint64, mu+1)
	for k := 0; k <= mu; k++ {
		d, err := DiagI(mu, k)
		if err != nil {
			return Profile{}, err
		}
		diag[k] = d
	}
	for r := 0; r <= mu; r++ {
		p.K[r] = make([]int64, mu+1)
		p.C[r] = make([]uint64, bitsN)
	}
	for w := uint64(0); w < total; w++ {
		rk, err := Rank(mu, w)
		if err != nil {
			return Profile{}, err
		}
		p.N[rk]++
		for k := 0; k <= mu; k++ {
			if Pair(bitsN, diag[k], w) {
				p.K[rk][k]--
			} else {
				p.K[rk][k]++
			}
		}
		for j := 0; j < bitsN; j++ {
			if (w>>uint(j))&1 == 1 {
				p.C[rk][j]++
			}
		}
	}
	return p, nil
}

// OrbitInvariant reports whether K_r(Λ) depends only on rank(Λ), for every matrix.
// The exhaustive check is for μ ≤ 3.
func OrbitInvariant(mu int) (bool, error) {
	if mu > 3 {
		return false, fmt.Errorf("%w: exhaustive orbit is for μ ≤ 3", ErrSize)
	}
	if err := checkCensus(mu); err != nil {
		return false, err
	}
	bitsN := mu * mu
	total := uint64(1) << uint(bitsN)
	ranks := make([]int, total)
	for w := uint64(0); w < total; w++ {
		rk, err := Rank(mu, w)
		if err != nil {
			return false, err
		}
		ranks[w] = rk
	}
	diag := make([]uint64, mu+1)
	diagK := make([][]int64, mu+1)
	for k := 0; k <= mu; k++ {
		d, err := DiagI(mu, k)
		if err != nil {
			return false, err
		}
		diag[k] = d
	}
	for r := 0; r <= mu; r++ {
		diagK[r] = make([]int64, mu+1)
	}
	for w := uint64(0); w < total; w++ {
		for k := 0; k <= mu; k++ {
			if Pair(bitsN, diag[k], w) {
				diagK[ranks[w]][k]--
			} else {
				diagK[ranks[w]][k]++
			}
		}
	}
	kl := make([]int64, mu+1)
	for lam := uint64(0); lam < total; lam++ {
		for i := range kl {
			kl[i] = 0
		}
		for w := uint64(0); w < total; w++ {
			if Pair(bitsN, lam, w) {
				kl[ranks[w]]--
			} else {
				kl[ranks[w]]++
			}
		}
		rk := ranks[lam]
		for r := 0; r <= mu; r++ {
			if kl[r] != diagK[r][rk] {
				return false, nil
			}
		}
	}
	return true, nil
}
