package tlm

import (
	"math"
	"math/rand"
	"testing"
	"time"
)

func randMat(rng *rand.Rand, r, c int) Mat {
	d := make([]float32, r*c)
	for i := range d {
		d[i] = float32(rng.NormFloat64())
	}
	return M(d, r, c)
}

func TestGemm(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	shapes := [][3]int{{1, 1, 1}, {6, 16, 1}, {7, 17, 3}, {13, 40, 300}, {100, 33, 257}, {97, 270, 520}, {6, 16, 256}}
	for _, s := range shapes {
		m, n, k := s[0], s[1], s[2]
		for _, ta := range []bool{false, true} {
			for _, tb := range []bool{false, true} {
				for _, acc := range []bool{false, true} {
					a := randMat(rng, m, k)
					if ta {
						a = randMat(rng, k, m).Tr()
					}
					b := randMat(rng, k, n)
					if tb {
						b = randMat(rng, n, k).Tr()
					}
					c := randMat(rng, m, n)
					want := M(append([]float32(nil), c.D...), m, n)
					Gemm(c, a, b, acc)
					gemmRef(want, a, b, acc)
					for i := range c.D {
						if d := math.Abs(float64(c.D[i] - want.D[i])); d > 1e-3*math.Sqrt(float64(k)) {
							t.Fatalf("%v ta=%v tb=%v acc=%v: [%d] = %g, want %g", s, ta, tb, acc, i, c.D[i], want.D[i])
						}
					}
				}
			}
		}
	}
}

func TestGemmSpeed(t *testing.T) {
	if testing.Short() {
		t.Skip()
	}
	rng := rand.New(rand.NewSource(1))
	for _, s := range [][3]int{{8192, 1536, 512}, {8192, 512, 1536}, {512, 512, 8192}, {512, 512, 64}} {
		m, n, k := s[0], s[1], s[2]
		a, b, c := randMat(rng, m, k), randMat(rng, k, n), randMat(rng, m, n)
		Gemm(c, a, b, false)
		t0 := time.Now()
		it := 0
		for time.Since(t0) < time.Second {
			Gemm(c, a, b, false)
			it++
		}
		gf := 2 * float64(m) * float64(n) * float64(k) * float64(it) / time.Since(t0).Seconds() / 1e9
		t.Logf("%v: %.1f GFLOPS (simd %v)", s, gf, SIMD)
	}
}
