//go:build !amd64

package tlm

// SIMD reports whether the AVX2/FMA micro-kernel is in use.
const SIMD = false

func kern(kk int, ap, bp []float32, c []float32, ldc int, load bool) {
	kernGo(kk, ap, bp, c, ldc, load)
}
