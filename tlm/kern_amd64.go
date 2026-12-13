package tlm

import "golang.org/x/sys/cpu"

//go:noescape
func kern6x16(kk int, ap, bp, c *float32, ldc int, load bool)

// SIMD reports whether the AVX2/FMA micro-kernel is in use.
var SIMD = cpu.X86.HasAVX2 && cpu.X86.HasFMA

func kern(kk int, ap, bp []float32, c []float32, ldc int, load bool) {
	if !SIMD {
		kernGo(kk, ap, bp, c, ldc, load)
		return
	}
	_ = ap[kk*mr-1]
	_ = bp[kk*nr-1]
	_ = c[(mr-1)*ldc+nr-1]
	kern6x16(kk, &ap[0], &bp[0], &c[0], ldc, load)
}
