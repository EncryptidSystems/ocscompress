package ocz

// Probabilities are 12-bit: p in [0, 4096) is P(bit = 1)·4096. stretch is
// ln(p/(1−p)) and squash its inverse, both in fixed point (×256), from a
// 33-point table so that the arithmetic is the same on every machine.

var sqT = [33]int32{1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546,
	2047, 2549, 2994, 3348, 3607, 3785, 3901, 3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094}

func squash(d int32) int32 {
	if d > 2047 {
		return 4095
	}
	if d < -2047 {
		return 1
	}
	w := d & 127
	i := (d >> 7) + 16
	return (sqT[i]*(128-w) + sqT[i+1]*w + 64) >> 7
}

var stretchT [4096]int16

func init() {
	pi := int32(0)
	for x := int32(-2047); x <= 2047; x++ {
		v := squash(x)
		for j := pi; j <= v; j++ {
			stretchT[j] = int16(x)
		}
		pi = v + 1
	}
	for j := pi; j < 4096; j++ {
		stretchT[j] = 2047
	}
}

func stretch(p int32) int32 { return int32(stretchT[p]) }
