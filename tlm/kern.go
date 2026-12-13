package tlm

// kernGo is the portable micro-kernel.
func kernGo(kk int, ap, bp []float32, c []float32, ldc int, load bool) {
	var acc [mr * nr]float32
	for p := 0; p < kk; p++ {
		b := bp[p*nr : p*nr+nr]
		a := ap[p*mr : p*mr+mr]
		for i := 0; i < mr; i++ {
			ai := a[i]
			r := acc[i*nr : i*nr+nr]
			for j := range r {
				r[j] += ai * b[j]
			}
		}
	}
	for i := 0; i < mr; i++ {
		row := c[i*ldc : i*ldc+nr]
		for j := range row {
			if load {
				row[j] += acc[i*nr+j]
			} else {
				row[j] = acc[i*nr+j]
			}
		}
	}
}

// axpy: y += a·x.
func axpy(a float32, x, y []float32) {
	y = y[:len(x)]
	for i, v := range x {
		y[i] += a * v
	}
}

// dot is Σ x·y, in four lanes.
func dot(x, y []float32) float32 {
	y = y[:len(x)]
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= len(x); i += 4 {
		s0 += x[i] * y[i]
		s1 += x[i+1] * y[i+1]
		s2 += x[i+2] * y[i+2]
		s3 += x[i+3] * y[i+3]
	}
	for ; i < len(x); i++ {
		s0 += x[i] * y[i]
	}
	return (s0 + s1) + (s2 + s3)
}
