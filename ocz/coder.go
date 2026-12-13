package ocz

// encoder is a binary arithmetic coder on a 32-bit range [x1, x2]. A bit
// with P(1) = p/4096 splits the range at xmid; once the top bytes of x1
// and x2 agree, that byte is settled and written.
type encoder struct {
	x1, x2 uint32
	out    []byte
}

func newEncoder(out []byte) *encoder { return &encoder{x2: 0xffffffff, out: out} }

// encode codes bit y with P(y = 1) = p/4096, p in [1, 4095].
func (e *encoder) encode(y int, p int32) {
	xmid := e.x1 + (e.x2-e.x1)>>12*uint32(p)
	if y != 0 {
		e.x2 = xmid
	} else {
		e.x1 = xmid + 1
	}
	for (e.x1^e.x2)&0xff000000 == 0 {
		e.out = append(e.out, byte(e.x2>>24))
		e.x1 <<= 8
		e.x2 = e.x2<<8 | 255
	}
}

// finish writes all of x1, so the decoder's window lands inside the range.
func (e *encoder) finish() []byte {
	return append(e.out, byte(e.x1>>24), byte(e.x1>>16), byte(e.x1>>8), byte(e.x1))
}

type decoder struct {
	x1, x2, x uint32
	in        []byte
	i         int
}

func newDecoder(in []byte) *decoder {
	d := &decoder{x2: 0xffffffff, in: in}
	for range 4 {
		d.x = d.x<<8 | uint32(d.next())
	}
	return d
}

// next is the next coded byte; past the end it is 0.
func (d *decoder) next() byte {
	if d.i < len(d.in) {
		b := d.in[d.i]
		d.i++
		return b
	}
	return 0
}

func (d *decoder) decode(p int32) int {
	xmid := d.x1 + (d.x2-d.x1)>>12*uint32(p)
	y := 0
	if d.x <= xmid {
		y = 1
		d.x2 = xmid
	} else {
		d.x1 = xmid + 1
	}
	for (d.x1^d.x2)&0xff000000 == 0 {
		d.x1 <<= 8
		d.x2 = d.x2<<8 | 255
		d.x = d.x<<8 | uint32(d.next())
	}
	return y
}
