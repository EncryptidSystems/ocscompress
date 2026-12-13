package ocz

const (
	nCtx     = 11         // hashed context tables
	nIn      = 2*nCtx + 3 // mixer inputs: the contexts twice, order 0, the match model, a bias
	setsB    = 4 * (nCtx + 1)
	minLen   = 6 // bytes the match model hashes
	maxMatch = 65535

	ctrInit = uint32(1) << 31 // p = 1/2, n = 0
	wInit   = 1 << 14
	wMax    = 16 << 16
)

// params are the predictor's tuning. They are part of the format: a stream
// decodes only with the params it was encoded with.
type params struct {
	limit    uint32 // context counters keep adapting at rate ≥ 1/(limit+1.5)
	lrA, lrB int32  // mixer learning rates
	apmRate  uint
	minLen   int
	skip     int32 // errors within ±skip (of 4096) do not train the mixers
}

var defaultParams = params{limit: 255, lrA: 3, lrB: 3, apmRate: 7, minLen: minLen, skip: 128}

// A counter is p (22 bits, P(1)) over n (10 bits, observations so far).
// Each bit moves p toward the bit by 1/(n+1.5): the first observations
// count as in a frequency estimate, and the limit keeps it adaptive.
var rec [1024]int64

func init() {
	for n := range rec {
		rec[n] = int64(65536 * 2 / (2*n + 3))
	}
}

func ctrP(e uint32) int32 { return int32(e >> 20) }

func ctrUpdate(e *uint32, y int, limit uint32) {
	v := *e
	n := v & 1023
	p := int64(v >> 10)
	p += ((int64(y) << 22) - p) * rec[n] >> 16
	if n < limit {
		n++
	}
	*e = uint32(p)<<10 | n
}

// apm maps a probability, in a context, to a refined one: 33 points on the
// stretched axis per context, interpolated, the nearer point trained.
type apm struct {
	t   []uint16
	idx int
}

func apmTable(n int) []uint16 {
	t := make([]uint16, n*33)
	for i := 0; i < n; i++ {
		for j := 0; j < 33; j++ {
			t[i*33+j] = uint16(squash(int32((j-16)*128)) * 16)
		}
	}
	return t
}

var apm1Init, apm2Init = apmTable(256), apmTable(1 << 16)

func (a *apm) pp(pr int32, cx int) int32 {
	s := stretch(pr) + 2048
	lo, w := s>>7, s&127
	base := cx*33 + int(lo)
	a.idx = base + int(w>>6)
	return (int32(a.t[base])*(128-w) + int32(a.t[base+1])*w) >> 11
}

func (a *apm) update(y int, rate uint) {
	g := int32(y<<16) + int32(y<<rate) - int32(y) - int32(y)
	v := int32(a.t[a.idx])
	a.t[a.idx] = uint16(v + (g-v)>>rate)
}

// dot2 is both mixers' outputs, in the stretched domain.
func dot2(x, wa, wb *[nIn]int32) (int32, int32) {
	var sa, sb int64
	for i := range nIn {
		sa += int64(x[i]) * int64(wa[i])
		sb += int64(x[i]) * int64(wb[i])
	}
	return int32(max(-2047, min(2047, sa>>16))), int32(max(-2047, min(2047, sb>>16)))
}

// train moves w toward a smaller coding cost, by err times each input.
func train(x, w *[nIn]int32, err int32) {
	for i := range nIn {
		v := w[i] + int32((int64(x[i])*int64(err))>>14)
		w[i] = max(-wMax, min(wMax, v))
	}
}

func hash2(a, b uint64) uint64 {
	h := (a ^ (b + 0x9e3779b97f4a7c15)) * 0xbf58476d1ce4e5b9
	h ^= h >> 31
	h *= 0x94d049bb133111eb
	h ^= h >> 29
	return h
}

// sizes are the table sizes for a budget of mem MiB: each context table
// gets an equal power-of-two share of seven eighths, the match index the
// rest. A slot group is 16 uint32: a tag and the 15 counters of a nibble.
func sizes(memMiB int) (groups, match int) {
	b := memMiB << 20
	groups = floorPow2(b * 7 / 8 / nCtx / 64)
	match = floorPow2(b / 8 / 4)
	return max(groups, 1024), max(match, 1024)
}

func floorPow2(v int) int {
	p := 1
	for p*2 <= v {
		p *= 2
	}
	return p
}

// blockPow2 is the power of two from lo up to hi that covers v.
func blockPow2(v, lo, hi int) int {
	p := lo
	for p < v && p < hi {
		p <<= 1
	}
	return min(p, hi)
}

type model struct {
	maxGroups, maxMatch int
	params

	tbl   [nCtx][]uint32
	gmask uint64
	base  [nCtx]int // slot group of each context for the current nibble
	cur   [nCtx]int // counter of each context for the current bit
	ctxh  [nCtx]uint64
	found int // contexts whose slot group was already there
	sink  uint32
	o0    [256]uint32

	mtbl       []uint32
	mmask      uint32
	mptr, mlen int
	mmiss      bool
	msm        [64]uint32
	mi         int

	x          [nIn]int32
	wA         [256][nIn]int32
	wB         [setsB][nIn]int32
	selA, selB int
	sA, sB     int32
	a1, a2, a3 apm

	buf    []byte // the history: every byte seen, up to pos
	hist   []byte // a worker's buffer for a prior's history and a block
	pos    int
	c0     uint32 // the bits of the current byte so far, after a leading 1
	k      int    // bits of the current byte so far
	c4, c8 uint32 // the last 8 bytes
	w0, w1 uint64 // current and previous word hashes
	js     jsonState
}

func newModel(memMiB int) *model {
	g, mt := sizes(memMiB)
	return &model{maxGroups: g, maxMatch: mt, params: defaultParams, a1: apm{t: make([]uint16, len(apm1Init))}, a2: apm{t: make([]uint16, len(apm2Init))}, a3: apm{t: make([]uint16, len(apm2Init))}}
}

// init empties the model, with tables sized for n bytes of history, up to
// the budget: a small input does not pay for a large budget. The sizes
// depend only on n and the budget, which the decoder knows too. The caller
// sets m.buf, which the model fills with the bytes it codes.
func (m *model) init(n int) {
	g := blockPow2(2*n, 1024, m.maxGroups)
	for i := range m.tbl {
		need := g * 16
		if cap(m.tbl[i]) < need {
			m.tbl[i] = make([]uint32, need)
		} else {
			m.tbl[i] = m.tbl[i][:need]
			clear(m.tbl[i])
		}
	}
	m.gmask = uint64(g - 1)
	mt := blockPow2(n, 1024, m.maxMatch)
	if cap(m.mtbl) < mt {
		m.mtbl = make([]uint32, mt)
	} else {
		m.mtbl = m.mtbl[:mt]
		clear(m.mtbl)
	}
	m.mmask = uint32(mt - 1)
	for i := range m.o0 {
		m.o0[i] = ctrInit
	}
	for i := range m.msm {
		m.msm[i] = ctrInit
	}
	for i := range m.wA {
		for j := range nIn {
			m.wA[i][j] = wInit
		}
	}
	for i := range m.wB {
		for j := range nIn {
			m.wB[i][j] = wInit
		}
	}
	copy(m.a1.t, apm1Init)
	copy(m.a2.t, apm2Init)
	copy(m.a3.t, apm2Init)
	m.pos, m.c0, m.k, m.c4, m.c8, m.w0, m.w1 = 0, 1, 0, 0, 0, 0, 0
	m.mptr, m.mlen, m.mmiss = 0, 0, false
	m.js = jsonState{}
	m.setContexts(0)
}

// restore makes m the state s is in, in m's own memory. m.hist, the
// worker's history buffer, is kept; the caller sets m.buf.
func (m *model) restore(s *model) {
	tbl, mtbl, hist := m.tbl, m.mtbl, m.hist
	a1, a2, a3 := m.a1.t, m.a2.t, m.a3.t
	*m = *s
	for i := range tbl {
		tbl[i] = grow(tbl[i], len(s.tbl[i]))
		copy(tbl[i], s.tbl[i])
	}
	m.tbl = tbl
	m.mtbl = grow(mtbl, len(s.mtbl))
	copy(m.mtbl, s.mtbl)
	m.a1.t, m.a2.t, m.a3.t = a1, a2, a3
	copy(a1, s.a1.t)
	copy(a2, s.a2.t)
	copy(a3, s.a3.t)
	m.hist, m.buf = hist, nil
}

func grow(b []uint32, n int) []uint32 {
	if cap(b) < n {
		return make([]uint32, n)
	}
	return b[:n]
}

// group finds context i's slot group for hash h among two candidates, or
// takes the one whose first counter has seen fewer bits and empties it.
func (m *model) group(i int, h uint64) (int, bool) {
	t := m.tbl[i]
	g0 := int(h&m.gmask) << 4
	g1 := g0 ^ 16
	tag := uint32(h>>32) | 1
	if t[g0] == tag {
		return g0, true
	}
	if t[g1] == tag {
		return g1, true
	}
	v := g0
	if t[g1+1]&1023 < t[g0+1]&1023 {
		v = g1
	}
	t[v] = tag
	for j := 1; j < 16; j++ {
		t[v+j] = ctrInit
	}
	return v, false
}

// groups sets every context's slot group for hashes hs and returns how
// many were already there. It reads every first candidate before deciding
// any, so the cache misses of the contexts overlap instead of queueing.
func (m *model) groups(hs *[nCtx]uint64) int {
	var sink uint32
	for i := 0; i < nCtx; i++ {
		sink += m.tbl[i][int(hs[i]&m.gmask)<<4]
	}
	m.sink = sink
	found := 0
	for i := 0; i < nCtx; i++ {
		b, ok := m.group(i, hs[i])
		m.base[i] = b
		if ok {
			found++
		}
	}
	return found
}

func lenBucket(n int) int {
	if n < 16 {
		return n
	}
	b := 16
	for n >= 32 && b < 31 {
		n >>= 1
		b++
	}
	return b
}

// predict is P(next bit = 1)·4096, in [1, 4095].
func (m *model) predict() int32 {
	k, c0 := m.k, m.c0
	nib := c0
	if k >= 4 {
		nib = c0&(1<<(k-4)-1) | 1<<(k-4)
	}
	for i := 0; i < nCtx; i++ {
		j := m.base[i] + int(nib)
		m.cur[i] = j
		e := m.tbl[i][j]
		if e&1023 == 0 {
			m.x[i], m.x[nCtx+3+i] = 0, 0
		} else {
			m.x[i] = stretch(ctrP(e))
			m.x[nCtx+3+i] = (ctrP(e) - 2048) >> 1
		}
	}
	m.x[nCtx] = stretch(ctrP(m.o0[c0]))
	mb := 0
	m.mi = 0
	if m.mlen > 0 && !m.mmiss {
		pb := uint32(m.buf[m.mptr]) | 256
		if pb>>(8-k) == c0 {
			m.mi = lenBucket(m.mlen)*2 + int(pb>>(7-k))&1
			switch {
			case m.mlen < 16:
				mb = 1
			case m.mlen < 32:
				mb = 2
			default:
				mb = 3
			}
		} else {
			m.mmiss = true
		}
	}
	m.x[nCtx+1] = stretch(ctrP(m.msm[m.mi]))
	m.x[nCtx+2] = 256
	m.selA, m.selB = int(c0), mb*(nCtx+1)+m.found
	m.sA, m.sB = dot2(&m.x, &m.wA[m.selA], &m.wB[m.selB])
	pm := squash((m.sA + m.sB) >> 1)
	p := (pm + 3*m.a1.pp(pm, int(c0))) >> 2
	p = (p + 3*m.a2.pp(p, int(c0|(m.c4&0xff)<<8))) >> 2
	p = (p + m.a3.pp(p, int(uint32(hash2(uint64(m.c4&0xffff), uint64(c0))>>48)))) >> 1
	return max(1, min(4095, p))
}

func (m *model) update(y int) {
	for i := 0; i < nCtx; i++ {
		ctrUpdate(&m.tbl[i][m.cur[i]], y, m.limit)
	}
	ctrUpdate(&m.o0[m.c0], y, 1023)
	ctrUpdate(&m.msm[m.mi], y, 1023)
	e := int32(y << 12)
	if ea := e - squash(m.sA); ea > m.skip || ea < -m.skip {
		train(&m.x, &m.wA[m.selA], ea*m.lrA)
	}
	if eb := e - squash(m.sB); eb > m.skip || eb < -m.skip {
		train(&m.x, &m.wB[m.selB], eb*m.lrB)
	}
	m.a1.update(y, m.apmRate)
	m.a2.update(y, m.apmRate)
	m.a3.update(y, m.apmRate)
	m.c0 = m.c0<<1 | uint32(y)
	m.k++
	switch m.k {
	case 4:
		var hs [nCtx]uint64
		for i := 0; i < nCtx; i++ {
			hs[i] = hash2(m.ctxh[i], uint64(m.c0))
		}
		m.groups(&hs)
	case 8:
		m.byteUpdate(byte(m.c0))
		m.c0, m.k = 1, 0
	}
}

func isWord(c byte) bool {
	return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c >= 128
}

func (m *model) byteUpdate(c byte) {
	m.buf[m.pos] = c
	if m.mlen > 0 {
		if !m.mmiss && m.buf[m.mptr] == c {
			m.mlen = min(m.mlen+1, maxMatch)
			m.mptr++
		} else {
			m.mlen = 0
		}
	}
	m.mmiss = false
	m.pos++
	m.c8 = m.c8<<8 | m.c4>>24
	m.c4 = m.c4<<8 | uint32(c)
	if m.pos >= m.minLen {
		h := uint32((uint64(m.c4)|uint64(m.c8&0xffff)<<32)*0x9e3779b97f4a7c15>>40) & m.mmask
		if m.mlen == 0 {
			if cand := int(m.mtbl[h]); cand > 0 {
				l := 0
				for l < 255 && l < cand && m.buf[cand-1-l] == m.buf[m.pos-1-l] {
					l++
				}
				if l >= m.minLen {
					m.mlen, m.mptr = l, cand
				}
			}
		}
		m.mtbl[h] = uint32(m.pos)
	}
	if isWord(c) {
		lc := c
		if lc >= 'A' && lc <= 'Z' {
			lc += 'a' - 'A'
		}
		m.w0 = (m.w0 + uint64(lc) + 1) * 0x100000001b3
	} else if m.w0 != 0 {
		m.w1, m.w0 = m.w0, 0
	}
	m.js.update(c)
	m.setContexts(c)
}

// setContexts hashes each context after byte c and finds its slot group
// for the first nibble of the next byte.
func (m *model) setContexts(c byte) {
	c1, c4, c8 := uint64(c), uint64(m.c4), uint64(m.c8)
	h := &m.ctxh
	h[0] = c1
	h[1] = c4 & 0xffff
	h[2] = c4 & 0xffffff
	h[3] = c4
	h[4] = c4 | (c8&0xff)<<32
	h[5] = c4 | (c8&0xffff)<<32
	h[6] = c4 | c8<<32
	if m.w0 != 0 {
		h[7] = hash2(m.w0, m.w1)
	} else {
		h[7] = hash2(m.w1, c1+0x1000)
	}
	js := &m.js
	key, st := js.key(), js.bits()
	switch {
	case js.inStr && js.isKey: // which key follows the last one: lm's schema layer
		h[8] = hash2(key^1, js.str)
	case js.inStr:
		h[8] = hash2(key^2, c4&0xffff)
	default:
		h[8] = hash2(key^3, st<<8|c1)
	}
	if js.inStr {
		h[9] = hash2(key^4, js.str)
	} else {
		h[9] = hash2(st|5<<40, c4&0xffff)
	}
	h[10] = c4 >> 8 & 0xffff
	var hs [nCtx]uint64
	for i := 0; i < nCtx; i++ {
		hs[i] = hash2(h[i], 1)
	}
	m.found = m.groups(&hs)
}

// encodeBytes codes src after what the model has seen. m.buf must hold
// src at m.pos onward (the model writes each byte there as its history).
func (m *model) encodeBytes(e *encoder, src []byte) {
	for _, c := range src {
		for k := 7; k >= 0; k-- {
			y := int(c>>k) & 1
			e.encode(y, m.predict())
			m.update(y)
		}
	}
}

// primeBytes runs the model over src as encodeBytes does, without coding:
// it leaves the state coding src would.
func (m *model) primeBytes(src []byte) {
	for _, c := range src {
		for k := 7; k >= 0; k-- {
			m.predict()
			m.update(int(c>>k) & 1)
		}
	}
}

// decodeBytes decodes n bytes into m.buf at m.pos onward.
func (m *model) decodeBytes(d *decoder, n int) {
	for range n * 8 {
		m.update(d.decode(m.predict()))
	}
}

// encode codes src from an empty model; it writes src (with the same
// bytes) as its history.
func (m *model) encode(src, out []byte) []byte {
	m.buf = src
	m.init(len(src))
	e := newEncoder(out)
	m.encodeBytes(e, src)
	m.buf = nil
	return e.finish()
}

// decode fills dst from comp, from an empty model.
func (m *model) decode(comp, dst []byte) {
	m.buf = dst
	m.init(len(dst))
	m.decodeBytes(newDecoder(comp), len(dst))
	m.buf = nil
}
