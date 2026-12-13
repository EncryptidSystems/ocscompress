package ocz

import "slices"

// A prior is the state a model reaches after it has seen data. Every block
// of a stream with a prior starts from that state, with data as the history
// before the block, instead of from an empty model: a block does not pay
// again to learn what the corpus is like, the match model finds repeats in
// data, and blocks can be small, for parallelism and random access, at
// little cost. The prior is never stored: both sides rebuild it by running
// the model over data, which is exact because the model is integer-only.
//
// data is either the stream's own first block, coded from an empty model,
// whose end state is then the prior at no extra cost, or a dictionary kept
// outside the stream and shared by many streams (BuildDict).
type prior struct {
	data []byte
	snap *model
}

// fullSize sizes a prior's tables at the whole budget: they are shared by
// every block, whatever its length.
const fullSize = 1 << 40

// buildPrior runs an empty model of memMiB over data, which it keeps; with
// code set it also returns data coded, which leaves the same state.
func buildPrior(memMiB int, data []byte, code bool) (*prior, []byte) {
	s := newModel(memMiB)
	s.buf = data
	s.init(fullSize)
	var comp []byte
	if code {
		e := newEncoder(make([]byte, 0, len(data)/4+64))
		s.encodeBytes(e, data)
		comp = e.finish()
	} else {
		s.primeBytes(data)
	}
	s.buf = nil
	return &prior{data: data, snap: s}, comp
}

// decodePrior decodes the n-byte first block of a stream and returns the
// prior it leaves.
func decodePrior(memMiB int, comp []byte, n int) *prior {
	s := newModel(memMiB)
	s.buf = make([]byte, n)
	s.init(fullSize)
	s.decodeBytes(newDecoder(comp), n)
	data := s.buf
	s.buf = nil
	return &prior{data: data, snap: s}
}

// at readies m for an n-byte block after p: p's state, and a history of
// p's data with room for the block after it.
func (m *model) at(p *prior, n int) []byte {
	m.restore(p.snap)
	P := len(p.data)
	if cap(m.hist) < P+n || len(m.hist) < P || !slices.Equal(m.hist[:P], p.data) {
		m.hist = make([]byte, P+n)
		copy(m.hist, p.data)
	}
	m.buf = m.hist[:P+n]
	return m.buf[P:]
}

// encodeAfter codes src as a block after p.
func (m *model) encodeAfter(p *prior, src, out []byte) []byte {
	copy(m.at(p, len(src)), src)
	e := newEncoder(out)
	m.encodeBytes(e, src)
	m.buf = nil
	return e.finish()
}

// decodeAfter decodes a block after p into dst.
func (m *model) decodeAfter(p *prior, comp, dst []byte) {
	blk := m.at(p, len(dst))
	m.decodeBytes(newDecoder(comp), len(dst))
	copy(dst, blk)
	m.buf = nil
}
