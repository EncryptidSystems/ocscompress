package lm

import (
	"bufio"
	"encoding/gob"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
)

// Model is the gated mix: p(v) ∝ p_anchor(v)·exp(Lambda·δ_v).
type Model struct {
	Anchor *NGram
	Net    *Net
	Lambda float64
}

// ShiftBound is 2·Lambda·Bound: no symbol's log-probability under the model
// differs from the anchor's by more, whatever the weights.
func (m *Model) ShiftBound() float64 { return 2 * m.Lambda * m.Net.Bound }

// Score is the total negative log-likelihood of a document in nats, under
// the model and under the anchor alone, and the number of symbols scored:
// every byte and the closing Boundary. raw must be one compact JSON value.
func (m *Model) Score(raw []byte) (model, anchor float64, n int, err error) {
	d := NewDoc(raw)
	sn, err := snaps(d, m.Net.KeyBuckets)
	if err != nil {
		return 0, 0, 0, fmt.Errorf("lm: not compact JSON: %v", err)
	}
	s := m.Net.newScratch()
	b := newAnchorBuf(m.Anchor.layers())
	for t := 1; t < len(d); t++ {
		b.fill(m.Anchor, d, t, false, sn[t])
		m.Net.forward(d, t, b, sn[t], s)
		model += mixLoss(b.logA, s.delta, m.Lambda, d[t], s.p)
		anchor -= b.logA[d[t]]
	}
	return model, anchor, len(d) - 1, nil
}

// ScoreAll scores many documents in parallel: bits per symbol under the
// model and under the anchor, and the number of symbols. Each raw must be
// one compact JSON value, as LoadCorpus returns them.
func (m *Model) ScoreAll(raws [][]byte) (model, anchor float64, n int, err error) {
	docs := make([]Doc, len(raws))
	for i, r := range raws {
		docs[i] = NewDoc(r)
	}
	if err := checkDocs(docs, m.Net.KeyBuckets, "scored"); err != nil {
		return 0, 0, 0, err
	}
	sc := make([]*scratch, nChunks)
	for i := range sc {
		sc[i] = m.Net.newScratch()
	}
	model, anchor, _, n = m.evaluate(docs, sc)
	return model, anchor, n, nil
}

// Generate samples one document that starts with prefix. temp scales the
// logits (1 is the model). A temperature that is not positive is 1.
// Only symbols the grammar allows are drawn, so a document that closes is
// one compact JSON value. Generation stops at Boundary or after maxLen
// bytes; ok reports whether it closed. prefix must be a legal start of a
// compact JSON value.
func (m *Model) Generate(rng *rand.Rand, prefix []byte, maxLen int, temp float64) (out []byte, ok bool, err error) {
	if !(temp > 0) {
		temp = 1
	}
	return m.draw(rng, prefix, maxLen, temp, nil, nil)
}

// Draw samples one document that starts with prefix, as Generate does.
// A temperature that is not positive picks the most probable legal symbol
// at every step. emit, when set, receives each document byte as it is
// accepted. stop, when set, is checked before each new symbol; once it
// reports true, Draw returns the bytes accepted so far and ok is false.
func (m *Model) Draw(rng *rand.Rand, prefix []byte, maxLen int, temp float64, emit func(byte), stop func() bool) (out []byte, ok bool, err error) {
	return m.draw(rng, prefix, maxLen, temp, emit, stop)
}

func (m *Model) draw(rng *rand.Rand, prefix []byte, maxLen int, temp float64, emit func(byte), stop func() bool) (out []byte, ok bool, err error) {
	greedy := !(temp > 0)
	if greedy {
		temp = 1
	}
	mc := newMachine(m.Net.KeyBuckets)
	d := Doc{Boundary}
	for i, b := range prefix {
		if err := mc.step(uint16(b)); err != nil {
			return nil, false, fmt.Errorf("lm: prefix byte %d: %v", i, err)
		}
		d = append(d, uint16(b))
	}
	s := m.Net.newScratch()
	b := newAnchorBuf(m.Anchor.layers())
	logP := make([]float64, V)
	mask := &b.mask
	for len(d)-1 < maxLen {
		if stop != nil && stop() {
			return d.openBytes(), false, nil
		}
		d = append(d, 0) // the slot being predicted
		t := len(d) - 1
		b.fill(m.Anchor, d, t, false, mc.snap)
		m.Net.forward(d, t, b, mc.snap, s)
		mixLoss(b.logA, s.delta, m.Lambda, 0, s.p)
		var pick int
		if greedy {
			pick = -1
			best := -1.0
			for v, q := range s.p {
				if mask[v] && q > best {
					best = q
					pick = v
				}
			}
		} else {
			max := math.Inf(-1)
			for v, q := range s.p {
				logP[v] = math.Inf(-1)
				if mask[v] && q > 0 {
					logP[v] = math.Log(q) / temp
					max = math.Max(max, logP[v])
				}
			}
			var z float64
			last := -1
			for v := range logP {
				logP[v] = math.Exp(logP[v] - max)
				if logP[v] > 0 {
					z += logP[v]
					last = v
				}
			}
			u := rng.Float64() * z
			pick = last
			for v, e := range logP {
				if e > 0 && u < e {
					pick = v
					break
				}
				u -= e
			}
		}
		if err := mc.step(uint16(pick)); err != nil {
			return nil, false, fmt.Errorf("lm: sampled an illegal symbol: %v", err)
		}
		if pick == Boundary {
			return d[:t].openBytes(), true, nil
		}
		d[t] = uint16(pick)
		if emit != nil {
			emit(byte(pick))
		}
	}
	return d.openBytes(), false, nil
}

// openBytes is the document's bytes after its opening Boundary, for a document
// that has not been closed.
func (d Doc) openBytes() []byte {
	out := make([]byte, 0, len(d))
	for _, s := range d[1:] {
		if s == Boundary {
			break
		}
		out = append(out, byte(s))
	}
	return out
}

// SampleStats is how often generated documents close and parse.
type SampleStats struct {
	N, Closed, ValidJSON int
}

// Sample generates n documents and counts those that close and parse as JSON.
func (m *Model) Sample(rng *rand.Rand, n, maxLen int, temp float64) ([][]byte, SampleStats) {
	st := SampleStats{N: n}
	docs := make([][]byte, n)
	for i := range docs {
		out, ok, err := m.Generate(rng, nil, maxLen, temp)
		if err != nil {
			panic(err) // an empty prefix is always legal
		}
		docs[i] = out
		if ok {
			st.Closed++
			if json.Valid(out) {
				st.ValidJSON++
			}
		}
	}
	return docs, st
}

// modelMagic heads a saved model so a wrong file fails clearly.
const modelMagic = "ocs-lm/5"

// fileHeader is everything in a model file but the count tables: small
// enough for encoding/gob. The tables follow it as raw little-endian
// arrays, streamed, so saving and loading a model of a gigabyte does not
// hold a second copy of it in memory.
type fileHeader struct {
	Order, MinLong, Words int
	Cont                  bool
	Long                  []int
	Escape                []float64
	Lambda                float64
	Net                   *Net
}

// tables lists the anchor's count tables in file order.
func (g *NGram) tables() []**Counts {
	out := []**Counts{&g.Context, &g.Schema}
	for i := range g.LongCounts {
		out = append(out, &g.LongCounts[i])
	}
	for i := range g.WordCounts {
		out = append(out, &g.WordCounts[i])
	}
	return out
}

// Save writes the model: a gob header, then each count table's arrays.
func (m *Model) Save(w io.Writer) error {
	bw := bufio.NewWriterSize(w, 1<<20)
	enc := gob.NewEncoder(bw)
	g := m.Anchor
	h := fileHeader{Order: g.Order, MinLong: g.MinLong, Words: g.Words, Cont: g.Cont, Long: g.Long, Escape: g.Escape, Lambda: m.Lambda, Net: m.Net}
	if err := enc.Encode(modelMagic); err != nil {
		return err
	}
	if err := enc.Encode(h); err != nil {
		return err
	}
	for _, c := range g.tables() {
		if err := (*c).write(bw); err != nil {
			return err
		}
	}
	return bw.Flush()
}

// Load reads a model written by Save and checks its shapes.
func Load(r io.Reader) (*Model, error) {
	br := bufio.NewReaderSize(r, 1<<20) // a ByteReader, so gob reads no further than its messages
	dec := gob.NewDecoder(br)
	var magic string
	if err := dec.Decode(&magic); err != nil {
		return nil, fmt.Errorf("lm: not a model file: %v", err)
	}
	if magic != modelMagic {
		return nil, fmt.Errorf("lm: model format %q, want %q", magic, modelMagic)
	}
	var h fileHeader
	if err := dec.Decode(&h); err != nil {
		return nil, err
	}
	if h.Net == nil || h.Words < 0 || h.Words > MaxWords || len(h.Long) > MaxLong {
		return nil, fmt.Errorf("lm: model file has inconsistent shapes")
	}
	g := &NGram{Order: h.Order, MinLong: h.MinLong, Words: h.Words, Cont: h.Cont, Long: h.Long, Escape: h.Escape,
		LongCounts: make([]*Counts, len(h.Long)), WordCounts: make([]*Counts, h.Words)}
	for _, c := range g.tables() {
		*c = &Counts{}
		if err := (*c).read(br); err != nil {
			return nil, fmt.Errorf("lm: model file count table: %v", err)
		}
	}
	m := Model{Anchor: g, Net: h.Net, Lambda: h.Lambda}
	n := m.Net
	if n.Ctx < 1 || n.Dim < 1 || n.Hidden < 1 ||
		n.KeyBuckets < 1 || n.KeyBuckets > 1<<16 || len(n.K) != n.KeyBuckets*n.Dim ||
		len(n.E) != V*n.Dim || len(n.W1) != n.Hidden*n.inWidth() || len(n.B1) != n.Hidden ||
		len(n.W2) != V*n.Hidden || len(n.B2) != V || !(n.Bound > 0) || m.Lambda < 0 || m.Lambda > 1 ||
		n.Layers < 1 {
		return nil, fmt.Errorf("lm: model file has inconsistent shapes")
	}
	if err := m.Anchor.check(); err != nil {
		return nil, err
	}
	if n.Layers != m.Anchor.layers() {
		return nil, fmt.Errorf("lm: the network reads %d anchor layers, the anchor has %d", n.Layers, m.Anchor.layers())
	}
	return &m, nil
}

// SaveFile writes the model to path.
func (m *Model) SaveFile(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := m.Save(f); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// LoadFile reads a model from path.
func LoadFile(path string) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return Load(f)
}
