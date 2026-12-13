// Package cap is a capabilities model.
//
// It scores a question in an embedding this model owns. embed.go is the
// reader of that matrix (model.embed_tokens.weight). The checkpoint that
// speaks is not the embedding. An ocs-lm n-gram file has no embedding and
// is not this format.
package cap

import (
	"bufio"
	"encoding/gob"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
)

// Magic heads a capabilities file.
const Magic = "ocs-cap/1"

// NGramMagic is the ocs-lm file. It is a byte n-gram and has no embedding.
const NGramMagic = "ocs-lm/5"

const (
	// Fact is a checkable fact a lookup can settle.
	Fact = "fact"
	// Command is a command or a file listing in the guest.
	Command = "command"
	// Talk is a question the larger model answers itself.
	Talk = "talk"
)

// Capability is one thing the model can choose.
// Prompt is the system text for a capability the harness does not already
// run. Fact, command, and talk leave it empty.
type Capability struct {
	Name   string
	Prompt string
}

// Model is one capabilities checkpoint.
type Model struct {
	Embed string // OCS embedding embed.go opens; not the speaker checkpoint
	Dim   int
	Rows  int
	Caps  []Capability
	W     []float32 // len(Caps) by Dim, row-major
	B     []float32 // len(Caps)
}

// New builds a model bound to an embedding. An empty caps list is fact,
// command, and talk. The talk bias is 1, so an untrained head chooses talk.
func New(embed string, dim, rows int, caps []Capability) (*Model, error) {
	embed = strings.TrimSpace(embed)
	if embed == "" || dim < 1 || rows < 1 {
		return nil, fmt.Errorf("cap: embed %q dim %d rows %d", embed, dim, rows)
	}
	if len(caps) == 0 {
		caps = []Capability{{Name: Fact}, {Name: Command}, {Name: Talk}}
	}
	seen := map[string]bool{}
	out := make([]Capability, len(caps))
	for i, c := range caps {
		name := strings.ToLower(strings.TrimSpace(c.Name))
		if name == "" || seen[name] {
			return nil, fmt.Errorf("cap: capability %q", c.Name)
		}
		seen[name] = true
		out[i] = Capability{Name: name, Prompt: strings.TrimSpace(c.Prompt)}
	}
	m := &Model{
		Embed: embed, Dim: dim, Rows: rows, Caps: out,
		W: make([]float32, len(out)*dim),
		B: make([]float32, len(out)),
	}
	for i, c := range m.Caps {
		if c.Name == Talk {
			m.B[i] = 1
		}
	}
	return m, nil
}

// Choice is one model's decision. Margin is its score minus the next score.
type Choice struct {
	Name   string
	Prompt string
	Margin float64
}

// Decide returns the capability whose row scores highest on vec.
// vec is the embedding of the question, one value per dimension.
// Fact, command, and talk return an empty prompt. Any other capability
// returns the prompt stored with it.
func (m *Model) Decide(vec []float32) (name, prompt string, err error) {
	c, err := m.Choice(vec)
	if err != nil {
		return "", "", err
	}
	return c.Name, c.Prompt, nil
}

// Choice is Decide plus the margin between the best row and the next one.
func (m *Model) Choice(vec []float32) (Choice, error) {
	if m == nil || len(m.Caps) == 0 || m.Dim < 1 || len(m.W) != len(m.Caps)*m.Dim || len(m.B) != len(m.Caps) {
		return Choice{}, fmt.Errorf("cap: empty model")
	}
	if len(vec) != m.Dim {
		return Choice{}, fmt.Errorf("cap: embedding width %d, model wants %d", len(vec), m.Dim)
	}
	best, second := math.Inf(-1), math.Inf(-1)
	pick := 0
	for i := range m.Caps {
		s := float64(m.B[i])
		row := m.W[i*m.Dim : (i+1)*m.Dim]
		for j, x := range vec {
			s += float64(row[j]) * float64(x)
		}
		if s > best {
			second, best, pick = best, s, i
			continue
		}
		if s > second {
			second = s
		}
	}
	margin := best
	if !math.IsInf(second, -1) {
		margin = best - second
	}
	c := m.Caps[pick]
	ch := Choice{Name: c.Name, Margin: margin}
	if c.Name != Fact && c.Name != Command && c.Name != Talk {
		ch.Prompt = c.Prompt
	}
	return ch, nil
}

// Prefer keeps the choice with the larger margin. The one already held wins a tie.
func Prefer(held Choice, have bool, next Choice) (Choice, bool) {
	if !have || next.Margin > held.Margin {
		return next, true
	}
	return held, true
}

type fileHeader struct {
	Embed     string
	Dim, Rows int
	Caps      []Capability
	W, B      []float32
}

// Save writes the model. The embedding matrix is not copied.
func (m *Model) Save(w io.Writer) error {
	if _, _, err := m.Decide(make([]float32, m.Dim)); err != nil {
		return err
	}
	bw := bufio.NewWriterSize(w, 1<<20)
	enc := gob.NewEncoder(bw)
	if err := enc.Encode(Magic); err != nil {
		return err
	}
	h := fileHeader{Embed: m.Embed, Dim: m.Dim, Rows: m.Rows, Caps: m.Caps, W: m.W, B: m.B}
	if err := enc.Encode(h); err != nil {
		return err
	}
	return bw.Flush()
}

// Load reads a model written by Save.
func Load(r io.Reader) (*Model, error) {
	br := bufio.NewReaderSize(r, 1<<20)
	dec := gob.NewDecoder(br)
	var magic string
	if err := dec.Decode(&magic); err != nil {
		return nil, fmt.Errorf("cap: not a capabilities model: %v", err)
	}
	if magic == NGramMagic {
		return nil, fmt.Errorf("cap: %s is an n-gram file and has no embedding", magic)
	}
	if magic != Magic {
		return nil, fmt.Errorf("cap: model format %q, want %q", magic, Magic)
	}
	var h fileHeader
	if err := dec.Decode(&h); err != nil {
		return nil, err
	}
	m := &Model{Embed: h.Embed, Dim: h.Dim, Rows: h.Rows, Caps: h.Caps, W: h.W, B: h.B}
	if _, _, err := m.Decide(make([]float32, m.Dim)); err != nil {
		return nil, fmt.Errorf("cap: model file has inconsistent shapes")
	}
	if strings.TrimSpace(m.Embed) == "" || m.Rows < 1 {
		return nil, fmt.Errorf("cap: model file has no embedding")
	}
	return m, nil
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
