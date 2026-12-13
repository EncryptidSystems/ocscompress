package tok

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"
)

// Special tokens, appended after the merged vocabulary in this order.
var Specials = []string{"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>"}

// EOT separates documents in a token stream.
const EOT = "<|endoftext|>"

// b2u is GPT-2's printable stand-in for each byte; u2b inverts it.
var (
	b2u [256]rune
	u2b = map[rune]byte{}
)

func init() {
	n := 0
	for b := 0; b < 256; b++ {
		if (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE {
			b2u[b] = rune(b)
		} else {
			b2u[b] = rune(256 + n)
			n++
		}
		u2b[b2u[b]] = byte(b)
	}
}

// show is a byte string in GPT-2's printable form.
func show(b []byte) string {
	var sb strings.Builder
	for _, c := range b {
		sb.WriteRune(b2u[c])
	}
	return sb.String()
}

// unshow inverts show.
func unshow(s string) ([]byte, error) {
	out := make([]byte, 0, len(s))
	for _, r := range s {
		b, ok := u2b[r]
		if !ok {
			return nil, fmt.Errorf("tok: %q is not a byte-level token", s)
		}
		out = append(out, b)
	}
	return out, nil
}

// Merge is one BPE merge: tokens A and B become token ID (ID = 256 + rank).
type Merge struct{ A, B int32 }

// Tokenizer is a byte-level BPE vocabulary. Ids 0–255 are the bytes, id
// 256+r is merge r, and the specials follow the merges.
type Tokenizer struct {
	Merges  []Merge
	Bytes   [][]byte // each id's bytes (nil for a special)
	Special map[string]int32
	rank    map[uint64]int32 // pair → merge rank
}

func pairKey(a, b int32) uint64 { return uint64(uint32(a))<<32 | uint64(uint32(b)) }

// New builds a tokenizer from its merges.
func New(merges []Merge) (*Tokenizer, error) {
	t := &Tokenizer{Merges: merges, Special: map[string]int32{}, rank: make(map[uint64]int32, len(merges))}
	for b := 0; b < 256; b++ {
		t.Bytes = append(t.Bytes, []byte{byte(b)})
	}
	for r, m := range merges {
		id := int32(256 + r)
		if m.A < 0 || m.B < 0 || m.A >= id || m.B >= id {
			return nil, fmt.Errorf("tok: merge %d uses a later token", r)
		}
		k := pairKey(m.A, m.B)
		if _, dup := t.rank[k]; dup {
			return nil, fmt.Errorf("tok: merge %d repeats a pair", r)
		}
		t.rank[k] = int32(r)
		t.Bytes = append(t.Bytes, append(append([]byte(nil), t.Bytes[m.A]...), t.Bytes[m.B]...))
	}
	for _, s := range Specials {
		t.Special[s] = int32(len(t.Bytes))
		t.Bytes = append(t.Bytes, nil)
	}
	return t, nil
}

// Size is the number of ids.
func (t *Tokenizer) Size() int { return len(t.Bytes) }

// ID is a special token's id.
func (t *Tokenizer) ID(special string) int32 {
	id, ok := t.Special[special]
	if !ok {
		panic("tok: no special " + special)
	}
	return id
}

// Piece appends the ids of one pre-token to dst. sym is scratch.
func (t *Tokenizer) piece(dst []int32, p []byte, sym []int32) ([]int32, []int32) {
	sym = sym[:0]
	for _, c := range p {
		sym = append(sym, int32(c))
	}
	for len(sym) > 1 {
		best, bi := int32(1<<30), -1
		for i := 0; i+1 < len(sym); i++ {
			if r, ok := t.rank[pairKey(sym[i], sym[i+1])]; ok && r < best {
				best, bi = r, i
			}
		}
		if bi < 0 {
			break
		}
		// Merge every occurrence of the best pair, left to right.
		m := t.Merges[best]
		id := 256 + best
		w := 0
		for i := 0; i < len(sym); i++ {
			if i+1 < len(sym) && sym[i] == m.A && sym[i+1] == m.B {
				sym[w] = id
				i++
			} else {
				sym[w] = sym[i]
			}
			w++
		}
		sym = sym[:w]
	}
	return append(dst, sym...), sym
}

// Encoder encodes text with a cache of frequent pre-tokens. It is not safe
// for concurrent use; make one per goroutine.
type Encoder struct {
	t     *Tokenizer
	cache map[string][]int32
	sym   []int32
	max   int
}

// NewEncoder caches up to maxCache pre-tokens (the cache is cleared when full).
func (t *Tokenizer) NewEncoder(maxCache int) *Encoder {
	return &Encoder{t: t, cache: make(map[string][]int32), max: maxCache}
}

// Append appends the ids of s to dst. Special-token text in s is encoded
// as ordinary bytes; callers insert specials themselves.
func (e *Encoder) Append(dst []int32, s []byte) []int32 {
	Split(s, func(p []byte) {
		if len(p) == 1 {
			dst = append(dst, int32(p[0]))
			return
		}
		if ids, ok := e.cache[string(p)]; ok {
			dst = append(dst, ids...)
			return
		}
		n := len(dst)
		dst, e.sym = e.t.piece(dst, p, e.sym)
		if len(p) <= 64 {
			if len(e.cache) >= e.max {
				clear(e.cache)
			}
			e.cache[string(p)] = append([]int32(nil), dst[n:]...)
		}
	})
	return dst
}

// Encode is the ids of s.
func (t *Tokenizer) Encode(s string) []int32 {
	return t.NewEncoder(1 << 12).Append(nil, []byte(s))
}

// Decode is the bytes of ids; specials are written as their names.
func (t *Tokenizer) Decode(ids []int32) []byte {
	var out []byte
	for _, id := range ids {
		if id < 0 || int(id) >= len(t.Bytes) {
			out = append(out, "�"...)
			continue
		}
		if b := t.Bytes[id]; b != nil {
			out = append(out, b...)
			continue
		}
		for s, sid := range t.Special {
			if sid == id {
				out = append(out, s...)
			}
		}
	}
	return out
}

// ---- tokenizer.json (Hugging Face format) ----

type hfAdded struct {
	ID         int    `json:"id"`
	Content    string `json:"content"`
	SingleWord bool   `json:"single_word"`
	Lstrip     bool   `json:"lstrip"`
	Rstrip     bool   `json:"rstrip"`
	Normalized bool   `json:"normalized"`
	Special    bool   `json:"special"`
}

// Save writes t as a Hugging Face tokenizer.json. The pre-tokenizer is the
// Split on Pattern followed by ByteLevel without its own regex, so Hugging
// Face cuts text exactly as Split does; hodgemix reads vocab and merges.
func (t *Tokenizer) Save(path string) error {
	vocab := make(map[string]int, len(t.Bytes))
	for id, b := range t.Bytes {
		if b != nil {
			vocab[show(b)] = id
		}
	}
	merges := make([][2]string, len(t.Merges))
	for i, m := range t.Merges {
		merges[i] = [2]string{show(t.Bytes[m.A]), show(t.Bytes[m.B])}
	}
	var added []hfAdded
	for _, s := range Specials {
		added = append(added, hfAdded{ID: int(t.Special[s]), Content: s, Special: true})
	}
	doc := map[string]any{
		"version":    "1.0",
		"truncation": nil,
		"padding":    nil,
		"added_tokens": added,
		"normalizer": nil,
		"pre_tokenizer": map[string]any{
			"type": "Sequence",
			"pretokenizers": []any{
				map[string]any{"type": "Split", "pattern": map[string]any{"Regex": Pattern}, "behavior": "Isolated", "invert": false},
				map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
			},
		},
		"post_processor": nil,
		"decoder":        map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
		"model": map[string]any{
			"type": "BPE", "dropout": nil, "unk_token": nil, "continuing_subword_prefix": nil,
			"end_of_word_suffix": nil, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
			"vocab": vocab, "merges": merges,
		},
	}
	b, err := json.MarshalIndent(doc, "", " ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

// Load reads a tokenizer.json written by Save (or any GPT-2 byte-level BPE
// whose ids are bytes first, then merges in order).
func Load(path string) (*Tokenizer, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var j struct {
		Added []hfAdded `json:"added_tokens"`
		Model struct {
			Vocab  map[string]int  `json:"vocab"`
			Merges json.RawMessage `json:"merges"`
		} `json:"model"`
	}
	if err := json.Unmarshal(b, &j); err != nil {
		return nil, fmt.Errorf("tok: %s: %v", path, err)
	}
	var pairs [][2]string
	if json.Unmarshal(j.Model.Merges, &pairs) != nil {
		var ms []string
		if err := json.Unmarshal(j.Model.Merges, &ms); err != nil {
			return nil, fmt.Errorf("tok: %s: merges: %v", path, err)
		}
		for _, m := range ms {
			a, c, _ := strings.Cut(m, " ")
			pairs = append(pairs, [2]string{a, c})
		}
	}
	id := func(s string) (int32, error) {
		v, ok := j.Model.Vocab[s]
		if !ok {
			return 0, fmt.Errorf("tok: %s: %q not in vocab", path, s)
		}
		return int32(v), nil
	}
	for c := 0; c < 256; c++ {
		if v, err := id(string(b2u[c])); err != nil || v != int32(c) {
			return nil, fmt.Errorf("tok: %s: byte %#x is not id %d", path, c, c)
		}
	}
	merges := make([]Merge, len(pairs))
	for i, p := range pairs {
		a, err := id(p[0])
		if err != nil {
			return nil, err
		}
		c, err := id(p[1])
		if err != nil {
			return nil, err
		}
		merges[i] = Merge{a, c}
		if v, err := id(p[0] + p[1]); err != nil || v != int32(256+i) {
			return nil, fmt.Errorf("tok: %s: merge %d is not id %d", path, i, 256+i)
		}
	}
	t, err := New(merges)
	if err != nil {
		return nil, err
	}
	sort.Slice(j.Added, func(a, c int) bool { return j.Added[a].ID < j.Added[c].ID })
	for _, a := range j.Added {
		if t.Special[a.Content] != int32(a.ID) {
			return nil, fmt.Errorf("tok: %s: special %q is id %d, want %d", path, a.Content, a.ID, t.Special[a.Content])
		}
	}
	return t, nil
}
