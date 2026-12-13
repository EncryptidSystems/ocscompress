package lm

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"
	"unicode/utf8"
)

// compactValid is the language the automaton must accept: valid UTF-8
// JSON that json.Compact leaves unchanged.
func compactValid(b []byte) bool {
	if !json.Valid(b) || !utf8.Valid(b) {
		return false
	}
	var buf bytes.Buffer
	if json.Compact(&buf, b) != nil {
		return false
	}
	return bytes.Equal(buf.Bytes(), b)
}

func accepts(b []byte) bool {
	_, err := snaps(NewDoc(b), 16)
	return err == nil
}

func TestGrammarAgreesWithJSON(t *testing.T) {
	const alphabet = "{}[]\",:0123456789.eE+-truefalsnl\\u/ bA\x01\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\xed\xa0\xc0\xf4\x90\x8f\xff"
	r := testRng(20)
	for i := 0; i < 300000; i++ {
		n := 1 + r.IntN(10)
		b := make([]byte, n)
		for j := range b {
			b[j] = alphabet[r.IntN(len(alphabet))]
		}
		if got, want := accepts(b), compactValid(b); got != want {
			t.Fatalf("%q: automaton %v, encoding/json %v", b, got, want)
		}
	}
	// Single-byte mutations of real documents: near-misses with structure.
	valid := 0
	for i := 0; i < 20000; i++ {
		b, err := json.Marshal(randomValue(r, 3))
		if err != nil {
			t.Fatal(err)
		}
		at := r.IntN(len(b) + 1)
		c := alphabet[r.IntN(len(alphabet))]
		switch r.IntN(3) {
		case 0:
			b = append(b[:at:at], append([]byte{c}, b[at:]...)...)
		case 1:
			if at < len(b) {
				b = append(b[:at:at], b[at+1:]...)
			}
		default:
			if at < len(b) {
				b[at] = c
			}
		}
		got, want := accepts(b), compactValid(b)
		if got != want {
			t.Fatalf("%q: automaton %v, encoding/json %v", b, got, want)
		}
		if want {
			valid++
		}
	}
	if valid < 2000 {
		t.Fatalf("only %d mutated documents were valid; the check is too weak", valid)
	}
}

func TestGrammarCases(t *testing.T) {
	good := []string{
		`0`, `-0`, `12`, `-0.5e+10`, `1E5`, `1.25E-3`, `true`, `false`, `null`, `""`, `"a\"b\\c\/\b\f\n\r\t"`,
		`"é😀"`, `"é ok"`, "\"\xf4\x8f\xbf\xbf\xed\x9f\xbf\xe0\xa0\x80€\"", `[]`, `{}`, `[[]]`, `[1,[2,{"a":null}]]`, `{"a":{"b":[true,false,"x"]},"c":-1}`,
	}
	bad := []string{
		``, ` 1`, `1 `, `{"a" :1}`, `{"a": 1}`, `01`, `-`, `1.`, `.5`, `1e`, `1e+`, `+1`, `[1,]`, `{"a":1,}`, `{,}`,
		`{"a"}`, `{1:2}`, `[1 2]`, `"\x"`, `"\u12g4"`, `tru`, `nul`, `"a`, `1}`, `]`, `[1}`, `{"a":1]`, `""""`,
		"\"a\nb\"", `[`, `{"a":`, `truee`, `1,2`,
		// UTF-8: a lone lead, a stray continuation, overlong forms, a
		// surrogate, past U+10FFFF, bytes that never occur, a cut sequence.
		"\"\xc3\"", "\"\xc3\xa9\xa9\"", "\"\xc0\xaf\"", "\"\xe0\x80\xaf\"", "\"\xf0\x8f\xbf\xbf\"",
		"\"\xed\xa0\x80\"", "\"\xf4\x90\x80\x80\"", "\"\xf5\x80\x80\x80\"", "\"\xff\"", "\"\xe2\x82\"",
	}
	for _, s := range good {
		if !compactValid([]byte(s)) {
			t.Fatalf("test case %q is not compact JSON", s)
		}
		if !accepts([]byte(s)) {
			_, err := snaps(NewDoc([]byte(s)), 16)
			t.Fatalf("rejected %q: %v", s, err)
		}
	}
	for _, s := range bad {
		if accepts([]byte(s)) {
			t.Fatalf("accepted %q", s)
		}
	}
}

// randomValue is a random JSON value of bounded depth.
func randomValue(r *rand.Rand, depth int) any {
	k := r.IntN(8)
	if depth <= 0 && k >= 6 {
		k = r.IntN(6)
	}
	switch k {
	case 0:
		return nil
	case 1:
		return r.IntN(2) == 0
	case 2:
		return r.NormFloat64() * []float64{1, 1e-9, 1e12}[r.IntN(3)]
	case 3:
		return r.IntN(2000) - 1000
	case 4, 5:
		const pool = "ab\"\\/\n\t\x01é😀<>& z"
		var sb strings.Builder
		for range r.IntN(8) {
			sb.WriteString(string([]rune(pool)[r.IntN(len([]rune(pool)))]))
		}
		return sb.String()
	case 6:
		a := make([]any, r.IntN(4))
		for i := range a {
			a[i] = randomValue(r, depth-1)
		}
		return a
	default:
		m := map[string]any{}
		for range r.IntN(4) {
			m[string(rune('a'+r.IntN(5)))] = randomValue(r, depth-1)
		}
		return m
	}
}

func machineCopy(m *machine) *machine {
	c := *m
	c.stack = append([]uint8(nil), m.stack...)
	c.keys = append([]uint16(nil), m.keys...)
	c.full = append([]uint64(nil), m.full...)
	c.parent = append([]uint64(nil), m.parent...)
	return &c
}

// TestLegalMatchesStep checks, at every prefix of many documents, that the
// legal set is exactly the set of symbols step accepts. The true next
// symbol is therefore never masked, and a sampled symbol is never refused.
func TestLegalMatchesStep(t *testing.T) {
	r := testRng(21)
	var docs [][]byte
	for range 300 {
		b, err := json.Marshal(randomValue(r, 4))
		if err != nil {
			t.Fatal(err)
		}
		docs = append(docs, b)
	}
	docs = append(docs, records(20, 22)...)
	for _, s := range []string{`-0.5e+10`, `1E5`, `0`, `[0,-1.5]`, `"é"`, `{"a":true}`} {
		docs = append(docs, []byte(s))
	}
	var mask [V]bool
	for _, raw := range docs {
		d := NewDoc(raw)
		m := newMachine(16)
		for tt := 1; tt < len(d); tt++ {
			m.snap.legal(&mask)
			for v := 0; v < V; v++ {
				ok := machineCopy(m).step(uint16(v)) == nil
				if ok != mask[v] {
					t.Fatalf("%q at byte %d (mode %d): legal[%s]=%v, step accepts=%v", raw, tt-1, m.mode, symName(uint16(v)), mask[v], ok)
				}
			}
			if !mask[d[tt]] {
				t.Fatalf("%q at byte %d: the true symbol is not legal", raw, tt-1)
			}
			if err := m.step(d[tt]); err != nil {
				t.Fatalf("%q at byte %d: %v", raw, tt-1, err)
			}
		}
	}
}

func TestKeyBuckets(t *testing.T) {
	d := NewDoc([]byte(`{"user":"ada","tags":["x"],"o":{"k":1}}`))
	sn, err := snaps(d, 64)
	if err != nil {
		t.Fatal(err)
	}
	at := func(sub string, nth int) snap {
		raw := d.Bytes()
		i := -1
		for range nth {
			j := bytes.Index(raw[i+1:], []byte(sub))
			if j < 0 {
				t.Fatalf("no %q", sub)
			}
			i += 1 + j
		}
		return sn[i+1] // the state before that byte
	}
	user, tags := at(`ada`, 1).key, at(`x"`, 1).key
	if user == 0 || tags == 0 || user == tags {
		t.Fatalf("key buckets user=%d tags=%d", user, tags)
	}
	// Inside an array the key is the array's own key; inside an object, the
	// object's latest key.
	if k := at(`1}`, 1).key; k == 0 || k == tags || k == user {
		t.Fatalf("nested key bucket %d", k)
	}
	if s := at(`ada`, 1); s.mode != jStr || s.isKey || s.depth != 1 || s.top != topObject {
		t.Fatalf("state in a value string: %+v", s)
	}
}

func TestSchemaAnchor(t *testing.T) {
	var raws [][]byte
	for i := range 40 {
		raws = append(raws, fmt.Appendf(nil, `{"name":"n%d","x":{"left":%d},"y":{"right":%d}}`, i, i, i*2))
	}
	docs := make([]Doc, len(raws))
	for i, r := range raws {
		docs[i] = NewDoc(r)
	}
	g, err := BuildNGram(docs, 1) // no byte context: only the schema can know
	if err != nil {
		t.Fatal(err)
	}
	if err := g.countSchema(docs, 16); err != nil {
		t.Fatal(err)
	}
	probe := func(raw string, tt int) []float64 {
		d := NewDoc([]byte(raw))
		s, err := snaps(d, 16)
		if err != nil {
			t.Fatal(err)
		}
		var mask [V]bool
		s[tt].legal(&mask)
		p := make([]float64, V)
		g.Dist(d, tt, false, &mask, s[tt].schema, p)
		return p
	}
	// Two-digit values: every training value of that length ends there.
	doc := `{"name":"zz","x":{"left":17},"y":{"right":18}}`
	pos := func(sub string) int { return strings.Index(doc, sub) + 1 } // t of sub's first byte
	cases := []struct {
		t    int
		want byte
		why  string
	}{
		{pos(`name"`), 'n', "first key of the top object"},
		{pos(`,"x"`), ',', `after "name"'s value: another member`},
		{pos(`x"`), 'x', "second key"},
		{pos(`{"left`), '{', `"x"'s value is an object`},
		{pos(`left"`), 'l', `first key under "x"`},
		{pos(`right"`), 'r', `first key under "y": a different parent key`},
		{pos(`},"y"`), '}', `after "left"'s two digits: the "x" object closes`},
		{pos(`}}`), '}', `after "right"'s two digits: the "y" object closes`},
		{len(doc), '}', "after the last member: the top object closes"},
	}
	for _, c := range cases {
		if doc[c.t-1] != c.want {
			t.Fatalf("test setup (%s): byte %d is %q", c.why, c.t-1, doc[c.t-1])
		}
		if p := probe(doc, c.t)[c.want]; p < 0.9 {
			t.Fatalf("%s: p(%q) = %.3f, want ≥ 0.9", c.why, c.want, p)
		}
	}
}

// docSnaps runs snaps over every document.
func docSnaps(docs []Doc, buckets int, split string) ([][]snap, error) {
	out := make([][]snap, len(docs))
	for i, d := range docs {
		s, err := snaps(d, buckets)
		if err != nil {
			return nil, fmt.Errorf("lm: %s document %d is not compact JSON: %v", split, i, err)
		}
		out[i] = s
	}
	return out, nil
}
