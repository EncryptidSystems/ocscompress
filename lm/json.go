package lm

import (
	"fmt"
	"math"
)

// The grammar is compact JSON, the form LoadCorpus writes: one value per
// document and no whitespace outside strings. A pushdown automaton reads a
// document byte by byte. Before each byte its state is a snap, and the
// snap alone fixes the set of legal next symbols.
//
// The anchor is restricted to that set (Dist with a mask), so Boundary is
// legal only once the top-level value is complete, and a sampled document
// that closes is valid JSON. Every byte of a document the grammar accepts
// is legal where it stands, so the restriction never removes a true
// symbol; it only moves the anchor's mass off impossible ones.
//
// Strings are not checked for UTF-8, as encoding/json's scanner does not
// check them: any byte from 0x20 up is legal inside a string.

// Automaton modes.
const (
	jValue      uint8 = iota // a value must start
	jValueClose              // after '[': a value or ']'
	jKeyClose                // after '{': '"' or '}'
	jKey                     // after ',' in an object: '"'
	jColon                   // after a key: ':'
	jAfter                   // after a value in a container: ',' or its close
	jDone                    // after the top-level value: Boundary only
	jStr                     // inside a string
	jEsc                     // after '\' in a string
	jUni                     // inside \uXXXX
	jLit                     // inside true, false or null
	jMinus                   // after '-'
	jZero                    // after a leading 0
	jInt                     // integer digits
	jDot                     // after '.'
	jFrac                    // fraction digits
	jE                       // after 'e' or 'E'
	jESign                   // after the exponent's sign
	jExp                     // exponent digits
	jEnd                     // after the closing Boundary: nothing
)

// Containers.
const (
	topNone uint8 = iota
	topObject
	topArray
)

var literals = [3]string{"true", "false", "null"}

// snap is the automaton state before a symbol.
type snap struct {
	mode  uint8
	isKey bool   // the string being read is an object key
	aux   uint8  // jStr: UTF-8 state (utf8Left); jUni: hex digits left; jLit: literal index<<4 | next position
	top   uint8  // innermost container
	depth uint16 // containers open
	key   uint16 // key bucket of the nearest enclosing object's current key; 0 is none
	slen  uint16 // bytes read into the current string or number, capped at 65535
	// schema is the key-schema context, 0 where none applies. It is set
	// where an object's members are being decided: just after '{' (a key or
	// '}'), after a member's value (',' or '}'), inside a key, at the start
	// of a member's value (its type), and inside a member's number where it
	// may end. It hashes the object's parent key, the object's current key
	// (the previous one, inside a key), the kind of position, and the key
	// bytes read so far.
	schema uint64
}

// nStruct is the number of structure features the network reads.
const nStruct = 7

// features are: inside a string, inside a key, depth/16 (capped at 1),
// innermost container is an object, is an array, the document is complete,
// and log(1 + bytes into the current string)/8.
func (s snap) features() [nStruct]float64 {
	var f [nStruct]float64
	in := s.mode == jStr || s.mode == jEsc || s.mode == jUni
	if in {
		f[0] = 1
		if s.isKey {
			f[1] = 1
		}
		f[6] = math.Log1p(float64(s.slen)) / 8
	}
	f[2] = math.Min(float64(s.depth), 16) / 16
	switch s.top {
	case topObject:
		f[3] = 1
	case topArray:
		f[4] = 1
	}
	if s.mode == jDone {
		f[5] = 1
	}
	return f
}

// legal sets mask[v] for every symbol that may follow in state s.
func (s snap) legal(mask *[V]bool) {
	*mask = [V]bool{}
	set := func(chars string) {
		for i := 0; i < len(chars); i++ {
			mask[chars[i]] = true
		}
	}
	digits := func() { set("0123456789") }
	valueStart := func() { set(`"-0123456789tfn{[`) }
	end := func() { // what may follow a complete value
		switch {
		case s.depth == 0:
			mask[Boundary] = true
		case s.top == topObject:
			set(",}")
		default:
			set(",]")
		}
	}
	switch s.mode {
	case jValue:
		valueStart()
	case jValueClose:
		valueStart()
		set("]")
	case jKeyClose:
		set(`"}`)
	case jKey:
		set(`"`)
	case jColon:
		set(":")
	case jAfter:
		end()
	case jDone:
		mask[Boundary] = true
	case jStr:
		if s.aux != 0 {
			lo, hi := utf8Range(s.aux)
			for b := lo; b <= hi; b++ {
				mask[b] = true
			}
			break
		}
		for b := 0x20; b < 0x80; b++ {
			mask[b] = true
		}
		for b := 0xC2; b <= 0xF4; b++ {
			mask[b] = true
		}
	case jEsc:
		set(`"\/bfnrtu`)
	case jUni:
		set("0123456789abcdefABCDEF")
	case jLit:
		mask[literals[s.aux>>4][s.aux&15]] = true
	case jMinus, jDot, jESign:
		digits()
	case jZero:
		set(".eE")
		end()
	case jInt:
		digits()
		set(".eE")
		end()
	case jFrac:
		digits()
		set("eE")
		end()
	case jE:
		digits()
		set("+-")
	case jExp:
		digits()
		end()
	}
}

// machine is the automaton: the snap and the container and key stacks.
type machine struct {
	snap
	stack   []uint8  // containers
	keys    []uint16 // per container: the key bucket its values sit under
	full    []uint64 // per container: that key's full hash; 0 is none
	parent  []uint64 // per container: the full hash of the key it sits under
	buckets uint16
	hash    uint64 // FNV-1a of the key being read
}

const fnvBasis = 14695981039346656037

// mix combines hashes; splitmix64's finalizer on each step.
func mix(h ...uint64) uint64 {
	var x uint64 = 0x9e3779b97f4a7c15
	for _, v := range h {
		x ^= v
		x ^= x >> 30
		x *= 0xbf58476d1ce4e5b9
		x ^= x >> 27
		x *= 0x94d049bb133111eb
		x ^= x >> 31
	}
	if x == 0 {
		x = 1
	}
	return x
}

// schemaCtx is the schema context of the current state (see snap.schema).
func (m *machine) schemaCtx() uint64 {
	n := len(m.stack)
	if n == 0 || m.stack[n-1] != topObject {
		return 0
	}
	par, prev := m.parent[n-1], m.full[n-1]
	switch m.mode {
	case jKeyClose:
		return mix(par, prev, 1)
	case jAfter:
		return mix(par, prev, 2)
	case jStr, jEsc, jUni:
		if m.isKey {
			return mix(par, prev, 3, m.hash)
		}
	case jZero, jInt, jFrac, jExp:
		// Inside a member's number, where it may end, by its length so far:
		// its next digit, or the ',' or '}' after it.
		return mix(par, prev, 4, uint64(min(m.slen, 24)))
	case jValue:
		// After a member's ':': the first byte of its value, its type.
		return mix(par, prev, 5)
	}
	return 0
}

func newMachine(buckets int) *machine {
	return &machine{buckets: uint16(buckets)}
}

// bucket maps a key's hash into 1..buckets−1; 0 means no key.
func (m *machine) bucket(h uint64) uint16 {
	if m.buckets < 2 {
		return 0
	}
	return 1 + uint16(h%uint64(m.buckets-1))
}

func (m *machine) push(top uint8, key uint16, full uint64) {
	var par uint64
	if n := len(m.full); n > 0 {
		par = m.full[n-1]
	}
	m.stack = append(m.stack, top)
	m.keys = append(m.keys, key)
	m.full = append(m.full, full)
	m.parent = append(m.parent, par)
	m.depth++
	m.top = top
	m.key = key
}

func (m *machine) pop() {
	m.stack = m.stack[:len(m.stack)-1]
	m.keys = m.keys[:len(m.keys)-1]
	m.full = m.full[:len(m.full)-1]
	m.parent = m.parent[:len(m.parent)-1]
	m.depth--
	m.top, m.key = topNone, 0
	if n := len(m.stack); n > 0 {
		m.top, m.key = m.stack[n-1], m.keys[n-1]
	}
}

func (m *machine) endValue() {
	if m.depth == 0 {
		m.mode = jDone
	} else {
		m.mode = jAfter
	}
}

// A string's bytes must be well-formed UTF-8 (RFC 3629): no overlong
// forms, surrogates or code points past U+10FFFF. In jStr, aux is 0
// between characters; otherwise its low two bits are the continuation
// bytes still due and its high bits the allowed range of the next one.
const (
	utf8Any = iota // 80–BF
	utf8E0         // A0–BF, after E0: no overlong three-byte forms
	utf8ED         // 80–9F, after ED: no surrogates
	utf8F0         // 90–BF, after F0: no overlong four-byte forms
	utf8F4         // 80–8F, after F4: nothing past U+10FFFF
)

// utf8Range is the range of the next byte in UTF-8 state a ≠ 0.
func utf8Range(a uint8) (lo, hi int) {
	switch a >> 2 {
	case utf8E0:
		return 0xA0, 0xBF
	case utf8ED:
		return 0x80, 0x9F
	case utf8F0:
		return 0x90, 0xBF
	case utf8F4:
		return 0x80, 0x8F
	}
	return 0x80, 0xBF
}

// utf8Lead is the state after lead byte b ≥ 0x80, if b can lead.
func utf8Lead(b uint16) (uint8, bool) {
	switch {
	case b >= 0xC2 && b <= 0xDF:
		return 1, true
	case b == 0xE0:
		return 2 | utf8E0<<2, true
	case b == 0xED:
		return 2 | utf8ED<<2, true
	case b >= 0xE1 && b <= 0xEF:
		return 2, true
	case b == 0xF0:
		return 3 | utf8F0<<2, true
	case b >= 0xF1 && b <= 0xF3:
		return 3, true
	case b == 0xF4:
		return 3 | utf8F4<<2, true
	}
	return 0, false
}

func (m *machine) startString(isKey bool) {
	m.mode, m.isKey, m.slen, m.aux = jStr, isKey, 0, 0
	m.hash = fnvBasis
}

func (m *machine) strByte(b uint16) {
	if m.slen < math.MaxUint16 {
		m.slen++
	}
	if m.isKey {
		m.hash = (m.hash ^ uint64(b)) * 1099511628211
	}
}

func (m *machine) startValue(b uint16) error {
	switch {
	case b == '"':
		m.startString(false)
	case b == '-':
		m.mode = jMinus
	case b == '0':
		m.mode = jZero
	case b >= '1' && b <= '9':
		m.mode = jInt
	case b == 't' || b == 'f' || b == 'n':
		i := map[uint16]uint8{'t': 0, 'f': 1, 'n': 2}[b]
		m.mode, m.aux = jLit, i<<4|1
	case b == '{':
		m.push(topObject, 0, 0)
		m.mode = jKeyClose
	case b == '[':
		var full uint64
		if n := len(m.full); n > 0 {
			full = m.full[n-1]
		}
		m.push(topArray, m.key, full)
		m.mode = jValueClose
	default:
		return fmt.Errorf("a value cannot start with %s", symName(b))
	}
	return nil
}

// closeOrComma handles ',' and the container's close after a value.
func (m *machine) closeOrComma(b uint16) error {
	switch {
	case m.depth == 0 && b == Boundary:
		m.mode = jEnd
	case m.depth == 0:
		return fmt.Errorf("%s after the top-level value", symName(b))
	case b == ',' && m.top == topObject:
		m.mode = jKey
	case b == ',':
		m.mode = jValue
	case b == '}' && m.top == topObject, b == ']' && m.top == topArray:
		m.pop()
		m.endValue()
	default:
		return fmt.Errorf("%s after a value", symName(b))
	}
	return nil
}

// step reads one symbol and sets the schema context of the new state. An
// error leaves the machine unusable.
func (m *machine) step(b uint16) error {
	wasNum := isNumMode(m.mode)
	err := m.read(b)
	if isNumMode(m.mode) {
		if wasNum {
			m.slen = min(m.slen+1, math.MaxUint16)
		} else {
			m.slen = 1
		}
	}
	m.schema = m.schemaCtx()
	return err
}

func (m *machine) read(b uint16) error {
	isDigit := b >= '0' && b <= '9'
	switch m.mode {
	case jValue:
		return m.startValue(b)
	case jValueClose:
		if b == ']' {
			m.pop()
			m.endValue()
			return nil
		}
		return m.startValue(b)
	case jKeyClose, jKey:
		if b == '"' {
			m.startString(true)
			return nil
		}
		if b == '}' && m.mode == jKeyClose {
			m.pop()
			m.endValue()
			return nil
		}
		return fmt.Errorf("%s where a key must start", symName(b))
	case jColon:
		if b != ':' {
			return fmt.Errorf("%s where ':' must follow a key", symName(b))
		}
		m.mode = jValue
	case jAfter, jDone:
		if m.mode == jDone && b != Boundary {
			return fmt.Errorf("%s after the top-level value", symName(b))
		}
		return m.closeOrComma(b)
	case jStr:
		switch {
		case m.aux != 0:
			if lo, hi := utf8Range(m.aux); int(b) < lo || int(b) > hi {
				return fmt.Errorf("%s inside a UTF-8 sequence", symName(b))
			}
			m.aux = (m.aux & 3) - 1 // later continuation bytes take 80–BF
			m.strByte(b)
		case b == '"':
			if m.isKey {
				m.keys[len(m.keys)-1] = m.bucket(m.hash)
				m.full[len(m.full)-1] = mix(m.hash)
				m.key = m.keys[len(m.keys)-1]
				m.mode = jColon
			} else {
				m.endValue()
			}
			m.isKey, m.slen = false, 0
		case b == '\\':
			m.strByte(b)
			m.mode = jEsc
		case b < 0x20 || b == Boundary:
			return fmt.Errorf("%s inside a string", symName(b))
		case b < 0x80:
			m.strByte(b)
		default:
			a, ok := utf8Lead(b)
			if !ok {
				return fmt.Errorf("%s cannot start a UTF-8 sequence", symName(b))
			}
			m.aux = a
			m.strByte(b)
		}
	case jEsc:
		switch b {
		case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
			m.mode = jStr
		case 'u':
			m.mode, m.aux = jUni, 4
		default:
			return fmt.Errorf("bad escape %s", symName(b))
		}
		m.strByte(b)
	case jUni:
		if !(isDigit || b >= 'a' && b <= 'f' || b >= 'A' && b <= 'F') {
			return fmt.Errorf("%s in a \\u escape", symName(b))
		}
		m.strByte(b)
		if m.aux--; m.aux == 0 {
			m.mode = jStr
		}
	case jLit:
		lit := literals[m.aux>>4]
		pos := int(m.aux & 15)
		if b != uint16(lit[pos]) {
			return fmt.Errorf("%s in %s", symName(b), lit)
		}
		if pos+1 == len(lit) {
			m.endValue()
		} else {
			m.aux++
		}
	case jMinus:
		switch {
		case b == '0':
			m.mode = jZero
		case isDigit:
			m.mode = jInt
		default:
			return fmt.Errorf("%s after '-'", symName(b))
		}
	case jZero, jInt, jFrac, jExp:
		switch {
		case isDigit && m.mode != jZero:
		case b == '.' && (m.mode == jZero || m.mode == jInt):
			m.mode = jDot
		case (b == 'e' || b == 'E') && m.mode != jExp:
			m.mode = jE
		default:
			m.endValue()
			if m.mode == jDone {
				return m.closeOrComma(b)
			}
			return m.read(b)
		}
	case jDot:
		if !isDigit {
			return fmt.Errorf("%s after '.'", symName(b))
		}
		m.mode = jFrac
	case jE:
		switch {
		case b == '+' || b == '-':
			m.mode = jESign
		case isDigit:
			m.mode = jExp
		default:
			return fmt.Errorf("%s in an exponent", symName(b))
		}
	case jESign:
		if !isDigit {
			return fmt.Errorf("%s in an exponent", symName(b))
		}
		m.mode = jExp
	case jEnd:
		return fmt.Errorf("%s after the document's end", symName(b))
	}
	return nil
}

func isNumMode(mode uint8) bool { return mode >= jMinus && mode <= jExp }

func symName(b uint16) string {
	if b == Boundary {
		return "the document end"
	}
	return fmt.Sprintf("%q", rune(b))
}

// walk runs the grammar over d and calls f with each position t ≥ 1 and
// the state before d[t]. It fails if d is not one compact JSON value.
func walk(d Doc, buckets int, f func(t int, st *snap)) error {
	m := newMachine(buckets)
	for t := 1; t < len(d); t++ {
		f(t, &m.snap)
		if err := m.step(d[t]); err != nil {
			return fmt.Errorf("byte %d: %v", t-1, err)
		}
	}
	if m.mode != jEnd {
		return fmt.Errorf("the document ends inside a value")
	}
	return nil
}

// snaps is the grammar state before every symbol of d: out[t] is the state
// before d[t].
func snaps(d Doc, buckets int) ([]snap, error) {
	out := make([]snap, len(d))
	if err := walk(d, buckets, func(t int, st *snap) { out[t] = *st }); err != nil {
		return nil, err
	}
	return out, nil
}

// checkDocs fails, naming the first such document, if any of docs is not
// one compact JSON value.
func checkDocs(docs []Doc, buckets int, split string) error {
	var errs [nChunks]error
	parallel(len(docs), func(c, lo, hi int) {
		for i := lo; i < hi; i++ {
			if err := walk(docs[i], buckets, func(int, *snap) {}); err != nil {
				errs[c] = fmt.Errorf("lm: %s document %d is not compact JSON: %v", split, i, err)
				return
			}
		}
	})
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}

// mustStep steps a machine over a document checkDocs has passed.
func (m *machine) mustStep(b uint16) {
	if err := m.step(b); err != nil {
		panic("lm: grammar error in a checked document: " + err.Error())
	}
}

// fillSnaps sets out[i] to the grammar state before position pos[i]. pos
// must be sorted by document, then offset, and its documents checked.
func fillSnaps(docs []Doc, pos []position, buckets int, out []snap) {
	parallel(len(pos), func(_, lo, hi int) {
		var m *machine
		d, t := int32(-1), int32(1)
		for i := lo; i < hi; i++ {
			if pos[i].d != d {
				d, t, m = pos[i].d, 1, newMachine(buckets)
			}
			for ; t < pos[i].t; t++ {
				m.mustStep(docs[d][t])
			}
			out[i] = m.snap
		}
	})
}
