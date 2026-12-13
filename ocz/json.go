package ocz

const maxDepth = 64

// jsonState follows JSON structure byte by byte without ever failing: on
// input that is not JSON it is only a weaker context. It tracks whether the
// coder is inside a string, whether that string is an object key, the
// container stack, and for each depth the last key seen there. A raw
// newline inside a string cannot occur in JSON, so it resets the state:
// a broken JSONL line does not poison the lines after it.
type jsonState struct {
	inStr, esc, isKey, expectKey bool
	depth                        int
	top                          [maxDepth]byte
	keys                         [maxDepth]uint64
	str                          uint64 // hash of the current string so far
}

func (j *jsonState) d() int { return min(j.depth, maxDepth-1) }

// key is the last key closed at the current depth: inside a value, the
// value's key; inside a key, the key before it.
func (j *jsonState) key() uint64 { return j.keys[j.d()] }

func (j *jsonState) bits() uint64 {
	var b uint64
	if j.inStr {
		b |= 1
	}
	if j.isKey {
		b |= 2
	}
	if j.expectKey {
		b |= 4
	}
	b |= uint64(min(j.depth, 15)) << 3
	if j.depth > 0 {
		switch j.top[j.d()] {
		case '{':
			b |= 1 << 7
		case '[':
			b |= 2 << 7
		}
	}
	return b
}

func (j *jsonState) topIs(c byte) bool { return j.depth > 0 && j.top[j.d()] == c }

func (j *jsonState) update(c byte) {
	if j.inStr {
		switch {
		case j.esc:
			j.esc = false
			j.str = (j.str ^ uint64(c)) * 0x100000001b3
		case c == '\\':
			j.esc = true
		case c == '"':
			j.inStr = false
			if j.isKey {
				j.keys[j.d()] = j.str | 1
			}
		case c == '\n':
			*j = jsonState{}
		default:
			j.str = (j.str ^ uint64(c)) * 0x100000001b3
		}
		return
	}
	switch c {
	case '"':
		j.inStr, j.esc, j.str = true, false, 0xcbf29ce484222325
		j.isKey = j.topIs('{') && j.expectKey
	case '{', '[':
		j.depth++
		if j.depth < maxDepth {
			j.top[j.depth], j.keys[j.depth] = c, 0
		}
		j.expectKey = c == '{'
	case '}', ']':
		if j.depth > 0 {
			j.depth--
		}
		j.expectKey = false
	case ',':
		j.expectKey = j.topIs('{')
	case ':':
		j.expectKey = false
	}
}
