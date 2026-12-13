// Package tok is OcsCompress's tokenizer: byte-level BPE in the GPT-2
// format, the format hodgemix's runtime reads (hodgemix-go eval/eval.go
// loadTok). Every byte has a token, so any input encodes and decodes back
// exactly, invalid UTF-8 included.
//
// Text is first cut into pre-tokens, and merges never cross a pre-token
// boundary. The cut is the regular expression hodgemix uses,
//
//	's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|\s+
//
// with Go's semantics (leftmost-first alternation; \s is ASCII
// [\t\n\f\r ]; an invalid byte reads as U+FFFD, width 1). Split implements
// it by hand, about 20 times faster than package regexp, and the tests
// check it against the expression.
package tok

import (
	"regexp"
	"unicode"
	"unicode/utf8"
)

// Pattern is the pre-token expression, as written into tokenizer.json.
const Pattern = `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|\s+`

var preRE = regexp.MustCompile(Pattern)

const (
	clsSpace = iota // ASCII \s
	clsLetter
	clsNumber
	clsOther
)

var asciiCls [128]uint8

func init() {
	for c := 0; c < 128; c++ {
		r := rune(c)
		switch {
		case r == '\t' || r == '\n' || r == '\f' || r == '\r' || r == ' ':
			asciiCls[c] = clsSpace
		case unicode.IsLetter(r):
			asciiCls[c] = clsLetter
		case unicode.IsNumber(r):
			asciiCls[c] = clsNumber
		default:
			asciiCls[c] = clsOther
		}
	}
}

// class is the class of the rune at s[i] and its width.
func class(s []byte, i int) (uint8, int) {
	c := s[i]
	if c < utf8.RuneSelf {
		return asciiCls[c], 1
	}
	r, w := utf8.DecodeRune(s[i:])
	switch {
	case r == utf8.RuneError && w <= 1:
		return clsOther, 1
	case unicode.IsLetter(r):
		return clsLetter, w
	case unicode.IsNumber(r):
		return clsNumber, w
	}
	return clsOther, w
}

// run is the end of the run of class cls starting at i (at most max runes;
// max < 0 is unbounded).
func run(s []byte, i int, cls uint8, max int) int {
	for n := 0; i < len(s) && n != max; n++ {
		c, w := class(s, i)
		if c != cls {
			break
		}
		i += w
	}
	return i
}

// contraction is the length of the contraction at s[i:], or 0.
func contraction(s []byte) int {
	if len(s) < 2 || s[0] != '\'' {
		return 0
	}
	switch s[1] {
	case 's', 't', 'm', 'd':
		return 2
	case 'r', 'v':
		if len(s) >= 3 && s[2] == 'e' {
			return 3
		}
	case 'l':
		if len(s) >= 3 && s[2] == 'l' {
			return 3
		}
	}
	return 0
}

// Split calls fn with each pre-token of s in order; their concatenation is s.
func Split(s []byte, fn func(piece []byte)) {
	for i := 0; i < len(s); {
		j := next(s, i)
		fn(s[i:j])
		i = j
	}
}

// next is the end of the pre-token that starts at i.
func next(s []byte, i int) int {
	if n := contraction(s[i:]); n > 0 {
		return i + n
	}
	c, w := class(s, i)
	if s[i] == ' ' && i+1 < len(s) {
		// " ?X" alternatives: a space followed by a letter, number or other.
		c2, _ := class(s, i+1)
		switch c2 {
		case clsLetter:
			return run(s, i+1, clsLetter, -1)
		case clsNumber:
			return run(s, i+1, clsNumber, 3)
		case clsOther:
			return run(s, i+1, clsOther, -1)
		}
	}
	switch c {
	case clsLetter:
		return run(s, i, clsLetter, -1)
	case clsNumber:
		return run(s, i, clsNumber, 3)
	case clsOther:
		return run(s, i, clsOther, -1)
	}
	_ = w
	return run(s, i, clsSpace, -1)
}

// splitRE is the reference cut, by the expression itself.
func splitRE(s []byte) [][]byte { return preRE.FindAll(s, -1) }
