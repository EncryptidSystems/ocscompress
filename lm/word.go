package lm

// Word contexts: the bytes of the word being typed, with the one or two
// words before it (lowercased). The byte contexts need the exact phrase;
// these still apply when the phrase is new but the word pair is not, which
// is where a byte model of prose loses most. They are not nested in the
// byte contexts, so they are their own layers, between the exact contexts
// and the long ones, kept like the long ones: stored when the context
// occurs at least MinLong times, and used when its count net of
// leave-one-out reaches MinLong.

// MaxWords is the most words before the current one a word context uses.
const MaxWords = 2

const (
	wordMax = 24 // bytes of a word that count
	sepMax  = 4  // bytes between words that count
)

func isWordByte(s uint16) bool {
	return s >= 'a' && s <= 'z' || s >= 'A' && s <= 'Z' || s >= '0' && s <= '9' || s >= 0x80 && s < Boundary
}

func lower(s uint16) uint16 {
	if s >= 'A' && s <= 'Z' {
		return s + 'a' - 'A'
	}
	return s
}

// wordKeys sets keys[j] to the key of the word context with j+1 words
// before the current one, for j < len(keys), each a 55-bit hash. ok[j] is
// false when there are not that many words in the document before t.
func wordKeys(d Doc, t int, keys []uint64, ok []bool) {
	i := t - 1
	h := uint64(0x3c6ef372fe94f82b)
	n := 0
	for ; i >= 1 && isWordByte(d[i]) && n < wordMax; i-- {
		h = longStep(h, d[i]) // the current word, as typed
		n++
	}
	for ; i >= 1 && isWordByte(d[i]); i-- { // the rest of a long word
	}
	for j := range keys {
		// The separator: up to sepMax bytes, then skip the rest.
		h = longStep(h, Boundary)
		n = 0
		for ; i >= 1 && !isWordByte(d[i]); i-- {
			if n < sepMax {
				h = longStep(h, d[i])
				n++
			}
		}
		if i < 1 {
			for ; j < len(keys); j++ {
				ok[j] = false
			}
			return
		}
		h = longStep(h, Boundary)
		n = 0
		for ; i >= 1 && isWordByte(d[i]); i-- {
			if n < wordMax {
				h = longStep(h, lower(d[i]))
				n++
			}
		}
		keys[j], ok[j] = longStep(h, uint16(j))>>9, true
	}
}
