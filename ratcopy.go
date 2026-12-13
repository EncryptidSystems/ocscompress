package ocs

import "math/big"

// bigCopy is a named slot so row operations never assign a big.Rat.
// Assignment would share the numerator's backing words.
type bigCopy struct{ r big.Rat }

func (b *bigCopy) set(x *big.Rat) { b.r.Set(x) }
