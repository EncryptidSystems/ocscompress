// Package lm is a byte-level language model for a corpus of JSON, JSONL
// and Parquet files. Every document is one compact JSON value; a Parquet
// row becomes one JSON object.
//
// It follows hodgemix's gated mix, as nn.RatioNet does for the census ratio:
// a closed-form anchor, a learned displacement that is bounded whatever the
// weights, and a gate fitted on held-out data that keeps only what the data
// vouches for.
//
//   - Anchor: an interpolated Witten–Bell n-gram over bytes, restricted to
//     the bytes compact JSON allows next and renormalized. An exact pushdown
//     automaton gives that set (json.go). Every legal symbol has positive
//     probability, every true byte of a valid document is legal, and
//     Boundary is legal only once the top-level value is complete, so a
//     sampled document that closes is valid JSON. Strings must be
//     well-formed UTF-8. Its layers are the exact contexts of up to
//     Order−1 bytes, then word contexts (the current word with one or two
//     words before it, word.go), then hashed long contexts (12 to 32 bytes
//     by default), both kept only when they recur, then a key-schema
//     context. The exact contexts below the longest count, for each
//     follower, the distinct one-byte-longer contexts it was seen in
//     (Kneser–Ney continuation counts), since a short context is used
//     mostly where the longer ones were not seen. Each layer's escape
//     weight is scaled by a factor fitted to
//     leave-one-out training positions (escape.go). Counts are flat arrays
//     built in parallel shards (counts.go), so a corpus of hundreds of
//     megabytes trains in a few gigabytes.
//   - Displacement: a network reads the last Ctx bytes, the enclosing JSON
//     key (hashed to a learned embedding), four features of the anchor,
//     seven of the automaton's state (in a string, in a key, depth,
//     container type, complete, string length) and three per anchor layer,
//     and outputs δ = Bound·tanh(z), one entry per symbol.
//   - Mix: p(v) ∝ p_anchor(v)·exp(λ·δ_v), λ in [0, 1]. Whatever the weights,
//     |log p(v) − log p_anchor(v)| ≤ 2λ·Bound for every legal symbol: the
//     counterpart of the Lemma 4.5 band. An untrained network (output layer
//     zero) is the anchor exactly.
//   - Training: hodgemix tftrain.Run. Each step is one window of positions;
//     a step is taken only when the window's loss does not rise, and is
//     otherwise halved, at most eight times.
//   - Gate: λ minimises the gate split's loss on [0, 1]. It never amplifies
//     the network (λ ≤ 1) and is 0 when the network raises the loss. The
//     training checkpoint is replaced only when the gated loss on the gate
//     split does not rise, as hodgemix --keep does. The test split is scored
//     once, at the end, and decides nothing.
//
// The anchor's training-position probabilities are leave-one-out: each
// position's own count is removed. Without that the anchor is overconfident
// on exactly the data the network trains on, and the network learns a
// correction that does not hold on new text.
package lm
