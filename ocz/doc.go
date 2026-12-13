// Package ocz is the adaptive, bounded-memory coder of OcsCompress: it
// turns a byte stream of any size into a smaller one and back, exactly.
//
// Package lm fits a model on a corpus and stores it; on 431 MB of JSON that
// model is 1.8 GB, more than the data, and it grows with the corpus. ocz
// stores no model. The encoder and the decoder run the same predictor from
// the same empty state and update it after every bit with the bit just
// coded, so the decoder rebuilds every count from the bytes it has already
// decoded and nothing but the coded bits is written. Memory is fixed by
// Options.MemMiB, whatever the size of the input: every context table is a
// fixed array of hashed slots, and a context that does not fit replaces
// the least-seen of two candidate slots.
//
// The predictor follows lm's layering, on bits instead of bytes, with
// integer arithmetic only so that every machine decodes what any machine
// encoded:
//
//   - Anchor: adaptive counters in the contexts lm uses: the exact byte
//     contexts of orders 1–6 and 8, a word context (current word and the
//     one before), a sparse context, and two JSON contexts from a tolerant
//     structure tracker (json.go): the enclosing key with the key or value
//     so far, as lm's schema layer does. A match model plays the part of
//     lm's long hashed contexts: it finds the last occurrence of the
//     previous six bytes and predicts the byte that followed.
//   - Displacement: two logistic mixers, one selected by the partial byte
//     and one by the match length and by how many contexts were found
//     (lm's "matched" feature), learn online how far to trust each input.
//     Each context feeds them its stretched probability and a linear one.
//     A mixer is not trained on a bit it predicted within 128/4096: on
//     structured text that both saves time and codes smaller.
//   - Gate: three adaptive probability maps refine the mixed probability by
//     the partial byte, the previous byte and the previous two bytes, and
//     are averaged with it.
//
// A stream may start every block from a prior (prior.go): the model state
// after the stream's own first block, or after a dictionary shared by many
// streams of one corpus.
//
// A binary arithmetic coder writes the bits. The input is cut into blocks
// that are coded independently, in parallel, each from an empty model; the
// output does not depend on the number of workers. Each block carries a
// CRC-32C and the stream ends with the length and SHA-256 of the input.
//
// Definition 3.1 is a separate operation: CompressVec and CompressRelation.
// Both take a system (V, P, Z, B) that Check has accepted, and they verify
// that certificate again. There is no default system. CompressVec returns
// Pz for z = Z·coeffs. That representative satisfies P(Pz) = Pz, and z − Pz
// lies in B, so the class in Z/B is kept and the component in B is not
// returned. CompressRelation returns A_P, E_P, C_P and the Theorem 3.7
// split, compressed = split − term. When a map is admissible it checks
// Theorem 3.6, and when all three are it checks that the compressed defect
// and the raw defect are the same class. Corollary 3.10 is checked when E
// preserves the image of P. Tensor is Theorem 3.11. BilinearIdentity is
// Theorem 3.8 on a bilinear map the caller supplies. The byte coder does
// not call these functions. A file of bytes is not a vector in a system
// the caller did not supply.
package ocz
