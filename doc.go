// Package ocs is the executable observed-compression algorithm.
//
// A system is the quadruple (V, P, Z, B) of Definition 3.1. V is ℚⁿ, P is
// an n×n matrix, and Z and B are column spans. Check accepts the quadruple
// only when the five defining equations hold exactly. There is no default
// system: every entry point takes P, Z, and B.
//
// Solve is an untrusted exact solver. Its output is a certificate only after
// those equations have been checked.
//
// CompressVec returns Pz and CompressRelation returns the defect split.
// CompressRelation also checks Theorem 3.6 when the map is admissible, the
// class half of Theorem 3.7 when all three maps are, and Corollary 3.10 when
// E sends the image of P₃ into the image of P₂. Tensor is Theorem 3.11.
// BilinearIdentity is Theorem 3.8.
package ocs
