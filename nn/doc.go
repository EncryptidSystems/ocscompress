// Package nn learns the Radix–Reynolds compression ratio and applies the
// observed-compression sandwich.
//
// The ratio of a μ×μ matrix depends on the matrix through μ and its rank.
// At rank 1 it is the equality value (2^μ−1)/2^{μ−1}. A small network learns
// the strict falloff at higher rank. Labels come from the census. The
// sandwich P A P is the exact compression, with P the coordinate projection
// of that rank.
package nn
