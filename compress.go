package ocs

import "fmt"

// Report is the compression of a relation A E = C on three checked systems.
// A : V₂ → V₁, E : V₃ → V₂, C : V₃ → V₁.
//
//	A_P = P₁ A P₂,  E_P = P₂ E P₃,  C_P = P₁ C P₃
//	raw = A E − C
//	compressed = A_P E_P − C_P
//	split = P₁ (A E − C) P₃
//	term = P₁ A (I − P₂) E P₃
//
// Identity (1) is compressed = split − term. The three admissibility flags
// are the Definition 3.3 checks; the identity does not use them.
type Report struct {
	AP         Mat
	EP         Mat
	CP         Mat
	Raw        Mat
	Compressed Mat
	Split      Mat
	Term       Mat
	AOK        bool
	EOK        bool
	COK        bool
}

// Admissible reports whether A sends Z(src) into Z(dst) and B(src) into B(dst).
func Admissible(src, dst Checked, a Mat) (bool, error) {
	if a.c != src.Data.P.r || a.r != dst.Data.P.r {
		return false, fmt.Errorf("%w: admissible map is %d×%d, want %d×%d", ErrDim, a.r, a.c, dst.Data.P.r, src.Data.P.r)
	}
	az, err := Mul(a, src.Data.Z)
	if err != nil {
		return false, err
	}
	okZ, err := dst.InZ(az)
	if err != nil || !okZ {
		return okZ, err
	}
	ab, err := Mul(a, src.Data.B)
	if err != nil {
		return false, err
	}
	return dst.InB(ab)
}

// CompressVec returns P z for z = Z·coeffs, a compressed representative of z.
func CompressVec(s Checked, coeffs Mat) (Mat, error) {
	if coeffs.r != s.Data.Z.c || coeffs.c != 1 {
		return Mat{}, fmt.Errorf("%w: coefficients are %d×%d, Z has %d generators", ErrDim, coeffs.r, coeffs.c, s.Data.Z.c)
	}
	z, err := Mul(s.Data.Z, coeffs)
	if err != nil {
		return Mat{}, err
	}
	return Mul(s.Data.P, z)
}

// CompressRelation runs the relation algorithm on three checked systems.
func CompressRelation(s1, s2, s3 Checked, a, e, c Mat) (Report, error) {
	n1, n2, n3 := s1.Data.P.r, s2.Data.P.r, s3.Data.P.r
	if a.r != n1 || a.c != n2 || e.r != n2 || e.c != n3 || c.r != n1 || c.c != n3 {
		return Report{}, fmt.Errorf("%w: A is %d×%d, E is %d×%d, C is %d×%d; systems are %d, %d, %d",
			ErrDim, a.r, a.c, e.r, e.c, c.r, c.c, n1, n2, n3)
	}
	ap, err := mulAll(s1.Data.P, a, s2.Data.P)
	if err != nil {
		return Report{}, err
	}
	ep, err := mulAll(s2.Data.P, e, s3.Data.P)
	if err != nil {
		return Report{}, err
	}
	cp, err := mulAll(s1.Data.P, c, s3.Data.P)
	if err != nil {
		return Report{}, err
	}
	ae, err := Mul(a, e)
	if err != nil {
		return Report{}, err
	}
	raw, err := Sub(ae, c)
	if err != nil {
		return Report{}, err
	}
	split, err := mulAll(s1.Data.P, raw, s3.Data.P)
	if err != nil {
		return Report{}, err
	}
	im, err := IMinus(s2.Data.P)
	if err != nil {
		return Report{}, err
	}
	term, err := mulAll(s1.Data.P, a, im, e, s3.Data.P)
	if err != nil {
		return Report{}, err
	}
	apep, err := Mul(ap, ep)
	if err != nil {
		return Report{}, err
	}
	comp, err := Sub(apep, cp)
	if err != nil {
		return Report{}, err
	}
	aok, err := Admissible(s2, s1, a)
	if err != nil {
		return Report{}, err
	}
	eok, err := Admissible(s3, s2, e)
	if err != nil {
		return Report{}, err
	}
	cok, err := Admissible(s3, s1, c)
	if err != nil {
		return Report{}, err
	}
	rep := Report{
		AP: ap, EP: ep, CP: cp,
		Raw: raw, Compressed: comp, Split: split, Term: term,
		AOK: aok, EOK: eok, COK: cok,
	}
	if err := Faithful(s2, s1, a); err != nil {
		return Report{}, err
	}
	if err := Faithful(s3, s2, e); err != nil {
		return Report{}, err
	}
	if err := Faithful(s3, s1, c); err != nil {
		return Report{}, err
	}
	if err := ObserveDefect(s1, s3, rep); err != nil {
		return Report{}, err
	}
	if err := Vanishing(s2, s3, e, rep); err != nil {
		return Report{}, err
	}
	return rep, nil
}
