package ocs

import (
	"errors"
	"fmt"
)

// ErrHypothesis is a rejected hypothesis of Propositions 3.12–3.14.
var ErrHypothesis = errors.New("ocs: hypothesis")

func hyp(msg string) error {
	return fmt.Errorf("%w: %s", ErrHypothesis, msg)
}

// Reynolds builds the Proposition 3.14 system (V, π, V, ker π).
// π is a required input. The constructor does not build it from a group action.
func Reynolds(pi Mat) (Checked, error) {
	if pi.r != pi.c {
		return Checked{}, fmt.Errorf("%w: Reynolds projection is %d×%d", ErrDim, pi.r, pi.c)
	}
	z, err := Eye(pi.r)
	if err != nil {
		return Checked{}, err
	}
	b, err := KernelBasis(pi)
	if err != nil {
		return Checked{}, err
	}
	return Check(Data{P: pi, Z: z, B: b})
}

// Cohomological builds the Proposition 3.12 system for a finite-dimensional
// complex. d∘d = 0 and P∘d = d∘P are required. Z = ker d and B = im d, and
// Check is H(P) = id.
func Cohomological(d, p Mat) (Checked, error) {
	if d.r != d.c || p.r != p.c || d.r != p.r || d.c != p.c {
		return Checked{}, fmt.Errorf("%w: cohomological d is %d×%d, P is %d×%d", ErrDim, d.r, d.c, p.r, p.c)
	}
	dd, err := Mul(d, d)
	if err != nil {
		return Checked{}, err
	}
	zero, err := New(d.r, d.c)
	if err != nil {
		return Checked{}, err
	}
	if !dd.Equal(zero) {
		return Checked{}, hyp("d\u2218d \u2260 0")
	}
	pd, err := Mul(p, d)
	if err != nil {
		return Checked{}, err
	}
	dp, err := Mul(d, p)
	if err != nil {
		return Checked{}, err
	}
	if !pd.Equal(dp) {
		return Checked{}, hyp("P\u2218d \u2260 d\u2218P")
	}
	z, err := KernelBasis(d)
	if err != nil {
		return Checked{}, err
	}
	b, err := ImageBasis(d)
	if err != nil {
		return Checked{}, err
	}
	return Check(Data{P: p, Z: z, B: b})
}

// homologyInjective is the finite check of H(R) injective:
// a cocycle a with R a ∈ im dC lies in im dA.
func homologyInjective(dA, dC, r Mat) error {
	ker, err := KernelBasis(dA)
	if err != nil {
		return err
	}
	imC, err := ImageBasis(dC)
	if err != nil {
		return err
	}
	imA, err := ImageBasis(dA)
	if err != nil {
		return err
	}
	rk, err := Mul(r, ker)
	if err != nil {
		return err
	}
	coeffs, err := preimageCoeffs(imC, rk)
	if err != nil {
		return err
	}
	images, err := Mul(ker, coeffs)
	if err != nil {
		return err
	}
	ok, err := InColumnSpan(imA, images)
	if err != nil {
		return err
	}
	if !ok {
		return hyp("H(R) is not injective on cocycles")
	}
	return nil
}

// preimageCoeffs returns a basis of the c such that rhs·c lies in the column span of gens.
func preimageCoeffs(gens, rhs Mat) (Mat, error) {
	neg := Neg(rhs)
	aug, err := ConcatCols(gens, neg)
	if err != nil {
		return Mat{}, err
	}
	ker, err := KernelBasis(aug)
	if err != nil {
		return Mat{}, err
	}
	return Rows(ker, gens.c, gens.c+rhs.c)
}

// Whitney builds the Proposition 3.13 system P = W R.
// R and W are cochain maps, R W = id, and H(R) is injective.
func Whitney(dA, dC, r, w Mat) (Checked, error) {
	if dA.r != dA.c || dC.r != dC.c {
		return Checked{}, fmt.Errorf("%w: Whitney differentials %d×%d and %d×%d", ErrDim, dA.r, dA.c, dC.r, dC.c)
	}
	if r.r != dC.r || r.c != dA.c || w.r != dA.r || w.c != dC.c {
		return Checked{}, fmt.Errorf("%w: Whitney R is %d×%d, W is %d×%d", ErrDim, r.r, r.c, w.r, w.c)
	}
	dd, err := Mul(dA, dA)
	if err != nil {
		return Checked{}, err
	}
	zero, err := New(dA.r, dA.c)
	if err != nil {
		return Checked{}, err
	}
	if !dd.Equal(zero) {
		return Checked{}, hyp("d\u2218d \u2260 0")
	}
	rd, err := Mul(r, dA)
	if err != nil {
		return Checked{}, err
	}
	dr, err := Mul(dC, r)
	if err != nil {
		return Checked{}, err
	}
	if !rd.Equal(dr) {
		return Checked{}, hyp("R\u2218dA \u2260 dC\u2218R")
	}
	wd, err := Mul(w, dC)
	if err != nil {
		return Checked{}, err
	}
	dw, err := Mul(dA, w)
	if err != nil {
		return Checked{}, err
	}
	if !wd.Equal(dw) {
		return Checked{}, hyp("W\u2218dC \u2260 dA\u2218W")
	}
	rw, err := Mul(r, w)
	if err != nil {
		return Checked{}, err
	}
	id, err := Eye(dC.r)
	if err != nil {
		return Checked{}, err
	}
	if !rw.Equal(id) {
		return Checked{}, hyp("R\u2218W \u2260 id")
	}
	if err := homologyInjective(dA, dC, r); err != nil {
		return Checked{}, err
	}
	p, err := Mul(w, r)
	if err != nil {
		return Checked{}, err
	}
	return Cohomological(dA, p)
}
