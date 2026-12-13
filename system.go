package ocs

import (
	"errors"
	"fmt"
)

// ErrSystem is the class of Definition 3.1 rejections.
// The error text is the lab diagnostic from Exec.lean.
var ErrSystem = errors.New("ocs: not a system")

const (
	failIdem = "Def 3.1 fails: P\u00b2 \u2260 P"
	failBZ   = "Def 3.1 not verified: B \u2282 Z"
	failPZ   = "Def 3.1 (i) not verified: P Z \u2282 Z"
	failPB   = "Def 3.1 (i) not verified: P B \u2282 B"
	failII   = "Def 3.1 (ii) not verified: (1 \u2212 P) Z \u2282 B"
)

type systemFail struct{ msg string }

func (e *systemFail) Error() string { return e.msg }

func (e *systemFail) Unwrap() error { return ErrSystem }

// Data is a candidate system on V = ℚⁿ. Z and B are spanning matrices:
// Z is the column span of Z, and B is the column span of B.
type Data struct {
	P Mat
	Z Mat
	B Mat
}

// Cert is a witness for B ⊂ Z, PZ ⊂ Z, PB ⊂ B, and (1−P)Z ⊂ B.
type Cert struct {
	XBZ Mat
	XPZ Mat
	XPB Mat
	XII Mat
}

// Checked is data whose certificate has passed the five equations.
type Checked struct {
	Data Data
	Cert Cert
}

func shapes(d Data) error {
	if d.P.r != d.P.c {
		return fmt.Errorf("%w: P is %d×%d", ErrDim, d.P.r, d.P.c)
	}
	if d.Z.r != d.P.r {
		return fmt.Errorf("%w: Z has %d rows, P is %d×%d", ErrDim, d.Z.r, d.P.r, d.P.c)
	}
	if d.B.r != d.P.r {
		return fmt.Errorf("%w: B has %d rows, P is %d×%d", ErrDim, d.B.r, d.P.r, d.P.c)
	}
	return nil
}

func autoCert(d Data) (Cert, error) {
	xbz, err := Solve(d.Z, d.B)
	if err != nil {
		return Cert{}, err
	}
	pz, err := Mul(d.P, d.Z)
	if err != nil {
		return Cert{}, err
	}
	xpz, err := Solve(d.Z, pz)
	if err != nil {
		return Cert{}, err
	}
	pb, err := Mul(d.P, d.B)
	if err != nil {
		return Cert{}, err
	}
	xpb, err := Solve(d.B, pb)
	if err != nil {
		return Cert{}, err
	}
	im, err := IMinus(d.P)
	if err != nil {
		return Cert{}, err
	}
	imz, err := Mul(im, d.Z)
	if err != nil {
		return Cert{}, err
	}
	xii, err := Solve(d.B, imz)
	if err != nil {
		return Cert{}, err
	}
	return Cert{XBZ: xbz, XPZ: xpz, XPB: xpb, XII: xii}, nil
}

// Verify checks a supplied certificate. It does not search for another one.
func Verify(d Data, c Cert) error {
	if err := shapes(d); err != nil {
		return err
	}
	pp, err := Mul(d.P, d.P)
	if err != nil {
		return err
	}
	if !pp.Equal(d.P) {
		return &systemFail{failIdem}
	}
	bz, err := Mul(d.Z, c.XBZ)
	if err != nil {
		return err
	}
	if !bz.Equal(d.B) {
		return &systemFail{failBZ}
	}
	pz, err := Mul(d.P, d.Z)
	if err != nil {
		return err
	}
	zp, err := Mul(d.Z, c.XPZ)
	if err != nil {
		return err
	}
	if !pz.Equal(zp) {
		return &systemFail{failPZ}
	}
	pb, err := Mul(d.P, d.B)
	if err != nil {
		return err
	}
	bp, err := Mul(d.B, c.XPB)
	if err != nil {
		return err
	}
	if !pb.Equal(bp) {
		return &systemFail{failPB}
	}
	im, err := IMinus(d.P)
	if err != nil {
		return err
	}
	left, err := Mul(im, d.Z)
	if err != nil {
		return err
	}
	right, err := Mul(d.B, c.XII)
	if err != nil {
		return err
	}
	if !left.Equal(right) {
		return &systemFail{failII}
	}
	return nil
}

// Check builds a candidate certificate and accepts it only when Verify does.
func Check(d Data) (Checked, error) {
	if err := shapes(d); err != nil {
		return Checked{}, err
	}
	c, err := autoCert(d)
	if err != nil {
		return Checked{}, err
	}
	if err := Verify(d, c); err != nil {
		return Checked{}, err
	}
	return Checked{Data: d, Cert: c}, nil
}

// ObservableRank is dim Z − dim B for a checked system.
func (s Checked) ObservableRank() (int, error) {
	rz, err := Rank(s.Data.Z)
	if err != nil {
		return 0, err
	}
	rb, err := Rank(s.Data.B)
	if err != nil {
		return 0, err
	}
	if rb > rz {
		return 0, fmt.Errorf("ocs: rank B %d exceeds rank Z %d", rb, rz)
	}
	return rz - rb, nil
}

// InZ reports whether every column of v lies in Z.
func (s Checked) InZ(v Mat) (bool, error) { return InColumnSpan(s.Data.Z, v) }

// InB reports whether every column of v lies in B.
func (s Checked) InB(v Mat) (bool, error) { return InColumnSpan(s.Data.B, v) }
