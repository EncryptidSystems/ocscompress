package ocs

import "fmt"

// Kronecker is the Kronecker product. The basis of the product space is
// e_i ⊗ f_k at row index i·(rows of b) + k.
func Kronecker(a, b Mat) (Mat, error) {
	out, err := New(a.r*b.r, a.c*b.c)
	if err != nil {
		return Mat{}, err
	}
	for i := 0; i < a.r; i++ {
		for j := 0; j < a.c; j++ {
			if a.a[i*a.c+j].Sign() == 0 {
				continue
			}
			for k := 0; k < b.r; k++ {
				for l := 0; l < b.c; l++ {
					var t bigCopy
					t.r.Mul(&a.a[i*a.c+j], &b.a[k*b.c+l])
					out.a[(i*b.r+k)*out.c+(j*b.c+l)].Set(&t.r)
				}
			}
		}
	}
	return out, nil
}

// Tensor builds the Theorem 3.11 system S₁ ⊗ S₂ on V₁ ⊗ V₂.
// P = P₁ ⊗ P₂, Z = Z₁ ⊗ Z₂, and B = B₁⊗Z₂ + Z₁⊗B₂, then Check.
func Tensor(s1, s2 Checked) (Checked, error) {
	p, err := Kronecker(s1.Data.P, s2.Data.P)
	if err != nil {
		return Checked{}, err
	}
	z, err := Kronecker(s1.Data.Z, s2.Data.Z)
	if err != nil {
		return Checked{}, err
	}
	bz, err := Kronecker(s1.Data.B, s2.Data.Z)
	if err != nil {
		return Checked{}, err
	}
	zb, err := Kronecker(s1.Data.Z, s2.Data.B)
	if err != nil {
		return Checked{}, err
	}
	b, err := ConcatCols(bz, zb)
	if err != nil {
		return Checked{}, err
	}
	out, err := Check(Data{P: p, Z: z, B: b})
	if err != nil {
		return Checked{}, err
	}
	r1, err := s1.ObservableRank()
	if err != nil {
		return Checked{}, err
	}
	r2, err := s2.ObservableRank()
	if err != nil {
		return Checked{}, err
	}
	rt, err := out.ObservableRank()
	if err != nil {
		return Checked{}, err
	}
	if rt != r1*r2 {
		return Checked{}, fmt.Errorf("ocs: Thm 3.11: dim O = %d, dim O₁ dim O₂ = %d", rt, r1*r2)
	}
	return out, nil
}
