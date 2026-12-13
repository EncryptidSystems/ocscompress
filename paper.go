package ocs

import (
	"fmt"
	"math/big"
)

func matColumn(m Mat, j int) (Mat, error) {
	if j < 0 || j >= m.c {
		return Mat{}, fmt.Errorf("%w: column %d of %d", ErrDim, j, m.c)
	}
	out, err := New(m.r, 1)
	if err != nil {
		return Mat{}, err
	}
	for i := 0; i < m.r; i++ {
		out.a[i].Set(&m.a[i*m.c+j])
	}
	return out, nil
}

// SameClass reports whether a and b lie in Z and a − b lies in B, which is
// q(a) = q(b) in the observable Z/B.
func (s Checked) SameClass(a, b Mat) (bool, error) {
	if a.r != s.Data.P.r || b.r != s.Data.P.r || a.c != b.c {
		return false, fmt.Errorf("%w: classes %d×%d and %d×%d on %d", ErrDim, a.r, a.c, b.r, b.c, s.Data.P.r)
	}
	inA, err := s.InZ(a)
	if err != nil {
		return false, err
	}
	inB, err := s.InZ(b)
	if err != nil {
		return false, err
	}
	if !inA || !inB {
		return false, nil
	}
	d, err := Sub(a, b)
	if err != nil {
		return false, err
	}
	return s.InB(d)
}

// Faithful checks Theorem 3.6 when A is admissible: A_P is admissible, and
// A_P z − A z lies in B for every column of Z. A map that is not admissible
// is outside the hypothesis.
func Faithful(src, dst Checked, a Mat) error {
	ok, err := Admissible(src, dst, a)
	if err != nil || !ok {
		return err
	}
	ap, err := mulAll(dst.Data.P, a, src.Data.P)
	if err != nil {
		return err
	}
	okP, err := Admissible(src, dst, ap)
	if err != nil {
		return err
	}
	if !okP {
		return fmt.Errorf("ocs: Thm 3.6: A_P is not admissible")
	}
	for j := 0; j < src.Data.Z.c; j++ {
		z, err := matColumn(src.Data.Z, j)
		if err != nil {
			return err
		}
		az, err := Mul(a, z)
		if err != nil {
			return err
		}
		apz, err := Mul(ap, z)
		if err != nil {
			return err
		}
		d, err := Sub(apz, az)
		if err != nil {
			return err
		}
		in, err := dst.InB(d)
		if err != nil {
			return err
		}
		if !in {
			return fmt.Errorf("ocs: Thm 3.6: [A_P] ≠ [A]")
		}
	}
	return nil
}

// ObserveDefect checks the class half of Theorem 3.7 when A, E, and C are
// admissible. On each column z of Z₃ the compression term lies in B₁, and
// the compressed defect and the raw defect are the same class. If the raw
// defect on z is in B₁, the compressed defect is too.
func ObserveDefect(s1, s3 Checked, rep Report) error {
	if !rep.AOK || !rep.EOK || !rep.COK {
		return nil
	}
	diff, err := Sub(rep.Compressed, rep.Raw)
	if err != nil {
		return err
	}
	for j := 0; j < s3.Data.Z.c; j++ {
		z, err := matColumn(s3.Data.Z, j)
		if err != nil {
			return err
		}
		tz, err := Mul(rep.Term, z)
		if err != nil {
			return err
		}
		in, err := s1.InB(tz)
		if err != nil {
			return err
		}
		if !in {
			return fmt.Errorf("ocs: Thm 3.7: compression term is outside B")
		}
		dz, err := Mul(diff, z)
		if err != nil {
			return err
		}
		in, err = s1.InB(dz)
		if err != nil {
			return err
		}
		if !in {
			return fmt.Errorf("ocs: Thm 3.7: compressed and raw defects are different classes")
		}
		rz, err := Mul(rep.Raw, z)
		if err != nil {
			return err
		}
		rawIn, err := s1.InB(rz)
		if err != nil {
			return err
		}
		if !rawIn {
			continue
		}
		cz, err := Mul(rep.Compressed, z)
		if err != nil {
			return err
		}
		in, err = s1.InB(cz)
		if err != nil {
			return err
		}
		if !in {
			return fmt.Errorf("ocs: Thm 3.7: compressed defect is observable")
		}
	}
	return nil
}

// Vanishing checks Corollary 3.10 when E sends im P₃ into im P₂: the
// compression term is 0 and the compressed defect equals P₁ D P₃.
func Vanishing(s2, s3 Checked, e Mat, rep Report) error {
	for j := 0; j < s3.Data.P.c; j++ {
		c, err := matColumn(s3.Data.P, j)
		if err != nil {
			return err
		}
		ec, err := Mul(e, c)
		if err != nil {
			return err
		}
		in, err := InColumnSpan(s2.Data.P, ec)
		if err != nil {
			return err
		}
		if !in {
			return nil
		}
	}
	zero, err := New(rep.Term.r, rep.Term.c)
	if err != nil {
		return err
	}
	if !rep.Term.Equal(zero) {
		return fmt.Errorf("ocs: Cor 3.10: compression term is not 0")
	}
	if !rep.Compressed.Equal(rep.Split) {
		return fmt.Errorf("ocs: Cor 3.10: compressed defect is not P₁ D P₃")
	}
	return nil
}

// TensorCompress checks Theorem 3.11's compression identity
// (A₁ ⊗ A₂)_{P₁⊗P₂} = (A₁)_{P₁} ⊗ (A₂)_{P₂} for endomorphisms.
func TensorCompress(s1, s2 Checked, a1, a2 Mat) error {
	if a1.r != a1.c || a1.r != s1.Data.P.r || a2.r != a2.c || a2.r != s2.Data.P.r {
		return fmt.Errorf("%w: Thm 3.11 endomorphisms %d×%d and %d×%d on %d and %d", ErrDim, a1.r, a1.c, a2.r, a2.c, s1.Data.P.r, s2.Data.P.r)
	}
	p, err := Kronecker(s1.Data.P, s2.Data.P)
	if err != nil {
		return err
	}
	aa, err := Kronecker(a1, a2)
	if err != nil {
		return err
	}
	left, err := mulAll(p, aa, p)
	if err != nil {
		return err
	}
	r1, err := mulAll(s1.Data.P, a1, s1.Data.P)
	if err != nil {
		return err
	}
	r2, err := mulAll(s2.Data.P, a2, s2.Data.P)
	if err != nil {
		return err
	}
	right, err := Kronecker(r1, r2)
	if err != nil {
		return err
	}
	if !left.Equal(right) {
		return fmt.Errorf("ocs: Thm 3.11: (A₁⊗A₂)_P ≠ (A₁)_P ⊗ (A₂)_P")
	}
	return nil
}

// TensorInduced checks Theorem 3.11's admissibility and induced-map identity
// when both factors are admissible. On pure tensors the two images are the
// same class in the target.
func TensorInduced(src1, dst1, src2, dst2 Checked, a1, a2 Mat) error {
	ok1, err := Admissible(src1, dst1, a1)
	if err != nil || !ok1 {
		return err
	}
	ok2, err := Admissible(src2, dst2, a2)
	if err != nil || !ok2 {
		return err
	}
	ts, err := Tensor(src1, src2)
	if err != nil {
		return err
	}
	td, err := Tensor(dst1, dst2)
	if err != nil {
		return err
	}
	a, err := Kronecker(a1, a2)
	if err != nil {
		return err
	}
	ok, err := Admissible(ts, td, a)
	if err != nil {
		return err
	}
	if !ok {
		return fmt.Errorf("ocs: Thm 3.11: A₁⊗A₂ is not admissible")
	}
	for i := 0; i < src1.Data.Z.c; i++ {
		z1, err := matColumn(src1.Data.Z, i)
		if err != nil {
			return err
		}
		for j := 0; j < src2.Data.Z.c; j++ {
			z2, err := matColumn(src2.Data.Z, j)
			if err != nil {
				return err
			}
			z, err := Kronecker(z1, z2)
			if err != nil {
				return err
			}
			left, err := Mul(a, z)
			if err != nil {
				return err
			}
			az1, err := Mul(a1, z1)
			if err != nil {
				return err
			}
			az2, err := Mul(a2, z2)
			if err != nil {
				return err
			}
			right, err := Kronecker(az1, az2)
			if err != nil {
				return err
			}
			d, err := Sub(left, right)
			if err != nil {
				return err
			}
			in, err := td.InB(d)
			if err != nil {
				return err
			}
			if !in {
				return fmt.Errorf("ocs: Thm 3.11: [A₁⊗A₂] ≠ [A₁]⊗[A₂]")
			}
		}
	}
	return nil
}

// Bilinear is an R-bilinear map V×V → V. Column j·n+k of Image is m(e_j, e_k).
type Bilinear struct {
	Image Mat
}

// Apply returns m(x, y).
func (m Bilinear) Apply(x, y Mat) (Mat, error) {
	n := m.Image.r
	if m.Image.c != n*n || x.r != n || y.r != n || x.c != 1 || y.c != 1 {
		return Mat{}, fmt.Errorf("%w: bilinear image %d×%d, arguments %d×%d and %d×%d", ErrDim, m.Image.r, m.Image.c, x.r, x.c, y.r, y.c)
	}
	out, err := New(n, 1)
	if err != nil {
		return Mat{}, err
	}
	for j := 0; j < n; j++ {
		if x.a[j].Sign() == 0 {
			continue
		}
		for k := 0; k < n; k++ {
			if y.a[k].Sign() == 0 {
				continue
			}
			var c big.Rat
			c.Mul(&x.a[j], &y.a[k])
			col := j*n + k
			for i := 0; i < n; i++ {
				var t big.Rat
				t.Mul(&c, &m.Image.a[i*m.Image.c+col])
				out.a[i].Add(&out.a[i], &t)
			}
		}
	}
	return out, nil
}

func compressM2(s Checked, m Bilinear, x, y Mat) (Mat, error) {
	px, err := Mul(s.Data.P, x)
	if err != nil {
		return Mat{}, err
	}
	py, err := Mul(s.Data.P, y)
	if err != nil {
		return Mat{}, err
	}
	v, err := m.Apply(px, py)
	if err != nil {
		return Mat{}, err
	}
	return Mul(s.Data.P, v)
}

func imageMeet(p, gens Mat) (Mat, error) {
	im, err := Mul(p, gens)
	if err != nil {
		return Mat{}, err
	}
	return ImageBasis(im)
}

// BilinearIdentity checks Theorem 3.8 on im P. When m is admissible in the
// sense of Definition 3.3, it also checks that the associator of m_P and the
// associator of m are the same class, and Corollary 3.9 on each triple whose
// induced associator vanishes.
func BilinearIdentity(s Checked, m Bilinear) error {
	n := s.Data.P.r
	if m.Image.r != n || m.Image.c != n*n {
		return fmt.Errorf("%w: bilinear image %d×%d on dimension %d", ErrDim, m.Image.r, m.Image.c, n)
	}
	for i := 0; i < n; i++ {
		x, err := matColumn(s.Data.P, i)
		if err != nil {
			return err
		}
		for j := 0; j < n; j++ {
			y, err := matColumn(s.Data.P, j)
			if err != nil {
				return err
			}
			for k := 0; k < n; k++ {
				w, err := matColumn(s.Data.P, k)
				if err != nil {
					return err
				}
				if err := bilinearIdentityAt(s, m, x, y, w); err != nil {
					return err
				}
			}
		}
	}
	ok, err := admissibleM(s, m)
	if err != nil || !ok {
		return err
	}
	return classOnCR(s, m)
}

func bilinearIdentityAt(s Checked, m Bilinear, x, y, w Mat) error {
	mpxy, err := compressM2(s, m, x, y)
	if err != nil {
		return err
	}
	mpyw, err := compressM2(s, m, y, w)
	if err != nil {
		return err
	}
	left1, err := compressM2(s, m, mpxy, w)
	if err != nil {
		return err
	}
	left2, err := compressM2(s, m, x, mpyw)
	if err != nil {
		return err
	}
	lhs, err := Sub(left1, left2)
	if err != nil {
		return err
	}
	mxy, err := m.Apply(x, y)
	if err != nil {
		return err
	}
	myw, err := m.Apply(y, w)
	if err != nil {
		return err
	}
	mxyw, err := m.Apply(mxy, w)
	if err != nil {
		return err
	}
	xmyw, err := m.Apply(x, myw)
	if err != nil {
		return err
	}
	assoc, err := Sub(mxyw, xmyw)
	if err != nil {
		return err
	}
	pAssoc, err := Mul(s.Data.P, assoc)
	if err != nil {
		return err
	}
	pmxy, err := Mul(s.Data.P, mxy)
	if err != nil {
		return err
	}
	d1, err := Sub(mxy, pmxy)
	if err != nil {
		return err
	}
	t1, err := m.Apply(d1, w)
	if err != nil {
		return err
	}
	pt1, err := Mul(s.Data.P, t1)
	if err != nil {
		return err
	}
	pmyw, err := Mul(s.Data.P, myw)
	if err != nil {
		return err
	}
	d2, err := Sub(myw, pmyw)
	if err != nil {
		return err
	}
	t2, err := m.Apply(x, d2)
	if err != nil {
		return err
	}
	pt2, err := Mul(s.Data.P, t2)
	if err != nil {
		return err
	}
	rhs, err := Sub(pAssoc, pt1)
	if err != nil {
		return err
	}
	rhs, err = Add(rhs, pt2)
	if err != nil {
		return err
	}
	if !lhs.Equal(rhs) {
		return fmt.Errorf("ocs: Thm 3.8: associator identity")
	}
	return nil
}

func admissibleM(s Checked, m Bilinear) (bool, error) {
	cr, err := imageMeet(s.Data.P, s.Data.Z)
	if err != nil {
		return false, err
	}
	bp, err := imageMeet(s.Data.P, s.Data.B)
	if err != nil {
		return false, err
	}
	for i := 0; i < cr.c; i++ {
		x, err := matColumn(cr, i)
		if err != nil {
			return false, err
		}
		for j := 0; j < cr.c; j++ {
			y, err := matColumn(cr, j)
			if err != nil {
				return false, err
			}
			v, err := m.Apply(x, y)
			if err != nil {
				return false, err
			}
			in, err := s.InZ(v)
			if err != nil {
				return false, err
			}
			if !in {
				return false, nil
			}
		}
	}
	for i := 0; i < bp.c; i++ {
		b, err := matColumn(bp, i)
		if err != nil {
			return false, err
		}
		for j := 0; j < cr.c; j++ {
			c, err := matColumn(cr, j)
			if err != nil {
				return false, err
			}
			v, err := m.Apply(b, c)
			if err != nil {
				return false, err
			}
			in, err := s.InB(v)
			if err != nil {
				return false, err
			}
			if !in {
				return false, nil
			}
			v, err = m.Apply(c, b)
			if err != nil {
				return false, err
			}
			in, err = s.InB(v)
			if err != nil {
				return false, err
			}
			if !in {
				return false, nil
			}
		}
	}
	return true, nil
}

func classOnCR(s Checked, m Bilinear) error {
	cr, err := imageMeet(s.Data.P, s.Data.Z)
	if err != nil {
		return err
	}
	for i := 0; i < cr.c; i++ {
		x, err := matColumn(cr, i)
		if err != nil {
			return err
		}
		for j := 0; j < cr.c; j++ {
			y, err := matColumn(cr, j)
			if err != nil {
				return err
			}
			for k := 0; k < cr.c; k++ {
				w, err := matColumn(cr, k)
				if err != nil {
					return err
				}
				if err := classAt(s, m, x, y, w); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func classAt(s Checked, m Bilinear, x, y, w Mat) error {
	mpxy, err := compressM2(s, m, x, y)
	if err != nil {
		return err
	}
	mpyw, err := compressM2(s, m, y, w)
	if err != nil {
		return err
	}
	a, err := compressM2(s, m, mpxy, w)
	if err != nil {
		return err
	}
	b, err := compressM2(s, m, x, mpyw)
	if err != nil {
		return err
	}
	assocP, err := Sub(a, b)
	if err != nil {
		return err
	}
	inZ, err := s.InZ(assocP)
	if err != nil {
		return err
	}
	if !inZ {
		return fmt.Errorf("ocs: Thm 3.8: associator is outside Z")
	}
	mxy, err := m.Apply(x, y)
	if err != nil {
		return err
	}
	myw, err := m.Apply(y, w)
	if err != nil {
		return err
	}
	left, err := m.Apply(mxy, w)
	if err != nil {
		return err
	}
	right, err := m.Apply(x, myw)
	if err != nil {
		return err
	}
	assoc, err := Sub(left, right)
	if err != nil {
		return err
	}
	diff, err := Sub(assocP, assoc)
	if err != nil {
		return err
	}
	same, err := s.InB(diff)
	if err != nil {
		return err
	}
	if !same {
		return fmt.Errorf("ocs: Thm 3.8: [m_P] and [m] differ")
	}
	inB, err := s.InB(assoc)
	if err != nil {
		return err
	}
	if !inB {
		return nil
	}
	inPB, err := s.InB(assocP)
	if err != nil {
		return err
	}
	if !inPB {
		return fmt.Errorf("ocs: Cor 3.9: associator of m_P is outside B")
	}
	return nil
}
