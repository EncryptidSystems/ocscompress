package ocs

import "fmt"

// RRef returns the reduced row echelon form of a, using only the first nc
// columns as pivot candidates, and the pivot column indices in order.
// nc is the width of the coefficient block when a is an augmented matrix.
func RRef(a Mat, nc int) (Mat, []int, error) {
	if nc < 0 || nc > a.c {
		return Mat{}, nil, fmt.Errorf("%w: pivot width %d outside 0..%d", ErrDim, nc, a.c)
	}
	m := a.Clone()
	pivots := make([]int, 0)
	r := 0
	for c := 0; c < nc; c++ {
		if r >= m.r {
			break
		}
		p := -1
		for i := r; i < m.r; i++ {
			if m.a[i*m.c+c].Sign() != 0 {
				p = i
				break
			}
		}
		if p < 0 {
			continue
		}
		swapRows(m, p, r)
		var pv bigCopy
		pv.set(&m.a[r*m.c+c])
		for j := 0; j < m.c; j++ {
			m.a[r*m.c+j].Quo(&m.a[r*m.c+j], &pv.r)
		}
		for k := 0; k < m.r; k++ {
			if k == r || m.a[k*m.c+c].Sign() == 0 {
				continue
			}
			var f bigCopy
			f.set(&m.a[k*m.c+c])
			for j := 0; j < m.c; j++ {
				var t bigCopy
				t.r.Mul(&f.r, &m.a[r*m.c+j])
				m.a[k*m.c+j].Sub(&m.a[k*m.c+j], &t.r)
			}
		}
		pivots = append(pivots, c)
		r++
	}
	return m, pivots, nil
}

// Solve returns one candidate X for N X = M. Free variables are 0.
// The candidate is a certificate only when N X equals M; the caller checks.
func Solve(n, m Mat) (Mat, error) {
	if n.r != m.r {
		return Mat{}, fmt.Errorf("%w: solve N is %d×%d, M is %d×%d", ErrDim, n.r, n.c, m.r, m.c)
	}
	aug, err := ConcatCols(n, m)
	if err != nil {
		return Mat{}, err
	}
	red, piv, err := RRef(aug, n.c)
	if err != nil {
		return Mat{}, err
	}
	x, err := New(n.c, m.c)
	if err != nil {
		return Mat{}, err
	}
	for ri, col := range piv {
		for j := 0; j < m.c; j++ {
			x.a[col*x.c+j].Set(&red.a[ri*red.c+n.c+j])
		}
	}
	return x, nil
}

// Rank is the column rank of a.
func Rank(a Mat) (int, error) {
	_, piv, err := RRef(a, a.c)
	if err != nil {
		return 0, err
	}
	return len(piv), nil
}

// KernelBasis returns a matrix whose columns are a basis of ker a.
func KernelBasis(a Mat) (Mat, error) {
	red, piv, err := RRef(a, a.c)
	if err != nil {
		return Mat{}, err
	}
	rowOf := make([]int, a.c)
	isP := make([]bool, a.c)
	for r, c := range piv {
		isP[c] = true
		rowOf[c] = r
	}
	free := make([]int, 0, a.c-len(piv))
	for c := 0; c < a.c; c++ {
		if !isP[c] {
			free = append(free, c)
		}
	}
	basis, err := New(a.c, len(free))
	if err != nil {
		return Mat{}, err
	}
	for j, f := range free {
		basis.a[f*basis.c+j].SetInt64(1)
		for _, pc := range piv {
			basis.a[pc*basis.c+j].Neg(&red.a[rowOf[pc]*red.c+f])
		}
	}
	return basis, nil
}

// ImageBasis returns the pivot columns of a, a basis of the column space.
func ImageBasis(a Mat) (Mat, error) {
	_, piv, err := RRef(a, a.c)
	if err != nil {
		return Mat{}, err
	}
	basis, err := New(a.r, len(piv))
	if err != nil {
		return Mat{}, err
	}
	for j, c := range piv {
		for i := 0; i < a.r; i++ {
			basis.a[i*basis.c+j].Set(&a.a[i*a.c+c])
		}
	}
	return basis, nil
}

// Inverse returns a⁻¹. It fails when a is not square or not invertible.
func Inverse(a Mat) (Mat, error) {
	if a.r != a.c {
		return Mat{}, fmt.Errorf("%w: inverse of %d×%d", ErrDim, a.r, a.c)
	}
	id, err := Eye(a.r)
	if err != nil {
		return Mat{}, err
	}
	x, err := Solve(a, id)
	if err != nil {
		return Mat{}, err
	}
	prod, err := Mul(a, x)
	if err != nil {
		return Mat{}, err
	}
	if !prod.Equal(id) {
		return Mat{}, fmt.Errorf("ocs: singular %d×%d matrix", a.r, a.c)
	}
	return x, nil
}

// InColumnSpan reports whether every column of v is in the column span of gens.
func InColumnSpan(gens, v Mat) (bool, error) {
	if gens.r != v.r {
		return false, fmt.Errorf("%w: span %d rows vs vector %d rows", ErrDim, gens.r, v.r)
	}
	x, err := Solve(gens, v)
	if err != nil {
		return false, err
	}
	prod, err := Mul(gens, x)
	if err != nil {
		return false, err
	}
	return prod.Equal(v), nil
}
