package ocs

import (
	"encoding/json"
	"fmt"
	"math/big"
	"strings"
)

// ErrDim reports a matrix size that the operation cannot accept.
var ErrDim = fmt.Errorf("ocs: dimension mismatch")

// Mat is a dense row-major matrix over ℚ.
// Entry (i, j) is stored at i*Cols+j. The zero Mat is the empty 0×0 matrix.
type Mat struct {
	r, c int
	a    []big.Rat
}

// New allocates a rows×cols zero matrix.
func New(rows, cols int) (Mat, error) {
	if rows < 0 || cols < 0 {
		return Mat{}, fmt.Errorf("%w: negative size %d×%d", ErrDim, rows, cols)
	}
	return Mat{r: rows, c: cols, a: make([]big.Rat, rows*cols)}, nil
}

// Ints builds a matrix from integer rows. A row of length 0 yields a matrix
// with that many rows and zero columns.
func Ints(rows [][]int64) (Mat, error) {
	r := len(rows)
	c := 0
	if r > 0 {
		c = len(rows[0])
	}
	m, err := New(r, c)
	if err != nil {
		return Mat{}, err
	}
	for i := range rows {
		if len(rows[i]) != c {
			return Mat{}, fmt.Errorf("%w: row %d has %d entries, want %d", ErrDim, i, len(rows[i]), c)
		}
		for j, v := range rows[i] {
			m.a[i*c+j].SetInt64(v)
		}
	}
	return m, nil
}

// Rats builds a matrix from rational strings accepted by big.Rat.SetString
// ("3", "-1", "1/2").
func Rats(rows [][]string) (Mat, error) {
	r := len(rows)
	c := 0
	if r > 0 {
		c = len(rows[0])
	}
	m, err := New(r, c)
	if err != nil {
		return Mat{}, err
	}
	for i := range rows {
		if len(rows[i]) != c {
			return Mat{}, fmt.Errorf("%w: row %d has %d entries, want %d", ErrDim, i, len(rows[i]), c)
		}
		for j, s := range rows[i] {
			if _, ok := m.a[i*c+j].SetString(strings.TrimSpace(s)); !ok {
				return Mat{}, fmt.Errorf("ocs: not a rational %q", s)
			}
		}
	}
	return m, nil
}

// Vec is an n×1 matrix.
func Vec(xs ...int64) (Mat, error) {
	m, err := New(len(xs), 1)
	if err != nil {
		return Mat{}, err
	}
	for i, v := range xs {
		m.a[i].SetInt64(v)
	}
	return m, nil
}

// Eye is the n×n identity. Eye(0) is the empty matrix.
func Eye(n int) (Mat, error) {
	m, err := New(n, n)
	if err != nil {
		return Mat{}, err
	}
	for i := 0; i < n; i++ {
		m.a[i*n+i].SetInt64(1)
	}
	return m, nil
}

func (m Mat) Rows() int { return m.r }
func (m Mat) Cols() int { return m.c }

// Entry returns a copy of entry (i, j).
func (m Mat) Entry(i, j int) (big.Rat, error) {
	if i < 0 || j < 0 || i >= m.r || j >= m.c {
		return big.Rat{}, fmt.Errorf("%w: entry (%d,%d) outside %d×%d", ErrDim, i, j, m.r, m.c)
	}
	var z big.Rat
	z.Set(&m.a[i*m.c+j])
	return z, nil
}

// Clone returns a matrix that does not share rational storage with m.
func (m Mat) Clone() Mat {
	a := make([]big.Rat, len(m.a))
	for i := range m.a {
		a[i].Set(&m.a[i])
	}
	return Mat{r: m.r, c: m.c, a: a}
}

// Equal reports exact equality over ℚ.
func (m Mat) Equal(n Mat) bool {
	if m.r != n.r || m.c != n.c {
		return false
	}
	for i := range m.a {
		if m.a[i].Cmp(&n.a[i]) != 0 {
			return false
		}
	}
	return true
}

func (m Mat) String() string {
	if m.r == 0 || m.c == 0 {
		return fmt.Sprintf("%d×%d []", m.r, m.c)
	}
	var b strings.Builder
	for i := 0; i < m.r; i++ {
		if i > 0 {
			b.WriteString("; ")
		}
		for j := 0; j < m.c; j++ {
			if j > 0 {
				b.WriteByte(' ')
			}
			b.WriteString(m.a[i*m.c+j].RatString())
		}
	}
	return b.String()
}

func sameShape(a, b Mat) error {
	if a.r != b.r || a.c != b.c {
		return fmt.Errorf("%w: %d×%d vs %d×%d", ErrDim, a.r, a.c, b.r, b.c)
	}
	return nil
}

// Add returns a+b.
func Add(a, b Mat) (Mat, error) {
	if err := sameShape(a, b); err != nil {
		return Mat{}, err
	}
	out, err := New(a.r, a.c)
	if err != nil {
		return Mat{}, err
	}
	for i := range out.a {
		out.a[i].Add(&a.a[i], &b.a[i])
	}
	return out, nil
}

// Sub returns a-b.
func Sub(a, b Mat) (Mat, error) {
	if err := sameShape(a, b); err != nil {
		return Mat{}, err
	}
	out, err := New(a.r, a.c)
	if err != nil {
		return Mat{}, err
	}
	for i := range out.a {
		out.a[i].Sub(&a.a[i], &b.a[i])
	}
	return out, nil
}

// Neg returns -a.
func Neg(a Mat) Mat {
	out := a.Clone()
	for i := range out.a {
		out.a[i].Neg(&out.a[i])
	}
	return out
}

// Mul returns a b.
func Mul(a, b Mat) (Mat, error) {
	if a.c != b.r {
		return Mat{}, fmt.Errorf("%w: %d×%d times %d×%d", ErrDim, a.r, a.c, b.r, b.c)
	}
	out, err := New(a.r, b.c)
	if err != nil {
		return Mat{}, err
	}
	for i := 0; i < a.r; i++ {
		for k := 0; k < a.c; k++ {
			if a.a[i*a.c+k].Sign() == 0 {
				continue
			}
			for j := 0; j < b.c; j++ {
				var t big.Rat
				t.Mul(&a.a[i*a.c+k], &b.a[k*b.c+j])
				out.a[i*out.c+j].Add(&out.a[i*out.c+j], &t)
			}
		}
	}
	return out, nil
}

func mulAll(ms ...Mat) (Mat, error) {
	if len(ms) == 0 {
		return Mat{}, fmt.Errorf("%w: empty product", ErrDim)
	}
	out := ms[0]
	for _, m := range ms[1:] {
		var err error
		out, err = Mul(out, m)
		if err != nil {
			return Mat{}, err
		}
	}
	return out, nil
}

// IMinus returns I-p for a square matrix.
func IMinus(p Mat) (Mat, error) {
	if p.r != p.c {
		return Mat{}, fmt.Errorf("%w: I-P needs a square matrix, got %d×%d", ErrDim, p.r, p.c)
	}
	id, err := Eye(p.r)
	if err != nil {
		return Mat{}, err
	}
	return Sub(id, p)
}

// ConcatCols places a and b side by side.
func ConcatCols(a, b Mat) (Mat, error) {
	if a.r != b.r {
		return Mat{}, fmt.Errorf("%w: concat %d rows vs %d rows", ErrDim, a.r, b.r)
	}
	out, err := New(a.r, a.c+b.c)
	if err != nil {
		return Mat{}, err
	}
	for i := 0; i < a.r; i++ {
		for j := 0; j < a.c; j++ {
			out.a[i*out.c+j].Set(&a.a[i*a.c+j])
		}
		for j := 0; j < b.c; j++ {
			out.a[i*out.c+a.c+j].Set(&b.a[i*b.c+j])
		}
	}
	return out, nil
}

// Rows returns rows [from, to) of m.
func Rows(m Mat, from, to int) (Mat, error) {
	if from < 0 || to > m.r || from > to {
		return Mat{}, fmt.Errorf("%w: rows [%d,%d) of %d", ErrDim, from, to, m.r)
	}
	out, err := New(to-from, m.c)
	if err != nil {
		return Mat{}, err
	}
	for i := from; i < to; i++ {
		for j := 0; j < m.c; j++ {
			out.a[(i-from)*out.c+j].Set(&m.a[i*m.c+j])
		}
	}
	return out, nil
}

func (m Mat) MarshalJSON() ([]byte, error) {
	rows := make([][]string, m.r)
	for i := 0; i < m.r; i++ {
		row := make([]string, m.c)
		for j := 0; j < m.c; j++ {
			row[j] = m.a[i*m.c+j].RatString()
		}
		rows[i] = row
	}
	return json.Marshal(rows)
}

func (m *Mat) UnmarshalJSON(b []byte) error {
	var rows [][]string
	if err := json.Unmarshal(b, &rows); err != nil {
		return err
	}
	parsed, err := Rats(rows)
	if err != nil {
		return err
	}
	*m = parsed
	return nil
}

// swapRows exchanges two rows. big.Rat assignment shares backing words, so
// the exchange copies through Set.
func swapRows(m Mat, i, j int) {
	if i == j || m.c == 0 {
		return
	}
	for c := 0; c < m.c; c++ {
		var tmp big.Rat
		tmp.Set(&m.a[i*m.c+c])
		m.a[i*m.c+c].Set(&m.a[j*m.c+c])
		m.a[j*m.c+c].Set(&tmp)
	}
}
