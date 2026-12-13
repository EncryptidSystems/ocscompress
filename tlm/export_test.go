package tlm

import (
	"math/rand"
	"testing"
)

func TestPackTrits(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	rows, cols := 12, 7
	q := make([]int8, rows*cols)
	for i := range q {
		q[i] = int8(rng.Intn(3) - 1)
	}
	got := UnpackTrits(PackTrits(q, rows, cols), rows, cols)
	for i := range q {
		if got[i] != q[i] {
			t.Fatalf("[%d] = %d, want %d", i, got[i], q[i])
		}
	}
}

// TestTernaryMatchesForward: the exported codes × scale are the weights the
// training forward pass used.
func TestTernaryMatchesForward(t *testing.T) {
	m := tinyModel(t, true)
	p := NewPass(m, 1, 8)
	for i, tn := range m.Tensors {
		if !tn.Linear {
			continue
		}
		q, s := m.Ternary(i)
		for j, v := range m.Of(p.Wq, i) {
			if float32(q[j])*s != v {
				t.Fatalf("%s[%d]: %d×%g ≠ %g", tn.Name, j, q[j], s, v)
			}
		}
	}
}
