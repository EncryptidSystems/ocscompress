package ocs

import "testing"

func TestBilinearIdentity(t *testing.T) {
	p := must(t)(Rats([][]string{{"1/2", "1/2"}, {"1/2", "1/2"}}))
	s, err := Reynolds(p)
	mustOK(t, err)
	// m(x, y) = (x₀ y₀, 0).
	img := must(t)(Ints([][]int64{
		{1, 0, 0, 0},
		{0, 0, 0, 0},
	}))
	if err := BilinearIdentity(s, Bilinear{Image: img}); err != nil {
		t.Fatal(err)
	}
}

func TestTensorInduced(t *testing.T) {
	p := must(t)(Ints([][]int64{{1, 0}, {0, 0}}))
	s, err := Reynolds(p)
	mustOK(t, err)
	// A = P sends ker P into ker P and V into V.
	if err := TensorInduced(s, s, s, s, p, p); err != nil {
		t.Fatal(err)
	}
	if err := TensorCompress(s, s, p, p); err != nil {
		t.Fatal(err)
	}
}
