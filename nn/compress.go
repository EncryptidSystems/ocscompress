package nn

import (
	"fmt"

	"github.com/EncryptidSystems/ocscompress"
	"github.com/EncryptidSystems/ocscompress/radix"
)

// SystemRatio is dim V / dim(Z/B) for a checked system.
func SystemRatio(s ocs.Checked) (float64, error) {
	obs, err := s.ObservableRank()
	if err != nil {
		return 0, err
	}
	if obs == 0 {
		return 0, fmt.Errorf("nn: observable dimension is 0")
	}
	return float64(s.Data.P.Rows()) / float64(obs), nil
}

// DiagonalProjection is diag(I_k, 0) on ℚⁿ.
func DiagonalProjection(n, k int) (ocs.Mat, error) {
	if n < 0 || k < 0 || k > n {
		return ocs.Mat{}, fmt.Errorf("nn: projection n=%d k=%d", n, k)
	}
	rows := make([][]int64, n)
	for i := 0; i < n; i++ {
		rows[i] = make([]int64, n)
		if i < k {
			rows[i][i] = 1
		}
	}
	return ocs.Ints(rows)
}

// Sandwich is the compression A ↦ P A P for the coordinate projection of rank k.
func Sandwich(a ocs.Mat, k int) (ocs.Mat, error) {
	p, err := DiagonalProjection(a.Rows(), k)
	if err != nil {
		return ocs.Mat{}, err
	}
	return mul3(p, a, p)
}

func mul3(a, b, c ocs.Mat) (ocs.Mat, error) {
	ab, err := ocs.Mul(a, b)
	if err != nil {
		return ocs.Mat{}, err
	}
	return ocs.Mul(ab, c)
}

// MatrixOfKey is the μ×μ 0-1 matrix of a multi-radix-heap key.
func MatrixOfKey(mu int, key uint64) (ocs.Mat, error) {
	if mu < 1 {
		return ocs.Mat{}, fmt.Errorf("nn: μ=%d", mu)
	}
	rows := make([][]int64, mu)
	for i := 0; i < mu; i++ {
		rows[i] = make([]int64, mu)
		for j := 0; j < mu; j++ {
			if (key>>uint(i*mu+j))&1 == 1 {
				rows[i][j] = 1
			}
		}
	}
	return ocs.Ints(rows)
}

// Compressed is the sandwich at the exact rank, scored by the ratio network.
type Compressed struct {
	Rank       int
	Ratio      float64
	Compressed ocs.Mat
}

// Compress runs the sandwich at the exact F₂ rank and scores it with the network.
func Compress(net *RatioNet, mu int, key uint64) (Compressed, error) {
	rk, err := radix.Rank(mu, key)
	if err != nil {
		return Compressed{}, err
	}
	a, err := MatrixOfKey(mu, key)
	if err != nil {
		return Compressed{}, err
	}
	if rk == 0 {
		z, err := Sandwich(a, 0)
		if err != nil {
			return Compressed{}, err
		}
		return Compressed{Rank: 0, Ratio: 0, Compressed: z}, nil
	}
	out, err := Sandwich(a, rk)
	if err != nil {
		return Compressed{}, err
	}
	ratio, err := net.Predict(mu, rk)
	if err != nil {
		return Compressed{}, err
	}
	return Compressed{Rank: rk, Ratio: ratio, Compressed: out}, nil
}
