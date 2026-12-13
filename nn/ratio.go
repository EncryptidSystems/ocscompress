package nn

import (
	"fmt"
	"math"
	"math/big"
	"math/rand/v2"

	"github.com/EncryptidSystems/ocscompress/radix"
)

// EqualityRatio is the profile ratio at rank 1, (2^μ−1)/2^{μ−1}.
func EqualityRatio(mu int) float64 {
	return (math.Exp2(float64(mu)) - 1) / math.Exp2(float64(mu-1))
}

// ProfileRatio is the census ratio r(μ, k) for k ≥ 1.
func ProfileRatio(p radix.Profile, k int) (float64, error) {
	mu := p.Mu
	if k < 1 || k > mu {
		return 0, fmt.Errorf("nn: rank %d outside 1..%d", k, mu)
	}
	if k >= len(p.K) || mu >= len(p.K) || k >= len(p.K[mu]) || k >= len(p.K[1]) {
		return 0, fmt.Errorf("nn: census has no K(%d,%d)", mu, k)
	}
	n1 := new(big.Int).SetUint64(p.N[1])
	nmu := new(big.Int).SetUint64(p.N[mu])
	num := new(big.Int).Mul(new(big.Int).Set(n1), new(big.Int).Sub(new(big.Int).Set(nmu), big.NewInt(p.K[mu][k])))
	den := new(big.Int).Mul(new(big.Int).Set(nmu), new(big.Int).Sub(new(big.Int).Set(n1), big.NewInt(p.K[1][k])))
	if den.Sign() == 0 {
		return 0, fmt.Errorf("nn: zero denominator at μ=%d k=%d", mu, k)
	}
	r := new(big.Rat).SetFrac(num, den)
	f, _ := r.Float64()
	return f, nil
}

// Anchor is the ratio with K_μ(k) set to 0: (1−2^{−μ})² / (1−2^{−k}).
//
// The census ratio factors exactly as
//
//	r(μ, k) = N₁(N_μ − K_μ(k)) / (N_μ(N₁ − K₁(k)))
//	        = Anchor(μ, k) · (1 − K_μ(k)/N_μ),
//
// because N₁ = (2^μ−1)² and N₁ − K₁(k) = 2^{2μ} − 2^{2μ−k}. Lemma 4.5 bounds
// the rest: |K_μ(k)|·(2^μ−1) ≤ N_μ, with equality at k = 1. So
// r = Anchor · (1 − e/(2^μ−1)) with e = K_μ(k)(2^μ−1)/N_μ in [−1, 1].
// TestAnchorIdentities checks all three facts on every census.
func Anchor(mu, k int) float64 {
	q := math.Exp2(float64(-mu))
	return (1 - q) * (1 - q) / (1 - math.Exp2(float64(-k)))
}

// residualBound is 1/(2^μ−1), the most the residual can move r relative to the anchor.
func residualBound(mu int) float64 {
	return 1 / (math.Exp2(float64(mu)) - 1)
}

// RatioNet maps (μ, k) to the profile ratio.
//
// It follows hodgemix's gated mix: a closed-form anchor, and a learned
// displacement that a certificate bounds. The anchor is Anchor(μ, k). The
// network outputs e = tanh(z) in (−1, 1), the residual of Lemma 4.5, and
// the ratio is Anchor · (1 − e/(2^μ−1)). Whatever the weights, a prediction
// stays inside the Lemma 4.5 band around the anchor, the band narrows like
// 2^{−μ}, and every k ≥ 2 falls strictly below the equality ratio
// (Theorem 4.4): r < (1−2^{−μ})/(1−2^{−k}) ≤ (4/3)(1−2^{−μ}) < 2(1−2^{−μ}).
// The k = 1 value is the equality ratio itself.
type RatioNet struct {
	mlp *MLP
}

// NewRatioNet builds the residual network. hidden is the hidden width.
// The output layer starts at zero, so an untrained network predicts the anchor.
func NewRatioNet(hidden int, rng *rand.Rand, lr, wd float64) (*RatioNet, error) {
	if hidden < 1 {
		return nil, fmt.Errorf("nn: hidden width %d", hidden)
	}
	mlp, err := NewMLP([]int{2, hidden, 1}, rng, lr, wd)
	if err != nil {
		return nil, err
	}
	last := len(mlp.w) - 1
	for i := range mlp.w[last] {
		mlp.w[last][i] = 0
	}
	for i := range mlp.b[last] {
		mlp.b[last][i] = 0
	}
	return &RatioNet{mlp: mlp}, nil
}

// residualFeatures is (t, 2^{1−μ}) with t = (k−1)/(μ−1). Every census count
// on Mat_μ(F₂) is a polynomial in powers of 2, as the equality ratio
// 2 − 2^{1−μ} is, so size enters through 2^{1−μ}, not 1/μ.
func residualFeatures(mu, k int) []float64 {
	return []float64{float64(k-1) / float64(mu-1), math.Exp2(float64(1 - mu))}
}

// residualTarget is the e of Lemma 4.5 that gives scale = r / equality ratio at (μ, k ≥ 2).
func residualTarget(mu, k int, scale float64) (float64, error) {
	r := scale * EqualityRatio(mu)
	e := (1 - r/Anchor(mu, k)) / residualBound(mu)
	if math.IsNaN(e) || math.Abs(e) > 1+1e-9 {
		return 0, fmt.Errorf("nn: scale %g at μ=%d k=%d is outside the Lemma 4.5 band (e=%g)", scale, mu, k, e)
	}
	return e, nil
}

// Predict returns the ratio at (μ, k).
func (n *RatioNet) Predict(mu, k int) (float64, error) {
	if mu < 2 || k < 1 || k > mu {
		return 0, fmt.Errorf("nn: ratio at μ=%d k=%d", mu, k)
	}
	if k == 1 {
		return EqualityRatio(mu), nil
	}
	z, err := n.mlp.Forward(residualFeatures(mu, k))
	if err != nil {
		return 0, err
	}
	return Anchor(mu, k) * (1 - math.Tanh(z[0])*residualBound(mu)), nil
}

// Fit takes one online step toward scale = r / equality ratio at (μ, k).
// The loss is ½(e − e*)² on the Lemma 4.5 residual. At k = 1 the scale is
// identically 1: the loss is ½(1 − scale)² and no step is taken. A scale
// outside the Lemma 4.5 band is refused, since no prediction can reach it.
func (n *RatioNet) Fit(mu, k int, scale float64) (float64, error) {
	if mu < 2 || k < 1 || k > mu {
		return 0, fmt.Errorf("nn: ratio at μ=%d k=%d", mu, k)
	}
	if k == 1 {
		d := 1 - scale
		return 0.5 * d * d, nil
	}
	target, err := residualTarget(mu, k, scale)
	if err != nil {
		return 0, err
	}
	ex := []residualEx{{residualFeatures(mu, k), target}}
	n.mlp.clearGrad()
	loss, err := n.accumResidual(ex)
	if err != nil {
		return 0, err
	}
	return n.mlp.descend(1, loss, func() (float64, error) {
		return n.residualLoss(ex)
	})
}

type residualEx struct {
	x []float64
	e float64
}

// residualLoss is Σ ½(tanh z − e*)² over ex.
func (n *RatioNet) residualLoss(ex []residualEx) (float64, error) {
	var sum float64
	for _, s := range ex {
		z, err := n.mlp.Forward(s.x)
		if err != nil {
			return 0, err
		}
		d := math.Tanh(z[0]) - s.e
		sum += 0.5 * d * d
	}
	return sum, nil
}

// accumResidual adds the gradient of residualLoss and returns residualLoss.
func (n *RatioNet) accumResidual(ex []residualEx) (float64, error) {
	var sum float64
	for _, s := range ex {
		z, err := n.mlp.Forward(s.x)
		if err != nil {
			return 0, err
		}
		th := math.Tanh(z[0])
		d := th - s.e
		sum += 0.5 * d * d
		if _, err := n.mlp.Backward([]float64{d * (1 - th*th)}); err != nil {
			return 0, err
		}
	}
	return sum, nil
}

// TrainRatio fits the residual on the censuses of trainMu.
// Each epoch is one full-batch step on the mean residual loss over k ≥ 2.
// The census values are the labels. They are not stored as a table.
func TrainRatio(trainMu []int, hidden, epochs int, seed int64, lr, wd float64) (*RatioNet, error) {
	if epochs < 1 {
		return nil, fmt.Errorf("nn: epochs %d", epochs)
	}
	rng := rand.New(rand.NewPCG(uint64(seed), uint64(seed)^0x9e3779b97f4a7c15))
	net, err := NewRatioNet(hidden, rng, lr, wd)
	if err != nil {
		return nil, err
	}
	var ex []residualEx
	for _, mu := range trainMu {
		p, err := radix.Census(mu)
		if err != nil {
			return nil, err
		}
		for k := 2; k <= mu; k++ {
			r, err := ProfileRatio(p, k)
			if err != nil {
				return nil, err
			}
			e, err := residualTarget(mu, k, r/EqualityRatio(mu))
			if err != nil {
				return nil, err
			}
			ex = append(ex, residualEx{residualFeatures(mu, k), e})
		}
	}
	if len(ex) == 0 {
		return net, nil
	}
	inv := 1 / float64(len(ex))
	for epoch := 0; epoch < epochs; epoch++ {
		net.mlp.clearGrad()
		sum, err := net.accumResidual(ex)
		if err != nil {
			return nil, err
		}
		if _, err := net.mlp.descendWarm(false, len(ex), sum, func() (float64, error) {
			l, err := net.residualLoss(ex)
			return l * inv, err
		}); err != nil {
			return nil, err
		}
	}
	return net, nil
}
