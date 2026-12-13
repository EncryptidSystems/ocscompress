package nn

import (
	"fmt"
	"math/rand/v2"

	"github.com/EncryptidSystems/ocscompress/radix"
)

// RankNet reads a μ×μ key, padded to maxMu, and predicts its F₂ rank.
type RankNet struct {
	maxMu int
	mlp   *MLP
}

// NewRankNet builds the rank network. The input is the padded matrix and μ/maxMu.
func NewRankNet(maxMu, hidden int, rng *rand.Rand, lr, wd float64) (*RankNet, error) {
	if maxMu < 2 || hidden < 1 {
		return nil, fmt.Errorf("nn: rank net maxMu=%d hidden=%d", maxMu, hidden)
	}
	mlp, err := NewMLP([]int{maxMu*maxMu + 1, hidden, hidden, maxMu + 1}, rng, lr, wd)
	if err != nil {
		return nil, err
	}
	return &RankNet{maxMu: maxMu, mlp: mlp}, nil
}

// encodeKey writes entry 1 as +1 and entry 0 as −1, so the input is centred.
// Cells outside the μ×μ block are 0: padding is not a zero entry.
func encodeKey(maxMu, mu int, key uint64) []float64 {
	x := make([]float64, maxMu*maxMu+1)
	for i := 0; i < mu; i++ {
		for j := 0; j < mu; j++ {
			if (key>>uint(i*mu+j))&1 == 1 {
				x[i*maxMu+j] = 1
			} else {
				x[i*maxMu+j] = -1
			}
		}
	}
	x[maxMu*maxMu] = float64(mu) / float64(maxMu)
	return x
}

// Predict returns the predicted rank in 0..μ.
func (n *RankNet) Predict(mu int, key uint64) (int, error) {
	if mu < 1 || mu > n.maxMu {
		return 0, fmt.Errorf("nn: rank predict μ=%d", mu)
	}
	return n.mlp.PredictCE(encodeKey(n.maxMu, mu, key), mu+1)
}

// rankEx is one key, its exact rank, and its weight in the loss.
type rankEx struct {
	mu  int
	key uint64
	rk  int
	w   float64
}

// Fit takes one online step toward the exact rank of key.
func (n *RankNet) Fit(mu int, key uint64) (float64, error) {
	if mu < 1 || mu > n.maxMu {
		return 0, fmt.Errorf("nn: rank fit μ=%d", mu)
	}
	rk, err := radix.Rank(mu, key)
	if err != nil {
		return 0, err
	}
	sample := []rankEx{{mu, key, rk, 1}}
	n.mlp.clearGrad()
	sum, err := n.accumCE(sample)
	if err != nil {
		return 0, err
	}
	return n.mlp.descend(1, sum, func() (float64, error) {
		return n.lossCE(sample)
	})
}

// lossCE is the weighted cross-entropy Σ w·CE of samples.
func (n *RankNet) lossCE(samples []rankEx) (float64, error) {
	var sum float64
	for _, s := range samples {
		logits, err := n.mlp.Forward(encodeKey(n.maxMu, s.mu, s.key))
		if err != nil {
			return 0, err
		}
		nClass := s.mu + 1
		if s.rk < 0 || s.rk >= nClass || nClass > len(logits) {
			return 0, fmt.Errorf("nn: rank %d outside 0..%d", s.rk, nClass-1)
		}
		sum += s.w * crossEntropy(logits, nClass, s.rk)
	}
	return sum, nil
}

// accumCE adds the gradient of lossCE and returns lossCE.
func (n *RankNet) accumCE(samples []rankEx) (float64, error) {
	var sum float64
	for _, s := range samples {
		logits, err := n.mlp.Forward(encodeKey(n.maxMu, s.mu, s.key))
		if err != nil {
			return 0, err
		}
		nClass := s.mu + 1
		if s.rk < 0 || s.rk >= nClass || nClass > len(logits) {
			return 0, fmt.Errorf("nn: rank %d outside 0..%d", s.rk, nClass-1)
		}
		sum += s.w * crossEntropy(logits, nClass, s.rk)
		p := softmax(logits, nClass)
		dy := make([]float64, len(logits))
		for i := 0; i < nClass; i++ {
			dy[i] = s.w * p[i]
		}
		dy[s.rk] -= s.w
		if _, err := n.mlp.Backward(dy); err != nil {
			return 0, err
		}
	}
	return sum, nil
}

// KeysByRank lists every key of Mat_μ(F₂), grouped by rank.
// μ² must be small enough to enumerate, which the census already requires.
func KeysByRank(mu int) ([][]uint64, error) {
	p, err := radix.Census(mu)
	if err != nil {
		return nil, err
	}
	out := make([][]uint64, mu+1)
	for k := 0; k <= mu; k++ {
		out[k] = make([]uint64, 0, p.N[k])
	}
	total := uint64(1) << uint(mu*mu)
	for w := uint64(0); w < total; w++ {
		rk, err := radix.Rank(mu, w)
		if err != nil {
			return nil, err
		}
		out[rk] = append(out[rk], w)
	}
	return out, nil
}

// TrainRank fits a rank network to every key of Mat_μ(F₂) for μ in trainMu.
// The loss is class-balanced: each (μ, rank) class has the same total
// weight, shared evenly by its keys. The keys are enumerated, so the loss
// is exact and the same at every epoch, and each epoch is one full-batch
// step of it.
func TrainRank(trainMu []int, hidden, epochs int, seed int64, lr, wd float64, maxMu int) (*RankNet, error) {
	if epochs < 1 {
		return nil, fmt.Errorf("nn: rank epochs %d", epochs)
	}
	rng := rand.New(rand.NewPCG(uint64(seed), uint64(seed)^0x6a09e667f3bcc909))
	net, err := NewRankNet(maxMu, hidden, rng, lr, wd)
	if err != nil {
		return nil, err
	}
	var samples []rankEx
	classes := 0
	for _, mu := range trainMu {
		if mu > maxMu {
			return nil, fmt.Errorf("nn: train μ=%d above max %d", mu, maxMu)
		}
		bags, err := KeysByRank(mu)
		if err != nil {
			return nil, err
		}
		for k, bag := range bags {
			if len(bag) == 0 {
				continue
			}
			classes++
			w := 1 / float64(len(bag))
			for _, key := range bag {
				samples = append(samples, rankEx{mu, key, k, w})
			}
		}
	}
	if classes == 0 {
		return nil, fmt.Errorf("nn: no training keys")
	}
	for i := range samples {
		samples[i].w /= float64(classes)
	}
	for epoch := 0; epoch < epochs; epoch++ {
		net.mlp.clearGrad()
		sum, err := net.accumCE(samples)
		if err != nil {
			return nil, err
		}
		if _, err := net.mlp.descendWarm(true, 1, sum, func() (float64, error) {
			return net.lossCE(samples)
		}); err != nil {
			return nil, err
		}
	}
	return net, nil
}
