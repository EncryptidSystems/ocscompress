package nn

import (
	"fmt"
	"math"
	"math/rand/v2"
)

// MLP is a SiLU network with a linear output.
// A step is the step size times the mean gradient. It is kept only when the
// loss does not rise; otherwise the step is halved and tried again, as in
// hodgemix tftrain.Run. Online steps start at the learning rate. Full-batch
// training starts each step from twice the last size, so the size adapts.
// The network is not safe for concurrent use.
type MLP struct {
	in, out []int
	w, b    [][]float64
	gw, gb  [][]float64
	x, z    [][]float64
	bufA    []float64
	bufB    []float64
	lr, wd  float64
	step    float64
	vw, vb  [][]float64
	nv      int
	maxW    int
}

// NewMLP builds a network with the given layer widths.
// sizes lists the input width and every layer's output width.
func NewMLP(sizes []int, rng *rand.Rand, lr, wd float64) (*MLP, error) {
	if len(sizes) < 2 {
		return nil, fmt.Errorf("nn: mlp needs an input and an output width")
	}
	if lr <= 0 {
		return nil, fmt.Errorf("nn: learning rate must be positive")
	}
	m := &MLP{lr: lr, wd: wd, step: lr}
	for i := 0; i < len(sizes)-1; i++ {
		in, out := sizes[i], sizes[i+1]
		if in <= 0 || out <= 0 {
			return nil, fmt.Errorf("nn: bad width %d -> %d", in, out)
		}
		m.in = append(m.in, in)
		m.out = append(m.out, out)
		w := make([]float64, in*out)
		scale := math.Sqrt(2 / float64(in))
		for j := range w {
			w[j] = (rng.Float64()*2 - 1) * scale
		}
		m.w = append(m.w, w)
		m.b = append(m.b, make([]float64, out))
		m.gw = append(m.gw, make([]float64, len(w)))
		m.gb = append(m.gb, make([]float64, out))
		m.z = append(m.z, make([]float64, out))
		if in > m.maxW {
			m.maxW = in
		}
		if out > m.maxW {
			m.maxW = out
		}
	}
	m.x = make([][]float64, len(m.w)+1)
	m.x[0] = make([]float64, m.in[0])
	for i := range m.w {
		m.x[i+1] = make([]float64, m.out[i])
	}
	m.bufA = make([]float64, m.maxW)
	m.bufB = make([]float64, m.maxW)
	return m, nil
}

// Forward runs the network. The returned slice is reused on the next call.
func (m *MLP) Forward(in []float64) ([]float64, error) {
	if len(in) != m.in[0] {
		return nil, fmt.Errorf("nn: input width %d, want %d", len(in), m.in[0])
	}
	copy(m.x[0], in)
	n := len(m.w)
	for l := 0; l < n; l++ {
		x := m.x[l]
		z := m.z[l]
		y := m.x[l+1]
		W := m.w[l]
		in, out := m.in[l], m.out[l]
		last := l == n-1
		for i := 0; i < out; i++ {
			s := m.b[l][i]
			base := i * in
			for j := 0; j < in; j++ {
				s += W[base+j] * x[j]
			}
			z[i] = s
			if last {
				y[i] = s
			} else {
				y[i] = silu(s)
			}
		}
	}
	return m.x[n], nil
}

// Backward accumulates gradients of the output activation into the parameters.
// It returns the gradient with respect to the input. That slice is reused
// on the next Backward or Forward call.
func (m *MLP) Backward(dY []float64) ([]float64, error) {
	n := len(m.w)
	if len(dY) != m.out[n-1] {
		return nil, fmt.Errorf("nn: output grad width %d, want %d", len(dY), m.out[n-1])
	}
	cur := m.bufA
	for i := range cur {
		cur[i] = 0
	}
	copy(cur, dY)
	for l := n - 1; l >= 0; l-- {
		out, in := m.out[l], m.in[l]
		dz := m.bufB
		if l == n-1 {
			copy(dz[:out], cur[:out])
		} else {
			for i := 0; i < out; i++ {
				dz[i] = cur[i] * siluD(m.z[l][i])
			}
		}
		W := m.w[l]
		gw := m.gw[l]
		gb := m.gb[l]
		x := m.x[l]
		for i := 0; i < out; i++ {
			gb[i] += dz[i]
			base := i * in
			dzi := dz[i]
			for j := 0; j < in; j++ {
				gw[base+j] += dzi * x[j]
			}
		}
		for j := 0; j < in; j++ {
			s := 0.0
			for i := 0; i < out; i++ {
				s += W[i*in+j] * dz[i]
			}
			cur[j] = s
		}
		for j := in; j < len(cur); j++ {
			cur[j] = 0
		}
	}
	return cur[:m.in[0]], nil
}

// descend is an online step on a loss that may differ from the last call's.
// It starts from the base learning rate, as hodgemix tftrain.Run does.
func (m *MLP) descend(n int, dataSum float64, meanData func() (float64, error)) (float64, error) {
	loss, _, err := m.search(m.lr, false, n, dataSum, meanData)
	return loss, err
}

// descendWarm is a full-batch step on a loss that is the same on every call.
// It starts from twice the last size it tried, capped at maxStep times the
// base learning rate, so the size grows while steps land and falls when
// they do not. Calls on different losses must use descend: a size that
// suits one loss can overshoot another, and the line search sees only the
// loss it is given.
//
// With precond set, the direction is the gradient divided by the running
// RMS of each parameter's gradient. That is a positive diagonal scaling, so
// it is still a descent direction and the line search still applies. It
// speeds up an ill-conditioned fit, but it gives up plain gradient descent's
// bias toward small, smooth solutions, which a fit on a few points relies
// on to extrapolate.
func (m *MLP) descendWarm(precond bool, n int, dataSum float64, meanData func() (float64, error)) (float64, error) {
	loss, lr, err := m.search(math.Min(2*m.step, maxStep*m.lr), precond, n, dataSum, meanData)
	if err == nil {
		m.step = lr
	}
	return loss, err
}

// search takes one step along the mean of n accumulated sample gradients,
// RMS-scaled when precond is set. dataSum is the sum of those sample losses.
// The step is kept only when the mean loss does not rise. A rejected step is
// halved, at most eight times, and then the weights are left where they
// were. It returns the loss and the last size tried.
func (m *MLP) search(lr float64, precond bool, n int, dataSum float64, meanData func() (float64, error)) (float64, float64, error) {
	if n < 1 {
		m.clearGrad()
		return 0, lr, nil
	}
	inv := 1 / float64(n)
	if n > 1 {
		for l := range m.gw {
			for i := range m.gw[l] {
				m.gw[l][i] *= inv
			}
			for i := range m.gb[l] {
				m.gb[l][i] *= inv
			}
		}
	}
	for l := range m.w {
		for i := range m.gw[l] {
			m.gw[l][i] += m.wd * m.w[l][i]
		}
	}
	if precond {
		m.precondition()
	}
	savedW := cloneRows(m.w)
	savedB := cloneRows(m.b)
	loss0 := dataSum*inv + m.l2()
	for try := 0; try < 8; try++ {
		for l := range m.w {
			for i := range m.w[l] {
				m.w[l][i] = savedW[l][i] - lr*m.gw[l][i]
			}
			for i := range m.b[l] {
				m.b[l][i] = savedB[l][i] - lr*m.gb[l][i]
			}
		}
		data, err := meanData()
		if err != nil {
			copyInto(m.w, savedW)
			copyInto(m.b, savedB)
			m.clearGrad()
			return 0, lr, err
		}
		if data+m.l2() <= loss0+1e-12 {
			m.clearGrad()
			return data + m.l2(), lr, nil
		}
		lr *= 0.5
	}
	copyInto(m.w, savedW)
	copyInto(m.b, savedB)
	m.clearGrad()
	return loss0, lr, nil
}

// precondition divides each gradient entry by the bias-corrected running RMS
// of that entry, decay 0.999, the second moment of Adam without momentum.
func (m *MLP) precondition() {
	const beta, eps = 0.999, 1e-8
	if m.vw == nil {
		m.vw = make([][]float64, len(m.w))
		m.vb = make([][]float64, len(m.b))
		for l := range m.w {
			m.vw[l] = make([]float64, len(m.w[l]))
			m.vb[l] = make([]float64, len(m.b[l]))
		}
	}
	m.nv++
	corr := 1 - math.Pow(beta, float64(m.nv))
	for l := range m.w {
		for i, g := range m.gw[l] {
			m.vw[l][i] = beta*m.vw[l][i] + (1-beta)*g*g
			m.gw[l][i] = g / (math.Sqrt(m.vw[l][i]/corr) + eps)
		}
		for i, g := range m.gb[l] {
			m.vb[l][i] = beta*m.vb[l][i] + (1-beta)*g*g
			m.gb[l][i] = g / (math.Sqrt(m.vb[l][i]/corr) + eps)
		}
	}
}

// maxStep bounds the step size as a multiple of the base learning rate.
const maxStep = 1e4

func (m *MLP) l2() float64 {
	if m.wd == 0 {
		return 0
	}
	var s float64
	for _, row := range m.w {
		for _, v := range row {
			s += v * v
		}
	}
	return 0.5 * m.wd * s
}

func (m *MLP) clearGrad() {
	for l := range m.gw {
		for i := range m.gw[l] {
			m.gw[l][i] = 0
		}
		for i := range m.gb[l] {
			m.gb[l][i] = 0
		}
	}
}

func silu(z float64) float64 {
	if z > 20 {
		return z
	}
	if z < -20 {
		return z * math.Exp(z)
	}
	return z / (1 + math.Exp(-z))
}

func siluD(z float64) float64 {
	var s float64
	if z >= 0 {
		e := math.Exp(-z)
		s = 1 / (1 + e)
	} else {
		e := math.Exp(z)
		s = e / (1 + e)
	}
	return s * (1 + z*(1-s))
}

func cloneRows(a [][]float64) [][]float64 {
	out := make([][]float64, len(a))
	for i := range a {
		out[i] = append([]float64(nil), a[i]...)
	}
	return out
}

func copyInto(dst, src [][]float64) {
	for i := range dst {
		copy(dst[i], src[i])
	}
}

// FitMSE takes one step on the squared error.
func (m *MLP) FitMSE(in, target []float64) (float64, error) {
	m.clearGrad()
	y, err := m.Forward(in)
	if err != nil {
		return 0, err
	}
	if len(target) != len(y) {
		return 0, fmt.Errorf("nn: target width %d, want %d", len(target), len(y))
	}
	dy := make([]float64, len(y))
	loss := 0.0
	for i := range y {
		e := y[i] - target[i]
		dy[i] = e
		loss += 0.5 * e * e
	}
	if _, err := m.Backward(dy); err != nil {
		return 0, err
	}
	return m.descend(1, loss, func() (float64, error) {
		y, err := m.Forward(in)
		if err != nil {
			return 0, err
		}
		s := 0.0
		for i := range y {
			e := y[i] - target[i]
			s += 0.5 * e * e
		}
		return s, nil
	})
}

// FitCE takes one step on the softmax cross-entropy.
// Classes at index >= nClass are masked out of the softmax.
func (m *MLP) FitCE(in []float64, class, nClass int) (float64, error) {
	m.clearGrad()
	logits, err := m.Forward(in)
	if err != nil {
		return 0, err
	}
	if class < 0 || class >= nClass || nClass > len(logits) {
		return 0, fmt.Errorf("nn: class %d outside 0..%d", class, nClass)
	}
	p := softmax(logits, nClass)
	dy := make([]float64, len(logits))
	for i := 0; i < nClass; i++ {
		dy[i] = p[i]
	}
	dy[class] -= 1
	if _, err := m.Backward(dy); err != nil {
		return 0, err
	}
	loss := crossEntropy(logits, nClass, class)
	return m.descend(1, loss, func() (float64, error) {
		z, err := m.Forward(in)
		if err != nil {
			return 0, err
		}
		return crossEntropy(z, nClass, class), nil
	})
}

// PredictCE returns the class in 0..nClass-1 with the largest logit.
func (m *MLP) PredictCE(in []float64, nClass int) (int, error) {
	logits, err := m.Forward(in)
	if err != nil {
		return 0, err
	}
	if nClass <= 0 || nClass > len(logits) {
		return 0, fmt.Errorf("nn: class count %d", nClass)
	}
	best, bi := logits[0], 0
	for i := 1; i < nClass; i++ {
		if logits[i] > best {
			best, bi = logits[i], i
		}
	}
	return bi, nil
}

// crossEntropy is −log softmax(z[:n])[class], computed as logsumexp − z[class].
// It is exact where the probability underflows, so the line search sees a
// step that makes a confident mistake worse.
func crossEntropy(z []float64, n, class int) float64 {
	max := z[0]
	for i := 1; i < n; i++ {
		if z[i] > max {
			max = z[i]
		}
	}
	sum := 0.0
	for i := 0; i < n; i++ {
		sum += math.Exp(z[i] - max)
	}
	return max + math.Log(sum) - z[class]
}

func softmax(z []float64, n int) []float64 {
	max := z[0]
	for i := 1; i < n; i++ {
		if z[i] > max {
			max = z[i]
		}
	}
	p := make([]float64, n)
	sum := 0.0
	for i := 0; i < n; i++ {
		p[i] = math.Exp(z[i] - max)
		sum += p[i]
	}
	for i := range p {
		p[i] /= sum
	}
	return p
}
