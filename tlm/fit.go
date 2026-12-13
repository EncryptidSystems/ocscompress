package tlm

import (
	"fmt"
	"io"
	"math"
	"math/rand"
	"time"
)

// EvalLoss is the mean loss (nats per token) of p's model on held-out
// windows tok/tgt of p.T tokens, B windows per pass. Call p.Prepare first
// if the weights changed since p last quantized them.
func EvalLoss(p *Pass, tok, tgt []int32) float64 {
	B, T := p.B, p.T
	var sum float64
	var n int
	bt := make([]int32, B*T)
	bg := make([]int32, B*T)
	nw := len(tok) / T
	for w := 0; w < nw; w += B {
		for i := 0; i < B; i++ {
			src := w + i
			if src < nw {
				copy(bt[i*T:i*T+T], tok[src*T:src*T+T])
				copy(bg[i*T:i*T+T], tgt[src*T:src*T+T])
			} else {
				for j := i * T; j < i*T+T; j++ {
					bt[j], bg[j] = 0, -1
				}
			}
		}
		l, c := p.Step(bt, bg, nil, 1)
		sum += l
		n += c
	}
	return sum / float64(n)
}

// FitNGram writes the n-gram teacher g into m's weights: every step it draws
// o.Batch windows of t tokens at random places in sample and teaches each
// position (1−alpha) × the teacher's whole next-token distribution given
// the tokens before it (up to g.Order−1 of them) plus alpha on the token
// that really follows, by the soft-target cross-entropy, with the same
// ternary QAT and AdamW as training. A soft target carries what millions of
// sampled tokens would, so the model takes in the n-gram's statistics in
// far fewer steps than from raw text; the alpha share keeps it learning
// what the n-gram cannot see. Use t = the model's context: positions late
// in a long window are what held-out text scores.
//
// eval, when not nil, scores the model on real held-out text every
// o.EvalEvery steps (and before the first); keep is called with each new
// best, the --keep rule on the loss that matters.
func FitNGram(m *Model, g *NGram, sample []uint16, t int, alpha float32, o Opts, seed int64,
	eval func() float64, keep func(step int, val float64) error, log io.Writer) error {
	if g.V != m.Cfg.Vocab {
		return fmt.Errorf("tlm: n-gram vocabulary %d, model %d", g.V, m.Cfg.Vocab)
	}
	B := o.Batch
	p := NewPass(m, B, t)
	adam := NewAdam(len(m.W))
	grad := make([]float32, len(m.W))
	tok := make([]int32, B*t)
	next := make([]int32, B*t)
	w := make([]float32, B*t)
	for i := range w {
		w[i] = 1
	}
	rng := rand.New(rand.NewSource(seed))
	fill := func(i int, dst []float32) {
		b, j := i/t, i%t
		g.Prob(tok[b*t+max(0, j+2-g.Order):b*t+j+1], dst)
		if alpha > 0 {
			for k := range dst {
				dst[k] *= 1 - alpha
			}
			dst[next[i]] += alpha
		}
	}
	logf := func(format string, a ...any) {
		fmt.Fprintf(log, time.Now().Format("15:04:05 ")+format+"\n", a...)
	}
	best := math.Inf(1)
	check := func(step int) error {
		if eval == nil {
			return nil
		}
		v := eval()
		kept := ""
		if v < best {
			best = v
			kept = "  (kept)"
			if keep != nil {
				if err := keep(step, v); err != nil {
					return err
				}
			}
		}
		logf("eval step %d  val %.4f nats/token (real text, full context)  best %.4f%s", step, v, best, kept)
		return nil
	}
	if err := check(0); err != nil {
		return err
	}
	t0 := time.Now()
	var ceAcc, klAcc float64
	var nAcc int
	for step := 0; step < o.Steps; step++ {
		for b := 0; b < B; b++ {
			s := rng.Intn(len(sample) - t - 1)
			for j := 0; j < t; j++ {
				tok[b*t+j] = int32(sample[s+j])
				next[b*t+j] = int32(sample[s+j+1])
			}
		}
		clear(grad)
		ce, ent := p.StepSoft(tok, w, fill, grad, 1)
		gn := norm2(grad)
		if math.IsNaN(gn) || math.IsInf(gn, 0) || math.IsNaN(ce) {
			logf("step %d: non-finite loss or gradient, skipped", step+1)
			continue
		}
		if o.Clip > 0 && gn > o.Clip {
			scaleVec(grad, float32(o.Clip/gn))
		}
		adam.Update(m, grad, o.LRAt(step), o.WD)
		p.Prepare()
		ceAcc += ce
		klAcc += ce - ent
		nAcc++
		if (step+1)%o.LogEvery == 0 {
			el := time.Since(t0).Seconds()
			logf("step %d  ce %.4f  kl %.4f  lr %.3g  gnorm %.3f  %.1f s/step", step+1, ceAcc/float64(nAcc), klAcc/float64(nAcc), o.LRAt(step), gn, el/float64(step+1))
			ceAcc, klAcc, nAcc = 0, 0, 0
		}
		if (step+1)%o.EvalEvery == 0 || step+1 == o.Steps {
			if err := check(step + 1); err != nil {
				return err
			}
		}
	}
	return nil
}

// Interp sets dst's weights to base + λ(src − base): λ is lamEmb for the
// embedding (tied to the head) and lamBody for everything else. All three
// models must share a layout. λ in [0, 1] is a gated merge: 0 is base, 1 is
// src.
func Interp(dst, base, src *Model, lamEmb, lamBody float64) error {
	if len(dst.W) != len(base.W) || len(src.W) != len(base.W) {
		return fmt.Errorf("tlm: merging models of %d, %d and %d parameters", len(dst.W), len(base.W), len(src.W))
	}
	for i, t := range base.Tensors {
		if src.Tensors[i].Name != t.Name || src.Tensors[i].Size() != t.Size() {
			return fmt.Errorf("tlm: tensor %d is %s in one model, %s in the other", i, t.Name, src.Tensors[i].Name)
		}
		lam := float32(lamBody)
		if i == base.Emb {
			lam = float32(lamEmb)
		}
		d, b, s := dst.T(t), base.T(t), src.T(t)
		for j := range d {
			d[j] = b[j] + lam*(s[j]-b[j])
		}
	}
	return nil
}
