package tlm

import (
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"time"
)

// Opts are the training hyperparameters and run settings.
type Opts struct {
	Batch     int     `json:"batch"`      // sequences per micro-batch
	Accum     int     `json:"accum"`      // micro-batches per step
	Steps     int     `json:"steps"`      // planned steps (the decay ends here)
	Warmup    int     `json:"warmup"`     // linear warmup steps
	Decay     float64 `json:"decay"`      // fraction of Steps spent in the final linear decay (WSD)
	LR        float64 `json:"lr"`         // peak learning rate
	MinLR     float64 `json:"min_lr"`     // learning rate at the end of the decay, as a fraction of LR
	WD        float64 `json:"wd"`         // decoupled weight decay on projections
	Clip      float64 `json:"clip"`       // gradient norm clip
	Spike     float64 `json:"spike"`      // reject a step whose gradient norm exceeds Spike × its running mean
	EvalEvery int     `json:"eval_every"` // steps between held-out evaluations
	EvalWins  int     `json:"eval_wins"`  // held-out windows per evaluation
	SaveEvery int     `json:"save_every"` // steps between checkpoints of the latest state
	LogEvery  int     `json:"log_every"`
	// An n-gram teacher (tlm.NGram) mixed into the targets: each position
	// is taught (1−α) × the teacher's next-token distribution + α on the
	// real next token, α rising linearly from Alpha at step TeacherFrom to
	// 1 at TeacherFrom+TeacherRamp, after which training is plain. Order 0
	// is no teacher.
	TeacherOrder  int     `json:"teacher_order,omitempty"`
	TeacherTokens int64   `json:"teacher_tokens,omitempty"`
	Alpha         float64 `json:"teacher_alpha,omitempty"`
	TeacherFrom   int     `json:"teacher_from,omitempty"`
	TeacherRamp   int     `json:"teacher_ramp,omitempty"`
}

// AlphaAt is the real-token share of the targets at step (1: no teacher).
func (o Opts) AlphaAt(step int) float64 {
	if o.TeacherOrder == 0 {
		return 1
	}
	if o.TeacherRamp <= 0 {
		return o.Alpha
	}
	f := float64(step-o.TeacherFrom) / float64(o.TeacherRamp)
	return math.Min(1, math.Max(o.Alpha, o.Alpha+f*(1-o.Alpha)))
}

// DefaultOpts is a starting point for a CPU run.
func DefaultOpts() Opts {
	return Opts{Batch: 8, Accum: 2, Steps: 20000, Warmup: 300, Decay: 0.2, LR: 1.5e-3, MinLR: 0.1,
		WD: 0.1, Clip: 1, Spike: 6, EvalEvery: 250, EvalWins: 128, SaveEvery: 100, LogEvery: 10}
}

// LRAt is the warmup–stable–decay schedule.
func (o Opts) LRAt(step int) float64 {
	if step < o.Warmup {
		return o.LR * float64(step+1) / float64(o.Warmup)
	}
	ds := int(float64(o.Steps) * (1 - o.Decay))
	if step < ds || o.Decay <= 0 {
		return o.LR
	}
	f := math.Min(1, float64(step-ds)/float64(o.Steps-ds))
	return o.LR * (1 - f*(1-o.MinLR))
}

// Trainer is one run: model, optimizer, data and the held-out set.
type Trainer struct {
	M      *Model
	Adam   *Adam
	St     State
	Data   *Data
	Pass   *Pass
	Val    struct{ Tok, Tgt []int32 }
	Dir    string // checkpoints go here: last.ckpt, best.ckpt
	Log    io.Writer
	Sample func(step int) // optional, after each evaluation
	Stop   <-chan struct{}
	// Teacher is the n-gram of Opts.TeacherOrder (nil without one).
	Teacher *NGram
	grad    []float32
	ones    []float32
}

// Evaluate is the mean held-out loss (nats per token) over the val windows.
func (tr *Trainer) Evaluate() float64 {
	B, T := tr.Pass.B, tr.Pass.T
	var sum float64
	var n int
	tok := make([]int32, B*T)
	tgt := make([]int32, B*T)
	nw := len(tr.Val.Tok) / T
	for w := 0; w < nw; w += B {
		for i := 0; i < B; i++ {
			src := w + i
			if src < nw {
				copy(tok[i*T:i*T+T], tr.Val.Tok[src*T:src*T+T])
				copy(tgt[i*T:i*T+T], tr.Val.Tgt[src*T:src*T+T])
			} else {
				for j := i * T; j < i*T+T; j++ {
					tok[j], tgt[j] = 0, -1
				}
			}
		}
		l, c := tr.Pass.Step(tok, tgt, nil, 1)
		sum += l
		n += c
	}
	return sum / float64(n)
}

func (tr *Trainer) logf(format string, a ...any) {
	fmt.Fprintf(tr.Log, time.Now().Format("15:04:05 ")+format+"\n", a...)
}

// Run trains until St.Opts.Steps, or until Stop is closed (the current step
// finishes and the state is saved).
func (tr *Trainer) Run() error {
	o := tr.St.Opts
	B, T := tr.Pass.B, tr.Pass.T
	tok := make([]int32, B*T)
	tgt := make([]int32, B*T)
	if tr.grad == nil {
		tr.grad = make([]float32, len(tr.M.W))
	}
	if tr.St.LRScale == 0 {
		tr.St.LRScale = 1
	}
	save := func(name string) error {
		tr.St.Data = tr.Data.Pos
		return Save(filepath.Join(tr.Dir, name), tr.M, tr.Adam, tr.St)
	}
	snapW := make([]float32, len(tr.M.W))
	snapM := make([]float32, len(tr.M.W))
	snapV := make([]float32, len(tr.M.W))
	snapT, haveSnap, rejects := 0, false, 0
	t0 := time.Now()
	tok0 := tr.St.Tokens
	var lossAcc float64
	var lossN int
	for tr.St.Step < o.Steps {
		select {
		case <-tr.Stop:
			tr.logf("stopping at step %d", tr.St.Step)
			return save("last.ckpt")
		default:
		}
		// A file named STOP in the run directory stops the run cleanly.
		if stopFile := filepath.Join(tr.Dir, "STOP"); fileExists(stopFile) {
			os.Remove(stopFile)
			tr.logf("STOP file: stopping at step %d", tr.St.Step)
			return save("last.ckpt")
		}
		step := tr.St.Step
		lr := o.LRAt(step) * tr.St.LRScale
		clear(tr.grad)
		var loss float64
		var cnt int
		for a := 0; a < o.Accum; a++ {
			if err := tr.Data.Next(tok, tgt, B); err != nil {
				return err
			}
			if al := o.AlphaAt(step); tr.Teacher != nil && al < 1 {
				// Soft targets: the logged loss is the cross-entropy
				// against the mixed target, not the plain one.
				if tr.ones == nil {
					tr.ones = make([]float32, B*T)
					for i := range tr.ones {
						tr.ones[i] = 1
					}
				}
				g, a := tr.Teacher, float32(al)
				fill := func(i int, dst []float32) {
					b, j := i/T, i%T
					g.Prob(tok[b*T+max(0, j+2-g.Order):b*T+j+1], dst)
					for k := range dst {
						dst[k] *= 1 - a
					}
					dst[tgt[i]] += a
				}
				ce, _ := tr.Pass.StepSoft(tok, tr.ones, fill, tr.grad, float32(1/float64(o.Accum)))
				loss += ce * float64(B*T)
				cnt += B * T
			} else {
				l, c := tr.Pass.Step(tok, tgt, tr.grad, float32(1/float64(o.Accum)))
				loss += l
				cnt += c
			}
		}
		loss /= float64(cnt)
		gn := norm2(tr.grad)
		tr.St.Tokens += int64(B * T * o.Accum)
		// hodgemix's accept/halve rule: a step that would blow up is not
		// taken, and the step size is halved; it recovers as steps succeed.
		bad := math.IsNaN(loss) || math.IsInf(loss, 0) || math.IsNaN(gn) || math.IsInf(gn, 0)
		if !bad && step > o.Warmup && tr.St.GNormEMA > 0 && gn > o.Spike*tr.St.GNormEMA {
			bad = true
		}
		if bad {
			// The damage was done by the last update: undo it, halve.
			reverted := ""
			if haveSnap {
				copy(tr.M.W, snapW)
				copy(tr.Adam.M, snapM)
				copy(tr.Adam.V, snapV)
				tr.Adam.T = snapT
				tr.Pass.Prepare()
				haveSnap = false
				reverted = ", last update undone"
			}
			tr.St.LRScale /= 2
			rejects++
			tr.logf("step %d rejected: loss %.4f gnorm %.3g (mean %.3g)%s; lr scale %.3g", step, loss, gn, tr.St.GNormEMA, reverted, tr.St.LRScale)
			tr.St.Step++
			if rejects >= 8 {
				save("last.ckpt")
				return fmt.Errorf("tlm: %d rejected steps in a row at step %d", rejects, step)
			}
			continue
		}
		rejects = 0
		if tr.St.GNormEMA == 0 {
			tr.St.GNormEMA = gn
		} else {
			tr.St.GNormEMA = 0.98*tr.St.GNormEMA + 0.02*math.Min(gn, 3*tr.St.GNormEMA)
		}
		if o.Clip > 0 && gn > o.Clip {
			scaleVec(tr.grad, float32(o.Clip/gn))
		}
		copy(snapW, tr.M.W)
		copy(snapM, tr.Adam.M)
		copy(snapV, tr.Adam.V)
		snapT, haveSnap = tr.Adam.T, true
		tr.Adam.Update(tr.M, tr.grad, lr, o.WD)
		tr.Pass.Prepare()
		tr.St.LRScale = math.Min(1, tr.St.LRScale*1.05)
		tr.St.Step++
		lossAcc += loss
		lossN++
		if tr.St.Step%o.LogEvery == 0 {
			el := time.Since(t0).Seconds()
			tps := float64(tr.St.Tokens-tok0) / el
			al := ""
			if tr.Teacher != nil && o.AlphaAt(step) < 1 {
				al = fmt.Sprintf("  (soft, α %.2f)", o.AlphaAt(step))
			}
			tr.logf("step %d  tok %.1fM  loss %.4f%s  lr %.3g  gnorm %.3f  %.0f tok/s  %.1f GFLOP/s",
				tr.St.Step, float64(tr.St.Tokens)/1e6, lossAcc/float64(lossN), al, lr, gn, tps, tps*tr.M.FlopsPerToken()/1e9)
			lossAcc, lossN = 0, 0
		}
		if tr.St.Step%o.EvalEvery == 0 || tr.St.Step == o.Steps {
			v := tr.Evaluate()
			kept := ""
			if tr.St.BestVal == 0 || v < tr.St.BestVal {
				tr.St.BestVal, tr.St.BestStep = v, tr.St.Step
				if err := save("best.ckpt"); err != nil {
					return err
				}
				kept = "  (kept: best.ckpt)"
			}
			tr.logf("eval step %d  val %.4f nats/token  ppl %.1f  best %.4f @%d%s",
				tr.St.Step, v, math.Exp(v), tr.St.BestVal, tr.St.BestStep, kept)
			if tr.Sample != nil {
				tr.Sample(tr.St.Step)
			}
		}
		if tr.St.Step%o.SaveEvery == 0 {
			if err := save("last.ckpt"); err != nil {
				return err
			}
		}
	}
	return save("last.ckpt")
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

// Generate continues prompt by n tokens, sampling at temperature temp from
// the top k (temp 0 is greedy). p must have B = 1 and T ≥ len(prompt)+n.
func Generate(p *Pass, prompt []int32, n int, temp float64, k int, rng *rand.Rand, stop int32) []int32 {
	V := p.m.Cfg.Vocab
	seq := make([]int32, p.T)
	copy(seq, prompt)
	cur := len(prompt)
	logits := make([]float32, V)
	var out []int32
	for i := 0; i < n && cur < p.T; i++ {
		p.Logits(seq, cur-1, logits)
		next := pick(logits, temp, k, rng)
		out = append(out, next)
		if next == stop {
			break
		}
		seq[cur] = next
		cur++
	}
	return out
}

func pick(z []float32, temp float64, k int, rng *rand.Rand) int32 {
	best := 0
	for i, v := range z {
		if v > z[best] {
			best = i
		}
	}
	if temp <= 0 {
		return int32(best)
	}
	if k <= 0 || k > len(z) {
		k = len(z)
	}
	// Top k by partial selection.
	idx := make([]int, 0, k)
	for i := range z {
		if len(idx) < k {
			idx = append(idx, i)
			continue
		}
		mi := 0
		for j := range idx {
			if z[idx[j]] < z[idx[mi]] {
				mi = j
			}
		}
		if z[i] > z[idx[mi]] {
			idx[mi] = i
		}
	}
	ps := make([]float64, len(idx))
	var s float64
	for j, i := range idx {
		ps[j] = math.Exp(float64(z[i]-z[best]) / temp)
		s += ps[j]
	}
	r := rng.Float64() * s
	for j, i := range idx {
		r -= ps[j]
		if r <= 0 {
			return int32(i)
		}
	}
	return int32(idx[len(idx)-1])
}
