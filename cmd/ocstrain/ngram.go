package main

import (
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/EncryptidSystems/ocscompress/tlm"
)

// readU16 reads n tokens of a uint16 shard from token offset off.
func readU16(path string, off, n int64) ([]uint16, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	raw := make([]byte, n*2)
	got, err := f.ReadAt(raw, off*2)
	if err != nil && err != io.EOF {
		return nil, err
	}
	out := make([]uint16, got/2)
	for i := range out {
		out[i] = binary.LittleEndian.Uint16(raw[2*i:])
	}
	return out, nil
}

// ngramSample reads about total tokens, an equal run from the middle of
// every shard, so the counts see the whole corpus's spread.
func ngramSample(dir string, total int64) ([]uint16, error) {
	files, err := filepath.Glob(filepath.Join(dir, "train-*.u16"))
	if err != nil {
		return nil, err
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("no train-*.u16 in %s", dir)
	}
	sort.Strings(files)
	per := total / int64(len(files))
	var out []uint16
	for _, f := range files {
		st, err := os.Stat(f)
		if err != nil {
			return nil, err
		}
		size := st.Size() / 2
		n := min(per, size)
		part, err := readU16(f, (size-n)/2, n)
		if err != nil {
			return nil, err
		}
		out = append(out, part...)
	}
	return out, nil
}

func openLog(dir, name string) (io.Writer, func(), error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, nil, err
	}
	lf, err := os.OpenFile(filepath.Join(dir, name), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, nil, err
	}
	return io.MultiWriter(os.Stderr, lf), func() { lf.Close() }, nil
}

// ngramCmd counts a token n-gram and writes it into a model's weights
// (tlm.FitNGram), keeping the version that scores best on real held-out
// text as DIR/ngram.safetensors.
func ngramCmd(args []string) error {
	fs := flag.NewFlagSet("ngram", flag.ExitOnError)
	data := fs.String("data", "D:/corpus/tok/fwe-ocs32k", "token shard directory")
	ntok := fs.Int64("tokens", 300_000_000, "tokens to count")
	order := fs.Int("order", 4, "n-gram order (2..4)")
	init := fs.String("init", "", "starting weights: a .ckpt or .safetensors (its layout is the model's)")
	out := fs.String("out", "", "output directory")
	t := fs.Int("t", 0, "window length of the fit (default: the model's context)")
	alpha := fs.Float64("alpha", 0.3, "share of each target on the real next token (the rest is the teacher's distribution)")
	evalWins := fs.Int("evalwins", 64, "held-out windows (full context) per evaluation")
	seed := fs.Int64("seed", 1, "window sampling seed")
	o := tlm.Opts{Batch: 4, Steps: 1500, Warmup: 50, Decay: 0.3, LR: 1e-3, MinLR: 0.1, WD: 0.1, Clip: 1, EvalEvery: 250, LogEvery: 10}
	fs.IntVar(&o.Batch, "batch", o.Batch, "windows per step")
	fs.IntVar(&o.Steps, "steps", o.Steps, "steps")
	fs.IntVar(&o.Warmup, "warmup", o.Warmup, "warmup steps")
	fs.Float64Var(&o.Decay, "decay", o.Decay, "fraction of steps in the final decay")
	fs.Float64Var(&o.LR, "lr", o.LR, "peak learning rate")
	fs.IntVar(&o.EvalEvery, "eval", o.EvalEvery, "steps between held-out evaluations")
	fs.IntVar(&o.LogEvery, "log", o.LogEvery, "steps between log lines")
	fs.Parse(args)
	if *out == "" || *init == "" {
		return errors.New("-init and -out are required")
	}
	logw, done, err := openLog(*out, "fit.log")
	if err != nil {
		return err
	}
	defer done()
	logf := func(format string, a ...any) {
		fmt.Fprintf(logw, time.Now().Format("15:04:05 ")+format+"\n", a...)
	}
	m, err := tlm.LoadWeights(*init)
	if err != nil {
		return err
	}
	describe(logw, m)
	t0 := time.Now()
	sample, err := ngramSample(*data, *ntok)
	if err != nil {
		return err
	}
	logf("read %dM tokens from %s in %.0f s", len(sample)/1e6, *data, time.Since(t0).Seconds())
	t0 = time.Now()
	g, err := tlm.CountNGram(sample, *order, m.Cfg.Vocab)
	if err != nil {
		return err
	}
	var dist []string
	for n := 2; n <= *order; n++ {
		dist = append(dist, fmt.Sprintf("%d-grams %dM (D %.3f)", n, g.Distinct(n)/1e6, g.D[n]))
	}
	logf("counted in %.0f s: %s", time.Since(t0).Seconds(), strings.Join(dist, ", "))
	valTok, valTgt, err := tlm.ReadVal(filepath.Join(*data, "val.u16"), m.Cfg.Ctx, *evalWins)
	if err != nil {
		return err
	}
	// The teacher's own held-out loss on the same text the model is scored on.
	vt := append(append([]int32{}, valTok...), valTgt[len(valTgt)-1])
	logf("teacher (order %d) held-out loss %.4f nats/token on %d tokens", *order, g.CrossEntropy(vt), len(vt)-1)
	ep := tlm.NewPass(m, 4, m.Cfg.Ctx)
	eval := func() float64 {
		ep.Prepare()
		return tlm.EvalLoss(ep, valTok, valTgt)
	}
	path := filepath.Join(*out, "ngram.safetensors")
	keep := func(step int, val float64) error {
		return tlm.SaveST(path, m, map[string]string{
			"source": "ocstrain ngram", "init": *init, "order": strconv.Itoa(*order),
			"sample_tokens": strconv.Itoa(len(sample)), "step": strconv.Itoa(step),
			"val": strconv.FormatFloat(val, 'f', 4, 64),
		})
	}
	if *t == 0 {
		*t = m.Cfg.Ctx
	}
	logf("fit: %d steps of %d windows × %d tokens, alpha %g, lr %g", o.Steps, o.Batch, *t, *alpha, o.LR)
	if err := tlm.FitNGram(m, g, sample, *t, float32(*alpha), o, *seed, eval, keep, logw); err != nil {
		return err
	}
	logf("wrote %s", path)
	return nil
}

// mergeCmd merges two models of one layout, base + λ(src − base), choosing λ
// in [0, 1] on held-out text (hodgemix's gate: never extrapolate, keep what
// scores best), and writes the merge as safetensors.
func mergeCmd(args []string) error {
	fs := flag.NewFlagSet("merge", flag.ExitOnError)
	basep := fs.String("base", "", "base weights (.ckpt or .safetensors)")
	srcp := fs.String("src", "", "contributor weights")
	data := fs.String("data", "D:/corpus/tok/fwe-ocs32k", "directory holding val.u16")
	out := fs.String("out", "", "output .safetensors")
	lams := fs.String("lams", "0,0.25,0.5,0.75,1", "λ values to score")
	evalWins := fs.Int("evalwins", 64, "held-out windows per score")
	fs.Parse(args)
	if *basep == "" || *srcp == "" || *out == "" {
		return errors.New("-base, -src and -out are required")
	}
	logw, done, err := openLog(filepath.Dir(*out), "merge.log")
	if err != nil {
		return err
	}
	defer done()
	logf := func(format string, a ...any) {
		fmt.Fprintf(logw, time.Now().Format("15:04:05 ")+format+"\n", a...)
	}
	base, err := tlm.LoadWeights(*basep)
	if err != nil {
		return err
	}
	src, err := tlm.LoadWeights(*srcp)
	if err != nil {
		return err
	}
	if base.Cfg != src.Cfg {
		return fmt.Errorf("layouts differ: %+v vs %+v", base.Cfg, src.Cfg)
	}
	dst, err := tlm.New(base.Cfg, 0)
	if err != nil {
		return err
	}
	valTok, valTgt, err := tlm.ReadVal(filepath.Join(*data, "val.u16"), base.Cfg.Ctx, *evalWins)
	if err != nil {
		return err
	}
	ep := tlm.NewPass(dst, 4, base.Cfg.Ctx)
	score := func(le, lb float64) (float64, error) {
		if err := tlm.Interp(dst, base, src, le, lb); err != nil {
			return 0, err
		}
		ep.Prepare()
		v := tlm.EvalLoss(ep, valTok, valTgt)
		logf("λ embedding %.3g, body %.3g: val %.4f", le, lb, v)
		return v, nil
	}
	bestV, bestE, bestB := 0.0, 0.0, 0.0
	first := true
	try := func(le, lb float64) error {
		v, err := score(le, lb)
		if err != nil {
			return err
		}
		if first || v < bestV {
			bestV, bestE, bestB, first = v, le, lb, false
		}
		return nil
	}
	logf("merge: base %s, src %s", *basep, *srcp)
	for _, s := range strings.Split(*lams, ",") {
		l, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
		if err != nil || l < 0 || l > 1 {
			return fmt.Errorf("bad λ %q (want 0..1)", s)
		}
		if err := try(l, l); err != nil {
			return err
		}
	}
	// Then the embedding on its own, a quarter step either side.
	b := bestB
	for _, le := range []float64{b - 0.25, b + 0.25} {
		if le >= 0 && le <= 1 {
			if err := try(le, b); err != nil {
				return err
			}
		}
	}
	if err := tlm.Interp(dst, base, src, bestE, bestB); err != nil {
		return err
	}
	if err := tlm.SaveST(*out, dst, map[string]string{
		"source": "ocstrain merge", "base": *basep, "src": *srcp,
		"lambda_embedding": strconv.FormatFloat(bestE, 'g', 4, 64),
		"lambda_body":      strconv.FormatFloat(bestB, 'g', 4, 64),
		"val":              strconv.FormatFloat(bestV, 'f', 4, 64),
	}); err != nil {
		return err
	}
	logf("kept λ embedding %.3g, body %.3g: val %.4f; wrote %s", bestE, bestB, bestV, *out)
	return nil
}
