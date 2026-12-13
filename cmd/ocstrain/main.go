// Command ocstrain trains OcsCompress's ternary token LM (package tlm) on
// token shards made by ocstok encode, and samples from it.
//
//	ocstrain bench  [-preset m] [-batch 8] [-ctx 512]
//	ocstrain train  -data DIR -tok tokenizer.json -out DIR [-preset m] [flags]
//	ocstrain train  -out DIR -resume [flags to change]
//	ocstrain sample -ckpt FILE -tok tokenizer.json [-prompt TEXT] [-n 200] [-temp 0.8] [-topk 40]
//	ocstrain export -ckpt FILE -out DIR [-tok tokenizer.json]
//	ocstrain ngram  -init WEIGHTS -out DIR [-tokens 300000000] [-order 4] [flags]
//	ocstrain merge  -base WEIGHTS -src WEIGHTS -out FILE.safetensors [-lams 0,0.25,...]
//	ocstrain train  -init WEIGHTS -out DIR [flags]   (a new run from merged weights)
//
// ngram counts a token n-gram and writes it into a model's weights by
// soft-target fitting, keeping the best on real held-out text as
// DIR/ngram.safetensors. merge chooses base + λ(src − base), λ in [0, 1],
// on held-out text. WEIGHTS is a .ckpt or a .safetensors those write.
//
// export writes the packed-ternary "hodge" checkpoint hodgemix runs:
// DIR/model.safetensors, config.json, tokenizer files and model.yaml.
//
// train writes DIR/train.log, DIR/last.ckpt (every -save steps and on
// Ctrl-C) and DIR/best.ckpt (the lowest held-out loss so far: the --keep
// rule). Ctrl-C finishes the current step, saves and exits; -resume
// continues the exact data stream and optimizer state.
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"math/rand"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/EncryptidSystems/ocscompress/tlm"
	"github.com/EncryptidSystems/ocscompress/tok"
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	var err error
	switch os.Args[1] {
	case "bench":
		err = bench(os.Args[2:])
	case "train":
		err = train(os.Args[2:])
	case "sample":
		err = sample(os.Args[2:])
	case "export":
		err = export(os.Args[2:])
	case "ngram":
		err = ngramCmd(os.Args[2:])
	case "merge":
		err = mergeCmd(os.Args[2:])
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "ocstrain:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: ocstrain bench|train|sample|export|ngram|merge [flags]")
	os.Exit(2)
}

func preset(name string, vocab, ctx int) (tlm.Config, error) {
	c, ok := tlm.Presets[name]
	if !ok {
		var names []string
		for k := range tlm.Presets {
			names = append(names, k)
		}
		return c, fmt.Errorf("no preset %q (have %s)", name, strings.Join(names, ", "))
	}
	c.Vocab = vocab
	if ctx > 0 {
		c.Ctx = ctx
	}
	c.Quant = true
	return c, nil
}

func describe(w io.Writer, m *tlm.Model) {
	tern, fl := m.Counts()
	c := m.Cfg
	fmt.Fprintf(w, "model: d %d, %d layers, %d heads (%d kv), ffn %d, ctx %d, vocab %d, ternary %v, wedge %v\n", c.D, c.L, c.H, c.KVH, c.F, c.Ctx, c.Vocab, c.Quant, c.Wedge)
	fmt.Fprintf(w, "params: %.1fM ternary + %.1fM float (embedding/head, norms) = %.1fM; %.0f MFLOP per training token\n",
		float64(tern)/1e6, float64(fl)/1e6, float64(tern+fl)/1e6, m.FlopsPerToken()/1e6)
}

func bench(args []string) error {
	fs := flag.NewFlagSet("bench", flag.ExitOnError)
	pre := fs.String("preset", "m", "model size")
	b := fs.Int("batch", 8, "sequences per micro-batch")
	ctx := fs.Int("ctx", 0, "context (default: preset)")
	vocab := fs.Int("vocab", 32768, "vocabulary size")
	steps := fs.Int("steps", 3, "timed steps")
	fs.Parse(args)
	cfg, err := preset(*pre, *vocab, *ctx)
	if err != nil {
		return err
	}
	m, err := tlm.New(cfg, 1)
	if err != nil {
		return err
	}
	describe(os.Stdout, m)
	p := tlm.NewPass(m, *b, cfg.Ctx)
	rng := rand.New(rand.NewSource(1))
	n := *b * cfg.Ctx
	tokn, tgt := make([]int32, n), make([]int32, n)
	for i := range tokn {
		tokn[i], tgt[i] = int32(rng.Intn(cfg.Vocab)), int32(rng.Intn(cfg.Vocab))
	}
	grad := make([]float32, len(m.W))
	adam := tlm.NewAdam(len(m.W))
	p.Step(tokn, tgt, grad, 1) // warm up
	t0 := time.Now()
	for i := 0; i < *steps; i++ {
		p.Step(tokn, tgt, grad, 1)
		adam.Update(m, grad, 1e-3, 0.1)
		p.Prepare()
	}
	el := time.Since(t0).Seconds() / float64(*steps)
	tps := float64(n) / el
	fmt.Printf("%.2f s per micro-batch of %d tokens: %.0f tokens/s, %.1f GFLOP/s, %.1fM tokens/day, threads %d\n",
		el, n, tps, tps*m.FlopsPerToken()/1e9, tps*86400/1e6, runtime.GOMAXPROCS(0))
	return nil
}

func train(args []string) error {
	fs := flag.NewFlagSet("train", flag.ExitOnError)
	data := fs.String("data", "", "token shard directory (ocstok encode -out)")
	tokp := fs.String("tok", "", "tokenizer.json")
	out := fs.String("out", "", "run directory")
	pre := fs.String("preset", "m", "model size: "+presetNames())
	ctx := fs.Int("ctx", 0, "context length (default: preset)")
	seed := fs.Int64("seed", 1, "init and data-order seed")
	resume := fs.Bool("resume", false, "continue DIR/last.ckpt")
	initW := fs.String("init", "", "start a new run from these weights (.ckpt or .safetensors; fresh optimizer, their layout)")
	float := fs.Bool("float", false, "full-precision weights instead of ternary (for comparison runs)")
	wedge := fs.Bool("wedge", false, "hodgemix's residual gate: a sublayer write joins the residual only when it is positively aligned with it (as hodgemix's runtime computes)")
	d := tlm.DefaultOpts()
	fs.IntVar(&d.Batch, "batch", d.Batch, "sequences per micro-batch")
	fs.IntVar(&d.Accum, "accum", d.Accum, "micro-batches per step")
	fs.IntVar(&d.Steps, "steps", d.Steps, "planned steps (decay ends here; raise it on -resume to extend)")
	fs.IntVar(&d.Warmup, "warmup", d.Warmup, "warmup steps")
	fs.Float64Var(&d.Decay, "decay", d.Decay, "fraction of steps in the final decay")
	fs.Float64Var(&d.LR, "lr", d.LR, "peak learning rate")
	fs.Float64Var(&d.WD, "wd", d.WD, "weight decay")
	fs.IntVar(&d.EvalEvery, "eval", d.EvalEvery, "steps between evaluations")
	fs.IntVar(&d.EvalWins, "evalwins", d.EvalWins, "held-out windows per evaluation")
	fs.IntVar(&d.SaveEvery, "save", d.SaveEvery, "steps between checkpoints")
	fs.IntVar(&d.LogEvery, "log", d.LogEvery, "steps between log lines")
	fs.IntVar(&d.TeacherOrder, "teacher", 0, "n-gram teacher order (2..4; 0 = none): soft targets mixed with the real next token")
	fs.Int64Var(&d.TeacherTokens, "teacher-tokens", 300_000_000, "tokens the teacher counts")
	fs.Float64Var(&d.Alpha, "alpha", 0.3, "real-token share of the targets at the start of the teacher ramp")
	fs.IntVar(&d.TeacherRamp, "alpha-ramp", 4000, "steps over which the real-token share rises to 1 (plain training)")
	fs.Parse(args)
	if *out == "" {
		return errors.New("-out is required")
	}
	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	lf, err := os.OpenFile(filepath.Join(*out, "train.log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer lf.Close()
	logw := io.MultiWriter(os.Stderr, lf)
	tr := &tlm.Trainer{Dir: *out, Log: logw}
	if *resume {
		m, adam, st, err := tlm.Load(filepath.Join(*out, "last.ckpt"))
		if err != nil {
			return err
		}
		if adam == nil {
			return errors.New("last.ckpt holds no optimizer state")
		}
		// Flags given on the command line override the saved options.
		o := st.Opts
		if set["steps"] {
			o.Steps = d.Steps
		}
		if set["lr"] {
			o.LR = d.LR
		}
		if set["decay"] {
			o.Decay = d.Decay
		}
		if set["eval"] {
			o.EvalEvery = d.EvalEvery
		}
		if set["save"] {
			o.SaveEvery = d.SaveEvery
		}
		if set["log"] {
			o.LogEvery = d.LogEvery
		}
		if set["accum"] {
			o.Accum = d.Accum
		}
		if set["teacher"] {
			o.TeacherOrder, o.TeacherTokens, o.TeacherFrom = d.TeacherOrder, d.TeacherTokens, st.Step
		}
		if set["alpha"] {
			o.Alpha = d.Alpha
		}
		if set["alpha-ramp"] {
			o.TeacherRamp = d.TeacherRamp
		}
		st.Opts = o
		tr.M, tr.Adam, tr.St = m, adam, st
		if *data == "" {
			*data = st.DataDir
		}
		if *tokp == "" {
			*tokp = st.Tokenizer
		}
	} else {
		if *data == "" || *tokp == "" {
			return errors.New("-data and -tok are required")
		}
		tk, err := tok.Load(*tokp)
		if err != nil {
			return err
		}
		cfg, err := preset(*pre, tk.Size(), *ctx)
		if err != nil {
			return err
		}
		cfg.Quant = !*float
		cfg.Wedge = *wedge
		m, err := tlm.New(cfg, *seed)
		if err != nil {
			return err
		}
		if *initW != "" {
			if m, err = tlm.LoadWeights(*initW); err != nil {
				return err
			}
			if m.Cfg.Vocab != tk.Size() {
				return fmt.Errorf("%s has vocabulary %d, the tokenizer %d", *initW, m.Cfg.Vocab, tk.Size())
			}
			fmt.Fprintf(logw, "init: weights from %s\n", *initW)
		}
		tr.M, tr.Adam = m, tlm.NewAdam(len(m.W))
		tr.St = tlm.State{Opts: d, DataSeed: *seed, LRScale: 1, Tokenizer: *tokp}
		tr.St.DataDir = *data
	}
	if o := tr.St.Opts; o.TeacherOrder > 0 && o.AlphaAt(tr.St.Step) < 1 {
		t0 := time.Now()
		sample, err := ngramSample(*data, o.TeacherTokens)
		if err != nil {
			return err
		}
		g, err := tlm.CountNGram(sample, o.TeacherOrder, tr.M.Cfg.Vocab)
		if err != nil {
			return err
		}
		tr.Teacher = g
		fmt.Fprintf(logw, "teacher: order %d on %dM tokens (%.0f s); real-token share %.2f now, 1 at step %d\n",
			o.TeacherOrder, len(sample)/1e6, time.Since(t0).Seconds(), o.AlphaAt(tr.St.Step), o.TeacherFrom+o.TeacherRamp)
	}
	dd, err := tlm.OpenData(*data, tr.M.Cfg.Ctx, tr.St.DataSeed)
	if err != nil {
		return err
	}
	dd.Pos = tr.St.Data
	tr.Data = dd
	o := tr.St.Opts
	tr.Pass = tlm.NewPass(tr.M, o.Batch, tr.M.Cfg.Ctx)
	tr.Val.Tok, tr.Val.Tgt, err = tlm.ReadVal(filepath.Join(*data, "val.u16"), tr.M.Cfg.Ctx, o.EvalWins)
	if err != nil {
		return err
	}
	describe(logw, tr.M)
	perStep := o.Batch * o.Accum * tr.M.Cfg.Ctx
	fmt.Fprintf(logw, "data: %s, %.0fM tokens on disk; %d tokens per step; %d steps planned = %.0fM tokens; step %d now\n",
		*data, float64(dd.Tokens())/1e6, perStep, o.Steps, float64(perStep)*float64(o.Steps)/1e6, tr.St.Step)
	if tk, err := tok.Load(*tokp); err == nil {
		gp := tlm.NewPass(tr.M, 1, min(tr.M.Cfg.Ctx, 96))
		rng := rand.New(rand.NewSource(1))
		prompts := []string{"The history of the", "Photosynthesis is the process", "In mathematics, a prime number"}
		tr.Sample = func(step int) {
			copy(gp.Wq, tr.Pass.Wq)
			copy(gp.Scale, tr.Pass.Scale)
			pr := prompts[(step/o.EvalEvery)%len(prompts)]
			ids := tk.Encode(pr)
			outIDs := tlm.Generate(gp, ids, gp.T-len(ids), 0.8, 40, rng, tk.ID(tok.EOT))
			fmt.Fprintf(logw, "sample: %q\n", pr+string(tk.Decode(outIDs)))
		}
	}
	stop := make(chan struct{})
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt)
	go func() {
		<-sig
		fmt.Fprintln(logw, "interrupt: finishing this step, then saving")
		close(stop)
		<-sig
		os.Exit(130)
	}()
	tr.Stop = stop
	return tr.Run()
}

func presetNames() string {
	return "tiny, s, m, l, xl"
}

func sample(args []string) error {
	fs := flag.NewFlagSet("sample", flag.ExitOnError)
	ck := fs.String("ckpt", "", "checkpoint")
	tokp := fs.String("tok", "", "tokenizer.json (default: the run's)")
	prompt := fs.String("prompt", "The", "prompt text")
	n := fs.Int("n", 200, "tokens to generate")
	temp := fs.Float64("temp", 0.8, "temperature (0 = greedy)")
	topk := fs.Int("topk", 40, "sample from the top k")
	seed := fs.Int64("seed", time.Now().UnixNano(), "sampling seed")
	fs.Parse(args)
	var m *tlm.Model
	var st tlm.State
	var err error
	if strings.HasSuffix(*ck, ".safetensors") {
		m, err = tlm.LoadWeights(*ck)
		st.Tokenizer = "C:/Users/grego/OcsCompress/runs/tok/ocs32k.json"
	} else {
		m, _, st, err = tlm.Load(*ck)
	}
	if err != nil {
		return err
	}
	if *tokp == "" {
		*tokp = st.Tokenizer
	}
	tk, err := tok.Load(*tokp)
	if err != nil {
		return err
	}
	ids := tk.Encode(*prompt)
	T := min(m.Cfg.Ctx, len(ids)+*n)
	p := tlm.NewPass(m, 1, T)
	out := tlm.Generate(p, ids, *n, *temp, *topk, rand.New(rand.NewSource(*seed)), tk.ID(tok.EOT))
	fmt.Printf("[step %d, %.0fM tokens, best val %.4f @%d]\n%s%s\n", st.Step, float64(st.Tokens)/1e6, st.BestVal, st.BestStep, *prompt, tk.Decode(out))
	return nil
}

func export(args []string) error {
	fs := flag.NewFlagSet("export", flag.ExitOnError)
	ck := fs.String("ckpt", "", "checkpoint")
	out := fs.String("out", "", "output directory")
	tokp := fs.String("tok", "", "tokenizer.json (default: the run's)")
	fs.Parse(args)
	m, _, st, err := tlm.Load(*ck)
	if err != nil {
		return err
	}
	if *tokp == "" {
		*tokp = st.Tokenizer
	}
	tk, err := tok.Load(*tokp)
	if err != nil {
		return err
	}
	if !m.Cfg.Quant {
		return errors.New("a float (-float) run has no ternary weights to export")
	}
	if err := tlm.ExportHodge(m, *out, *tokp, int(tk.ID(tok.EOT))); err != nil {
		return err
	}
	fmt.Printf("wrote %s (step %d, best val %.4f @%d)\n", *out, st.Step, st.BestVal, st.BestStep)
	return nil
}
