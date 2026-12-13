// Command ocslm trains, samples, and scores the gated byte-level language
// model of package lm on a corpus of JSON, JSONL and Parquet files.
//
//	ocslm train  -out model.gob [flags] PATH...
//	ocslm sample -model model.gob [-n 5] [-max 4096] [-temp 1] [-seed 1]
//	ocslm score  -model model.gob PATH...
//
// PATH is a file or a directory walked for *.json, *.jsonl and *.parquet
// (one document per row). train writes progress to stderr and its report
// as JSON to stdout.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/EncryptidSystems/ocscompress/lm"
)

var errUsage = errors.New("usage: ocslm train|sample|score [flags] (run a subcommand with -h for its flags)")

func main() {
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		if errors.Is(err, errUsage) || errors.Is(err, flag.ErrHelp) {
			os.Exit(2)
		}
		os.Exit(1)
	}
}

func run(args []string, out, errw io.Writer) error {
	if len(args) < 1 {
		return errUsage
	}
	switch args[0] {
	case "train":
		return train(args[1:], out, errw)
	case "sample":
		return sample(args[1:], out, errw)
	case "score":
		return score(args[1:], out, errw)
	}
	return errUsage
}

func train(args []string, out, errw io.Writer) error {
	def := lm.DefaultConfig()
	fs := flag.NewFlagSet("train", flag.ContinueOnError)
	fs.SetOutput(errw)
	dst := fs.String("out", "", "model file to write (required)")
	order := fs.Int("order", def.Order, "anchor n-gram order, 1..8")
	ctx := fs.Int("ctx", def.Ctx, "bytes the network reads")
	long := fs.String("long", joinInts(def.Long), "longer hashed context lengths, comma-separated and increasing; \"\" for none")
	minLong := fs.Int("min-long", def.MinLong, "occurrences a long or word context needs before it is used")
	words := fs.Int("words", def.Words, "word-context layers: the current word's bytes with up to this many words before it (0-2)")
	cont := fs.Bool("cont", def.Cont, "exact contexts below the longest use Kneser–Ney continuation counts")
	escFit := fs.Int("escape-fit", def.EscapeFit, "training positions the anchor's escape factors are fitted on (0: plain Witten–Bell)")
	dim := fs.Int("dim", def.Dim, "embedding width per byte")
	hidden := fs.Int("hidden", def.Hidden, "hidden width")
	keys := fs.Int("keys", def.KeyBuckets, "buckets the enclosing JSON key is hashed into")
	bound := fs.Float64("bound", def.Bound, "|δ| bound; no log-probability moves more than 2·λ·bound from the anchor")
	lr := fs.Float64("lr", def.LR, "first step size tried at every step")
	batch := fs.Int("batch", def.Batch, "positions per step")
	steps := fs.Int("steps", def.Steps, "training steps")
	eval := fs.Int("eval", def.EvalEvery, "steps between gate checkpoints")
	gateMax := fs.Int("gate-max", def.GateMax, "most gate positions cached (0 keeps all)")
	precond := fs.Bool("precond", def.Precond, "scale each gradient entry by its running RMS")
	seed := fs.Uint64("seed", def.Seed, "random seed")
	skip := fs.Bool("skip-invalid", false, "drop documents that are not valid JSON instead of failing")
	quiet := fs.Bool("q", false, "no progress lines")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *dst == "" || fs.NArg() == 0 {
		return fmt.Errorf("usage: ocslm train -out model.gob [flags] PATH...")
	}
	longs, err := parseInts(*long)
	if err != nil {
		return fmt.Errorf("-long: %v", err)
	}
	start := time.Now()
	raws, st, err := lm.LoadCorpus(fs.Args(), lm.LoadOptions{SkipInvalid: *skip})
	if err != nil {
		return err
	}
	c := lm.NewCorpus(raws)
	fmt.Fprintf(errw, "corpus  %d files  %d documents  %d skipped  train %d  gate %d  test %d\n",
		st.Files, st.Docs, st.Skipped, len(c.Train), len(c.Gate), len(c.Test))
	cfg := lm.Config{Order: *order, Long: longs, MinLong: *minLong, Words: *words, Cont: *cont, EscapeFit: *escFit, Ctx: *ctx, Dim: *dim, Hidden: *hidden, KeyBuckets: *keys, Bound: *bound, LR: *lr,
		Batch: *batch, Steps: *steps, EvalEvery: *eval, GateMax: *gateMax, Precond: *precond, Seed: *seed}
	if !*quiet {
		cfg.Log = func(s string) { fmt.Fprintf(errw, "%7.1fs  %s\n", time.Since(start).Seconds(), s) }
	}
	m, rep, err := lm.Train(c, cfg)
	if err != nil {
		return err
	}
	if err := m.SaveFile(*dst); err != nil {
		return err
	}
	enc := json.NewEncoder(out)
	enc.SetIndent("", "  ")
	return enc.Encode(struct {
		Config lm.Config
		lm.Report
		Load lm.LoadStats
	}{cfg, rep, st})
}

func joinInts(a []int) string {
	s := make([]string, len(a))
	for i, x := range a {
		s[i] = strconv.Itoa(x)
	}
	return strings.Join(s, ",")
}

func parseInts(s string) ([]int, error) {
	if strings.TrimSpace(s) == "" {
		return nil, nil
	}
	var out []int
	for _, f := range strings.Split(s, ",") {
		x, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil {
			return nil, err
		}
		out = append(out, x)
	}
	return out, nil
}

func sample(args []string, out, errw io.Writer) error {
	fs := flag.NewFlagSet("sample", flag.ContinueOnError)
	fs.SetOutput(errw)
	path := fs.String("model", "", "model file (required)")
	n := fs.Int("n", 5, "documents to generate")
	max := fs.Int("max", 4096, "most bytes per document")
	temp := fs.Float64("temp", 1, "temperature")
	seed := fs.Uint64("seed", 1, "random seed")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *path == "" || fs.NArg() != 0 || *n < 0 || *max < 1 {
		return fmt.Errorf("usage: ocslm sample -model model.gob [-n 5] [-max 4096] [-temp 1] [-seed 1]")
	}
	m, err := lm.LoadFile(*path)
	if err != nil {
		return err
	}
	docs, st := m.Sample(rand.New(rand.NewPCG(*seed, *seed^0x9e3779b97f4a7c15)), *n, *max, *temp)
	for _, d := range docs {
		if _, err := fmt.Fprintf(out, "%s\n", d); err != nil {
			return err
		}
	}
	fmt.Fprintf(errw, "%d documents  %d closed  %d valid JSON\n", st.N, st.Closed, st.ValidJSON)
	return nil
}

func score(args []string, out, errw io.Writer) error {
	fs := flag.NewFlagSet("score", flag.ContinueOnError)
	fs.SetOutput(errw)
	path := fs.String("model", "", "model file (required)")
	skip := fs.Bool("skip-invalid", false, "drop documents that are not valid JSON instead of failing")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *path == "" || fs.NArg() == 0 {
		return fmt.Errorf("usage: ocslm score -model model.gob PATH...")
	}
	m, err := lm.LoadFile(*path)
	if err != nil {
		return err
	}
	raws, st, err := lm.LoadCorpus(fs.Args(), lm.LoadOptions{SkipInvalid: *skip})
	if err != nil {
		return err
	}
	model, anchor, n, err := m.ScoreAll(raws)
	if err != nil {
		return err
	}
	res := struct {
		Documents, Symbols    int
		ModelBits, AnchorBits float64 // per symbol
		Lambda, ShiftBound    float64
		Load                  lm.LoadStats
	}{Documents: len(raws), Symbols: n, ModelBits: model, AnchorBits: anchor, Lambda: m.Lambda, ShiftBound: m.ShiftBound(), Load: st}
	enc := json.NewEncoder(out)
	enc.SetIndent("", "  ")
	return enc.Encode(res)
}
