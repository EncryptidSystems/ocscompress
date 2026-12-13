// Command ocz compresses and decompresses files with package ocz: an
// adaptive model in a fixed memory budget, so nothing but the coded bits is
// stored and memory does not grow with the input.
//
//	ocz c [-mem MiB] [-block MiB] [-prime MiB | -dict FILE] [-j N] IN OUT
//	ocz d [-dict FILE] [-j N] IN OUT
//	ocz rel [IN]     Definition 3.1 on a relation spec (stdin if IN is omitted)
//	ocz dict [-size MiB] [-chunk KiB] OUT IN...
//	ocz pqc [c flags] IN.parquet OUT     Parquet rows, exactly, then c
//	ocz pqd [d flags] IN OUT.parquet     d, then the rows back into Parquet
//	ocz pqcmp A.parquet B.parquet        do two files hold the same rows?
//
// pqc and pqd keep every value of every row (package pqx), the schema, the
// key-value metadata, the row groups and the codec, but not the original
// file's bytes: a Parquet file is already compressed, and coding its rows
// instead of its pages is what makes it much smaller.
//
// -prime codes the first MiB of the input as a block whose end state starts
// every later block, at no extra cost. -dict starts every block from a
// dictionary instead, kept outside the stream: build one with ocz dict from
// a sample of the corpus and code each shard with it. The decoder needs the
// same dictionary; the stream records its hash.
//
// IN or OUT may be - for stdin or stdout. To pack a directory, stream a tar
// through it: tar cf - DIR | ocz c - DIR.tar.ocz. A failed d removes OUT.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/EncryptidSystems/ocscompress"
	"github.com/EncryptidSystems/ocscompress/ocz"
	"github.com/EncryptidSystems/ocscompress/pqx"
)

func main() {
	if err := run(os.Args[1:], os.Stderr); err != nil {
		msg := err.Error()
		if !strings.HasPrefix(msg, "ocz:") {
			msg = "ocz: " + msg
		}
		fmt.Fprintln(os.Stderr, msg)
		if errors.Is(err, flag.ErrHelp) || errors.Is(err, errUsage) {
			os.Exit(2)
		}
		os.Exit(1)
	}
}

var errUsage = errors.New("usage: ocz c|pqc [-mem MiB] [-block MiB] [-prime MiB | -dict FILE] [-j N] IN OUT | ocz d|pqd [-dict FILE] [-j N] IN OUT | ocz rel [IN] | ocz dict [-size MiB] [-chunk KiB] OUT IN... | ocz pqcmp A B")

func run(args []string, logw io.Writer) error {
	if len(args) < 1 {
		return errUsage
	}
	switch args[0] {
	case "dict":
		return dict(args[1:], logw)
	case "rel":
		return rel(args[1:], os.Stdin, os.Stdout)
	case "pqcmp":
		if len(args) != 3 {
			return errUsage
		}
		n, err := pqx.Compare(args[1], args[2])
		if err != nil {
			return err
		}
		fmt.Fprintf(logw, "same rows: %d\n", n)
		return nil
	case "c", "d", "pqc", "pqd":
	default:
		return errUsage
	}
	pq := args[0] == "pqc" || args[0] == "pqd"
	decoding := args[0] == "d" || args[0] == "pqd"
	def := ocz.DefaultOptions()
	fs := flag.NewFlagSet(args[0], flag.ContinueOnError)
	fs.SetOutput(logw)
	mem := fs.Int("mem", def.MemMiB, "context-table budget per worker, MiB (the decoder uses the same)")
	block := fs.Int("block", def.BlockSize>>20, "MiB per independently coded block: larger compresses better, smaller runs more workers")
	workers := fs.Int("j", 0, "blocks coded at once (0: cores, within 16 GiB)")
	prime := fs.Int("prime", 0, "MiB at the start of the input whose model state starts every later block (0: none)")
	dictPath := fs.String("dict", "", "dictionary whose model state starts every block (ocz dict makes one)")
	quiet := fs.Bool("q", false, "no summary line")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	if fs.NArg() != 2 {
		return errUsage
	}
	if decoding && (isSet(fs, "mem") || isSet(fs, "block") || isSet(fs, "prime")) {
		return errors.New("d reads -mem, -block and -prime from the stream")
	}
	var dictBytes []byte
	if *dictPath != "" {
		var err error
		if dictBytes, err = os.ReadFile(*dictPath); err != nil {
			return err
		}
	}
	in, out := fs.Arg(0), fs.Arg(1)
	if args[0] == "pqc" && in == "-" {
		return errors.New("pqc reads a Parquet file, not stdin")
	}
	var r io.Reader
	var closeIn func()
	var pqErr chan error
	var pqStats pqx.Stats
	if args[0] == "pqc" {
		pr, pw := io.Pipe()
		pqErr = make(chan error, 1)
		go func() {
			var err error
			pqStats, err = pqx.Encode(pw, in)
			pw.CloseWithError(err)
			pqErr <- err
		}()
		r, closeIn = pr, func() { pr.Close() }
	} else {
		var err error
		if r, closeIn, err = open(in); err != nil {
			return err
		}
	}
	defer closeIn()
	w, finish, err := create(out)
	if err != nil {
		return err
	}
	start := time.Now()
	var st ocz.Stats
	switch args[0] {
	case "c", "pqc":
		st, err = ocz.Compress(w, r, ocz.Options{MemMiB: *mem, BlockSize: *block << 20, Workers: *workers, PrimeSize: *prime << 20, Dict: dictBytes})
		if pqErr != nil {
			closeIn() // unblocks the Parquet reader if Compress stopped early
			if perr := <-pqErr; err == nil {
				err = perr
			}
		}
	case "d":
		st, err = ocz.Decompress(w, r, ocz.DecodeOptions{Workers: *workers, Dict: dictBytes})
	case "pqd":
		pr, pw := io.Pipe()
		done := make(chan error, 1)
		go func() {
			var err error
			pqStats, err = pqx.Decode(w, pr)
			pr.CloseWithError(err)
			done <- err
		}()
		st, err = ocz.Decompress(pw, r, ocz.DecodeOptions{Workers: *workers, Dict: dictBytes})
		pw.CloseWithError(err)
		if perr := <-done; err == nil {
			err = perr
		}
	}
	if err = finish(err); err != nil {
		return err
	}
	if pq && !*quiet {
		fmt.Fprintf(logw, "%d row groups  %d rows  %d values\n", pqStats.RowGroups, pqStats.Rows, pqStats.Values)
	}
	if !*quiet {
		el := time.Since(start).Seconds()
		bpb := 0.0
		if st.In > 0 {
			bpb = 8 * float64(st.Out) / float64(st.In)
		}
		fmt.Fprintf(logw, "%d raw  %d coded  %.4f bits/byte  %d blocks  %.1fs  %.2f MB/s raw\n", st.In, st.Out, bpb, st.Blocks, el, float64(st.In)/1e6/el)
	}
	return nil
}

func rel(args []string, in io.Reader, out io.Writer) error {
	if len(args) > 1 {
		return errUsage
	}
	var b []byte
	var err error
	if len(args) == 0 || args[0] == "-" {
		b, err = io.ReadAll(in)
	} else {
		b, err = os.ReadFile(args[0])
	}
	if err != nil {
		return err
	}
	var spec ocs.RelationSpec
	if err := json.Unmarshal(b, &spec); err != nil {
		return err
	}
	res, err := ocz.RunSpec(spec)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(out)
	enc.SetIndent("", "  ")
	return enc.Encode(res)
}

func dict(args []string, logw io.Writer) error {
	fs := flag.NewFlagSet("dict", flag.ContinueOnError)
	fs.SetOutput(logw)
	size := fs.Int("size", 64, "dictionary MiB")
	chunk := fs.Int("chunk", 256, "KiB per sampled chunk")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() < 2 {
		return errUsage
	}
	d, err := ocz.BuildDict(fs.Args()[1:], *size<<20, *chunk<<10)
	if err != nil {
		return err
	}
	if err := os.WriteFile(fs.Arg(0), d, 0o644); err != nil {
		return err
	}
	fmt.Fprintf(logw, "%d bytes from %d files\n", len(d), fs.NArg()-1)
	return nil
}

func isSet(fs *flag.FlagSet, name string) bool {
	set := false
	fs.Visit(func(f *flag.Flag) { set = set || f.Name == name })
	return set
}

func open(p string) (io.Reader, func(), error) {
	if p == "-" {
		return os.Stdin, func() {}, nil
	}
	f, err := os.Open(p)
	if err != nil {
		return nil, nil, err
	}
	return f, func() { f.Close() }, nil
}

// create opens OUT; finish closes it and removes it if the run failed.
func create(p string) (io.Writer, func(error) error, error) {
	if p == "-" {
		return os.Stdout, func(err error) error { return err }, nil
	}
	f, err := os.Create(p)
	if err != nil {
		return nil, nil, err
	}
	return f, func(err error) error {
		if cerr := f.Close(); err == nil {
			err = cerr
		}
		if err != nil {
			os.Remove(p)
		}
		return err
	}, nil
}
