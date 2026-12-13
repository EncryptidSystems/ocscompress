// Command ocstok trains the byte-level BPE tokenizer and turns a corpus into
// token shards for training.
//
//	ocstok train  [-vocab N] [-min N] -out tokenizer.json SPEC...
//	ocstok encode -tok tokenizer.json -out DIR [-shard M] [-val 1000] [-max M] SPEC...
//	ocstok stats  -tok tokenizer.json SPEC...
//
// SPEC is PATH[@COLUMN][=MIB]: a file, directory or glob of .parquet,
// .jsonl, .json or .txt files; COLUMN is a Parquet text column (default
// "text"); MIB caps the bytes taken from that spec, read from units spread
// evenly over its files (default: all of it).
//
// encode writes DIR/train-NNNNN.u16 (little-endian uint16 ids, at most
// -shard million tokens each) and DIR/val.u16, with <|endoftext|> after
// every document. A document goes to val when the FNV-1a hash of its bytes
// is 0 modulo -val. Output is in unit order whatever the number of workers,
// and -resume skips the units an earlier run finished (DIR/progress.json).
package main

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"hash/fnv"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/EncryptidSystems/ocscompress/textsrc"
	"github.com/EncryptidSystems/ocscompress/tok"
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	var err error
	switch os.Args[1] {
	case "train":
		err = train(os.Args[2:])
	case "encode":
		err = encode(os.Args[2:])
	case "stats":
		err = stats(os.Args[2:])
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "ocstok:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: ocstok train|encode|stats [flags] SPEC...  (SPEC = PATH[@COLUMN][=MIB])")
	os.Exit(2)
}

type spec struct {
	units  []textsrc.Unit
	column string
	limit  int64 // bytes; 0 = all
}

func parseSpecs(args []string) ([]spec, error) {
	if len(args) == 0 {
		return nil, errors.New("no SPEC")
	}
	var out []spec
	for _, a := range args {
		var s spec
		if i := strings.LastIndex(a, "="); i > 0 {
			mib, err := strconv.ParseFloat(a[i+1:], 64)
			if err != nil {
				return nil, fmt.Errorf("%s: bad MiB", a)
			}
			s.limit = int64(mib * (1 << 20))
			a = a[:i]
		}
		if i := strings.LastIndex(a, "@"); i > 0 {
			s.column = a[i+1:]
			a = a[:i]
		}
		files, err := textsrc.Expand([]string{a})
		if err != nil {
			return nil, err
		}
		for _, f := range files {
			us, err := textsrc.Units(f)
			if err != nil {
				return nil, err
			}
			s.units = append(s.units, us...)
		}
		if len(s.units) == 0 {
			return nil, fmt.Errorf("%s: no corpus files", a)
		}
		out = append(out, s)
	}
	return out, nil
}

// spread reorders units so that any prefix samples the whole spec evenly:
// unit i of n goes to position bitreverse-like order (golden-ratio stride).
func spread(us []textsrc.Unit) []textsrc.Unit {
	n := len(us)
	out := make([]textsrc.Unit, 0, n)
	used := make([]bool, n)
	step := int(float64(n)*0.6180339887) | 1
	for i, j := 0, 0; i < n; i++ {
		for used[j] {
			j = (j + 1) % n
		}
		used[j] = true
		out = append(out, us[j])
		j = (j + step) % n
	}
	return out
}

func train(args []string) error {
	fs := flag.NewFlagSet("train", flag.ExitOnError)
	vocab := fs.Int("vocab", 32768, "vocabulary size, specials included")
	minN := fs.Int64("min", 2, "drop pre-tokens seen fewer times")
	out := fs.String("out", "", "tokenizer.json to write")
	fs.Parse(args)
	if *out == "" {
		return errors.New("train: -out is required")
	}
	specs, err := parseSpecs(fs.Args())
	if err != nil {
		return err
	}
	t0 := time.Now()
	c := tok.NewCounter()
	var total atomic.Int64
	for _, s := range specs {
		us := s.units
		if s.limit > 0 {
			us = spread(us)
		}
		var taken atomic.Int64
		jobs := make(chan textsrc.Unit)
		var wg sync.WaitGroup
		var firstErr error
		var once sync.Once
		for w := 0; w < runtime.GOMAXPROCS(0); w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				l := c.Local()
				defer l.Flush()
				for u := range jobs {
					err := textsrc.Read(u, s.column, func(d []byte) error {
						if s.limit > 0 && taken.Load() >= s.limit {
							return textsrc.ErrStop
						}
						taken.Add(int64(len(d)))
						l.Add(d)
						return nil
					})
					if err != nil {
						once.Do(func() { firstErr = err })
					}
				}
			}()
		}
		for _, u := range us {
			if s.limit > 0 && taken.Load() >= s.limit {
				break
			}
			jobs <- u
		}
		close(jobs)
		wg.Wait()
		if firstErr != nil {
			return firstErr
		}
		total.Add(taken.Load())
		fmt.Fprintf(os.Stderr, "counted %s: %.1f MiB  (%v)\n", s.units[0].Path, float64(taken.Load())/(1<<20), time.Since(t0).Round(time.Second))
	}
	ws, ns := c.Words(*minN)
	fmt.Fprintf(os.Stderr, "%.1f MiB, %d distinct pre-tokens with count >= %d  (%v)\n", float64(total.Load())/(1<<20), len(ws), *minN, time.Since(t0).Round(time.Second))
	c = nil
	tk, err := tok.Train(ws, ns, *vocab, func(m int, last []byte, n int64) {
		if m%4000 == 0 {
			fmt.Fprintf(os.Stderr, "merge %d  %q x%d  (%v)\n", m, last, n, time.Since(t0).Round(time.Second))
		}
	})
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(*out), 0o755); err != nil {
		return err
	}
	if err := tk.Save(*out); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "wrote %s: %d ids (%d merges)  (%v)\n", *out, tk.Size(), len(tk.Merges), time.Since(t0).Round(time.Second))
	return nil
}

func stats(args []string) error {
	fs := flag.NewFlagSet("stats", flag.ExitOnError)
	tp := fs.String("tok", "", "tokenizer.json")
	fs.Parse(args)
	tk, err := tok.Load(*tp)
	if err != nil {
		return err
	}
	specs, err := parseSpecs(fs.Args())
	if err != nil {
		return err
	}
	for _, s := range specs {
		lim := s.limit
		if lim == 0 {
			lim = 64 << 20
		}
		enc := tk.NewEncoder(1 << 16)
		var nb, nt int64
		var ids []int32
		t0 := time.Now()
		for _, u := range spread(s.units) {
			if nb >= lim {
				break
			}
			err := textsrc.Read(u, s.column, func(d []byte) error {
				if nb >= lim {
					return textsrc.ErrStop
				}
				ids = enc.Append(ids[:0], d)
				nb += int64(len(d))
				nt += int64(len(ids))
				return nil
			})
			if err != nil {
				return err
			}
		}
		fmt.Printf("%s: %.1f MiB, %d tokens, %.3f bytes/token, %.1f MB/s on one core\n",
			s.units[0].Path, float64(nb)/(1<<20), nt, float64(nb)/float64(nt), float64(nb)/1e6/time.Since(t0).Seconds())
	}
	return nil
}

type progress struct {
	Units      []string `json:"units_done"`
	Shard      int      `json:"next_shard"`
	TrainTok   int64    `json:"train_tokens"`
	ValTok     int64    `json:"val_tokens"`
	Bytes      int64    `json:"bytes"`
	Tokenizer  string   `json:"tokenizer"`
	ShardLimit int64    `json:"shard_tokens"`
	ShardTok   int64    `json:"tokens_in_last_shard"`
}

func encode(args []string) error {
	fs := flag.NewFlagSet("encode", flag.ExitOnError)
	tp := fs.String("tok", "", "tokenizer.json")
	outDir := fs.String("out", "", "output directory")
	shardM := fs.Float64("shard", 256, "million tokens per train shard")
	valMod := fs.Uint64("val", 1000, "a document is held out when hash % val == 0")
	maxM := fs.Float64("max", 0, "stop after this many million train tokens (0 = all)")
	resume := fs.Bool("resume", false, "continue an earlier run in -out")
	fs.Parse(args)
	tk, err := tok.Load(*tp)
	if err != nil {
		return err
	}
	if tk.Size() > 65536 {
		return fmt.Errorf("vocabulary of %d does not fit uint16", tk.Size())
	}
	specs, err := parseSpecs(fs.Args())
	if err != nil {
		return err
	}
	if err := os.MkdirAll(*outDir, 0o755); err != nil {
		return err
	}
	progPath := filepath.Join(*outDir, "progress.json")
	prog := progress{Tokenizer: *tp, ShardLimit: int64(*shardM * 1e6)}
	done := map[string]bool{}
	if *resume {
		b, err := os.ReadFile(progPath)
		if err != nil {
			return err
		}
		if err := json.Unmarshal(b, &prog); err != nil {
			return err
		}
		for _, u := range prog.Units {
			done[u] = true
		}
		// Drop whatever was written after the last save.
		if err := os.Truncate(filepath.Join(*outDir, "val.u16"), prog.ValTok*2); err != nil {
			return err
		}
		if err := os.Truncate(filepath.Join(*outDir, fmt.Sprintf("train-%05d.u16", prog.Shard)), prog.ShardTok*2); err != nil {
			return err
		}
		for k := prog.Shard + 1; ; k++ {
			if os.Remove(filepath.Join(*outDir, fmt.Sprintf("train-%05d.u16", k))) != nil {
				break
			}
		}
	} else if _, err := os.Stat(progPath); err == nil {
		return fmt.Errorf("%s exists: pass -resume or use a new -out", progPath)
	}
	var units []struct {
		u   textsrc.Unit
		col string
	}
	for _, s := range specs {
		for _, u := range s.units {
			if !done[u.String()] {
				units = append(units, struct {
					u   textsrc.Unit
					col string
				}{u, s.column})
			}
		}
	}
	eot := tk.ID(tok.EOT)
	type result struct {
		train, val []uint16
		bytes      int64
		err        error
	}
	nw := runtime.GOMAXPROCS(0)
	results := make([]chan result, len(units))
	for i := range results {
		results[i] = make(chan result, 1)
	}
	var next atomic.Int64
	stop := make(chan struct{})
	var wg sync.WaitGroup
	sem := make(chan struct{}, 2*nw) // bounds results waiting to be written
	for w := 0; w < nw; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			enc := tk.NewEncoder(1 << 17)
			var ids []int32
			for {
				select {
				case sem <- struct{}{}:
				case <-stop:
					return
				}
				i := int(next.Add(1) - 1)
				if i >= len(units) {
					<-sem
					return
				}
				var r result
				r.err = textsrc.Read(units[i].u, units[i].col, func(d []byte) error {
					h := fnv.New64a()
					h.Write(d)
					ids = enc.Append(ids[:0], d)
					ids = append(ids, eot)
					dst := &r.train
					if h.Sum64()%*valMod == 0 {
						dst = &r.val
					}
					for _, id := range ids {
						*dst = append(*dst, uint16(id))
					}
					r.bytes += int64(len(d))
					return nil
				})
				results[i] <- r
			}
		}()
	}
	valF, err := os.OpenFile(filepath.Join(*outDir, "val.u16"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer valF.Close()
	var shardF *os.File
	var shardTok int64
	openShard := func() error {
		if shardF != nil {
			if err := shardF.Close(); err != nil {
				return err
			}
		}
		p := filepath.Join(*outDir, fmt.Sprintf("train-%05d.u16", prog.Shard))
		f, err := os.OpenFile(p, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return err
		}
		st, _ := f.Stat()
		shardTok = st.Size() / 2
		shardF = f
		return nil
	}
	if err := openShard(); err != nil {
		return err
	}
	save := func() error {
		if err := shardF.Sync(); err != nil {
			return err
		}
		if err := valF.Sync(); err != nil {
			return err
		}
		prog.ShardTok = shardTok
		b, _ := json.MarshalIndent(prog, "", " ")
		tmp := progPath + ".tmp"
		if err := os.WriteFile(tmp, b, 0o644); err != nil {
			return err
		}
		return os.Rename(tmp, progPath)
	}
	t0 := time.Now()
	var startTok = prog.TrainTok
	buf := make([]byte, 0, 1<<20)
	write := func(f *os.File, ids []uint16) error {
		buf = buf[:0]
		for _, id := range ids {
			buf = binary.LittleEndian.AppendUint16(buf, id)
		}
		_, err := f.Write(buf)
		return err
	}
	var werr error
	for i := range units {
		r := <-results[i]
		<-sem
		if r.err != nil {
			werr = r.err
			break
		}
		// Cut shards only at document boundaries (after an EOT).
		if shardTok > 0 && shardTok+int64(len(r.train)) > prog.ShardLimit {
			prog.Shard++
			if werr = openShard(); werr != nil {
				break
			}
		}
		if werr = write(shardF, r.train); werr != nil {
			break
		}
		if werr = write(valF, r.val); werr != nil {
			break
		}
		shardTok += int64(len(r.train))
		prog.TrainTok += int64(len(r.train))
		prog.ValTok += int64(len(r.val))
		prog.Bytes += r.bytes
		prog.Units = append(prog.Units, units[i].u.String())
		if i%50 == 0 || i == len(units)-1 {
			if werr = save(); werr != nil {
				break
			}
			el := time.Since(t0).Seconds()
			fmt.Fprintf(os.Stderr, "unit %d/%d  train %.1fM tok  val %.2fM  %.3f B/tok  %.2fM tok/s\n",
				i+1, len(units), float64(prog.TrainTok)/1e6, float64(prog.ValTok)/1e6,
				float64(prog.Bytes)/float64(prog.TrainTok+prog.ValTok), float64(prog.TrainTok-startTok)/1e6/el)
		}
		if *maxM > 0 && float64(prog.TrainTok) >= *maxM*1e6 {
			break
		}
	}
	close(stop) // results are buffered, so no worker blocks on a send
	if werr == nil {
		werr = save()
	}
	if err := shardF.Close(); err != nil && werr == nil {
		werr = err
	}
	fmt.Fprintf(os.Stderr, "train %d tokens, val %d tokens, in %v\n", prog.TrainTok, prog.ValTok, time.Since(t0).Round(time.Second))
	return werr
}
