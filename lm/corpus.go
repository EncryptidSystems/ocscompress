package lm

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode/utf8"
)

const (
	// Boundary marks the start and the end of a document.
	Boundary = 256
	// V is the number of symbols: the 256 byte values and Boundary.
	V = 257
)

// Doc is one document's symbols: Boundary, its bytes, Boundary.
type Doc []uint16

// NewDoc wraps raw bytes in boundaries.
func NewDoc(raw []byte) Doc {
	d := make(Doc, len(raw)+2)
	d[0] = Boundary
	for i, b := range raw {
		d[i+1] = uint16(b)
	}
	d[len(d)-1] = Boundary
	return d
}

// Bytes is the document without its boundaries.
func (d Doc) Bytes() []byte {
	if len(d) < 2 {
		return nil
	}
	out := make([]byte, len(d)-2)
	for i := range out {
		out[i] = byte(d[i+1])
	}
	return out
}

// sym is d[t], with positions before the start read as Boundary.
func (d Doc) sym(t int) uint16 {
	if t < 0 {
		return Boundary
	}
	return d[t]
}

// Split names the three parts of a corpus.
type Split int

const (
	SplitTrain Split = iota
	SplitGate
	SplitTest
)

// SplitOf assigns a document by the FNV-1a hash of its bytes: 1 in 20 to
// Test, 1 in 20 to Gate, the rest to Train. The split depends only on the
// document, so adding documents never moves another, and exact duplicates
// always land together, never on both sides.
func SplitOf(raw []byte) Split {
	h := fnv.New64a()
	h.Write(raw)
	switch h.Sum64() % 20 {
	case 0:
		return SplitTest
	case 1:
		return SplitGate
	}
	return SplitTrain
}

// Corpus is a split set of documents.
type Corpus struct {
	Train, Gate, Test []Doc
}

// NewCorpus splits raw documents with SplitOf.
func NewCorpus(raws [][]byte) Corpus {
	var c Corpus
	for _, r := range raws {
		d := NewDoc(r)
		switch SplitOf(r) {
		case SplitTest:
			c.Test = append(c.Test, d)
		case SplitGate:
			c.Gate = append(c.Gate, d)
		default:
			c.Train = append(c.Train, d)
		}
	}
	return c
}

// LoadOptions controls LoadCorpus.
type LoadOptions struct {
	// SkipInvalid drops documents that are not valid JSON instead of failing.
	SkipInvalid bool
}

// LoadStats counts what LoadCorpus read.
type LoadStats struct {
	Files, Docs, Skipped int
}

// LoadCorpus reads documents from files and directories. A directory is
// walked for *.json, *.jsonl and *.parquet files, in lexical order. A
// .jsonl file holds one document per non-blank line, a .parquet file one
// document per row (see readParquet), and any other file is one document. Each
// document must be valid JSON, and is compacted: whitespace outside strings
// is removed, so the model spends nothing on formatting.
func LoadCorpus(paths []string, opt LoadOptions) ([][]byte, LoadStats, error) {
	var st LoadStats
	var files []string
	for _, p := range paths {
		info, err := os.Stat(p)
		if err != nil {
			return nil, st, err
		}
		if !info.IsDir() {
			files = append(files, p)
			continue
		}
		var found []string
		err = filepath.WalkDir(p, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() {
				return nil
			}
			switch strings.ToLower(filepath.Ext(path)) {
			case ".json", ".jsonl", ".parquet":
				found = append(found, path)
			}
			return nil
		})
		if err != nil {
			return nil, st, err
		}
		sort.Strings(found)
		files = append(files, found...)
	}
	var docs [][]byte
	add := func(where string, raw []byte) error {
		var buf bytes.Buffer
		err := json.Compact(&buf, raw)
		if err == nil && !utf8.Valid(raw) {
			err = fmt.Errorf("invalid UTF-8") // JSON text is UTF-8 (RFC 8259 §8.1)
		}
		if err != nil {
			if opt.SkipInvalid {
				st.Skipped++
				return nil
			}
			return fmt.Errorf("lm: %s: not valid JSON: %v", where, err)
		}
		docs = append(docs, buf.Bytes())
		st.Docs++
		return nil
	}
	for _, f := range files {
		st.Files++
		switch strings.ToLower(filepath.Ext(f)) {
		case ".jsonl":
			if err := readLines(f, add); err != nil {
				return nil, st, err
			}
			continue
		case ".parquet":
			err := readParquet(f, func(where string, raw []byte, encErr error) error {
				if encErr == nil {
					return add(where, raw)
				}
				if opt.SkipInvalid {
					st.Skipped++
					return nil
				}
				return fmt.Errorf("lm: %s: no JSON form: %v", where, encErr)
			})
			if err != nil {
				return nil, st, err
			}
			continue
		}
		raw, err := os.ReadFile(f)
		if err != nil {
			return nil, st, err
		}
		if err := add(f, raw); err != nil {
			return nil, st, err
		}
	}
	return docs, st, nil
}

func readLines(path string, add func(string, []byte) error) error {
	fh, err := os.Open(path)
	if err != nil {
		return err
	}
	defer fh.Close()
	r := bufio.NewReaderSize(fh, 1<<20)
	for line := 1; ; line++ {
		raw, err := r.ReadBytes('\n')
		if len(bytes.TrimSpace(raw)) > 0 {
			if aerr := add(fmt.Sprintf("%s:%d", path, line), raw); aerr != nil {
				return aerr
			}
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
	}
}
