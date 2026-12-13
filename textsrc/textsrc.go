// Package textsrc streams documents out of corpus files without holding a
// file in memory: the text column of a Parquet file (FineWeb, FineWeb-Edu,
// Cosmopedia, ...), the lines of a JSONL file, or a plain text file as one
// document. A Parquet file is read one row group at a time, so callers can
// spread row groups over workers; memory is one row group's column pages.
package textsrc

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/parquet-go/parquet-go"
)

// Unit is one independently readable piece of the corpus: a row group of a
// Parquet file, or a whole JSONL or text file (RowGroup -1).
type Unit struct {
	Path     string
	RowGroup int
	Rows     int64
}

func (u Unit) String() string {
	if u.RowGroup < 0 {
		return u.Path
	}
	return fmt.Sprintf("%s#rg%d", u.Path, u.RowGroup)
}

// Expand turns paths (files, directories or globs) into the sorted list of
// corpus files under them: *.parquet, *.jsonl, *.json, *.txt.
func Expand(paths []string) ([]string, error) {
	var out []string
	seen := map[string]bool{}
	add := func(p string) {
		switch strings.ToLower(filepath.Ext(p)) {
		case ".parquet", ".jsonl", ".json", ".txt":
			if !seen[p] {
				seen[p] = true
				out = append(out, p)
			}
		}
	}
	for _, p := range paths {
		ms, err := filepath.Glob(p)
		if err != nil {
			return nil, err
		}
		if len(ms) == 0 {
			return nil, fmt.Errorf("textsrc: %s: no such file", p)
		}
		for _, m := range ms {
			st, err := os.Stat(m)
			if err != nil {
				return nil, err
			}
			if !st.IsDir() {
				add(m)
				continue
			}
			err = filepath.WalkDir(m, func(q string, d os.DirEntry, err error) error {
				if err != nil {
					return err
				}
				if d.IsDir() && strings.HasPrefix(d.Name(), ".") && q != m {
					return filepath.SkipDir // .cache of the HF downloader
				}
				if !d.IsDir() {
					add(q)
				}
				return nil
			})
			if err != nil {
				return nil, err
			}
		}
	}
	sort.Strings(out)
	return out, nil
}

// Units lists the readable units of a file.
func Units(path string) ([]Unit, error) {
	if strings.ToLower(filepath.Ext(path)) != ".parquet" {
		return []Unit{{Path: path, RowGroup: -1}}, nil
	}
	f, pf, err := open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var us []Unit
	for i, rg := range pf.RowGroups() {
		us = append(us, Unit{Path: path, RowGroup: i, Rows: rg.NumRows()})
	}
	return us, nil
}

func open(path string) (*os.File, *parquet.File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, nil, err
	}
	pf, err := parquet.OpenFile(f, st.Size(), parquet.SkipPageIndex(true), parquet.SkipBloomFilters(true))
	if err != nil {
		f.Close()
		return nil, nil, fmt.Errorf("textsrc: %s: %v", path, err)
	}
	return f, pf, nil
}

// ErrStop ends a Read early without an error.
var ErrStop = errors.New("textsrc: stop")

// Read calls fn with every document of u in order. The slice is only valid
// during the call. For Parquet, column names the text column ("text" when
// empty). For JSONL each line is a document; a .txt or .json file is one.
func Read(u Unit, column string, fn func(doc []byte) error) (err error) {
	if u.RowGroup < 0 {
		return readFile(u.Path, fn)
	}
	if column == "" {
		column = "text"
	}
	f, pf, err := open(u.Path)
	if err != nil {
		return err
	}
	defer f.Close()
	defer func() { // parquet-go reports some malformed files by panicking
		if r := recover(); r != nil {
			err = fmt.Errorf("textsrc: %s: %v", u, r)
		}
	}()
	leaf, ok := pf.Schema().Lookup(column)
	if !ok {
		var have []string
		for _, f := range pf.Schema().Fields() {
			have = append(have, f.Name())
		}
		return fmt.Errorf("textsrc: %s: no column %q (columns: %s)", u.Path, column, strings.Join(have, ", "))
	}
	rgs := pf.RowGroups()
	if u.RowGroup >= len(rgs) {
		return fmt.Errorf("textsrc: %s: no row group %d", u.Path, u.RowGroup)
	}
	pages := rgs[u.RowGroup].ColumnChunks()[leaf.ColumnIndex].Pages()
	defer pages.Close()
	vals := make([]parquet.Value, 256)
	for {
		p, err := pages.ReadPage()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return fmt.Errorf("textsrc: %s: %v", u, err)
		}
		vr := p.Values()
		for {
			n, rerr := vr.ReadValues(vals)
			for _, v := range vals[:n] {
				if v.IsNull() {
					continue
				}
				if err := fn(v.ByteArray()); err != nil {
					parquet.Release(p)
					if errors.Is(err, ErrStop) {
						return nil
					}
					return err
				}
			}
			if errors.Is(rerr, io.EOF) {
				break
			}
			if rerr != nil {
				parquet.Release(p)
				return fmt.Errorf("textsrc: %s: %v", u, rerr)
			}
		}
		parquet.Release(p)
	}
}

func readFile(path string, fn func([]byte) error) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	ext := strings.ToLower(filepath.Ext(path))
	if ext != ".jsonl" {
		b, err := io.ReadAll(f)
		if err != nil {
			return err
		}
		if err := fn(b); err != nil && !errors.Is(err, ErrStop) {
			return err
		}
		return nil
	}
	r := bufio.NewReaderSize(f, 1<<20)
	var line []byte
	for {
		chunk, isPrefix, err := r.ReadLine()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		line = append(line, chunk...)
		if isPrefix {
			continue
		}
		if len(line) > 0 {
			if err := fn(line); err != nil {
				if errors.Is(err, ErrStop) {
					return nil
				}
				return err
			}
		}
		line = line[:0]
	}
}
