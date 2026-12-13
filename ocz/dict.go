package ocz

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
)

// BuildDict samples size bytes from files, to prime many streams of the
// same corpus: chunks of about chunk bytes at an even stride through the
// files taken end to end, each moved to whole lines where it holds a
// newline, so that JSONL documents are not split; the total stays within
// size. If the files hold no more than
// size bytes, the dictionary is all of them.
func BuildDict(paths []string, size, chunk int) ([]byte, error) {
	if size < 1 || chunk < 1 || chunk > size {
		return nil, fmt.Errorf("ocz: dictionary of %d bytes in chunks of %d", size, chunk)
	}
	type src struct {
		f *os.File
		n int64
	}
	var srcs []src
	defer func() {
		for _, s := range srcs {
			s.f.Close()
		}
	}()
	var total int64
	for _, p := range paths {
		f, err := os.Open(p)
		if err != nil {
			return nil, err
		}
		fi, err := f.Stat()
		if err != nil {
			f.Close()
			return nil, err
		}
		if !fi.Mode().IsRegular() {
			f.Close()
			return nil, fmt.Errorf("ocz: %s is not a regular file", p)
		}
		srcs = append(srcs, src{f, fi.Size()})
		total += fi.Size()
	}
	if total == 0 {
		return nil, errors.New("ocz: no input for a dictionary")
	}
	// readAt reads up to len(b) bytes at offset off of the files end to end.
	readAt := func(b []byte, off int64) int {
		got := 0
		for _, s := range srcs {
			if off >= s.n {
				off -= s.n
				continue
			}
			n, err := s.f.ReadAt(b[got:min(len(b), got+int(s.n-off))], off)
			got += n
			if (err != nil && err != io.EOF) || got == len(b) {
				return got
			}
			off = 0
		}
		return got
	}
	if total <= int64(size) {
		b := make([]byte, total)
		return b[:readAt(b, 0)], nil
	}
	k := size / chunk
	stride := total / int64(k)
	out := make([]byte, 0, size)
	buf := make([]byte, chunk+chunk/2)
	for i := 0; i < k; i++ {
		n := readAt(buf, int64(i)*stride)
		c := buf[:n]
		if j := bytes.IndexByte(c, '\n'); j >= 0 && j < len(c)-1 {
			c = c[j+1:] // start at a line
		}
		if len(c) > chunk {
			if j := bytes.IndexByte(c[chunk:], '\n'); j >= 0 {
				c = c[:chunk+j+1] // end at the next line
			} else if j := bytes.LastIndexByte(c[:chunk], '\n'); j > chunk/2 {
				c = c[:j+1] // or the last one
			} else {
				c = c[:chunk]
			}
		}
		if len(out)+len(c) > size {
			break
		}
		out = append(out, c...)
	}
	return out, nil
}
