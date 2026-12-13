package lm

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"

	"github.com/parquet-go/parquet-go"
)

// readParquet reads every row of a Parquet file as one JSON object. The
// object's keys are the file's top-level columns, in schema order; a
// nested group is an object with sorted keys, a list is an array, and a
// null is null. Byte arrays become strings (invalid UTF-8 becomes U+FFFD),
// and timestamps are the integers Parquet stores. HTML characters are not
// escaped, so text reads as written.
//
// add receives each row's document, or the reason the row cannot be one
// (a NaN or an infinity has no JSON form).
func readParquet(path string, add func(where string, raw []byte, err error) error) (err error) {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return err
	}
	// parquet-go reports some malformed files by panicking.
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("lm: %s: cannot read Parquet: %v", path, r)
		}
	}()
	pf, err := parquet.OpenFile(f, info.Size())
	if err != nil {
		return fmt.Errorf("lm: %s: %v", path, err)
	}
	var cols []string
	for _, fl := range pf.Schema().Fields() {
		cols = append(cols, fl.Name())
	}
	r := parquet.NewReader(pf)
	defer r.Close()
	var buf bytes.Buffer
	for row := 1; ; row++ {
		m := map[string]any{}
		if err := r.Read(&m); errors.Is(err, io.EOF) {
			return nil
		} else if err != nil {
			return fmt.Errorf("lm: %s: row %d: %v", path, row, err)
		}
		buf.Reset()
		encErr := encodeRow(&buf, cols, m)
		if err := add(fmt.Sprintf("%s:row %d", path, row), bytes.Clone(buf.Bytes()), encErr); err != nil {
			return err
		}
	}
}

// encodeRow writes {"col":value,...} in column order, compact.
func encodeRow(buf *bytes.Buffer, cols []string, m map[string]any) error {
	enc := json.NewEncoder(buf)
	enc.SetEscapeHTML(false)
	buf.WriteByte('{')
	for i, c := range cols {
		if i > 0 {
			buf.WriteByte(',')
		}
		// Encoder.Encode appends a newline; it is trimmed after each value.
		if err := enc.Encode(c); err != nil {
			return err
		}
		buf.Truncate(buf.Len() - 1)
		buf.WriteByte(':')
		if err := enc.Encode(m[c]); err != nil {
			return fmt.Errorf("column %q: %v", c, err)
		}
		buf.Truncate(buf.Len() - 1)
	}
	buf.WriteByte('}')
	return nil
}
