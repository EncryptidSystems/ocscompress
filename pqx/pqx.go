// Package pqx turns a Parquet file into a byte stream that holds every
// value of every row exactly, and back into a Parquet file with the same
// schema, values, row groups and compression codec. The bytes of the file
// are not reproduced (page layout and encodings are the writer's choice);
// the rows are. The stream is laid out for package ocz: values are raw
// bytes in row order, with no escaping, so text reads as text.
//
// Stream layout, integers little-endian, varints unsigned LEB128:
//
//	"PQX1" | u32 stubLen | stub | u8 codec | u32 rowGroups | u32 rows × rowGroups
//	then every row, in order: varint values, then each value:
//	  u8 kind (0 null, else parquet.Kind+1) | varint column | varint repetition
//	  | varint definition | payload
//
// The stub is a Parquet file with the original footer and no row groups:
// it carries the schema and key-value metadata. Payloads: BOOLEAN 1 byte,
// INT32 and FLOAT 4, INT64 and DOUBLE 8, INT96 12 (raw bits), BYTE_ARRAY
// and FIXED_LEN_BYTE_ARRAY a varint length and the bytes.
package pqx

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"

	"github.com/parquet-go/parquet-go"
	"github.com/parquet-go/parquet-go/deprecated"
	"github.com/parquet-go/parquet-go/encoding/thrift"
	"github.com/parquet-go/parquet-go/format"
)

var magic = []byte("PQX1")

// ErrFormat reports a stream that is not a pqx stream.
var ErrFormat = errors.New("pqx: not a valid stream")

// Stats counts what a stream held.
type Stats struct {
	RowGroups int
	Rows      int64
	Values    int64
}

func openParquet(path string) (*os.File, *parquet.File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, nil, err
	}
	pf, err := parquet.OpenFile(f, st.Size())
	if err != nil {
		f.Close()
		return nil, nil, fmt.Errorf("pqx: %s: %v", path, err)
	}
	return f, pf, nil
}

// stub is a Parquet file holding md's footer without its row groups.
func stub(md *format.FileMetaData) ([]byte, error) {
	m := *md
	m.RowGroups, m.NumRows = nil, 0
	footer, err := thrift.Marshal(new(thrift.CompactProtocol), &m)
	if err != nil {
		return nil, err
	}
	b := append([]byte("PAR1"), footer...)
	b = binary.LittleEndian.AppendUint32(b, uint32(len(footer)))
	return append(b, "PAR1"...), nil
}

// fileCodec is the codec of the file's first column chunk.
func fileCodec(md *format.FileMetaData) format.CompressionCodec {
	for _, rg := range md.RowGroups {
		for _, c := range rg.Columns {
			return c.MetaData.Codec
		}
	}
	return format.Snappy
}

// Encode writes the stream of the Parquet file at path to w.
func Encode(w io.Writer, path string) (st Stats, err error) {
	f, pf, err := openParquet(path)
	if err != nil {
		return st, err
	}
	defer f.Close()
	defer func() {
		if r := recover(); r != nil { // parquet-go panics on some malformed files
			err = fmt.Errorf("pqx: %s: %v", path, r)
		}
	}()
	md := pf.Metadata()
	sb, err := stub(md)
	if err != nil {
		return st, err
	}
	bw := bufio.NewWriterSize(w, 1<<20)
	hdr := append([]byte(nil), magic...)
	hdr = binary.LittleEndian.AppendUint32(hdr, uint32(len(sb)))
	hdr = append(hdr, sb...)
	hdr = append(hdr, byte(fileCodec(md)))
	rgs := pf.RowGroups()
	hdr = binary.LittleEndian.AppendUint32(hdr, uint32(len(rgs)))
	for _, rg := range rgs {
		hdr = binary.LittleEndian.AppendUint32(hdr, uint32(rg.NumRows()))
	}
	if _, err := bw.Write(hdr); err != nil {
		return st, err
	}
	var scratch []byte
	rows := make([]parquet.Row, 64)
	for gi, rg := range rgs {
		rr := rg.Rows()
		var n int64
		for {
			k, rerr := rr.ReadRows(rows)
			for _, row := range rows[:k] {
				scratch = appendRow(scratch[:0], row)
				if _, err := bw.Write(scratch); err != nil {
					rr.Close()
					return st, err
				}
				st.Values += int64(len(row))
			}
			n += int64(k)
			if rerr == io.EOF {
				break
			}
			if rerr != nil {
				rr.Close()
				return st, fmt.Errorf("pqx: %s: row group %d: %v", path, gi, rerr)
			}
		}
		rr.Close()
		if n != rg.NumRows() {
			return st, fmt.Errorf("pqx: %s: row group %d read %d rows of %d", path, gi, n, rg.NumRows())
		}
		st.Rows += n
		st.RowGroups++
	}
	return st, bw.Flush()
}

func appendRow(b []byte, row parquet.Row) []byte {
	b = binary.AppendUvarint(b, uint64(len(row)))
	for _, v := range row {
		if v.IsNull() {
			b = append(b, 0)
		} else {
			b = append(b, byte(v.Kind())+1)
		}
		b = binary.AppendUvarint(b, uint64(v.Column()))
		b = binary.AppendUvarint(b, uint64(v.RepetitionLevel()))
		b = binary.AppendUvarint(b, uint64(v.DefinitionLevel()))
		if v.IsNull() {
			continue
		}
		switch v.Kind() {
		case parquet.Boolean:
			if v.Boolean() {
				b = append(b, 1)
			} else {
				b = append(b, 0)
			}
		case parquet.Int32:
			b = binary.LittleEndian.AppendUint32(b, uint32(v.Int32()))
		case parquet.Int64:
			b = binary.LittleEndian.AppendUint64(b, uint64(v.Int64()))
		case parquet.Int96:
			for _, x := range v.Int96() {
				b = binary.LittleEndian.AppendUint32(b, x)
			}
		case parquet.Float:
			b = binary.LittleEndian.AppendUint32(b, math.Float32bits(v.Float()))
		case parquet.Double:
			b = binary.LittleEndian.AppendUint64(b, math.Float64bits(v.Double()))
		case parquet.ByteArray, parquet.FixedLenByteArray:
			ba := v.ByteArray()
			b = binary.AppendUvarint(b, uint64(len(ba)))
			b = append(b, ba...)
		default:
			panic(fmt.Sprintf("pqx: value kind %v", v.Kind()))
		}
	}
	return b
}

type reader struct {
	r   *bufio.Reader
	buf []byte
}

func (r *reader) uvarint() (uint64, error) {
	x, err := binary.ReadUvarint(r.r)
	if err == io.EOF {
		err = io.ErrUnexpectedEOF
	}
	return x, err
}

func (r *reader) n(k int) ([]byte, error) {
	if cap(r.buf) < k {
		r.buf = make([]byte, k)
	}
	b := r.buf[:k]
	_, err := io.ReadFull(r.r, b)
	if err == io.EOF {
		err = io.ErrUnexpectedEOF
	}
	return b, err
}

const maxValueLen = 1 << 31

// readRow reads one row; byte arrays are copied, so the row owns them.
func (r *reader) readRow() (parquet.Row, error) {
	nv, err := r.uvarint()
	if err != nil {
		return nil, err
	}
	if nv > 1<<24 {
		return nil, fmt.Errorf("%w: row of %d values", ErrFormat, nv)
	}
	row := make(parquet.Row, nv)
	for i := range row {
		kb, err := r.r.ReadByte()
		if err != nil {
			return nil, io.ErrUnexpectedEOF
		}
		var lv [3]uint64
		for j := range lv {
			if lv[j], err = r.uvarint(); err != nil {
				return nil, err
			}
			if lv[j] > math.MaxInt32 {
				return nil, fmt.Errorf("%w: level %d", ErrFormat, lv[j])
			}
		}
		var v parquet.Value
		if kb != 0 {
			var b []byte
			switch parquet.Kind(kb - 1) {
			case parquet.Boolean:
				if b, err = r.n(1); err == nil {
					v = parquet.BooleanValue(b[0] != 0)
				}
			case parquet.Int32:
				if b, err = r.n(4); err == nil {
					v = parquet.Int32Value(int32(binary.LittleEndian.Uint32(b)))
				}
			case parquet.Int64:
				if b, err = r.n(8); err == nil {
					v = parquet.Int64Value(int64(binary.LittleEndian.Uint64(b)))
				}
			case parquet.Int96:
				if b, err = r.n(12); err == nil {
					v = parquet.Int96Value(deprecated.Int96{binary.LittleEndian.Uint32(b), binary.LittleEndian.Uint32(b[4:]), binary.LittleEndian.Uint32(b[8:])})
				}
			case parquet.Float:
				if b, err = r.n(4); err == nil {
					v = parquet.FloatValue(math.Float32frombits(binary.LittleEndian.Uint32(b)))
				}
			case parquet.Double:
				if b, err = r.n(8); err == nil {
					v = parquet.DoubleValue(math.Float64frombits(binary.LittleEndian.Uint64(b)))
				}
			case parquet.ByteArray, parquet.FixedLenByteArray:
				var l uint64
				if l, err = r.uvarint(); err == nil {
					if l > maxValueLen {
						return nil, fmt.Errorf("%w: value of %d bytes", ErrFormat, l)
					}
					ba := make([]byte, l)
					if _, err = io.ReadFull(r.r, ba); err == nil {
						if parquet.Kind(kb-1) == parquet.ByteArray {
							v = parquet.ByteArrayValue(ba)
						} else {
							v = parquet.FixedLenByteArrayValue(ba)
						}
					}
				}
			default:
				return nil, fmt.Errorf("%w: value kind %d", ErrFormat, kb)
			}
			if err != nil {
				if err == io.EOF {
					err = io.ErrUnexpectedEOF
				}
				return nil, err
			}
		}
		row[i] = v.Level(int(lv[1]), int(lv[2]), int(lv[0]))
	}
	return row, nil
}

// header is a stream's header.
type header struct {
	schema    *parquet.Schema
	md        *format.FileMetaData
	codec     format.CompressionCodec
	rowGroups []int64
}

func readHeader(r *reader) (header, error) {
	var h header
	m, err := r.n(4)
	if err != nil || !bytes.Equal(m, magic) {
		return h, fmt.Errorf("%w: no PQX1 magic", ErrFormat)
	}
	b, err := r.n(4)
	if err != nil {
		return h, err
	}
	sl := binary.LittleEndian.Uint32(b)
	if sl > 1<<30 {
		return h, fmt.Errorf("%w: stub of %d bytes", ErrFormat, sl)
	}
	sb := make([]byte, sl)
	if _, err := io.ReadFull(r.r, sb); err != nil {
		return h, err
	}
	pf, err := parquet.OpenFile(bytes.NewReader(sb), int64(len(sb)))
	if err != nil {
		return h, fmt.Errorf("%w: stub: %v", ErrFormat, err)
	}
	h.schema, h.md = pf.Schema(), pf.Metadata()
	cb, err := r.r.ReadByte()
	if err != nil {
		return h, io.ErrUnexpectedEOF
	}
	h.codec = format.CompressionCodec(cb)
	if b, err = r.n(4); err != nil {
		return h, err
	}
	ng := binary.LittleEndian.Uint32(b)
	if ng > 1<<24 {
		return h, fmt.Errorf("%w: %d row groups", ErrFormat, ng)
	}
	for range ng {
		if b, err = r.n(4); err != nil {
			return h, err
		}
		h.rowGroups = append(h.rowGroups, int64(binary.LittleEndian.Uint32(b)))
	}
	return h, nil
}

// Decode reads a stream from r and writes the Parquet file it describes.
func Decode(w io.Writer, r io.Reader) (st Stats, err error) {
	defer func() {
		if rec := recover(); rec != nil {
			err = fmt.Errorf("pqx: writing Parquet: %v", rec)
		}
	}()
	rd := &reader{r: bufio.NewReaderSize(r, 1<<20)}
	h, err := readHeader(rd)
	if err != nil {
		return st, err
	}
	opts := []parquet.WriterOption{h.schema, parquet.MaxRowsPerRowGroup(math.MaxInt64)}
	if c := parquet.LookupCompressionCodec(h.codec); c != nil {
		opts = append(opts, parquet.Compression(c))
	}
	for _, kv := range h.md.KeyValueMetadata {
		opts = append(opts, parquet.KeyValueMetadata(kv.Key, kv.Value))
	}
	bw := bufio.NewWriterSize(w, 1<<20)
	pw := parquet.NewWriter(bw, opts...)
	batch := make([]parquet.Row, 0, 256)
	for gi, n := range h.rowGroups {
		for i := int64(0); i < n; i++ {
			row, err := rd.readRow()
			if err != nil {
				return st, fmt.Errorf("pqx: row group %d row %d: %w", gi, i, err)
			}
			batch = append(batch, row)
			st.Values += int64(len(row))
			if len(batch) == cap(batch) || i == n-1 {
				if _, err := pw.WriteRows(batch); err != nil {
					return st, err
				}
				batch = batch[:0]
			}
		}
		if err := pw.Flush(); err != nil {
			return st, err
		}
		st.Rows += n
		st.RowGroups++
	}
	if _, err := rd.r.ReadByte(); err != io.EOF {
		return st, fmt.Errorf("%w: data after the last row", ErrFormat)
	}
	if err := pw.Close(); err != nil {
		return st, err
	}
	return st, bw.Flush()
}

// Compare reports whether two Parquet files hold the same rows: the same
// number, in the same order, with every value equal in kind, column,
// levels and bits.
func Compare(a, b string) (rows int64, err error) {
	fa, pa, err := openParquet(a)
	if err != nil {
		return 0, err
	}
	defer fa.Close()
	fb, pb, err := openParquet(b)
	if err != nil {
		return 0, err
	}
	defer fb.Close()
	if !parquet.EqualNodes(pa.Schema(), pb.Schema()) {
		return 0, errors.New("pqx: schemas differ")
	}
	ra, rb := parquet.NewReader(pa), parquet.NewReader(pb)
	defer ra.Close()
	defer rb.Close()
	ba, bb := make([]parquet.Row, 64), make([]parquet.Row, 64)
	for {
		na, ea := ra.ReadRows(ba)
		nb, eb := rb.ReadRows(bb[:na])
		if nb != na {
			return rows, fmt.Errorf("pqx: row %d: one file ends first", rows+int64(min(na, nb)))
		}
		for i := range na {
			if !sameRow(ba[i], bb[i]) {
				return rows + int64(i), fmt.Errorf("pqx: row %d differs", rows+int64(i))
			}
		}
		rows += int64(na)
		if ea == io.EOF || na == 0 {
			if n2, _ := rb.ReadRows(bb[:1]); n2 != 0 {
				return rows, fmt.Errorf("pqx: %s has rows after %d", b, rows)
			}
			return rows, nil
		}
		if ea != nil {
			return rows, ea
		}
		if eb != nil && eb != io.EOF {
			return rows, eb
		}
	}
}

func sameRow(x, y parquet.Row) bool {
	if len(x) != len(y) {
		return false
	}
	for i := range x {
		a, b := x[i], y[i]
		if a.IsNull() != b.IsNull() || a.Column() != b.Column() || a.RepetitionLevel() != b.RepetitionLevel() || a.DefinitionLevel() != b.DefinitionLevel() {
			return false
		}
		if !a.IsNull() && (a.Kind() != b.Kind() || !bytes.Equal(appendRow(nil, parquet.Row{a}), appendRow(nil, parquet.Row{b}))) {
			return false
		}
	}
	return true
}
