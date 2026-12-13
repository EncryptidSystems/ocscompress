package pqx

import (
	"bytes"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/parquet-go/parquet-go"
)

type inner struct {
	K string  `parquet:"k"`
	V float32 `parquet:"v"`
}

type rec struct {
	ID    int64    `parquet:"id"`
	Name  *string  `parquet:"name,optional"`
	Score float64  `parquet:"score"`
	OK    bool     `parquet:"ok"`
	N     *int32   `parquet:"n,optional"`
	Tags  []string `parquet:"tags,list"`
	Blob  []byte   `parquet:"blob"`
	Sub   []inner  `parquet:"sub"`
}

func writeSample(t *testing.T, path string, n int) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	w := parquet.NewGenericWriter[rec](f, parquet.KeyValueMetadata("origin", "test"))
	r := rand.New(rand.NewPCG(1, 2))
	for i := 0; i < n; i++ {
		x := rec{ID: int64(i) * 7919, Score: r.Float64(), OK: i%3 == 0, Blob: []byte{0xff, 0xfe, byte(i), 0x80}}
		if i%5 != 0 {
			s := string([]byte{'h', 0xc3, 'i', byte(i)}) // invalid UTF-8 too
			x.Name = &s
		}
		if i%4 == 0 {
			v := int32(-i)
			x.N = &v
		}
		if i%7 == 0 {
			x.Score = math.NaN()
		}
		for j := 0; j < i%4; j++ {
			x.Tags = append(x.Tags, "tag")
			x.Sub = append(x.Sub, inner{K: "k", V: float32(j) / 3})
		}
		if _, err := w.Write([]rec{x}); err != nil {
			t.Fatal(err)
		}
		if i%300 == 299 {
			w.Flush()
		}
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	f.Close()
}

func TestRoundTrip(t *testing.T) {
	dir := t.TempDir()
	src, dst := filepath.Join(dir, "a.parquet"), filepath.Join(dir, "b.parquet")
	writeSample(t, src, 1000)
	var s bytes.Buffer
	est, err := Encode(&s, src)
	if err != nil {
		t.Fatal(err)
	}
	out, _ := os.Create(dst)
	dst2, err := Decode(out, bytes.NewReader(s.Bytes()))
	out.Close()
	if err != nil {
		t.Fatal(err)
	}
	if est != dst2 || est.Rows != 1000 || est.RowGroups != 4 {
		t.Fatalf("stats: encode %+v, decode %+v", est, dst2)
	}
	n, err := Compare(src, dst)
	if err != nil || n != 1000 {
		t.Fatalf("compare: %d rows, %v", n, err)
	}
	f, pf, err := openParquet(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if v, ok := pf.Lookup("origin"); !ok || v != "test" || len(pf.RowGroups()) != 4 {
		t.Errorf("metadata %q %v, %d row groups", v, ok, len(pf.RowGroups()))
	}
	// A changed value is caught.
	bad := bytes.Clone(s.Bytes())
	i := bytes.LastIndex(bad, []byte{'t', 'a', 'g'})
	bad[i] = 'T'
	out, _ = os.Create(dst)
	if _, err := Decode(out, bytes.NewReader(bad)); err != nil {
		t.Fatal(err)
	}
	out.Close()
	if _, err := Compare(src, dst); err == nil {
		t.Error("Compare missed a changed value")
	}
	// A truncated stream fails.
	if _, err := Decode(&bytes.Buffer{}, bytes.NewReader(s.Bytes()[:s.Len()-3])); err == nil {
		t.Error("truncated stream decoded")
	}
}
