package lm

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/parquet-go/parquet-go"
)

type pqMsg struct {
	Role    string `parquet:"role"`
	Content string `parquet:"content"`
}

type pqRec struct {
	Zeta  string   `parquet:"zeta"`
	ID    int64    `parquet:"id"`
	Score float64  `parquet:"score"`
	Opt   *int32   `parquet:"opt,optional"`
	Tags  []string `parquet:"tags,list"`
	Msgs  []pqMsg  `parquet:"msgs,list"`
	OK    bool     `parquet:"ok"`
}

func writeParquet[T any](t *testing.T, path string, rows []T) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	w := parquet.NewGenericWriter[T](f)
	if _, err := w.Write(rows); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestLoadParquet(t *testing.T) {
	dir := t.TempDir()
	five := int32(5)
	writeParquet(t, filepath.Join(dir, "b.parquet"), []pqRec{
		{Zeta: "a<b>&c", ID: 1, Score: 1.5, Opt: &five, Tags: []string{"x", "y"},
			Msgs: []pqMsg{{"user", "hi"}, {"assistant", "hello"}}, OK: true},
		{Zeta: "", ID: -2, Score: 0, Opt: nil, Tags: nil, Msgs: nil, OK: false},
	})
	if err := os.WriteFile(filepath.Join(dir, "a.jsonl"), []byte("{\"j\": 1}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	docs, st, err := LoadCorpus([]string{dir}, LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{
		`{"j":1}`,
		`{"zeta":"a<b>&c","id":1,"score":1.5,"opt":5,"tags":["x","y"],"msgs":[{"content":"hi","role":"user"},{"content":"hello","role":"assistant"}],"ok":true}`,
		`{"zeta":"","id":-2,"score":0,"opt":null,"tags":[],"msgs":[],"ok":false}`,
	}
	if st.Files != 2 || st.Docs != 3 || len(docs) != 3 {
		t.Fatalf("stats %+v, %d docs", st, len(docs))
	}
	for i, w := range want {
		if string(docs[i]) != w {
			t.Fatalf("doc %d\n got %s\nwant %s", i, docs[i], w)
		}
		if !accepts(docs[i]) {
			t.Fatalf("doc %d is not compact JSON for the grammar", i)
		}
	}
}

func TestLoadParquetInvalid(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "nan.parquet")
	writeParquet(t, path, []pqRec{{ID: 1}, {ID: 2, Score: math.NaN()}, {ID: 3}})
	_, _, err := LoadCorpus([]string{path}, LoadOptions{})
	if err == nil || !strings.Contains(err.Error(), "row 2") || !strings.Contains(err.Error(), "score") {
		t.Fatalf("want an error naming row 2 and column score, got %v", err)
	}
	docs, st, err := LoadCorpus([]string{path}, LoadOptions{SkipInvalid: true})
	if err != nil || st.Skipped != 1 || len(docs) != 2 {
		t.Fatalf("skip: %d docs %+v %v", len(docs), st, err)
	}

	bad := filepath.Join(dir, "bad.parquet")
	if err := os.WriteFile(bad, []byte("PAR1 this is not a parquet file PAR1"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := LoadCorpus([]string{bad}, LoadOptions{}); err == nil {
		t.Fatal("want an error for a corrupt Parquet file")
	}
}
