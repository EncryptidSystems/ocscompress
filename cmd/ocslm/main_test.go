package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/parquet-go/parquet-go"
)

type row struct {
	ID   int64  `parquet:"id"`
	Name string `parquet:"name"`
	OK   bool   `parquet:"ok"`
}

func TestTrainSampleScore(t *testing.T) {
	dir := t.TempDir()
	var b strings.Builder
	names := []string{"ada", "bo", "cy", "di"}
	for i := 0; i < 800; i++ {
		fmt.Fprintf(&b, "{\"id\": %d, \"name\": \"%s\", \"ok\": %t}\n", i, names[i%len(names)], i%3 == 0)
	}
	if err := os.WriteFile(filepath.Join(dir, "c.jsonl"), []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	var rows []row
	for i := 800; i < 1200; i++ {
		rows = append(rows, row{int64(i), names[i%len(names)], i%3 == 0})
	}
	pf, err := os.Create(filepath.Join(dir, "d.parquet"))
	if err != nil {
		t.Fatal(err)
	}
	pw := parquet.NewGenericWriter[row](pf)
	if _, err := pw.Write(rows); err != nil {
		t.Fatal(err)
	}
	if err := pw.Close(); err != nil {
		t.Fatal(err)
	}
	pf.Close()
	model := filepath.Join(t.TempDir(), "m.gob")
	var out, errw bytes.Buffer
	err = run([]string{"train", "-out", model, "-q", "-steps", "60", "-eval", "20", "-ctx", "8", "-hidden", "16", "-batch", "128", dir}, &out, &errw)
	if err != nil {
		t.Fatalf("%v\n%s", err, errw.String())
	}
	var rep struct {
		TrainDocs             int
		Load                  struct{ Files, Docs int }
		TestAnchor, TestModel float64
		Lambda, ShiftBound    float64
	}
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatalf("%v\n%s", err, out.String())
	}
	if rep.Load.Files != 2 || rep.Load.Docs != 1200 || rep.TrainDocs < 900 || rep.TestModel <= 0 || rep.TestAnchor <= 0 {
		t.Fatalf("report %+v", rep)
	}

	out.Reset()
	errw.Reset()
	if err := run([]string{"sample", "-model", model, "-n", "3", "-seed", "2"}, &out, &errw); err != nil {
		t.Fatal(err)
	}
	if got := strings.Count(out.String(), "\n"); got != 3 || !strings.Contains(errw.String(), "3 documents") {
		t.Fatalf("sample: %d lines\n%s%s", got, out.String(), errw.String())
	}

	out.Reset()
	if err := run([]string{"score", "-model", model, dir}, &out, &errw); err != nil {
		t.Fatal(err)
	}
	var sc struct {
		Documents             int
		ModelBits, AnchorBits float64
	}
	if err := json.Unmarshal(out.Bytes(), &sc); err != nil || sc.Documents != 1200 || !(sc.ModelBits > 0) {
		t.Fatalf("score %+v %v\n%s", sc, err, out.String())
	}
}

func TestUsage(t *testing.T) {
	var out, errw bytes.Buffer
	for _, args := range [][]string{nil, {"nope"}, {"train"}, {"sample"}, {"score"}} {
		if err := run(args, &out, &errw); err == nil {
			t.Fatalf("%v: want an error", args)
		}
	}
}
