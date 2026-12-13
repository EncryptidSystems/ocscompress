package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/EncryptidSystems/ocscompress"
)

func TestDemoCommand(t *testing.T) {
	var buf bytes.Buffer
	if err := run([]string{"demo"}, strings.NewReader(""), &buf); err != nil {
		t.Fatal(err)
	}
	var got ocs.RelationResult
	if err := json.Unmarshal(buf.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if !got.AOK || !got.EOK || !got.COK {
		t.Fatalf("admissible %+v", got)
	}
	if len(got.Vector) != 4 || got.Vector[0] != "5" || got.Vector[1] != "-1" || got.Vector[2] != "7" || got.Vector[3] != "0" {
		t.Fatalf("vector %v", got.Vector)
	}
	e, err := got.Compressed.Entry(2, 0)
	if err != nil || e.RatString() != "-1" {
		t.Fatalf("compressed %s err %v", got.Compressed, err)
	}
	if !got.Raw.Equal(mustZero(4)) {
		t.Fatalf("raw %s", got.Raw)
	}
}

func TestRunRejectsBadSystem(t *testing.T) {
	in := `{"s1":{"p":[["2","0"],["0","2"]],"z":[["1","0"],["0","1"]],"b":[["0"],["0"]]},"s2":{"p":[["2","0"],["0","2"]],"z":[["1","0"],["0","1"]],"b":[["0"],["0"]]},"s3":{"p":[["2","0"],["0","2"]],"z":[["1","0"],["0","1"]],"b":[["0"],["0"]]},"a":[["1","0"],["0","1"]],"e":[["1","0"],["0","1"]],"c":[["1","0"],["0","1"]]}`
	err := run([]string{"run"}, strings.NewReader(in), &bytes.Buffer{})
	if err == nil || !strings.Contains(err.Error(), "P\u00b2") {
		t.Fatalf("err %v", err)
	}
}

func TestUsage(t *testing.T) {
	if err := run(nil, strings.NewReader(""), &bytes.Buffer{}); err == nil {
		t.Fatal("expected usage")
	}
}

func mustZero(n int) ocs.Mat {
	m, err := ocs.New(n, n)
	if err != nil {
		panic(err)
	}
	return m
}
