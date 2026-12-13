package ocz

import (
	"os"
	"testing"
)

func BenchmarkEncodeSlice(b *testing.B) {
	in, err := os.ReadFile("../runs/corpus/slice.jsonl")
	if err != nil {
		b.Skip(err)
	}
	m := newModel(256)
	b.SetBytes(int64(len(in)))
	var n int
	for b.Loop() {
		n = len(m.encode(in, nil))
	}
	b.ReportMetric(8*float64(n)/float64(len(in)), "bits/byte")
}
