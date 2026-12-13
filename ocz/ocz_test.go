package ocz

import (
	"bytes"
	"errors"
	"fmt"
	"math/rand/v2"
	"os"
	"testing"
	"time"
)

func roundTrip(t *testing.T, name string, in []byte, o Options) []byte {
	t.Helper()
	var c bytes.Buffer
	st, err := Compress(&c, bytes.NewReader(in), o)
	if err != nil {
		t.Fatalf("%s: compress: %v", name, err)
	}
	if st.In != int64(len(in)) || st.Out != int64(c.Len()) {
		t.Fatalf("%s: stats %+v for %d in, %d out", name, st, len(in), c.Len())
	}
	var d bytes.Buffer
	if _, err := Decompress(&d, bytes.NewReader(c.Bytes()), DecodeOptions{Workers: o.Workers, Dict: o.Dict}); err != nil {
		t.Fatalf("%s: decompress: %v", name, err)
	}
	if !bytes.Equal(d.Bytes(), in) {
		t.Fatalf("%s: round trip differs (%d bytes in, %d out)", name, len(in), d.Len())
	}
	return c.Bytes()
}

func jsonl(r *rand.Rand, n int) []byte {
	var b bytes.Buffer
	kinds := []string{"article", "comment", "review", "post"}
	words := []string{"the", "model", "compress", "corpus", "entropy", "bits", "of", "a", "json", "value", "\\\"q\\\"", "é", "数据"}
	for b.Len() < n {
		fmt.Fprintf(&b, `{"id":%d,"type":"%s","score":%.3f,"tags":["%s","%s"],"text":"`, r.IntN(1e6), kinds[r.IntN(4)], r.Float64(), words[r.IntN(len(words))], words[r.IntN(len(words))])
		for range 5 + r.IntN(30) {
			b.WriteString(words[r.IntN(len(words))])
			b.WriteByte(' ')
		}
		b.WriteString("\",\"meta\":{\"lang\":\"en\",\"ok\":true}}\n")
	}
	return b.Bytes()
}

func TestRoundTrip(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	random := make([]byte, 300_000)
	for i := range random {
		random[i] = byte(r.Uint32())
	}
	all := make([]byte, 256*4)
	for i := range all {
		all[i] = byte(i)
	}
	cases := map[string][]byte{
		"empty":   nil,
		"one":     {'x'},
		"zeros":   make([]byte, 100_000),
		"all256":  all,
		"random":  random,
		"jsonl":   jsonl(r, 500_000),
		"broken":  []byte("{\"a\":\"unterminated\n}}]]\"\\\n{\"b\":[1,2,{\"c\":\"\\u00e9\"}]}\n" + string(random[:5000])),
		"repeats": bytes.Repeat([]byte("abcabcabd"), 20_000),
	}
	for name, in := range cases {
		for _, o := range []Options{{MemMiB: 16}, {MemMiB: 16, BlockSize: 7777, Workers: 3}, {MemMiB: 16, BlockSize: 7777, PrimeSize: 20000, Workers: 3}, {MemMiB: 16, BlockSize: 30000, Dict: []byte(`{"id":1,"type":"article","text":"the model"}` + "\n")}} {
			c := roundTrip(t, name, in, o)
			if name == "random" && len(c) > len(in)+headerLen+12*(len(in)/7777+2)+44 {
				t.Errorf("random data expanded to %d from %d", len(c), len(in))
			}
		}
	}
}

func TestWorkersDoNotChangeOutput(t *testing.T) {
	in := jsonl(rand.New(rand.NewPCG(3, 4)), 400_000)
	var ref []byte
	for _, w := range []int{1, 2, 5} {
		c := roundTrip(t, "jsonl", in, Options{MemMiB: 16, BlockSize: 50_000, Workers: w})
		if ref == nil {
			ref = c
		} else if !bytes.Equal(c, ref) {
			t.Fatalf("output with %d workers differs from 1 worker", w)
		}
	}
}

func TestCorruptionDetected(t *testing.T) {
	in := jsonl(rand.New(rand.NewPCG(5, 6)), 100_000)
	var c bytes.Buffer
	if _, err := Compress(&c, bytes.NewReader(in), Options{MemMiB: 16}); err != nil {
		t.Fatal(err)
	}
	for _, at := range []int{headerLen + 12 + 10, c.Len() / 2, c.Len() - 40, c.Len() - 1} {
		bad := bytes.Clone(c.Bytes())
		bad[at] ^= 0x10
		_, err := Decompress(&bytes.Buffer{}, bytes.NewReader(bad), DecodeOptions{Workers: 1})
		if !errors.Is(err, ErrCorrupt) {
			t.Errorf("flip at %d of %d: err %v, want ErrCorrupt", at, len(bad), err)
		}
	}
	if _, err := Decompress(&bytes.Buffer{}, bytes.NewReader(c.Bytes()[:c.Len()-5]), DecodeOptions{Workers: 1}); !errors.Is(err, ErrCorrupt) {
		t.Errorf("truncated: err %v", err)
	}
}

// TestSlice codes the 4.5 MB JSONL slice in runs/corpus and reports bits
// per byte, for comparison with lm's score.
func TestSlice(t *testing.T) {
	in, err := os.ReadFile("../runs/corpus/slice.jsonl")
	if err != nil {
		t.Skip(err)
	}
	start := time.Now()
	c := roundTrip(t, "slice", in, Options{MemMiB: 256})
	el := time.Since(start)
	t.Logf("slice: %d → %d bytes, %.4f bits/byte, ratio %.2f, round trip %.1fs (%.2f MB/s each way)",
		len(in), len(c), 8*float64(len(c))/float64(len(in)), float64(len(in))/float64(len(c)), el.Seconds(), 2*float64(len(in))/1e6/el.Seconds())
}

// TestPrior checks that both priors decode, that they shrink small blocks,
// and that worker counts do not change their output.
func TestPrior(t *testing.T) {
	r := rand.New(rand.NewPCG(7, 8))
	in := jsonl(r, 600_000)
	plain := roundTrip(t, "plain", in, Options{MemMiB: 16, BlockSize: 20_000})
	var first []byte
	for _, w := range []int{1, 4} {
		c := roundTrip(t, "first", in, Options{MemMiB: 16, BlockSize: 20_000, PrimeSize: 100_000, Workers: w})
		if first != nil && !bytes.Equal(c, first) {
			t.Fatal("PriorFirst output depends on the workers")
		}
		first = c
	}
	dict := jsonl(rand.New(rand.NewPCG(9, 10)), 100_000)
	withDict := roundTrip(t, "dict", in, Options{MemMiB: 16, BlockSize: 20_000, Dict: dict})
	t.Logf("20 kB blocks: plain %d, first-block prior %d, dictionary prior %d (dictionary not stored)", len(plain), len(first), len(withDict))
	if len(first) >= len(plain) || len(withDict) >= len(plain) {
		t.Errorf("a prior did not help small blocks")
	}
	// The dictionary must be the one the stream was coded with.
	var c bytes.Buffer
	if _, err := Compress(&c, bytes.NewReader(in), Options{MemMiB: 16, Dict: dict}); err != nil {
		t.Fatal(err)
	}
	for _, d := range [][]byte{nil, dict[:len(dict)-1], append(bytes.Clone(dict[:len(dict)-1]), 'x')} {
		if _, err := Decompress(&bytes.Buffer{}, bytes.NewReader(c.Bytes()), DecodeOptions{Dict: d}); !errors.Is(err, ErrDict) {
			t.Errorf("dictionary of %d bytes: err %v, want ErrDict", len(d), err)
		}
	}
	// Input shorter than the prime: one block, the prime.
	short := in[:5000]
	roundTrip(t, "short", short, Options{MemMiB: 16, PrimeSize: 100_000})
}

// TestVersion1 decodes a stream with a version-1 header: no prior.
func TestVersion1(t *testing.T) {
	in := jsonl(rand.New(rand.NewPCG(11, 12)), 50_000)
	var c bytes.Buffer
	if _, err := Compress(&c, bytes.NewReader(in), Options{MemMiB: 16}); err != nil {
		t.Fatal(err)
	}
	v1 := append([]byte(nil), c.Bytes()[:headerLenV1]...)
	v1[4] = 1
	v1 = append(v1, c.Bytes()[headerLen:]...)
	var d bytes.Buffer
	if _, err := Decompress(&d, bytes.NewReader(v1), DecodeOptions{}); err != nil || !bytes.Equal(d.Bytes(), in) {
		t.Fatalf("version 1: err %v, equal %v", err, bytes.Equal(d.Bytes(), in))
	}
}

func TestBuildDict(t *testing.T) {
	dir := t.TempDir()
	a, b := dir+"/a.jsonl", dir+"/b.jsonl"
	da, db := jsonl(rand.New(rand.NewPCG(1, 1)), 300_000), jsonl(rand.New(rand.NewPCG(2, 2)), 200_000)
	os.WriteFile(a, da, 0o644)
	os.WriteFile(b, db, 0o644)
	d, err := BuildDict([]string{a, b}, 50_000, 5_000)
	if err != nil {
		t.Fatal(err)
	}
	if len(d) < 45_000 || len(d) > 50_000 {
		t.Errorf("dictionary of %d bytes, want about 50000", len(d))
	}
	for _, line := range bytes.Split(bytes.TrimSuffix(d, []byte("\n")), []byte("\n")) {
		if !bytes.HasPrefix(line, []byte(`{"id":`)) || !bytes.HasSuffix(line, []byte("}}")) {
			t.Fatalf("dictionary line is not a whole document: %.80q", line)
		}
	}
	all, err := BuildDict([]string{a, b}, 1<<20, 5_000)
	if err != nil || !bytes.Equal(all, append(da, db...)) {
		t.Errorf("small input: dictionary is not the whole input (err %v)", err)
	}
}
