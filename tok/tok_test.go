package tok

import (
	"bytes"
	"math/rand"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

var sampleText = `The quick brown fox's den isn't far — it's 1234567 metres away.
{"key": "value", "n": [1, 2.5e-3, null], "ünïcødé": "日本語のテキスト"}
	tabs	and   spaces   ,  'quoted' don't we'll they're I've I'm he'd
func main() { fmt.Println("hi") } // x := a+b*c; y='s'
$100.00 vs €20 or ２３４ digits; ..., !!! ?? -- __init__ 'S 'LL
` + "bad utf8: \xff\xfe\xc3 end\r\n\r\nlast"

func randomText(rng *rand.Rand, n int) []byte {
	alpha := []string{"a", "Z", " ", "  ", "'", "'s", "'ll", "'re", "1", "23", "\n", "\t", ".", ",", "é", "日", "٣", "\xff", "\xc3", "-", "\r", "\f", "\v", "\u00a0", "\u2003"}
	var b []byte
	for len(b) < n {
		b = append(b, alpha[rng.Intn(len(alpha))]...)
	}
	return b
}

func TestSplitMatchesRegexp(t *testing.T) {
	check := func(s []byte) {
		t.Helper()
		var got [][]byte
		Split(s, func(p []byte) { got = append(got, p) })
		want := splitRE(s)
		if len(got) != len(want) {
			t.Fatalf("%q: %d pieces, want %d\ngot  %q\nwant %q", s, len(got), len(want), got, want)
		}
		for i := range got {
			if !bytes.Equal(got[i], want[i]) {
				t.Fatalf("%q: piece %d = %q, want %q", s, i, got[i], want[i])
			}
		}
	}
	check([]byte(sampleText))
	rng := rand.New(rand.NewSource(1))
	for i := 0; i < 20000; i++ {
		check(randomText(rng, 1+rng.Intn(40)))
	}
}

func trainSmall(t *testing.T, size int) *Tokenizer {
	t.Helper()
	c := NewCounter()
	l := c.Local()
	for i := 0; i < 50; i++ {
		l.Add([]byte(sampleText))
	}
	rng := rand.New(rand.NewSource(2))
	for i := 0; i < 200; i++ {
		l.Add(randomText(rng, 200))
	}
	l.Flush()
	ws, ns := c.Words(1)
	tk, err := Train(ws, ns, size, nil)
	if err != nil {
		t.Fatal(err)
	}
	return tk
}

func TestRoundTrip(t *testing.T) {
	tk := trainSmall(t, 600)
	if tk.Size() > 600 {
		t.Fatalf("size %d", tk.Size())
	}
	rng := rand.New(rand.NewSource(3))
	enc := tk.NewEncoder(64)
	for i := 0; i < 2000; i++ {
		s := randomText(rng, rng.Intn(300))
		if i == 0 {
			s = []byte(sampleText)
		}
		ids := enc.Append(nil, s)
		if got := tk.Decode(ids); !bytes.Equal(got, s) {
			t.Fatalf("decode(encode(%q)) = %q", s, got)
		}
		if i == 0 && len(ids) >= len(s)/2 {
			t.Fatalf("sample: %d ids for %d bytes", len(ids), len(s))
		}
	}
}

// slowBPE is hodgemix's merge loop: merge the lowest-ranked pair's first
// occurrence, by token strings, until none is left.
func slowBPE(tk *Tokenizer, p []byte) []int32 {
	ranks := map[string]int{}
	vocab := map[string]int32{}
	for id, b := range tk.Bytes {
		if b != nil {
			vocab[show(b)] = int32(id)
		}
	}
	for i, m := range tk.Merges {
		ranks[show(tk.Bytes[m.A])+" "+show(tk.Bytes[m.B])] = i
	}
	var sym []string
	for _, c := range p {
		sym = append(sym, string(b2u[c]))
	}
	for {
		best, bi := 1<<30, -1
		for i := 0; i+1 < len(sym); i++ {
			if r, ok := ranks[sym[i]+" "+sym[i+1]]; ok && r < best {
				best, bi = r, i
			}
		}
		if bi < 0 {
			break
		}
		sym = append(sym[:bi], append([]string{sym[bi] + sym[bi+1]}, sym[bi+2:]...)...)
	}
	out := make([]int32, len(sym))
	for i, s := range sym {
		out[i] = vocab[s]
	}
	return out
}

func TestMatchesHodgemixBPE(t *testing.T) {
	tk := trainSmall(t, 700)
	rng := rand.New(rand.NewSource(4))
	for i := 0; i < 500; i++ {
		s := randomText(rng, rng.Intn(200))
		if i == 0 {
			s = []byte(sampleText)
		}
		var want []int32
		Split(s, func(p []byte) { want = append(want, slowBPE(tk, p)...) })
		if got := tk.Encode(string(s)); !slices.Equal(got, want) {
			t.Fatalf("%q:\n got %v\nwant %v", s, got, want)
		}
	}
}

func TestSaveLoad(t *testing.T) {
	tk := trainSmall(t, 500)
	p := filepath.Join(t.TempDir(), "tokenizer.json")
	if err := tk.Save(p); err != nil {
		t.Fatal(err)
	}
	tk2, err := Load(p)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(tk.Merges, tk2.Merges) || tk2.Size() != tk.Size() {
		t.Fatal("merges differ after load")
	}
	if tk2.ID(EOT) != int32(256+len(tk.Merges)) {
		t.Fatal("EOT id")
	}
	if !slices.Equal(tk.Encode(sampleText), tk2.Encode(sampleText)) {
		t.Fatal("encodings differ after load")
	}
	if strings.Contains(string(tk2.Decode([]int32{tk2.ID(EOT)})), "endoftext") == false {
		t.Fatal("special decode")
	}
}

func TestTrainDeterministic(t *testing.T) {
	a, b := trainSmall(t, 650), trainSmall(t, 650)
	if !slices.Equal(a.Merges, b.Merges) {
		t.Fatal("two trainings differ")
	}
}
