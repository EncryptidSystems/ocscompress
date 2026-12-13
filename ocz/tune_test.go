package ocz

import (
	"os"
	"sync"
	"testing"
	"time"
)

// TestTune codes the slice under variants of the params, in parallel.
// Run with OCZ_TUNE=1.
func TestTune(t *testing.T) {
	if os.Getenv("OCZ_TUNE") == "" {
		t.Skip("set OCZ_TUNE=1")
	}
	in, err := os.ReadFile("../runs/corpus/slice.jsonl")
	if err != nil {
		t.Skip(err)
	}
	d := defaultParams
	vars := map[string]func(p *params){
		"skip128":     func(p *params) { p.skip = 128 },
		"skip256":     func(p *params) { p.skip = 256 },
		"skip512":     func(p *params) { p.skip = 512 },
		"skip256-lr4": func(p *params) { p.skip = 256; p.lrA, p.lrB = 4, 4 },
		"skip256-lr6": func(p *params) { p.skip = 256; p.lrA, p.lrB = 6, 6 },
	}
	var mu sync.Mutex
	var wg sync.WaitGroup
	for name, f := range vars {
		wg.Add(1)
		go func() {
			defer wg.Done()
			m := newModel(256)
			p := d
			f(&p)
			m.params = p
			start := time.Now()
			n := len(m.encode(in, nil))
			mu.Lock()
			t.Logf("%-10s %d bytes  %.4f bits/byte  %.1fs", name, n, 8*float64(n)/float64(len(in)), time.Since(start).Seconds())
			mu.Unlock()
		}()
	}
	wg.Wait()
}
