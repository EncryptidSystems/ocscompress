package tlm

import (
	"encoding/binary"
	"fmt"
	"io"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
)

// Data streams training windows out of uint16 token shards (ocstok encode).
// A shard is read one chunk at a time; the windows of a chunk are visited
// in a seeded random order. Memory is one chunk, whatever the corpus size.
// The position is plain data, so a checkpoint resumes the exact stream.
type Data struct {
	Files []string
	Ctx   int
	Chunk int // tokens per chunk
	Seed  int64
	Pos   DataPos

	sizes []int64 // tokens per file
	buf   []uint16
	perm  []int32
	at    DataPos // the chunk in buf (File −1: none)
}

// DataPos is where the stream is.
type DataPos struct {
	Epoch, File, Chunk, Win int
}

// OpenData lists dir/train-*.u16.
func OpenData(dir string, ctx int, seed int64) (*Data, error) {
	files, err := filepath.Glob(filepath.Join(dir, "train-*.u16"))
	if err != nil {
		return nil, err
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("tlm: no train-*.u16 in %s", dir)
	}
	sort.Strings(files)
	d := &Data{Files: files, Ctx: ctx, Chunk: 1 << 25, Seed: seed, at: DataPos{File: -1}}
	var total int64
	for _, f := range files {
		st, err := os.Stat(f)
		if err != nil {
			return nil, err
		}
		d.sizes = append(d.sizes, st.Size()/2)
		total += st.Size() / 2
	}
	if total < int64(ctx+1) {
		return nil, fmt.Errorf("tlm: %d tokens in %s", total, dir)
	}
	return d, nil
}

// Tokens is the number of training tokens on disk.
func (d *Data) Tokens() int64 {
	var t int64
	for _, s := range d.sizes {
		t += s
	}
	return t
}

func (d *Data) load() error {
	p := d.Pos
	if d.at.File == p.File && d.at.Chunk == p.Chunk && d.at.Epoch == p.Epoch && d.buf != nil {
		return nil
	}
	start := int64(p.Chunk) * int64(d.Chunk)
	n := min(int64(d.Chunk), d.sizes[p.File]-start)
	f, err := os.Open(d.Files[p.File])
	if err != nil {
		return err
	}
	defer f.Close()
	raw := make([]byte, n*2)
	if _, err := f.ReadAt(raw, start*2); err != nil && err != io.EOF {
		return err
	}
	if cap(d.buf) < int(n) {
		d.buf = make([]uint16, n)
	}
	d.buf = d.buf[:n]
	for i := range d.buf {
		d.buf[i] = binary.LittleEndian.Uint16(raw[2*i:])
	}
	nw := (int(n) - 1) / d.Ctx
	rng := rand.New(rand.NewSource(d.Seed ^ int64(p.Epoch)<<40 ^ int64(p.File)<<20 ^ int64(p.Chunk)))
	d.perm = d.perm[:0]
	for i := 0; i < nw; i++ {
		d.perm = append(d.perm, int32(i))
	}
	rng.Shuffle(len(d.perm), func(i, j int) { d.perm[i], d.perm[j] = d.perm[j], d.perm[i] })
	d.at = p
	return nil
}

func (d *Data) advance() {
	d.Pos.Win = 0
	d.Pos.Chunk++
	if int64(d.Pos.Chunk)*int64(d.Chunk) >= d.sizes[d.Pos.File]-1 {
		d.Pos.Chunk = 0
		d.Pos.File++
		if d.Pos.File == len(d.Files) {
			d.Pos.File = 0
			d.Pos.Epoch++
		}
	}
}

// Next fills b windows: tokens[i*Ctx+t] and the next token as its target.
func (d *Data) Next(tokens, targets []int32, b int) error {
	T := d.Ctx
	for i := 0; i < b; i++ {
		for {
			if err := d.load(); err != nil {
				return err
			}
			if d.Pos.Win < len(d.perm) {
				break
			}
			d.advance()
		}
		w := int(d.perm[d.Pos.Win]) * T
		d.Pos.Win++
		for t := 0; t < T; t++ {
			tokens[i*T+t] = int32(d.buf[w+t])
			targets[i*T+t] = int32(d.buf[w+t+1])
		}
	}
	return nil
}

// ReadVal reads the first n windows of ctx+1 tokens from a val.u16 file.
func ReadVal(path string, ctx, n int) (tokens, targets []int32, err error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	raw := make([]byte, (n*ctx+1)*2)
	got, err := io.ReadFull(f, raw)
	if err != nil && err != io.ErrUnexpectedEOF {
		return nil, nil, err
	}
	all := make([]uint16, got/2)
	for i := range all {
		all[i] = binary.LittleEndian.Uint16(raw[2*i:])
	}
	n = min(n, (len(all)-1)/ctx)
	if n < 1 {
		return nil, nil, fmt.Errorf("tlm: %s holds fewer than %d tokens", path, ctx+1)
	}
	tokens, targets = make([]int32, n*ctx), make([]int32, n*ctx)
	for i := 0; i < n*ctx; i++ {
		tokens[i] = int32(all[i])
		targets[i] = int32(all[i+1])
	}
	return tokens, targets, nil
}
