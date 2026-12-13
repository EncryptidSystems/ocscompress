package lm

import (
	"cmp"
	"encoding/binary"
	"fmt"
	"io"
	"slices"
	"sync"
)

// Counts is a set of follower tables, one per context key, stored flat so
// a corpus of hundreds of megabytes fits in a few arrays instead of
// millions of maps. Table i has the followers Sym[Off[i]:Off[i+1]], sorted,
// with the positive counts Cnt[Off[i]:Off[i+1]].
type Counts struct {
	Keys []uint64
	Off  []uint32
	Sym  []uint16
	Cnt  []uint32

	tot   []uint32 // table totals
	slots []uint32 // open addressing over Keys: 0 is empty, else index+1
}

// node is one table: a view into the flat arrays.
type node struct {
	total uint32
	sym   []uint16
	cnt   []uint32
	off   uint32 // where sym and cnt start in the table's arrays
}

func (n node) count(s uint16) uint32 {
	lo, hi := 0, len(n.sym)
	for lo < hi {
		m := int(uint(lo+hi) >> 1)
		if n.sym[m] < s {
			lo = m + 1
		} else {
			hi = m
		}
	}
	if lo < len(n.sym) && n.sym[lo] == s {
		return n.cnt[lo]
	}
	return 0
}

// slotHash spreads a key over the lookup slots.
func slotHash(key uint64) uint64 {
	key ^= key >> 31
	key *= 0x7fb5d329728ea185
	key ^= key >> 27
	key *= 0x81dadef4bc2dd44d
	return key ^ key>>33
}

// lookup is key's table.
func (c *Counts) lookup(key uint64) (node, bool) {
	if len(c.slots) == 0 {
		return node{}, false
	}
	mask := uint64(len(c.slots) - 1)
	for h := slotHash(key) & mask; ; h = (h + 1) & mask {
		s := c.slots[h]
		if s == 0 {
			return node{}, false
		}
		if i := s - 1; c.Keys[i] == key {
			lo, hi := c.Off[i], c.Off[i+1]
			return node{c.tot[i], c.Sym[lo:hi], c.Cnt[lo:hi], lo}, true
		}
	}
}

// Len is the number of tables.
func (c *Counts) Len() int { return len(c.Keys) }

// Pairs is the number of (context, follower) entries.
func (c *Counts) Pairs() int { return len(c.Sym) }

// index checks the arrays and builds the totals and the lookup slots. A
// malformed table (a file that was damaged, say) is an error, not a panic
// later.
func (c *Counts) index() error {
	bad := func(what string) error { return fmt.Errorf("lm: malformed count table: %s", what) }
	if len(c.Keys) == 0 && len(c.Off) == 0 {
		c.Off = []uint32{0} // gob leaves an empty slice nil
	}
	if len(c.Off) != len(c.Keys)+1 || len(c.Sym) != len(c.Cnt) || c.Off[0] != 0 || int(c.Off[len(c.Keys)]) != len(c.Sym) {
		return bad("array lengths")
	}
	c.tot = make([]uint32, len(c.Keys))
	for i := range c.Keys {
		lo, hi := c.Off[i], c.Off[i+1]
		if hi <= lo || int(hi) > len(c.Sym) {
			return bad("offsets")
		}
		var total uint64
		for j := lo; j < hi; j++ {
			if c.Sym[j] >= V || (j > lo && c.Sym[j] <= c.Sym[j-1]) || c.Cnt[j] == 0 {
				return bad("followers")
			}
			total += uint64(c.Cnt[j])
		}
		if total >= 1<<32 {
			return bad("total")
		}
		c.tot[i] = uint32(total)
	}
	size := 1
	for size < 2*len(c.Keys) {
		size <<= 1
	}
	c.slots = make([]uint32, size)
	mask := uint64(size - 1)
	for i, key := range c.Keys {
		h := slotHash(key) & mask
		for c.slots[h] != 0 {
			if c.Keys[c.slots[h]-1] == key {
				return bad("repeated key")
			}
			h = (h + 1) & mask
		}
		c.slots[h] = uint32(i) + 1
	}
	return nil
}

// pairCounter counts (key, symbol) events in an open-addressing table that
// grows as needed. A slot is empty when its count is 0.
type pairCounter struct {
	key  []uint64
	sym  []uint16
	cnt  []uint32
	used int
}

func newPairCounter() *pairCounter {
	const size = 1 << 12
	return &pairCounter{key: make([]uint64, size), sym: make([]uint16, size), cnt: make([]uint32, size)}
}

func pairHash(key uint64, sym uint16) uint64 {
	return slotHash(key*0x9e3779b97f4a7c15 + uint64(sym) + 1)
}

func (pc *pairCounter) add(key uint64, sym uint16, n uint32) {
	if 2*(pc.used+1) > len(pc.cnt) {
		pc.grow()
	}
	mask := uint64(len(pc.cnt) - 1)
	for h := pairHash(key, sym) & mask; ; h = (h + 1) & mask {
		if pc.cnt[h] == 0 {
			pc.key[h], pc.sym[h], pc.cnt[h] = key, sym, n
			pc.used++
			return
		}
		if pc.key[h] == key && pc.sym[h] == sym {
			pc.cnt[h] += n
			return
		}
	}
}

func (pc *pairCounter) grow() {
	old := *pc
	size := 2 * len(old.cnt)
	*pc = pairCounter{key: make([]uint64, size), sym: make([]uint16, size), cnt: make([]uint32, size)}
	for i, c := range old.cnt {
		if c != 0 {
			pc.add(old.key[i], old.sym[i], c)
		}
	}
}

type pairEntry struct {
	key uint64
	sym uint16
	cnt uint32
}

// entries are the counted pairs sorted by key, then symbol.
func (pc *pairCounter) entries() []pairEntry {
	out := make([]pairEntry, 0, pc.used)
	for i, c := range pc.cnt {
		if c != 0 {
			out = append(out, pairEntry{pc.key[i], pc.sym[i], c})
		}
	}
	slices.SortFunc(out, func(a, b pairEntry) int {
		if a.key != b.key {
			return cmp.Compare(a.key, b.key)
		}
		return cmp.Compare(a.sym, b.sym)
	})
	return out
}

// appendEntries adds sorted entries, whose keys are not yet in c, as tables.
func (c *Counts) appendEntries(es []pairEntry) {
	for i, e := range es {
		if i == 0 || e.key != es[i-1].key {
			if i > 0 {
				c.Off = append(c.Off, uint32(len(c.Sym)))
			}
			c.Keys = append(c.Keys, e.key)
		}
		c.Sym = append(c.Sym, e.sym)
		c.Cnt = append(c.Cnt, e.cnt)
	}
	if len(es) > 0 {
		c.Off = append(c.Off, uint32(len(c.Sym)))
	}
}

// shardBits sets the number of shards a count is split into.
const shardBits = 4

// shardOf is the shard that counts key: Fibonacci hashing, one multiply,
// since it runs for every event of every shard's pass.
func shardOf(key uint64) int { return int((key * 0x9e3779b97f4a7c15) >> (64 - shardBits)) }

// countShards builds a Counts from the events emit adds. Each shard runs
// emit over the whole input, and emit adds only the events whose key has
// shardOf(key) == shard, so each key's table is built by one shard and no
// counts are merged. The result does not depend on the number of cores.
func countShards(emit func(shard int, pc *pairCounter)) (*Counts, error) {
	const shards = 1 << shardBits
	parts := make([][]pairEntry, shards)
	var wg sync.WaitGroup
	for s := range shards {
		wg.Add(1)
		go func() {
			defer wg.Done()
			pc := newPairCounter()
			emit(s, pc)
			parts[s] = pc.entries()
		}()
	}
	wg.Wait()
	return fromEntries(parts...)
}

// fromEntries joins sorted entry lists whose keys are disjoint.
func fromEntries(parts ...[]pairEntry) (*Counts, error) {
	n := 0
	for _, p := range parts {
		n += len(p)
	}
	if n >= 1<<32 {
		return nil, fmt.Errorf("lm: %d count entries is more than a table holds", n)
	}
	c := &Counts{Off: []uint32{0}, Sym: make([]uint16, 0, n), Cnt: make([]uint32, 0, n)}
	for i, p := range parts {
		c.appendEntries(p)
		parts[i] = nil
	}
	return c, c.index()
}

// write streams c's arrays: the number of tables and of entries, then
// Keys, Off, Sym and Cnt, little-endian.
func (c *Counts) write(w io.Writer) error {
	var hdr [16]byte
	binary.LittleEndian.PutUint64(hdr[:8], uint64(len(c.Keys)))
	binary.LittleEndian.PutUint64(hdr[8:], uint64(len(c.Sym)))
	if _, err := w.Write(hdr[:]); err != nil {
		return err
	}
	off := c.Off
	if len(off) == 0 {
		off = []uint32{0}
	}
	buf := make([]byte, 1<<16)
	if err := writeWords(w, buf, len(c.Keys), 8, func(b []byte, i int) { binary.LittleEndian.PutUint64(b, c.Keys[i]) }); err != nil {
		return err
	}
	if err := writeWords(w, buf, len(off), 4, func(b []byte, i int) { binary.LittleEndian.PutUint32(b, off[i]) }); err != nil {
		return err
	}
	if err := writeWords(w, buf, len(c.Sym), 2, func(b []byte, i int) { binary.LittleEndian.PutUint16(b, c.Sym[i]) }); err != nil {
		return err
	}
	return writeWords(w, buf, len(c.Cnt), 4, func(b []byte, i int) { binary.LittleEndian.PutUint32(b, c.Cnt[i]) })
}

func writeWords(w io.Writer, buf []byte, n, size int, put func(b []byte, i int)) error {
	per := len(buf) / size
	for i := 0; i < n; i += per {
		k := min(per, n-i)
		for j := 0; j < k; j++ {
			put(buf[j*size:], i+j)
		}
		if _, err := w.Write(buf[:k*size]); err != nil {
			return err
		}
	}
	return nil
}

func readWords(r io.Reader, buf []byte, n, size int, get func(b []byte, i int)) error {
	per := len(buf) / size
	for i := 0; i < n; i += per {
		k := min(per, n-i)
		if _, err := io.ReadFull(r, buf[:k*size]); err != nil {
			return err
		}
		for j := 0; j < k; j++ {
			get(buf[j*size:], i+j)
		}
	}
	return nil
}

// read reads arrays written by write. index must follow to check them.
func (c *Counts) read(r io.Reader) error {
	var hdr [16]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return err
	}
	nk, ns := binary.LittleEndian.Uint64(hdr[:8]), binary.LittleEndian.Uint64(hdr[8:])
	if nk >= 1<<32 || ns >= 1<<32 || nk > ns {
		return fmt.Errorf("sizes %d tables, %d entries", nk, ns)
	}
	c.Keys, c.Off, c.Sym, c.Cnt = make([]uint64, nk), make([]uint32, nk+1), make([]uint16, ns), make([]uint32, ns)
	buf := make([]byte, 1<<16)
	if err := readWords(r, buf, len(c.Keys), 8, func(b []byte, i int) { c.Keys[i] = binary.LittleEndian.Uint64(b) }); err != nil {
		return err
	}
	if err := readWords(r, buf, len(c.Off), 4, func(b []byte, i int) { c.Off[i] = binary.LittleEndian.Uint32(b) }); err != nil {
		return err
	}
	if err := readWords(r, buf, len(c.Sym), 2, func(b []byte, i int) { c.Sym[i] = binary.LittleEndian.Uint16(b) }); err != nil {
		return err
	}
	return readWords(r, buf, len(c.Cnt), 4, func(b []byte, i int) { c.Cnt[i] = binary.LittleEndian.Uint32(b) })
}
