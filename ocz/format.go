package ocz

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"runtime"
	"sync"
)

// Stream layout, all integers little-endian:
//
//	header  "OCZ1" | u8 version 2 | u32 MemMiB | u32 BlockSize
//	        | u8 prior mode | u32 prior length | SHA-256 of the dictionary
//	block   u32 rawLen | u32 compLen | u32 CRC-32C of the raw bytes | payload
//	...
//	end     u32 0 | u64 total raw length | SHA-256 of the raw bytes
//
// The prior mode is PriorNone, PriorFirst (the first block, coded from an
// empty model, primes every later block; the length is the prime size
// asked for) or PriorDict (an outside dictionary primes every block; the
// length and hash identify it). A version-1 header is the first 13 bytes
// alone, with no prior.
//
// A block whose coded form is not shorter than the raw bytes is stored raw,
// with compLen = rawLen, so incompressible input grows only by its framing.
// The table sizes the decoder must reproduce follow from MemMiB, the prior
// mode and each block's rawLen, so the stream records MemMiB and the
// decoder allocates what the encoder did. Nothing needs the input's length
// in advance, so both directions stream.

var magic = [4]byte{'O', 'C', 'Z', '1'}

const (
	version      = 2
	headerLenV1  = 13
	headerLen    = headerLenV1 + 1 + 4 + sha256.Size
	MaxBlockSize = 1<<31 - 1
	minMemMiB    = 16
	maxMemMiB    = 1 << 16
)

// Prior modes.
const (
	PriorNone  = 0
	PriorFirst = 1
	PriorDict  = 2
)

var castagnoli = crc32.MakeTable(crc32.Castagnoli)

// ErrCorrupt reports a stream that does not decode to what was encoded.
var ErrCorrupt = errors.New("ocz: corrupt stream")

// ErrDict reports a missing or different dictionary.
var ErrDict = errors.New("ocz: dictionary")

// Options sets the encoder.
type Options struct {
	MemMiB    int // context-table budget per worker, in MiB (default 1024)
	BlockSize int // bytes per independently coded block (default 256 MiB)
	Workers   int // blocks coded at once (default: cores, within 16 GiB)
	// PrimeSize, if not 0, makes the first PrimeSize bytes of the input a
	// block whose end state primes every later block.
	PrimeSize int
	// Dict, if set, primes every block; the decoder needs the same bytes.
	Dict []byte
}

// DecodeOptions sets the decoder; the rest is read from the stream.
type DecodeOptions struct {
	Workers int
	Dict    []byte // the dictionary a PriorDict stream was coded with
}

// DefaultOptions is the encoder's default.
func DefaultOptions() Options { return Options{MemMiB: 1024, BlockSize: 256 << 20} }

func (o Options) check() (Options, error) {
	d := DefaultOptions()
	if o.MemMiB == 0 {
		o.MemMiB = d.MemMiB
	}
	if o.BlockSize == 0 {
		o.BlockSize = d.BlockSize
	}
	if o.MemMiB < minMemMiB || o.MemMiB > maxMemMiB {
		return o, fmt.Errorf("ocz: memory %d MiB outside %d..%d", o.MemMiB, minMemMiB, maxMemMiB)
	}
	if o.BlockSize < 1 || o.BlockSize > MaxBlockSize {
		return o, fmt.Errorf("ocz: block size %d outside 1..%d", o.BlockSize, MaxBlockSize)
	}
	if o.PrimeSize < 0 || o.Workers < 0 {
		return o, fmt.Errorf("ocz: prime size %d, %d workers", o.PrimeSize, o.Workers)
	}
	if o.PrimeSize > 0 && o.Dict != nil {
		return o, errors.New("ocz: a stream is primed by its first block or by a dictionary, not both")
	}
	if p := max(o.PrimeSize, len(o.Dict)); int64(p)+int64(o.BlockSize) > MaxBlockSize {
		return o, fmt.Errorf("ocz: prior of %d bytes and blocks of %d exceed %d", p, o.BlockSize, MaxBlockSize)
	}
	if o.Workers == 0 {
		o.Workers = defaultWorkers(o.MemMiB, o.BlockSize, max(o.PrimeSize, len(o.Dict)))
	}
	return o, nil
}

// WorkerBytes is the memory one worker holds: its tables, a prior's
// history and, at most, a raw block and its coded form.
func WorkerBytes(memMiB, blockSize, priorLen int) int64 {
	return int64(memMiB)<<20 + 2*int64(blockSize) + int64(priorLen)
}

// defaultWorkers fits the workers, and a prior's own tables, in 16 GiB.
func defaultWorkers(memMiB, blockSize, priorLen int) int {
	budget := int64(16 << 30)
	if priorLen > 0 {
		budget -= int64(memMiB)<<20 + int64(priorLen)
	}
	return max(1, min(runtime.NumCPU(), int(budget/WorkerBytes(memMiB, blockSize, priorLen))))
}

// Stats describes one stream.
type Stats struct {
	In, Out int64 // raw and coded bytes
	Blocks  int   // including a priming first block
}

type countWriter struct {
	w io.Writer
	n int64
}

func (c *countWriter) Write(p []byte) (int, error) {
	n, err := c.w.Write(p)
	c.n += int64(n)
	return n, err
}

type job struct {
	raw, comp []byte
	crc       uint32
	done      chan struct{}
}

// readBlock reads up to max bytes, growing its buffer as data arrives, so a
// small input does not allocate a whole block. last reports the end of r.
func readBlock(r io.Reader, max int) (b []byte, last bool, err error) {
	chunk := 1 << 20
	for len(b) < max {
		need := min(chunk, max-len(b))
		if cap(b)-len(b) < need {
			nb := make([]byte, len(b), len(b)+need+len(b)/2)
			copy(nb, b)
			b = nb
		}
		n, err := io.ReadFull(r, b[len(b):len(b)+need])
		b = b[:len(b)+n]
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			return b, true, nil
		}
		if err != nil {
			return b, true, err
		}
		chunk = min(chunk*2, 64<<20)
	}
	return b, false, nil
}

// pipeline runs work on jobs with workers goroutines, each with a model
// from mk, and hands the jobs to emit in the order they were fed.
func pipeline(workers int, feed func(submit func(*job) bool) error, mk func() *model, work func(m *model, j *job), emit func(j *job) error) error {
	jobs := make(chan *job)
	order := make(chan *job, workers)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var m *model
			for j := range jobs {
				if m == nil {
					m = mk()
				}
				work(m, j)
				close(j.done)
			}
		}()
	}
	var emitErr error
	var mu sync.Mutex
	stopped := false
	emitted := make(chan struct{})
	go func() {
		defer close(emitted)
		for j := range order {
			<-j.done
			if emitErr == nil {
				if emitErr = emit(j); emitErr != nil {
					mu.Lock()
					stopped = true
					mu.Unlock()
				}
			}
			j.raw, j.comp = nil, nil
		}
	}()
	feedErr := feed(func(j *job) bool {
		mu.Lock()
		s := stopped
		mu.Unlock()
		if s {
			return false
		}
		j.done = make(chan struct{})
		order <- j
		jobs <- j
		return true
	})
	close(jobs)
	close(order)
	<-emitted
	wg.Wait()
	if feedErr != nil {
		return feedErr
	}
	return emitErr
}

// Compress codes r to w.
func Compress(w io.Writer, r io.Reader, o Options) (Stats, error) {
	o, err := o.check()
	if err != nil {
		return Stats{}, err
	}
	bw := bufio.NewWriterSize(w, 1<<20)
	cw := &countWriter{w: bw}
	h := Header{Version: version, MemMiB: o.MemMiB, BlockSize: o.BlockSize}
	switch {
	case o.Dict != nil:
		h.Prior, h.PriorLen, h.DictSum = PriorDict, len(o.Dict), sha256.Sum256(o.Dict)
	case o.PrimeSize > 0:
		h.Prior, h.PriorLen = PriorFirst, o.PrimeSize
	}
	if _, err := cw.Write(h.bytes()); err != nil {
		return Stats{}, err
	}
	sum := sha256.New()
	var st Stats
	emit := func(raw, comp []byte, crc uint32) error {
		var fh [12]byte
		binary.LittleEndian.PutUint32(fh[0:], uint32(len(raw)))
		binary.LittleEndian.PutUint32(fh[4:], uint32(len(comp)))
		binary.LittleEndian.PutUint32(fh[8:], crc)
		sum.Write(raw)
		st.In += int64(len(raw))
		st.Blocks++
		if _, err := cw.Write(fh[:]); err != nil {
			return err
		}
		_, err := cw.Write(comp)
		return err
	}
	var p *prior
	done := false
	switch h.Prior {
	case PriorDict:
		p, _ = buildPrior(o.MemMiB, bytes.Clone(o.Dict), false)
	case PriorFirst:
		b, last, err := readBlock(r, o.PrimeSize)
		if err != nil {
			return st, err
		}
		if len(b) > 0 {
			crc := crc32.Checksum(b, castagnoli)
			var comp []byte
			p, comp = buildPrior(o.MemMiB, b, true)
			if len(comp) >= len(b) {
				comp = b
			}
			if err := emit(b, comp, crc); err != nil {
				return st, err
			}
		}
		done = last
	}
	if !done {
		err = pipeline(o.Workers,
			func(submit func(*job) bool) error {
				for {
					b, last, err := readBlock(r, o.BlockSize)
					if err != nil {
						return err
					}
					if len(b) > 0 && !submit(&job{raw: b}) {
						return nil
					}
					if last {
						return nil
					}
				}
			},
			func() *model { return newModel(o.MemMiB) },
			func(m *model, j *job) {
				j.crc = crc32.Checksum(j.raw, castagnoli)
				out := make([]byte, 0, len(j.raw)/4+64)
				if p != nil {
					j.comp = m.encodeAfter(p, j.raw, out)
				} else {
					j.comp = m.encode(j.raw, out)
				}
				if len(j.comp) >= len(j.raw) {
					j.comp = j.raw
				}
			},
			func(j *job) error { return emit(j.raw, j.comp, j.crc) })
		if err != nil {
			return st, err
		}
	}
	var end [4 + 8 + sha256.Size]byte
	binary.LittleEndian.PutUint64(end[4:], uint64(st.In))
	copy(end[12:], sum.Sum(nil))
	if _, err := cw.Write(end[:]); err != nil {
		return st, err
	}
	if err := bw.Flush(); err != nil {
		return st, err
	}
	st.Out = cw.n
	return st, nil
}

// Header is what a stream's header records.
type Header struct {
	Version           int
	MemMiB, BlockSize int
	Prior             int // PriorNone, PriorFirst or PriorDict
	PriorLen          int // PriorFirst: the prime size; PriorDict: the dictionary's length
	DictSum           [sha256.Size]byte
}

func (h Header) bytes() []byte {
	b := make([]byte, headerLen)
	copy(b, magic[:])
	b[4] = byte(h.Version)
	binary.LittleEndian.PutUint32(b[5:], uint32(h.MemMiB))
	binary.LittleEndian.PutUint32(b[9:], uint32(h.BlockSize))
	b[13] = byte(h.Prior)
	binary.LittleEndian.PutUint32(b[14:], uint32(h.PriorLen))
	copy(b[18:], h.DictSum[:])
	return b
}

// ReadHeader reads a stream's header.
func ReadHeader(r io.Reader) (Header, error) {
	b := make([]byte, headerLen)
	if _, err := io.ReadFull(r, b[:headerLenV1]); err != nil {
		return Header{}, fmt.Errorf("%w: header: %v", ErrCorrupt, err)
	}
	if !bytes.Equal(b[:4], magic[:]) {
		return Header{}, fmt.Errorf("%w: not an ocz stream", ErrCorrupt)
	}
	h := Header{Version: int(b[4]), MemMiB: int(binary.LittleEndian.Uint32(b[5:])), BlockSize: int(binary.LittleEndian.Uint32(b[9:]))}
	switch h.Version {
	case 1:
	case 2:
		if _, err := io.ReadFull(r, b[headerLenV1:]); err != nil {
			return Header{}, fmt.Errorf("%w: header: %v", ErrCorrupt, err)
		}
		h.Prior, h.PriorLen = int(b[13]), int(binary.LittleEndian.Uint32(b[14:]))
		copy(h.DictSum[:], b[18:])
	default:
		return Header{}, fmt.Errorf("ocz: stream version %d, this build reads 1 and 2", h.Version)
	}
	if h.MemMiB < minMemMiB || h.MemMiB > maxMemMiB || h.BlockSize < 1 || h.BlockSize > MaxBlockSize ||
		h.Prior > PriorDict || h.PriorLen < 0 || int64(h.PriorLen)+int64(h.BlockSize) > MaxBlockSize {
		return Header{}, fmt.Errorf("%w: header %+v", ErrCorrupt, h)
	}
	return h, nil
}

// frame is one block as read from a stream.
type frame struct {
	raw, comp []byte // raw is allocated, to be filled
	crc       uint32
}

// readFrames reads blocks until the end marker, then the trailer.
type frameReader struct {
	r     io.Reader
	h     Header
	n     int64 // stream bytes read after the header
	total uint64
	sum   []byte
}

// next returns the next block, or ok false at the end marker, after which
// fr.total and fr.sum hold the trailer.
func (fr *frameReader) next(maxRaw int) (f frame, ok bool, err error) {
	var fh [12]byte
	if _, err := io.ReadFull(fr.r, fh[:4]); err != nil {
		return f, false, fmt.Errorf("%w: block header: %v", ErrCorrupt, err)
	}
	rawLen := int(binary.LittleEndian.Uint32(fh[0:]))
	if rawLen == 0 {
		var end [8 + sha256.Size]byte
		if _, err := io.ReadFull(fr.r, end[:]); err != nil {
			return f, false, fmt.Errorf("%w: trailer: %v", ErrCorrupt, err)
		}
		fr.total, fr.sum = binary.LittleEndian.Uint64(end[:]), end[8:]
		fr.n += 4 + int64(len(end))
		return f, false, nil
	}
	if _, err := io.ReadFull(fr.r, fh[4:]); err != nil {
		return f, false, fmt.Errorf("%w: block header: %v", ErrCorrupt, err)
	}
	compLen := int(binary.LittleEndian.Uint32(fh[4:]))
	if rawLen > maxRaw || compLen > rawLen {
		return f, false, fmt.Errorf("%w: block of %d bytes coded in %d", ErrCorrupt, rawLen, compLen)
	}
	f = frame{raw: make([]byte, rawLen), comp: make([]byte, compLen), crc: binary.LittleEndian.Uint32(fh[8:])}
	if _, err := io.ReadFull(fr.r, f.comp); err != nil {
		return f, false, fmt.Errorf("%w: block payload: %v", ErrCorrupt, err)
	}
	fr.n += 12 + int64(compLen)
	return f, true, nil
}

// Decompress decodes r to w, checking every block's CRC and the whole
// stream's length and SHA-256. Workers 0 picks a default from the header.
func Decompress(w io.Writer, r io.Reader, o DecodeOptions) (Stats, error) {
	br := bufio.NewReaderSize(r, 1<<20)
	h, err := ReadHeader(br)
	if err != nil {
		return Stats{}, err
	}
	hdrLen := int64(headerLen)
	if h.Version == 1 {
		hdrLen = headerLenV1
	}
	workers := o.Workers
	if workers <= 0 {
		priorLen := 0
		if h.Prior != PriorNone {
			priorLen = h.PriorLen
		}
		workers = defaultWorkers(h.MemMiB, h.BlockSize, priorLen)
	}
	bw := bufio.NewWriterSize(w, 1<<20)
	sum := sha256.New()
	var st Stats
	fr := &frameReader{r: br, h: h}
	write := func(raw []byte, crc uint32) error {
		if crc32.Checksum(raw, castagnoli) != crc {
			return fmt.Errorf("%w: block %d fails its CRC", ErrCorrupt, st.Blocks)
		}
		sum.Write(raw)
		st.In += int64(len(raw))
		st.Blocks++
		_, err := bw.Write(raw)
		return err
	}
	var p *prior
	ended := false
	switch h.Prior {
	case PriorDict:
		if o.Dict == nil {
			return st, fmt.Errorf("%w: the stream was coded with a %d-byte dictionary; none given", ErrDict, h.PriorLen)
		}
		if len(o.Dict) != h.PriorLen || sha256.Sum256(o.Dict) != h.DictSum {
			return st, fmt.Errorf("%w: not the dictionary the stream was coded with", ErrDict)
		}
		p, _ = buildPrior(h.MemMiB, bytes.Clone(o.Dict), false)
	case PriorFirst:
		f, ok, err := fr.next(h.PriorLen)
		if err != nil {
			return st, err
		}
		if ok {
			if len(f.comp) == len(f.raw) {
				copy(f.raw, f.comp)
				p, _ = buildPrior(h.MemMiB, f.raw, false)
			} else {
				p = decodePrior(h.MemMiB, f.comp, len(f.raw))
				f.raw = p.data
			}
			if err := write(f.raw, f.crc); err != nil {
				return st, err
			}
		}
		ended = !ok
	}
	if !ended {
		err = pipeline(workers,
			func(submit func(*job) bool) error {
				for {
					f, ok, err := fr.next(h.BlockSize)
					if err != nil || !ok {
						return err
					}
					if !submit(&job{raw: f.raw, comp: f.comp, crc: f.crc}) {
						return nil
					}
				}
			},
			func() *model { return newModel(h.MemMiB) },
			func(m *model, j *job) {
				switch {
				case len(j.comp) == len(j.raw):
					copy(j.raw, j.comp)
				case p != nil:
					m.decodeAfter(p, j.comp, j.raw)
				default:
					m.decode(j.comp, j.raw)
				}
			},
			func(j *job) error { return write(j.raw, j.crc) })
		if err != nil {
			return st, err
		}
	}
	st.Out = hdrLen + fr.n
	if uint64(st.In) != fr.total || !bytes.Equal(sum.Sum(nil), fr.sum) {
		return st, fmt.Errorf("%w: decoded %d bytes, stream records %d; SHA-256 match %v", ErrCorrupt, st.In, fr.total, bytes.Equal(sum.Sum(nil), fr.sum))
	}
	return st, bw.Flush()
}
