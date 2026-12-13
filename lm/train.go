package lm

import (
	"cmp"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sort"
)

// Config is one training run.
type Config struct {
	Order      int     // anchor n-gram order, 1..MaxOrder
	Long       []int   // longer hashed context lengths, increasing, each ≥ Order
	MinLong    int     // a long or word context is used once it occurs this often
	Words      int     // word-context layers, 0..MaxWords
	Cont       bool    // exact layers below the top use continuation counts
	EscapeFit  int     // training positions the escape factors are fitted on; 0 keeps Witten–Bell's
	Ctx        int     // symbols the network reads
	Dim        int     // embedding width per symbol
	Hidden     int     // hidden width
	KeyBuckets int     // buckets the enclosing JSON key is hashed into
	Bound      float64 // |δ| ≤ Bound
	LR         float64 // first step size tried at every step
	Batch      int     // positions per step
	Steps      int     // steps
	EvalEvery  int     // steps between gate checkpoints
	GateMax    int     // most gate positions cached; 0 keeps all
	Precond    bool    // scale each gradient entry by its running RMS
	Seed       uint64
	Log        func(string) `json:"-"` // progress lines; nil is silent
}

// DefaultConfig is a starting point, measured on a 431 MB corpus of chat
// records and on a 4 MB slice of it.
func DefaultConfig() Config {
	return Config{Order: 8, Long: []int{12, 16, 20, 24, 32}, MinLong: 3, Words: 2, Cont: true, EscapeFit: 1 << 20, Ctx: 16, Dim: 16, Hidden: 128, KeyBuckets: 256, Bound: 4, LR: 0.005,
		Batch: 512, Steps: 2000, EvalEvery: 100, GateMax: 1 << 15, Precond: true, Seed: 1}
}

func (c Config) check() error {
	switch {
	case c.Order < 1 || c.Order > MaxOrder:
		return fmt.Errorf("lm: order %d outside 1..%d", c.Order, MaxOrder)
	case checkLong(c.Order, c.Long, c.MinLong) != nil:
		return checkLong(c.Order, c.Long, c.MinLong)
	case c.Words < 0 || c.Words > MaxWords || (c.Words > 0 && c.MinLong < 1):
		return fmt.Errorf("lm: %d word layers with minimum count %d", c.Words, c.MinLong)
	case c.Ctx < 1 || c.Dim < 1 || c.Hidden < 1 || c.KeyBuckets < 1 || c.KeyBuckets > 1<<16:
		return fmt.Errorf("lm: ctx=%d dim=%d hidden=%d key buckets=%d", c.Ctx, c.Dim, c.Hidden, c.KeyBuckets)
	case !(c.Bound > 0) || math.IsInf(c.Bound, 0):
		return fmt.Errorf("lm: bound %g", c.Bound)
	case !(c.LR > 0):
		return fmt.Errorf("lm: learning rate %g", c.LR)
	case c.EscapeFit < 0:
		return fmt.Errorf("lm: escape fit %d", c.EscapeFit)
	case c.Batch < 1 || c.Steps < 0 || c.EvalEvery < 1 || c.GateMax < 0:
		return fmt.Errorf("lm: batch=%d steps=%d eval=%d gate-max=%d", c.Batch, c.Steps, c.EvalEvery, c.GateMax)
	}
	return nil
}

// Report is what a run measured. Losses are bits per symbol: per byte,
// with each document's closing Boundary counted as one more symbol.
type Report struct {
	TrainDocs, GateDocs, TestDocs int
	TrainSymbols, TestSymbols     int
	AnchorContexts, AnchorEntries int     // byte-context tables and their entries, long ones included
	EscapeBefore, EscapeAfter     float64 // leave-one-out anchor bits on the escape-fit positions, before and after the fit
	Steps, Accepted               int
	KeptStep                      int // step of the checkpoint kept; 0 is the untrained net
	Lambda                        float64
	GateAnchor, GateModel         float64 // on the cached gate positions
	TestAnchor, TestModel         float64
	MaxShift                      float64 // largest |log p_model − log p_anchor| on test, nats
	ShiftBound                    float64 // 2·Lambda·Bound
}

// corpusIndex numbers the predicted positions of docs (symbols 1..len−1
// of each) from 0, in order.
type corpusIndex struct {
	cum []int64 // cum[i] is the number of positions in docs[:i]
}

func newIndex(docs []Doc) corpusIndex {
	cum := make([]int64, len(docs)+1)
	for i, d := range docs {
		cum[i+1] = cum[i] + int64(len(d)-1)
	}
	return corpusIndex{cum}
}

func (x corpusIndex) total() int64 { return x.cum[len(x.cum)-1] }

// at is position j.
func (x corpusIndex) at(j int64) position {
	i := sort.Search(len(x.cum)-1, func(i int) bool { return x.cum[i+1] > j })
	return position{int32(i), int32(j - x.cum[i] + 1)}
}

// permutation is a pseudo-random bijection of 0..n−1 that takes no memory:
// a four-round Feistel network on the smallest even number of bits that
// covers n, with cycle walking to stay below n. A training epoch visits
// every position once in its order without storing a list of positions.
type permutation struct {
	n    uint64
	half uint
	keys [4]uint64
}

func newPermutation(n uint64, rng *rand.Rand) permutation {
	p := permutation{n: n, half: 1}
	for uint64(1)<<(2*p.half) < n {
		p.half++
	}
	for i := range p.keys {
		p.keys[i] = rng.Uint64()
	}
	return p
}

func (p permutation) at(i uint64) uint64 {
	mask := uint64(1)<<p.half - 1
	x := i
	for {
		l, r := x>>p.half, x&mask
		for _, k := range p.keys {
			l, r = r, l^(slotHash(r^k)&mask)
		}
		if x = l<<p.half | r; x < p.n {
			return x
		}
	}
}

// forPositions calls f for every position of docs, which must be checked,
// with the grammar state before it, in nChunks pieces run in parallel; c
// is the piece.
func forPositions(docs []Doc, x corpusIndex, buckets int, f func(c int, d Doc, t int, st *snap)) {
	parallel(int(x.total()), func(c, lo, hi int) {
		p := x.at(int64(lo))
		di, t := int(p.d), int(p.t)
		m := newMachine(buckets)
		for i := 1; i < t; i++ {
			m.mustStep(docs[di][i])
		}
		for j := lo; j < hi; j++ {
			d := docs[di]
			f(c, d, t, &m.snap)
			m.mustStep(d[t])
			if t++; t == len(d) {
				di, t, m = di+1, 1, newMachine(buckets)
			}
		}
	})
}

// trainer holds one run's state.
type trainer struct {
	cfg   Config
	g     *NGram
	net   *Net
	docs  []Doc
	idx   corpusIndex
	rng   *rand.Rand
	perm  permutation // this epoch's order
	next  uint64      // the epoch's next index
	sc    []*scratch
	ab    []*anchorBuf // the batch's anchor, leave-one-out
	batch []position
	bsn   []snap // the batch's grammar states
	grad  [][]float64
	saved [][]float64
	rms   [][]float64
	nrms  int
}

func (tr *trainer) log(format string, a ...any) {
	if tr.cfg.Log != nil {
		tr.cfg.Log(fmt.Sprintf(format, a...))
	}
}

// draw takes the next batch of the epoch, starting a new epoch in a new
// order when this one has too few positions left, and sorts it so that
// positions in one document share one run of the grammar.
func (tr *trainer) draw() {
	if tr.next+uint64(len(tr.batch)) > tr.perm.n {
		tr.perm, tr.next = newPermutation(uint64(tr.idx.total()), tr.rng), 0
	}
	for i := range tr.batch {
		tr.batch[i] = tr.idx.at(int64(tr.perm.at(tr.next)))
		tr.next++
	}
	slices.SortFunc(tr.batch, func(a, b position) int {
		if a.d != b.d {
			return cmp.Compare(a.d, b.d)
		}
		return cmp.Compare(a.t, b.t)
	})
	fillSnaps(tr.docs, tr.batch, tr.cfg.KeyBuckets, tr.bsn)
}

// prepare computes the batch's leave-one-out anchor once; it does not
// depend on the weights, so every try of the step reuses it.
func (tr *trainer) prepare() {
	parallel(len(tr.batch), func(_, lo, hi int) {
		for i := lo; i < hi; i++ {
			ps := tr.batch[i]
			tr.ab[i].fill(tr.g, tr.docs[ps.d], int(ps.t), true, tr.bsn[i])
		}
	})
}

// batchLoss is the batch's mean loss at λ = 1. With grad set it also leaves
// the mean gradient in tr.grad.
func (tr *trainer) batchLoss(grad bool) float64 {
	var parts [nChunks]float64
	parallel(len(tr.batch), func(c, lo, hi int) {
		s := tr.sc[c]
		if grad {
			for _, g := range s.g {
				clear(g)
			}
		}
		var sum float64
		for i := lo; i < hi; i++ {
			ps := tr.batch[i]
			d := tr.docs[ps.d]
			tr.net.forward(d, int(ps.t), tr.ab[i], tr.bsn[i], s)
			w := d[ps.t]
			sum += mixLoss(tr.ab[i].logA, s.delta, 1, w, s.p)
			if grad {
				copy(s.dz, s.p)
				s.dz[w]--
				tr.net.backward(s)
			}
		}
		parts[c] = sum
	})
	var loss float64
	for _, p := range parts {
		loss += p
	}
	inv := 1 / float64(len(tr.batch))
	if grad {
		for k := range tr.grad {
			clear(tr.grad[k])
		}
		for c := 0; c < nChunks; c++ {
			lo, hi := c*len(tr.batch)/nChunks, (c+1)*len(tr.batch)/nChunks
			if lo == hi {
				continue
			}
			for k, g := range tr.sc[c].g {
				dst := tr.grad[k]
				for i, x := range g {
					dst[i] += x
				}
			}
		}
		for _, g := range tr.grad {
			for i := range g {
				g[i] *= inv
			}
		}
	}
	return loss * inv
}

// precondition divides each gradient entry by the bias-corrected running
// RMS of that entry, as nn.MLP.precondition does. It is a positive diagonal
// scaling, so the result is still a descent direction.
func (tr *trainer) precondition() {
	const beta, eps = 0.999, 1e-8
	if tr.rms == nil {
		tr.rms = tr.net.zeroLike()
	}
	tr.nrms++
	corr := 1 - math.Pow(beta, float64(tr.nrms))
	for k, g := range tr.grad {
		r := tr.rms[k]
		for i, x := range g {
			r[i] = beta*r[i] + (1-beta)*x*x
			g[i] = x / (math.Sqrt(r[i]/corr) + eps)
		}
	}
}

// step is hodgemix tftrain.Run's rule on one window: move along the
// gradient from the base step size, keep the move when the window's loss
// does not rise, otherwise halve it, at most eight times, and leave the
// weights where they were if no size lands. It returns the batch's loss
// before the step (an honest estimate: the batch has not been fitted yet)
// and after.
func (tr *trainer) step() (before, after float64, taken bool) {
	tr.draw()
	tr.prepare()
	loss0 := tr.batchLoss(true)
	if tr.cfg.Precond {
		tr.precondition()
	}
	ps := tr.net.params()
	for k, p := range ps {
		copy(tr.saved[k], p)
	}
	lr := tr.cfg.LR
	for try := 0; try < 8; try++ {
		for k, p := range ps {
			s, g := tr.saved[k], tr.grad[k]
			for i := range p {
				p[i] = s[i] - lr*g[i]
			}
		}
		if l := tr.batchLoss(false); l <= loss0+1e-12 {
			return loss0, l, true
		}
		lr *= 0.5
	}
	for k, p := range ps {
		copy(p, tr.saved[k])
	}
	return loss0, loss0, false
}

// Train builds the anchor from c.Train, trains the network on c.Train, and
// gates it on c.Gate. It scores c.Test once, at the end.
func Train(c Corpus, cfg Config) (*Model, Report, error) {
	if err := cfg.check(); err != nil {
		return nil, Report{}, err
	}
	if len(c.Train) == 0 || len(c.Gate) == 0 || len(c.Test) == 0 {
		return nil, Report{}, fmt.Errorf("lm: need documents in every split (train %d, gate %d, test %d)",
			len(c.Train), len(c.Gate), len(c.Test))
	}
	for _, sp := range []struct {
		docs []Doc
		name string
	}{{c.Train, "train"}, {c.Gate, "gate"}, {c.Test, "test"}} {
		if err := checkDocs(sp.docs, cfg.KeyBuckets, sp.name); err != nil {
			return nil, Report{}, err
		}
	}
	rng := rand.New(rand.NewPCG(cfg.Seed, cfg.Seed^0x9e3779b97f4a7c15))
	var rep Report
	g, err := BuildNGram(c.Train, cfg.Order)
	if err != nil {
		return nil, Report{}, err
	}
	g.Cont = cfg.Cont
	g.buildCont()
	if err := g.countSchema(c.Train, cfg.KeyBuckets); err != nil {
		return nil, Report{}, err
	}
	if err := g.countLong(c.Train, cfg.Long, cfg.MinLong); err != nil {
		return nil, Report{}, err
	}
	if err := g.countWords(c.Train, cfg.Words, cfg.MinLong); err != nil {
		return nil, Report{}, err
	}
	idx := newIndex(c.Train)
	if cfg.EscapeFit > 0 {
		n := int(min(int64(cfg.EscapeFit), idx.total()))
		pos := make([]position, n)
		for i := range pos {
			pos[i] = idx.at(int64(i) * idx.total() / int64(n))
		}
		sn := make([]snap, n)
		fillSnaps(c.Train, pos, cfg.KeyBuckets, sn)
		es := g.escStats(c.Train, pos, sn)
		beta, before, after := es.fit(g.layers())
		g.Escape = beta
		rep.EscapeBefore, rep.EscapeAfter = before/math.Ln2, after/math.Ln2
	}
	net, err := NewNet(cfg.Ctx, cfg.Dim, cfg.Hidden, cfg.KeyBuckets, g.layers(), 0, cfg.Bound, rng)
	if err != nil {
		return nil, Report{}, err
	}
	batch := int(min(int64(cfg.Batch), idx.total()))
	tr := &trainer{cfg: cfg, g: g, net: net, docs: c.Train, idx: idx, rng: rng,
		batch: make([]position, batch), bsn: make([]snap, batch),
		grad: net.zeroLike(), saved: net.zeroLike()}
	for range nChunks {
		tr.sc = append(tr.sc, net.newScratch())
	}
	for range batch {
		tr.ab = append(tr.ab, newAnchorBuf(g.layers()))
	}
	rep.TrainDocs, rep.GateDocs, rep.TestDocs, rep.TrainSymbols = len(c.Train), len(c.Gate), len(c.Test), int(idx.total())

	gs := newGateSet(g, c.Gate, cfg.KeyBuckets, cfg.GateMax)
	_, anchorGate, _ := gs.fitLambda()
	rep.GateAnchor = anchorGate / math.Ln2
	bestLoss, bestLambda, bestStep := anchorGate, 0.0, 0
	best := net.zeroLike()
	for k, p := range net.params() {
		copy(best[k], p)
	}
	rep.AnchorContexts, rep.AnchorEntries = g.Context.Len(), g.Context.Pairs()
	for i, lc := range g.LongCounts {
		rep.AnchorContexts += lc.Len()
		rep.AnchorEntries += lc.Pairs()
		tr.log("long context %d bytes: %d contexts seen at least %d times, %d entries", g.Long[i], lc.Len(), g.MinLong, lc.Pairs())
	}
	for i, wc := range g.WordCounts {
		rep.AnchorContexts += wc.Len()
		rep.AnchorEntries += wc.Pairs()
		tr.log("word context, %d words back: %d contexts seen at least %d times, %d entries", i+1, wc.Len(), g.MinLong, wc.Pairs())
	}
	if g.Escape != nil {
		tr.log("%d escape factors: leave-one-out %.4f → %.4f bits", len(g.Escape), rep.EscapeBefore, rep.EscapeAfter)
	}
	tr.log("anchor  order %d  %d contexts %d entries  train %d docs %d symbols  gate %.4f bits",
		cfg.Order, rep.AnchorContexts, rep.AnchorEntries, len(c.Train), idx.total(), rep.GateAnchor)

	for step := 1; step <= cfg.Steps; step++ {
		before, after, taken := tr.step()
		rep.Steps++
		if taken {
			rep.Accepted++
		}
		if step%cfg.EvalEvery != 0 && step != cfg.Steps {
			continue
		}
		gs.refresh(net, tr.sc)
		lambda, gl, _ := gs.fitLambda()
		kept := gl <= bestLoss
		if kept {
			bestLoss, bestLambda, bestStep = gl, lambda, step
			for k, p := range net.params() {
				copy(best[k], p)
			}
		}
		tr.log("step %d  batch %.4f → %.4f bits  gate %.4f bits at λ=%.3f  %s", step, before/math.Ln2, after/math.Ln2, gl/math.Ln2, lambda,
			map[bool]string{true: "kept", false: "not kept"}[kept])
	}
	for k, p := range net.params() {
		copy(p, best[k])
	}
	m := &Model{Anchor: g, Net: net, Lambda: bestLambda}
	rep.KeptStep, rep.Lambda, rep.GateModel = bestStep, bestLambda, bestLoss/math.Ln2
	rep.ShiftBound = m.ShiftBound()
	rep.TestModel, rep.TestAnchor, rep.MaxShift, rep.TestSymbols = m.evaluate(c.Test, tr.sc)
	tr.log("test  anchor %.4f bits  model %.4f bits  λ=%.3f  max shift %.3f ≤ %.3f nats",
		rep.TestAnchor, rep.TestModel, rep.Lambda, rep.MaxShift, rep.ShiftBound)
	return m, rep, nil
}

// evaluate scores docs, which must be checked: model and anchor bits per
// symbol, the largest |log p_model(v) − log p_anchor(v)| over every legal
// symbol of every position, and the number of positions.
func (m *Model) evaluate(docs []Doc, sc []*scratch) (model, anchor, maxShift float64, n int) {
	x := newIndex(docs)
	var parts [nChunks][3]float64
	var bufs [nChunks]*anchorBuf
	for c := range bufs {
		bufs[c] = newAnchorBuf(m.Anchor.layers())
	}
	forPositions(docs, x, m.Net.KeyBuckets, func(c int, d Doc, t int, st *snap) {
		s, b := sc[c], bufs[c]
		b.fill(m.Anchor, d, t, false, *st)
		la, mask := b.logA, &b.mask
		m.Net.forward(d, t, b, *st, s)
		pt := &parts[c]
		w := d[t]
		loss := mixLoss(la, s.delta, m.Lambda, w, s.p)
		pt[0] += loss
		pt[1] -= la[w]
		// log p(v) − log p_anchor(v) = λδ_v − log Z for every legal v, and
		// the loss at w gives log Z = λδ_w + loss − (−log p_anchor(w)).
		logZ := m.Lambda*s.delta[w] + loss + la[w]
		for v, ok := range mask {
			if ok {
				pt[2] = math.Max(pt[2], math.Abs(m.Lambda*s.delta[v]-logZ))
			}
		}
	})
	for _, p := range parts {
		model += p[0]
		anchor += p[1]
		maxShift = math.Max(maxShift, p[2])
	}
	n = int(x.total())
	if n > 0 {
		model /= float64(n) * math.Ln2
		anchor /= float64(n) * math.Ln2
	}
	return model, anchor, maxShift, n
}
