package tlm

import (
	"math"
	"sync"
)

// Pass runs forward and backward passes over micro-batches of B sequences
// of T tokens. It owns the activation buffers, sized once.
type Pass struct {
	m     *Model
	B, T  int
	N     int
	Wq    []float32 // the forward weights: quantized projections, others unused
	Scale []float32 // per tensor, the ternary scale s (1 when not quantized)
	cos   []float32
	sin   []float32

	tokens []int32
	x0     []float32
	ls     []acts
	xf     []float32
	rf     []float32
	hf     []float32

	// backward scratch
	dx, dx2, dxn, dxn2 []float32
	datq, datt, dq     []float32
	dk, dv             []float32
	dhq, dh, dg, du    []float32
	logits             []float32
	dhf                []float32
	ybuf               []float32 // a sublayer's write (forward) or its gradient (backward)
}

type acts struct {
	r1, xn          []float32
	q, k, v, p      []float32
	att, rs, atq    []float32
	x2, r2, xn2     []float32
	g, u, h, rh, hq []float32
	x               []float32 // layer input (aliases the previous layer's output)
	keepA, keepF    []bool    // wedge: rows whose attention / FFN write was admitted
}

const headChunk = 512

// NewPass allocates buffers for micro-batches of b×t tokens.
func NewPass(m *Model, b, t int) *Pass {
	c := m.Cfg
	if t > c.Ctx {
		panic("tlm: sequence longer than the context")
	}
	n := b * t
	D, A, KVA, F := c.D, c.A(), c.KVA(), c.F
	f := func(k int) []float32 { return make([]float32, k) }
	p := &Pass{m: m, B: b, T: t, N: n, Wq: f(len(m.W)), Scale: make([]float32, len(m.Tensors))}
	p.cos, p.sin = ropeTables(c.Ctx, c.HD, c.Theta)
	p.tokens = make([]int32, n)
	p.x0 = f(n * D)
	p.ls = make([]acts, c.L)
	for i := range p.ls {
		a := &p.ls[i]
		a.r1, a.xn = f(n), f(n*D)
		a.q, a.k, a.v = f(n*A), f(n*KVA), f(n*KVA)
		a.p = f(b * c.H * t * t)
		a.att, a.rs, a.atq = f(n*A), f(n), f(n*A)
		a.x2, a.r2, a.xn2 = f(n*D), f(n), f(n*D)
		a.g, a.u, a.h, a.rh, a.hq = f(n*F), f(n*F), f(n*F), f(n), f(n*F)
		a.keepA, a.keepF = make([]bool, n), make([]bool, n)
	}
	p.ybuf = f(n * D)
	p.xf, p.rf, p.hf = f(n*D), f(n), f(n*D)
	p.dx, p.dx2, p.dxn, p.dxn2 = f(n*D), f(n*D), f(n*D), f(n*D)
	p.datq, p.datt, p.dq = f(n*A), f(n*A), f(n*A)
	p.dk, p.dv = f(n*KVA), f(n*KVA)
	p.dhq, p.dh, p.dg, p.du = f(n*F), f(n*F), f(n*F), f(n*F)
	p.logits = f(headChunk * c.Vocab)
	p.dhf = f(n * D)
	p.Prepare()
	return p
}

// Prepare quantizes the projections. Call it after every weight update.
func (p *Pass) Prepare() {
	m := p.m
	for i, t := range m.Tensors {
		if t.Linear {
			p.Scale[i] = quantWeights(m.T(t), m.Of(p.Wq, i), m.Cfg.Quant)
		}
	}
}

func (p *Pass) w(i int) Mat {
	t := p.m.Tensors[i]
	return M(p.m.Of(p.Wq, i), t.Rows, t.Cols)
}

func (p *Pass) gain(i int) []float32 { return p.m.T(p.m.Tensors[i]) }

// linear: y (n×out) = x (n×in) · Wᵀ (+ y when acc).
func (p *Pass) linear(y, x []float32, i int, acc bool) {
	w := p.w(i)
	Gemm(M(y, p.N, w.Rows), M(x, p.N, w.Cols), w.Tr(), acc)
}

// linearBack: dx (+)= dy · W, and grad of W += dyᵀ · x.
func (p *Pass) linearBack(dx, dy, x []float32, i int, grad []float32, accDX bool) {
	w := p.w(i)
	Gemm(M(dx, p.N, w.Cols), M(dy, p.N, w.Rows), w, accDX)
	Gemm(M(p.m.Of(grad, i), w.Rows, w.Cols), M(dy, p.N, w.Rows).Tr(), M(x, p.N, w.Cols), true)
}

// Step runs the forward pass on tokens (B×T inputs) with targets (B×T,
// −1 = no target) and, when grad is not nil, adds scale × the gradient of
// the mean loss to grad. It returns the summed loss and the target count.
func (p *Pass) Step(tokens, targets []int32, grad []float32, scale float32) (float64, int) {
	p.forward(tokens)
	loss, cnt := p.head(targets, grad, scale)
	if grad == nil {
		return loss, cnt
	}
	p.backward(grad)
	return loss, cnt
}

// Logits writes the next-token logits after position pos of a single
// sequence (B must be 1; tokens past pos do not affect them).
func (p *Pass) Logits(tokens []int32, pos int, out []float32) {
	m, c := p.m, p.m.Cfg
	p.forward(tokens)
	emb := M(m.T(m.Tensors[m.Emb]), c.Vocab, c.D)
	h := p.hf[pos*c.D : pos*c.D+c.D]
	rows(c.Vocab, func(i0, i1 int) {
		for v := i0; v < i1; v++ {
			out[v] = dot(h, emb.D[v*c.D:v*c.D+c.D])
		}
	})
}

func (p *Pass) forward(tokens []int32) {
	m, c := p.m, p.m.Cfg
	N, D, A, F := p.N, c.D, c.A(), c.F
	copy(p.tokens, tokens)
	emb := m.T(m.Tensors[m.Emb])
	rows(N, func(i0, i1 int) {
		for i := i0; i < i1; i++ {
			copy(p.x0[i*D:i*D+D], emb[int(tokens[i])*D:int(tokens[i])*D+D])
		}
	})
	x := p.x0
	for li := range p.ls {
		a, l := &p.ls[li], m.Layers[li]
		a.x = x
		rmsNorm(a.xn, a.r1, x, p.gain(l.AttnNorm), N, D, c.Eps)
		p.quantAct(a.xn, D)
		p.linear(a.q, a.xn, l.Q, false)
		p.linear(a.k, a.xn, l.K, false)
		p.linear(a.v, a.xn, l.V, false)
		rope(a.q, N, p.T, c.H, c.HD, p.cos, p.sin, false)
		rope(a.k, N, p.T, c.KVH, c.HD, p.cos, p.sin, false)
		p.attention(a)
		rmsNorm(a.atq, a.rs, a.att, p.gain(l.AttnSub), N, A, c.Eps)
		p.quantAct(a.atq, A)
		p.linear(p.ybuf, a.atq, l.O, false)
		p.residual(a.x2, x, p.ybuf, a.keepA)
		rmsNorm(a.xn2, a.r2, a.x2, p.gain(l.FFNNorm), N, D, c.Eps)
		p.quantAct(a.xn2, D)
		p.linear(a.g, a.xn2, l.Gate, false)
		p.linear(a.u, a.xn2, l.Up, false)
		rows(N, func(i0, i1 int) {
			for j := i0 * F; j < i1*F; j++ {
				g := a.g[j]
				if g < 0 {
					g = 0
				}
				a.h[j] = g * g * a.u[j]
			}
		})
		rmsNorm(a.hq, a.rh, a.h, p.gain(l.FFNSub), N, F, c.Eps)
		p.quantAct(a.hq, F)
		out := p.xf
		if li+1 < len(p.ls) {
			out = p.ls[li+1].x
			if out == nil {
				out = make([]float32, N*D)
				p.ls[li+1].x = out
			}
		}
		p.linear(p.ybuf, a.hq, l.Down, false)
		p.residual(out, a.x2, p.ybuf, a.keepF)
		x = out
	}
	rmsNorm(p.hf, p.rf, p.xf, p.gain(m.Final), N, D, c.Eps)
}

func (p *Pass) backward(grad []float32) {
	m, c := p.m, p.m.Cfg
	N, D, A, F := p.N, c.D, c.A(), c.F
	rmsBack(p.dx, m.Of(grad, m.Final), p.dhf, p.xf, p.rf, p.gain(m.Final), N, D, false)
	for li := len(p.ls) - 1; li >= 0; li-- {
		a, l := &p.ls[li], m.Layers[li]
		// dx is the gradient at the layer output = x2 + down(hq).
		p.linearBack(p.dhq, p.admitted(p.dx, a.keepF), a.hq, l.Down, grad, false)
		rmsBack(p.dh, m.Of(grad, l.FFNSub), p.dhq, a.h, a.rh, p.gain(l.FFNSub), N, F, false)
		rows(N, func(i0, i1 int) {
			for j := i0 * F; j < i1*F; j++ {
				g := a.g[j]
				if g <= 0 {
					p.dg[j], p.du[j] = 0, 0
					continue
				}
				p.dg[j] = p.dh[j] * a.u[j] * 2 * g
				p.du[j] = p.dh[j] * g * g
			}
		})
		p.linearBack(p.dxn2, p.dg, a.xn2, l.Gate, grad, false)
		p.linearBack(p.dxn2, p.du, a.xn2, l.Up, grad, true)
		copy(p.dx2, p.dx)
		rmsBack(p.dx2, m.Of(grad, l.FFNNorm), p.dxn2, a.x2, a.r2, p.gain(l.FFNNorm), N, D, true)
		p.linearBack(p.datq, p.admitted(p.dx2, a.keepA), a.atq, l.O, grad, false)
		rmsBack(p.datt, m.Of(grad, l.AttnSub), p.datq, a.att, a.rs, p.gain(l.AttnSub), N, A, false)
		p.attentionBack(a)
		rope(p.dq, N, p.T, c.H, c.HD, p.cos, p.sin, true)
		rope(p.dk, N, p.T, c.KVH, c.HD, p.cos, p.sin, true)
		p.linearBack(p.dxn, p.dq, a.xn, l.Q, grad, false)
		p.linearBack(p.dxn, p.dk, a.xn, l.K, grad, true)
		p.linearBack(p.dxn, p.dv, a.xn, l.V, grad, true)
		copy(p.dx, p.dx2)
		rmsBack(p.dx, m.Of(grad, l.AttnNorm), p.dxn, a.x, a.r1, p.gain(l.AttnNorm), N, D, true)
	}
	ge := m.Of(grad, m.Emb)
	for i, tk := range p.tokens {
		axpy(1, p.dx[i*D:i*D+D], ge[int(tk)*D:int(tk)*D+D])
	}
}

// residual writes dst = carry + write per row, or dst = carry where the
// wedge refuses the write; keep records the branch.
func (p *Pass) residual(dst, carry, write []float32, keep []bool) {
	D, wedge := p.m.Cfg.D, p.m.Cfg.Wedge
	rows(p.N, func(i0, i1 int) {
		for i := i0; i < i1; i++ {
			c, w, d := carry[i*D:i*D+D], write[i*D:i*D+D], dst[i*D:i*D+D]
			k := !wedge || float64(dot(c, w)) > 0
			keep[i] = k
			copy(d, c)
			if k {
				axpy(1, w, d)
			}
		}
	})
}

// admitted is dy with the rows of refused writes zeroed (dy itself without
// the wedge).
func (p *Pass) admitted(dy []float32, keep []bool) []float32 {
	if !p.m.Cfg.Wedge {
		return dy
	}
	D := p.m.Cfg.D
	rows(p.N, func(i0, i1 int) {
		for i := i0; i < i1; i++ {
			if keep[i] {
				copy(p.ybuf[i*D:i*D+D], dy[i*D:i*D+D])
			} else {
				clear(p.ybuf[i*D : i*D+D])
			}
		}
	})
	return p.ybuf
}

func (p *Pass) quantAct(x []float32, d int) {
	if p.m.Cfg.Quant {
		actQuant(x, p.N, d)
	}
}

// head scores hf against the tied embedding in chunks of rows; with grad
// it writes dhf and adds the embedding's head gradient.
func (p *Pass) head(targets []int32, grad []float32, scale float32) (float64, int) {
	m, c := p.m, p.m.Cfg
	D, V := c.D, c.Vocab
	emb := M(m.T(m.Tensors[m.Emb]), V, D)
	cnt := 0
	for _, t := range targets {
		if t >= 0 {
			cnt++
		}
	}
	if cnt == 0 {
		clear(p.dhf)
		return 0, 0
	}
	var total float64
	var mu sync.Mutex
	for r0 := 0; r0 < p.N; r0 += headChunk {
		r1 := min(p.N, r0+headChunk)
		n := r1 - r0
		lg := p.logits[:n*V]
		hc := M(p.hf[r0*D:r1*D], n, D)
		Gemm(M(lg, n, V), hc, emb.Tr(), false)
		rows(n, func(i0, i1 int) {
			var part float64
			for i := i0; i < i1; i++ {
				z := lg[i*V : i*V+V]
				t := targets[r0+i]
				mx := z[0]
				for _, v := range z {
					if v > mx {
						mx = v
					}
				}
				var s float64
				for j, v := range z {
					e := math.Exp(float64(v - mx))
					s += e
					z[j] = float32(e)
				}
				if t < 0 {
					clear(z)
					continue
				}
				part += math.Log(s) - math.Log(float64(z[t]))
				if grad != nil {
					k := scale / float32(cnt) / float32(s)
					for j := range z {
						z[j] *= k
					}
					z[t] -= scale / float32(cnt)
				}
			}
			mu.Lock()
			total += part
			mu.Unlock()
		})
		if grad != nil {
			Gemm(M(p.dhf[r0*D:r1*D], n, D), M(lg, n, V), emb, false)
			Gemm(M(m.Of(grad, m.Emb), V, D), M(lg, n, V).Tr(), hc, true)
		}
	}
	return total, cnt
}

const attnBlock = 64

// attention computes att from q, k, v for every sequence and head, keeping
// the probabilities in a.p. Jobs are (sequence, kv head) pairs.
func (p *Pass) attention(a *acts) {
	c := p.m.Cfg
	T, A, KVA, HD := p.T, c.A(), c.KVA(), c.HD
	G := c.H / c.KVH
	sc := float32(1 / math.Sqrt(float64(HD)))
	parallel(p.B*c.KVH, func(job int) {
		b, kh := job/c.KVH, job%c.KVH
		kv := M(a.k[b*T*KVA+kh*HD:], T, HD)
		kv.Stride = KVA
		vv := M(a.v[b*T*KVA+kh*HD:], T, HD)
		vv.Stride = KVA
		for g := 0; g < G; g++ {
			h := kh*G + g
			P := a.p[(b*c.H+h)*T*T:]
			for r0 := 0; r0 < T; r0 += attnBlock {
				r1 := min(T, r0+attnBlock)
				q := Mat{D: a.q[(b*T+r0)*A+h*HD:], Rows: r1 - r0, Cols: HD, Stride: A}
				s := Mat{D: P[r0*T:], Rows: r1 - r0, Cols: r1, Stride: T}
				kb := kv
				kb.Rows = r1
				GemmSerial(s, q, kb.Tr(), false)
				for i := r0; i < r1; i++ {
					row := P[i*T : i*T+r1]
					mx := float32(math.Inf(-1))
					for j := 0; j <= i; j++ {
						row[j] *= sc
						if row[j] > mx {
							mx = row[j]
						}
					}
					var sum float32
					for j := 0; j <= i; j++ {
						e := float32(math.Exp(float64(row[j] - mx)))
						row[j] = e
						sum += e
					}
					inv := 1 / sum
					for j := 0; j <= i; j++ {
						row[j] *= inv
					}
					clear(row[i+1:])
				}
				o := Mat{D: a.att[(b*T+r0)*A+h*HD:], Rows: r1 - r0, Cols: HD, Stride: A}
				vb := vv
				vb.Rows = r1
				GemmSerial(o, s, vb, false)
			}
		}
	})
}

var dpPool sync.Pool

// attentionBack turns datt into dq, dk, dv.
func (p *Pass) attentionBack(a *acts) {
	c := p.m.Cfg
	T, A, KVA, HD := p.T, c.A(), c.KVA(), c.HD
	G := c.H / c.KVH
	sc := float32(1 / math.Sqrt(float64(HD)))
	clear(p.dk)
	clear(p.dv)
	parallel(p.B*c.KVH, func(job int) {
		b, kh := job/c.KVH, job%c.KVH
		var dP []float32
		if v, ok := dpPool.Get().(*[]float32); ok && len(*v) >= attnBlock*T {
			dP = *v
		} else {
			dP = make([]float32, attnBlock*T)
		}
		defer dpPool.Put(&dP)
		view := func(buf []float32, row, stride int) Mat {
			return Mat{D: buf[row*stride+kh*HD:], Rows: T, Cols: HD, Stride: stride}
		}
		kv, vv := view(a.k, b*T, KVA), view(a.v, b*T, KVA)
		dk, dv := view(p.dk, b*T, KVA), view(p.dv, b*T, KVA)
		for g := 0; g < G; g++ {
			h := kh*G + g
			P := a.p[(b*c.H+h)*T*T:]
			for r0 := 0; r0 < T; r0 += attnBlock {
				r1 := min(T, r0+attnBlock)
				n := r1 - r0
				do := Mat{D: p.datt[(b*T+r0)*A+h*HD:], Rows: n, Cols: HD, Stride: A}
				q := Mat{D: a.q[(b*T+r0)*A+h*HD:], Rows: n, Cols: HD, Stride: A}
				dq := Mat{D: p.dq[(b*T+r0)*A+h*HD:], Rows: n, Cols: HD, Stride: A}
				pb := Mat{D: P[r0*T:], Rows: n, Cols: r1, Stride: T}
				dp := Mat{D: dP, Rows: n, Cols: r1, Stride: T}
				kb, vb, dkb, dvb := kv, vv, dk, dv
				kb.Rows, vb.Rows, dkb.Rows, dvb.Rows = r1, r1, r1, r1
				GemmSerial(dp, do, vb.Tr(), false)
				for i := r0; i < r1; i++ {
					pr := P[i*T : i*T+r1]
					dr := dP[(i-r0)*T : (i-r0)*T+r1]
					rd := dot(pr[:i+1], dr[:i+1])
					for j := 0; j <= i; j++ {
						dr[j] = pr[j] * (dr[j] - rd) * sc
					}
					clear(dr[i+1:])
				}
				GemmSerial(dq, dp, kb, false)
				GemmSerial(dkb, dp.Tr(), q, true)
				GemmSerial(dvb, pb.Tr(), do, true)
			}
		}
	})
}
