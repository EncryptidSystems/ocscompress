// Package tlm is OcsCompress's token language model: a decoder-only
// transformer with ternary weights, trained from scratch on CPU.
//
// The block is hodgemix's "hodge" family (hodgemix-go eval/arch.go), so the
// trained model runs on hodgemix's LUT runtime once exported: pre-norm
// attention with RoPE (θ 500000) and grouped KV heads, an RMS sub-norm
// before o_proj and before down_proj, a relu²-gated feed-forward
// (down(subnorm(relu(gate)² ⊙ up))), and an embedding tied to the head.
//
// Training is BitNet b1.58 quantization-aware training. Every projection
// keeps latent float weights W; the forward pass uses s·clip(round(W/s),
// −1, 1) with s = mean|W| (the absmean scale hodgemix stores as
// weight_scale), and the projection's input is fake-quantized to int8 per
// token (absmax), as the LUT runtime quantizes it. Gradients pass both
// roundings straight through (STE) to the latent weights, which AdamW
// updates. Embedding, head and norm gains stay float.
//
// All compute is in this package: a packed, cache-blocked GEMM with an
// AVX2/FMA micro-kernel (gemm.go, kern_amd64.s) and hand-written backward
// passes, checked against finite differences in grad_test.go.
package tlm

import (
	"fmt"
	"math"
	"math/rand"
)

// Config is the shape of a model.
type Config struct {
	Vocab int     `json:"vocab_size"`
	D     int     `json:"hidden_size"`
	L     int     `json:"num_hidden_layers"`
	H     int     `json:"num_attention_heads"`
	KVH   int     `json:"num_key_value_heads"`
	HD    int     `json:"head_dim"`
	F     int     `json:"intermediate_size"`
	Ctx   int     `json:"max_position_embeddings"`
	Theta float64 `json:"rope_theta"`
	Eps   float64 `json:"rms_norm_eps"`
	// Quant turns on ternary weights and int8 activations. It is off only
	// in the gradient tests.
	Quant bool `json:"quant"`
	// Wedge is hodgemix's residual gate (hodgemix-go eval/wedge.go): a
	// sublayer's write y joins the residual x of its token only when
	// ⟨x, y⟩ > 0. hodgemix's runtime applies it to every model, so a model
	// trained with it runs there exactly. The gate is a step function, so
	// the gradient is exact almost everywhere: a refused write passes no
	// gradient into its sublayer, and the carry passes it straight on.
	Wedge bool `json:"wedge"`
}

// Presets are model sizes; Params gives their counts.
var Presets = map[string]Config{
	"tiny": {D: 128, L: 4, H: 4, KVH: 2, HD: 32, F: 352, Ctx: 256},
	"s":    {D: 512, L: 8, H: 8, KVH: 4, HD: 64, F: 1408, Ctx: 512},
	"m":    {D: 640, L: 12, H: 10, KVH: 5, HD: 64, F: 1728, Ctx: 512},
	"l":    {D: 768, L: 16, H: 12, KVH: 4, HD: 64, F: 2048, Ctx: 512},
	"xl":   {D: 1024, L: 20, H: 16, KVH: 4, HD: 64, F: 2752, Ctx: 512},
}

func (c Config) A() int   { return c.H * c.HD }
func (c Config) KVA() int { return c.KVH * c.HD }

// Validate checks the shape.
func (c Config) Validate() error {
	switch {
	case c.Vocab < 2 || c.D < 1 || c.L < 1 || c.H < 1 || c.KVH < 1 || c.HD < 2 || c.F < 1 || c.Ctx < 2:
		return fmt.Errorf("tlm: bad config %+v", c)
	case c.H%c.KVH != 0:
		return fmt.Errorf("tlm: %d heads over %d kv heads", c.H, c.KVH)
	case c.HD%2 != 0:
		return fmt.Errorf("tlm: odd head_dim %d", c.HD)
	}
	return nil
}

// Tensor is a named slice of the flat parameter vector.
type Tensor struct {
	Name       string
	Rows, Cols int
	Off        int
	Linear     bool // a ternary projection (weight-decayed, quantized)
	Norm       bool // an RMS gain (initialised to 1)
}

func (t Tensor) Size() int { return t.Rows * t.Cols }

// Layer indexes one block's tensors in Model.Tensors.
type Layer struct {
	AttnNorm, Q, K, V, AttnSub, O, FFNNorm, Gate, Up, FFNSub, Down int
}

// Model is the parameter layout and values.
type Model struct {
	Cfg     Config
	Tensors []Tensor
	W       []float32 // all parameters, flat
	Emb     int       // tensor index of model.embed_tokens.weight
	Final   int       // model.norm.weight
	Layers  []Layer
}

// New lays out a model and initialises it from seed.
func New(cfg Config, seed int64) (*Model, error) {
	if cfg.Theta == 0 {
		cfg.Theta = 500000
	}
	if cfg.Eps == 0 {
		cfg.Eps = 1e-5
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	m := &Model{Cfg: cfg}
	off := 0
	add := func(name string, rows, cols int, linear, norm bool) int {
		m.Tensors = append(m.Tensors, Tensor{Name: name, Rows: rows, Cols: cols, Off: off, Linear: linear, Norm: norm})
		off += rows * cols
		return len(m.Tensors) - 1
	}
	D, A, KVA, F := cfg.D, cfg.A(), cfg.KVA(), cfg.F
	m.Emb = add("model.embed_tokens.weight", cfg.Vocab, D, false, false)
	for i := 0; i < cfg.L; i++ {
		p := fmt.Sprintf("model.layers.%d.", i)
		var l Layer
		l.AttnNorm = add(p+"input_layernorm.weight", 1, D, false, true)
		l.Q = add(p+"self_attn.q_proj.weight", A, D, true, false)
		l.K = add(p+"self_attn.k_proj.weight", KVA, D, true, false)
		l.V = add(p+"self_attn.v_proj.weight", KVA, D, true, false)
		l.AttnSub = add(p+"self_attn.attn_sub_norm.weight", 1, A, false, true)
		l.O = add(p+"self_attn.o_proj.weight", D, A, true, false)
		l.FFNNorm = add(p+"post_attention_layernorm.weight", 1, D, false, true)
		l.Gate = add(p+"mlp.gate_proj.weight", F, D, true, false)
		l.Up = add(p+"mlp.up_proj.weight", F, D, true, false)
		l.FFNSub = add(p+"mlp.ffn_sub_norm.weight", 1, F, false, true)
		l.Down = add(p+"mlp.down_proj.weight", D, F, true, false)
		m.Layers = append(m.Layers, l)
	}
	m.Final = add("model.norm.weight", 1, D, false, true)
	m.W = make([]float32, off)
	rng := rand.New(rand.NewSource(seed))
	resid := 0.02 / math.Sqrt(2*float64(cfg.L))
	for _, t := range m.Tensors {
		w := m.T(t)
		switch {
		case t.Norm:
			for i := range w {
				w[i] = 1
			}
		default:
			sd := 0.02
			if hasSuffix(t.Name, "o_proj.weight") || hasSuffix(t.Name, "down_proj.weight") {
				sd = resid
			}
			for i := range w {
				w[i] = float32(rng.NormFloat64() * sd)
			}
		}
	}
	return m, nil
}

func hasSuffix(s, suf string) bool { return len(s) >= len(suf) && s[len(s)-len(suf):] == suf }

// T is tensor t's values in the flat vector.
func (m *Model) T(t Tensor) []float32 { return m.W[t.Off : t.Off+t.Size()] }

// Of is tensor i's slice of a flat vector shaped like W.
func (m *Model) Of(v []float32, i int) []float32 {
	t := m.Tensors[i]
	return v[t.Off : t.Off+t.Size()]
}

// Counts is (ternary projection parameters, float parameters).
func (m *Model) Counts() (ternary, float int) {
	for _, t := range m.Tensors {
		if t.Linear {
			ternary += t.Size()
		} else {
			float += t.Size()
		}
	}
	return
}

// FlopsPerToken estimates training FLOPs per token (forward + backward):
// 6 per matrix parameter (head included) plus causal attention.
func (m *Model) FlopsPerToken() float64 {
	tern, _ := m.Counts()
	c := m.Cfg
	head := float64(c.Vocab * c.D)
	attn := 2 * 2 * float64(c.Ctx) / 2 * float64(c.A()) * float64(c.L) // QKᵀ and PV, causal half
	return 6*(float64(tern)+head) + 3*attn
}
