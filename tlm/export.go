package tlm

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Ternary is tensor i quantized as the forward pass uses it: codes in
// {−1, 0, 1} and the scale s = mean|W|.
func (m *Model) Ternary(i int) ([]int8, float32) {
	w := m.T(m.Tensors[i])
	s := absMean(w)
	q := make([]int8, len(w))
	if s == 0 {
		return q, 0
	}
	for j, v := range w {
		switch x := v / s; {
		case x >= 0.5:
			q[j] = 1
		case x <= -0.5:
			q[j] = -1
		}
	}
	return q, s
}

// PackTrits is hodgemix's Champ U8 layout: shape [rows/4, cols], row
// s·(rows/4)+r stored as digit q+1 in bits 2s..2s+1 of packed row r.
func PackTrits(q []int8, rows, cols int) []byte {
	np := rows / 4
	b := make([]byte, np*cols)
	for i := 0; i < rows; i++ {
		slot, pr := i/np, i%np
		for j := 0; j < cols; j++ {
			b[pr*cols+j] |= byte(q[i*cols+j]+1) << (2 * slot)
		}
	}
	return b
}

// UnpackTrits inverts PackTrits.
func UnpackTrits(b []byte, rows, cols int) []int8 {
	np := rows / 4
	q := make([]int8, rows*cols)
	for i := 0; i < rows; i++ {
		slot, pr := i/np, i%np
		for j := 0; j < cols; j++ {
			q[i*cols+j] = int8((b[pr*cols+j]>>(2*slot))&3) - 1
		}
	}
	return q
}

type stEntry struct {
	Dtype   string   `json:"dtype"`
	Shape   []int    `json:"shape"`
	Offsets [2]int64 `json:"data_offsets"`
}

// ExportHodge writes dir/model.safetensors in hodgemix's packed-ternary
// "hodge" layout, with config.json, tokenizer files and model.yaml, the
// run file hodgemix's probes take (hodgemix --config model.yaml --chat
// model.safetensors).
func ExportHodge(m *Model, dir, tokenizer string, eot int) error {
	c := m.Cfg
	for _, t := range m.Tensors {
		if t.Linear && t.Rows%4 != 0 {
			return fmt.Errorf("tlm: %s has %d rows; the packed layout needs a multiple of 4", t.Name, t.Rows)
		}
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	type blob struct {
		name  string
		dtype string
		shape []int
		data  []byte
	}
	var blobs []blob
	f32 := func(v []float32) []byte {
		b := make([]byte, 4*len(v))
		for i, x := range v {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
		}
		return b
	}
	for i, t := range m.Tensors {
		if !t.Linear {
			shape := []int{t.Rows, t.Cols}
			if t.Norm {
				shape = []int{t.Cols}
			}
			blobs = append(blobs, blob{t.Name, "F32", shape, f32(m.T(t))})
			continue
		}
		q, s := m.Ternary(i)
		base := strings.TrimSuffix(t.Name, ".weight")
		blobs = append(blobs,
			blob{t.Name, "U8", []int{t.Rows / 4, t.Cols}, PackTrits(q, t.Rows, t.Cols)},
			blob{base + ".weight_scale", "F32", []int{1}, f32([]float32{s})})
	}
	sort.Slice(blobs, func(i, j int) bool { return blobs[i].name < blobs[j].name })
	hdr := map[string]any{"__metadata__": map[string]string{"format": "pt", "producer": "ocscompress tlm"}}
	var off int64
	for _, b := range blobs {
		hdr[b.name] = stEntry{b.dtype, b.shape, [2]int64{off, off + int64(len(b.data))}}
		off += int64(len(b.data))
	}
	hj, err := json.Marshal(hdr)
	if err != nil {
		return err
	}
	for len(hj)%8 != 0 {
		hj = append(hj, ' ')
	}
	stPath := filepath.Join(dir, "model.safetensors")
	f, err := os.Create(stPath)
	if err != nil {
		return err
	}
	var lb [8]byte
	binary.LittleEndian.PutUint64(lb[:], uint64(len(hj)))
	f.Write(lb[:])
	f.Write(hj)
	for _, b := range blobs {
		if _, err := f.Write(b.data); err != nil {
			f.Close()
			return err
		}
	}
	if err := f.Close(); err != nil {
		return err
	}
	cfg := map[string]any{
		"architectures":           []string{"BitNetForCausalLM"},
		"model_type":              "bitnet",
		"hidden_size":             c.D,
		"num_hidden_layers":       c.L,
		"num_attention_heads":     c.H,
		"num_key_value_heads":     c.KVH,
		"head_dim":                c.HD,
		"intermediate_size":       c.F,
		"vocab_size":              c.Vocab,
		"max_position_embeddings": c.Ctx,
		"rope_theta":              c.Theta,
		"rms_norm_eps":            c.Eps,
		"hidden_act":              "relu2",
		"tie_word_embeddings":     true,
		"bos_token_id":            eot,
		"eos_token_id":            eot,
		"torch_dtype":             "float32",
	}
	if err := writeJSON(filepath.Join(dir, "config.json"), cfg); err != nil {
		return err
	}
	tb, err := os.ReadFile(tokenizer)
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), tb, 0o644); err != nil {
		return err
	}
	tc := map[string]any{
		"tokenizer_class":  "PreTrainedTokenizerFast",
		"bos_token":        "<|endoftext|>",
		"eos_token":        "<|endoftext|>",
		"pad_token":        "<|pad|>",
		"add_bos_token":    false,
		"model_max_length": c.Ctx,
	}
	if err := writeJSON(filepath.Join(dir, "tokenizer_config.json"), tc); err != nil {
		return err
	}
	yaml := "# hodgemix --config model.yaml --generate model.safetensors \"The\" 32\n" +
		"base:\n  model: model.safetensors\n  tokenizer: tokenizer.json\n  tokenizer_config: tokenizer_config.json\n  config: config.json\n"
	return os.WriteFile(filepath.Join(dir, "model.yaml"), []byte(yaml), 0o644)
}

func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}
