package tlm

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
)

// SaveST writes the model's latent float weights as a safetensors file
// (F32, Hugging Face Llama names, gains 1-D). The config goes in the
// metadata under "config", with any extra entries of meta. Unlike
// ExportHodge's packed trits this keeps everything training needs, so a
// safetensors file can be merged and trained on.
func SaveST(path string, m *Model, meta map[string]string) error {
	cj, err := json.Marshal(m.Cfg)
	if err != nil {
		return err
	}
	md := map[string]string{"format": "pt", "config": string(cj)}
	for k, v := range meta {
		md[k] = v
	}
	hdr := map[string]any{"__metadata__": md}
	var off int64
	for _, t := range m.Tensors {
		shape := []int{t.Rows, t.Cols}
		if t.Norm {
			shape = []int{t.Cols}
		}
		n := int64(t.Size()) * 4
		hdr[t.Name] = stEntry{Dtype: "F32", Shape: shape, Offsets: [2]int64{off, off + n}}
		off += n
	}
	hj, err := json.Marshal(hdr)
	if err != nil {
		return err
	}
	for len(hj)%8 != 0 {
		hj = append(hj, ' ')
	}
	tmp := path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	w := bufio.NewWriterSize(f, 1<<22)
	binary.Write(w, binary.LittleEndian, uint64(len(hj)))
	w.Write(hj)
	for _, t := range m.Tensors {
		writeVec(w, m.T(t))
	}
	if err := w.Flush(); err != nil {
		f.Close()
		os.Remove(tmp)
		return err
	}
	if err := f.Close(); err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, path)
}

// LoadST reads a file SaveST wrote.
func LoadST(path string) (*Model, map[string]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	r := bufio.NewReaderSize(f, 1<<22)
	var hl uint64
	if err := binary.Read(r, binary.LittleEndian, &hl); err != nil {
		return nil, nil, err
	}
	if hl > 1<<26 {
		return nil, nil, fmt.Errorf("tlm: %s: header of %d bytes", path, hl)
	}
	hj := make([]byte, hl)
	if _, err := io.ReadFull(r, hj); err != nil {
		return nil, nil, err
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(hj, &raw); err != nil {
		return nil, nil, err
	}
	var md map[string]string
	if err := json.Unmarshal(raw["__metadata__"], &md); err != nil {
		return nil, nil, fmt.Errorf("tlm: %s: metadata: %v", path, err)
	}
	var cfg Config
	if err := json.Unmarshal([]byte(md["config"]), &cfg); err != nil {
		return nil, nil, fmt.Errorf("tlm: %s: no config in the metadata", path)
	}
	m, err := New(cfg, 0)
	if err != nil {
		return nil, nil, err
	}
	var pos int64
	for _, t := range m.Tensors {
		var e stEntry
		if err := json.Unmarshal(raw[t.Name], &e); err != nil {
			return nil, nil, fmt.Errorf("tlm: %s: tensor %s: %v", path, t.Name, err)
		}
		if e.Dtype != "F32" || e.Offsets[1]-e.Offsets[0] != int64(t.Size())*4 {
			return nil, nil, fmt.Errorf("tlm: %s: tensor %s is %s %v, want F32 of %d", path, t.Name, e.Dtype, e.Shape, t.Size())
		}
		if e.Offsets[0] != pos {
			return nil, nil, fmt.Errorf("tlm: %s: tensor %s out of order", path, t.Name)
		}
		if err := readVec(r, m.T(t)); err != nil {
			return nil, nil, err
		}
		pos = e.Offsets[1]
	}
	return m, md, nil
}

// LoadWeights reads a model from a checkpoint (.ckpt) or a SaveST file.
func LoadWeights(path string) (*Model, error) {
	if len(path) > 12 && path[len(path)-12:] == ".safetensors" {
		m, _, err := LoadST(path)
		return m, err
	}
	m, _, _, err := Load(path)
	return m, err
}
