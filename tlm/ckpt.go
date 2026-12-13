package tlm

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
)

const ckptMagic = "ocs-tlm/1\n"

// State is everything a run needs to continue exactly where it stopped.
type State struct {
	Cfg       Config   `json:"config"`
	Step      int      `json:"step"`
	Tokens    int64    `json:"tokens"`
	Data      DataPos  `json:"data"`
	DataSeed  int64    `json:"data_seed"`
	AdamT     int      `json:"adam_t"`
	LRScale   float64  `json:"lr_scale"`
	BestVal   float64  `json:"best_val"`
	BestStep  int      `json:"best_step"`
	GNormEMA  float64  `json:"gnorm_ema"`
	Opts      Opts     `json:"opts"`
	Tensors   []string `json:"tensors"`
	Tokenizer string   `json:"tokenizer"`
	DataDir   string   `json:"data_dir"`
}

// Save writes the model, and the optimizer moments when adam is not nil,
// to path atomically.
func Save(path string, m *Model, adam *Adam, st State) error {
	st.Cfg = m.Cfg
	st.Tensors = st.Tensors[:0]
	for _, t := range m.Tensors {
		st.Tensors = append(st.Tensors, fmt.Sprintf("%s %d %d", t.Name, t.Rows, t.Cols))
	}
	if adam != nil {
		st.AdamT = adam.T
	}
	hj, err := json.Marshal(st)
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	w := bufio.NewWriterSize(f, 1<<22)
	w.WriteString(ckptMagic)
	binary.Write(w, binary.LittleEndian, uint32(len(hj)))
	w.Write(hj)
	nvec := uint32(1)
	if adam != nil {
		nvec = 3
	}
	binary.Write(w, binary.LittleEndian, nvec)
	writeVec(w, m.W)
	if adam != nil {
		writeVec(w, adam.M)
		writeVec(w, adam.V)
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

func writeVec(w io.Writer, v []float32) {
	buf := make([]byte, 0, 1<<20)
	for i, x := range v {
		buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(x))
		if len(buf) == cap(buf) || i == len(v)-1 {
			w.Write(buf)
			buf = buf[:0]
		}
	}
}

func readVec(r io.Reader, v []float32) error {
	buf := make([]byte, 1<<20)
	for i := 0; i < len(v); {
		n := min(len(buf)/4, len(v)-i)
		if _, err := io.ReadFull(r, buf[:n*4]); err != nil {
			return err
		}
		for j := 0; j < n; j++ {
			v[i+j] = math.Float32frombits(binary.LittleEndian.Uint32(buf[4*j:]))
		}
		i += n
	}
	return nil
}

// Load reads a checkpoint. adam is nil when the file holds no moments.
func Load(path string) (*Model, *Adam, State, error) {
	var st State
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, st, err
	}
	defer f.Close()
	r := bufio.NewReaderSize(f, 1<<22)
	mg := make([]byte, len(ckptMagic))
	if _, err := io.ReadFull(r, mg); err != nil || string(mg) != ckptMagic {
		return nil, nil, st, fmt.Errorf("tlm: %s is not a checkpoint", path)
	}
	var hl uint32
	if err := binary.Read(r, binary.LittleEndian, &hl); err != nil {
		return nil, nil, st, err
	}
	hj := make([]byte, hl)
	if _, err := io.ReadFull(r, hj); err != nil {
		return nil, nil, st, err
	}
	if err := json.Unmarshal(hj, &st); err != nil {
		return nil, nil, st, err
	}
	m, err := New(st.Cfg, 0)
	if err != nil {
		return nil, nil, st, err
	}
	if len(st.Tensors) != len(m.Tensors) {
		return nil, nil, st, fmt.Errorf("tlm: %s: %d tensors, layout has %d", path, len(st.Tensors), len(m.Tensors))
	}
	for i, t := range m.Tensors {
		if want := fmt.Sprintf("%s %d %d", t.Name, t.Rows, t.Cols); st.Tensors[i] != want {
			return nil, nil, st, fmt.Errorf("tlm: %s: tensor %q, layout has %q", path, st.Tensors[i], want)
		}
	}
	var nvec uint32
	if err := binary.Read(r, binary.LittleEndian, &nvec); err != nil {
		return nil, nil, st, err
	}
	if err := readVec(r, m.W); err != nil {
		return nil, nil, st, err
	}
	var adam *Adam
	if nvec == 3 {
		adam = NewAdam(len(m.W))
		if err := readVec(r, adam.M); err != nil {
			return nil, nil, st, err
		}
		if err := readVec(r, adam.V); err != nil {
			return nil, nil, st, err
		}
		adam.T = st.AdamT
	}
	return m, adam, st, nil
}
