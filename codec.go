package ocs

import (
	"encoding/json"
	"fmt"
)

// SystemSpec is the JSON form of Data. Entries are rational strings.
type SystemSpec struct {
	P Mat `json:"p"`
	Z Mat `json:"z"`
	B Mat `json:"b"`
}

// RelationSpec is the JSON form of a relation compression.
// s1, s2, s3, a, e, and c are all required.
// vec, when set, holds coefficients of a vector on the columns of s1's Z.
type RelationSpec struct {
	S1  SystemSpec `json:"s1"`
	S2  SystemSpec `json:"s2"`
	S3  SystemSpec `json:"s3"`
	A   Mat        `json:"a"`
	E   Mat        `json:"e"`
	C   Mat        `json:"c"`
	Vec []string   `json:"vec,omitempty"`
}

// RelationResult is the JSON form of a Report, plus the certificates and the
// optional compressed vector.
type RelationResult struct {
	AP         Mat      `json:"A_P"`
	EP         Mat      `json:"E_P"`
	CP         Mat      `json:"C_P"`
	Raw        Mat      `json:"raw"`
	Compressed Mat      `json:"compressed"`
	Split      Mat      `json:"split"`
	Term       Mat      `json:"term"`
	AOK        bool     `json:"A_admissible"`
	EOK        bool     `json:"E_admissible"`
	COK        bool     `json:"C_admissible"`
	S1Cert     Cert     `json:"s1_cert"`
	S2Cert     Cert     `json:"s2_cert"`
	S3Cert     Cert     `json:"s3_cert"`
	Vector     []string `json:"vector,omitempty"`
}

func (s SystemSpec) data() Data { return Data{P: s.P, Z: s.Z, B: s.B} }

// RunSpec checks the three systems and compresses the relation.
func RunSpec(spec RelationSpec) (RelationResult, error) {
	s1, err := Check(spec.S1.data())
	if err != nil {
		return RelationResult{}, fmt.Errorf("s1: %w", err)
	}
	s2, err := Check(spec.S2.data())
	if err != nil {
		return RelationResult{}, fmt.Errorf("s2: %w", err)
	}
	s3, err := Check(spec.S3.data())
	if err != nil {
		return RelationResult{}, fmt.Errorf("s3: %w", err)
	}
	rep, err := CompressRelation(s1, s2, s3, spec.A, spec.E, spec.C)
	if err != nil {
		return RelationResult{}, err
	}
	out := RelationResult{
		AP: rep.AP, EP: rep.EP, CP: rep.CP,
		Raw: rep.Raw, Compressed: rep.Compressed, Split: rep.Split, Term: rep.Term,
		AOK: rep.AOK, EOK: rep.EOK, COK: rep.COK,
		S1Cert: s1.Cert, S2Cert: s2.Cert, S3Cert: s3.Cert,
	}
	if len(spec.Vec) > 0 {
		col, err := Rats(columns(spec.Vec))
		if err != nil {
			return RelationResult{}, err
		}
		v, err := CompressVec(s1, col)
		if err != nil {
			return RelationResult{}, err
		}
		out.Vector = columnStrings(v)
	}
	return out, nil
}

func columns(xs []string) [][]string {
	rows := make([][]string, len(xs))
	for i, x := range xs {
		rows[i] = []string{x}
	}
	return rows
}

func columnStrings(m Mat) []string {
	out := make([]string, m.r)
	for i := 0; i < m.r; i++ {
		if m.c == 0 {
			out[i] = "0"
			continue
		}
		out[i] = m.a[i*m.c].RatString()
	}
	return out
}

// RunJSON parses a RelationSpec and runs it.
func RunJSON(b []byte) (RelationResult, error) {
	var spec RelationSpec
	if err := json.Unmarshal(b, &spec); err != nil {
		return RelationResult{}, err
	}
	return RunSpec(spec)
}
