package ocz

import (
	"encoding/json"
	"errors"
	"os"
	"testing"

	"github.com/EncryptidSystems/ocscompress"
)

func TestObserveHalfProjection(t *testing.T) {
	p, err := ocs.Rats([][]string{{"1/2", "1/2"}, {"1/2", "1/2"}})
	if err != nil {
		t.Fatal(err)
	}
	s, err := ocs.Reynolds(p)
	if err != nil {
		t.Fatal(err)
	}
	coeffs, err := ocs.Vec(3, 1)
	if err != nil {
		t.Fatal(err)
	}
	rep, err := CompressVec(s, coeffs)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ocs.Vec(2, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !rep.Equal(want) {
		t.Fatalf("representative %s", rep)
	}
	if rep.Equal(coeffs) {
		t.Fatal("representative is the input vector")
	}
}

func TestObserveForgedCertificate(t *testing.T) {
	p, err := ocs.Rats([][]string{{"1/2", "1/2"}, {"1/2", "1/2"}})
	if err != nil {
		t.Fatal(err)
	}
	s, err := ocs.Reynolds(p)
	if err != nil {
		t.Fatal(err)
	}
	s.Cert.XBZ, err = ocs.New(s.Data.Z.Cols(), s.Data.B.Cols())
	if err != nil {
		t.Fatal(err)
	}
	coeffs, err := ocs.Vec(3, 1)
	if err != nil {
		t.Fatal(err)
	}
	_, err = CompressVec(s, coeffs)
	if err == nil || !errors.Is(err, ocs.ErrSystem) {
		t.Fatalf("forged certificate: %v", err)
	}
}

func TestObserveDemo(t *testing.T) {
	raw, err := os.ReadFile("../cmd/ocs/demo.json")
	if err != nil {
		t.Fatal(err)
	}
	var spec ocs.RelationSpec
	if err := json.Unmarshal(raw, &spec); err != nil {
		t.Fatal(err)
	}
	res, err := RunSpec(spec)
	if err != nil {
		t.Fatal(err)
	}
	if !res.AOK || !res.EOK || !res.COK {
		t.Fatalf("admissible A=%v E=%v C=%v", res.AOK, res.EOK, res.COK)
	}
	ap, err := ocs.Ints([][]int64{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 0}})
	if err != nil {
		t.Fatal(err)
	}
	if !res.AP.Equal(ap) || !res.EP.Equal(ap) {
		t.Fatalf("A_P %s E_P %s", res.AP, res.EP)
	}
	comp, err := ocs.Ints([][]int64{{0, 0, 0, 0}, {0, 0, 0, 0}, {-1, 0, 0, 0}, {0, 0, 0, 0}})
	if err != nil {
		t.Fatal(err)
	}
	if !res.Compressed.Equal(comp) {
		t.Fatalf("compressed %s", res.Compressed)
	}
	if len(res.Vector) != 4 || res.Vector[0] != "5" || res.Vector[1] != "-1" || res.Vector[2] != "7" || res.Vector[3] != "0" {
		t.Fatalf("vector %v", res.Vector)
	}
	if res.Vector[3] == spec.Vec[3] {
		t.Fatal("last coordinate was kept")
	}
}

func TestPaperOnHalfProjection(t *testing.T) {
	p, err := ocs.Rats([][]string{{"1/2", "1/2"}, {"1/2", "1/2"}})
	if err != nil {
		t.Fatal(err)
	}
	s, err := ocs.Reynolds(p)
	if err != nil {
		t.Fatal(err)
	}
	ts, err := Tensor(s, s)
	if err != nil {
		t.Fatal(err)
	}
	obs, err := ts.ObservableRank()
	if err != nil {
		t.Fatal(err)
	}
	if obs != 1 {
		t.Fatalf("tensor observable %d", obs)
	}
	if err := TensorCompress(s, s, p, p); err != nil {
		t.Fatal(err)
	}
	img, err := ocs.Ints([][]int64{{1, 0, 0, 0}, {0, 0, 0, 0}})
	if err != nil {
		t.Fatal(err)
	}
	if err := BilinearIdentity(s, ocs.Bilinear{Image: img}); err != nil {
		t.Fatal(err)
	}
}

func TestRunSpecRejectsNonSystem(t *testing.T) {
	p, err := ocs.Ints([][]int64{{1, 0}, {0, 0}})
	if err != nil {
		t.Fatal(err)
	}
	z, err := ocs.Eye(2)
	if err != nil {
		t.Fatal(err)
	}
	b, err := ocs.Ints([][]int64{{0}, {0}})
	if err != nil {
		t.Fatal(err)
	}
	id, err := ocs.Eye(2)
	if err != nil {
		t.Fatal(err)
	}
	sys := ocs.SystemSpec{P: p, Z: z, B: b}
	_, err = RunSpec(ocs.RelationSpec{S1: sys, S2: sys, S3: sys, A: id, E: id, C: id})
	if err == nil || !errors.Is(err, ocs.ErrSystem) {
		t.Fatalf("non-system: %v", err)
	}
}
