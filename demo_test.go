package ocs

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"testing"
)

func must(t *testing.T) func(Mat, error) Mat {
	t.Helper()
	return func(m Mat, err error) Mat {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
}

func mustOK(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func eq(t *testing.T, got Mat, rows [][]int64) {
	t.Helper()
	want := must(t)(Ints(rows))
	if !got.Equal(want) {
		t.Fatalf("got %s\nwant %s", got, want)
	}
}

func zero(r, c int) Mat {
	m, err := New(r, c)
	if err != nil {
		panic(err)
	}
	return m
}

func TestDiagnosticsMatchLab(t *testing.T) {
	b, err := os.ReadFile("lab/Exec.lean")
	mustOK(t, err)
	for _, msg := range []string{failIdem, failBZ, failPZ, failPB, failII} {
		if !bytes.Contains(b, []byte(msg)) {
			t.Errorf("lab diagnostic missing %q", msg)
		}
	}
}

func TestLabDemo(t *testing.T) {
	raw, err := os.ReadFile("cmd/ocs/demo.json")
	mustOK(t, err)
	res, err := RunJSON(raw)
	mustOK(t, err)

	if !res.AOK || !res.EOK || !res.COK {
		t.Fatalf("admissible A=%v E=%v C=%v", res.AOK, res.EOK, res.COK)
	}
	eq(t, res.AP, [][]int64{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 0}})
	eq(t, res.EP, [][]int64{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 0}})
	eq(t, res.CP, [][]int64{{1, 0, 0, 0}, {0, 1, 0, 0}, {1, 0, 1, 0}, {0, 0, 0, 0}})
	eq(t, res.Raw, [][]int64{{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}})
	eq(t, res.Compressed, [][]int64{{0, 0, 0, 0}, {0, 0, 0, 0}, {-1, 0, 0, 0}, {0, 0, 0, 0}})
	eq(t, res.Split, [][]int64{{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}})
	eq(t, res.Term, [][]int64{{0, 0, 0, 0}, {0, 0, 0, 0}, {1, 0, 0, 0}, {0, 0, 0, 0}})
	if len(res.Vector) != 4 || res.Vector[0] != "5" || res.Vector[1] != "-1" || res.Vector[2] != "7" || res.Vector[3] != "0" {
		t.Fatalf("vector %v", res.Vector)
	}
	eq(t, res.S1Cert.XBZ, [][]int64{{0, 0}, {0, 0}, {1, 0}, {0, 1}})
	eq(t, res.S1Cert.XPZ, [][]int64{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 0}})
	eq(t, res.S1Cert.XPB, [][]int64{{1, 0}, {0, 0}})
	eq(t, res.S1Cert.XII, [][]int64{{0, 0, 0, 0}, {0, 0, 0, 1}})

	sum, err := Sub(res.Compressed, res.Split)
	mustOK(t, err)
	sum, err = Add(sum, res.Term)
	mustOK(t, err)
	eq(t, sum, [][]int64{{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}})

	var spec RelationSpec
	mustOK(t, jsonUnmarshal(raw, &spec))
	s, err := Check(spec.S1.data())
	mustOK(t, err)
	in, err := s.InB(res.Compressed)
	mustOK(t, err)
	if !in {
		t.Fatal("compressed defect is outside B")
	}
}

func TestLabRejections(t *testing.T) {
	badII := Data{
		P: must(t)(Ints([][]int64{{1, 0}, {0, 0}})),
		Z: must(t)(Ints([][]int64{{1, 0}, {0, 1}})),
		B: must(t)(Ints([][]int64{{0}, {0}})),
	}
	_, err := Check(badII)
	if err == nil || err.Error() != failII || !errors.Is(err, ErrSystem) {
		t.Fatalf("bad II: %v", err)
	}

	badIdem := Data{
		P: must(t)(Ints([][]int64{{2, 0}, {0, 2}})),
		Z: must(t)(Ints([][]int64{{1, 0}, {0, 1}})),
		B: must(t)(Ints([][]int64{{0}, {0}})),
	}
	_, err = Check(badIdem)
	if err == nil || err.Error() != failIdem {
		t.Fatalf("bad idem: %v", err)
	}

	badBZ := Data{
		P: must(t)(Eye(2)),
		Z: must(t)(Ints([][]int64{{1}, {0}})),
		B: must(t)(Ints([][]int64{{0}, {1}})),
	}
	_, err = Check(badBZ)
	if err == nil || err.Error() != failBZ {
		t.Fatalf("bad BZ: %v", err)
	}

	badPB := Data{
		P: must(t)(Ints([][]int64{{1, 0}, {0, 0}})),
		Z: must(t)(Eye(2)),
		B: must(t)(Ints([][]int64{{1}, {1}})),
	}
	_, err = Check(badPB)
	if err == nil || err.Error() != failPB {
		t.Fatalf("bad PB: %v", err)
	}
}

func TestBadCertificateRejected(t *testing.T) {
	raw, err := os.ReadFile("cmd/ocs/demo.json")
	mustOK(t, err)
	var spec RelationSpec
	mustOK(t, jsonUnmarshal(raw, &spec))
	s, err := Check(spec.S1.data())
	mustOK(t, err)
	bad := s.Cert
	bad.XBZ = zero(s.Data.Z.c, s.Data.B.c)
	err = Verify(s.Data, bad)
	if err == nil || err.Error() != failBZ {
		t.Fatalf("forged certificate: %v", err)
	}
}

func TestHalfProjection(t *testing.T) {
	p := must(t)(Rats([][]string{{"1/2", "1/2"}, {"1/2", "1/2"}}))
	s, err := Reynolds(p)
	mustOK(t, err)
	obs, err := s.ObservableRank()
	mustOK(t, err)
	if obs != 1 {
		t.Fatalf("obs %d", obs)
	}
	v, err := CompressVec(s, must(t)(Vec(3, 1)))
	mustOK(t, err)
	eq(t, v, [][]int64{{2}, {2}})
	z := must(t)(Vec(3, 1))
	diff, err := Sub(z, v)
	mustOK(t, err)
	in, err := s.InB(diff)
	mustOK(t, err)
	if !in {
		t.Fatalf("z-Pz not in B: %s", diff)
	}
}

func TestJSONRoundTrip(t *testing.T) {
	p := must(t)(Rats([][]string{{"1/2", "-2/4"}, {"0", "3"}}))
	b, err := json.Marshal(p)
	mustOK(t, err)
	var q Mat
	mustOK(t, json.Unmarshal(b, &q))
	if !q.Equal(p) {
		t.Fatalf("round trip %s", q)
	}
	if !bytes.Contains(b, []byte(`"1/2"`)) || !bytes.Contains(b, []byte(`"-1/2"`)) || !bytes.Contains(b, []byte(`"3"`)) {
		t.Fatalf("json %s", b)
	}
}

func TestZeroSubspaceSystem(t *testing.T) {
	p := must(t)(Ints([][]int64{{1, 0}, {0, 0}}))
	s, err := Check(Data{P: p, Z: zero(2, 0), B: zero(2, 0)})
	mustOK(t, err)
	obs, err := s.ObservableRank()
	mustOK(t, err)
	if obs != 0 {
		t.Fatalf("obs %d", obs)
	}
}
