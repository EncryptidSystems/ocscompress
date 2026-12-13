package ocz

import (
	"fmt"

	"github.com/EncryptidSystems/ocscompress"
)

func certificate(s ocs.Checked) error {
	return ocs.Verify(s.Data, s.Cert)
}

// CompressVec is Definition 3.1 compression of z = Z·coeffs on a
// caller-supplied checked system. The result is Pz. It satisfies P(Pz) = Pz,
// and z − Pz lies in B.
func CompressVec(s ocs.Checked, coeffs ocs.Mat) (ocs.Mat, error) {
	if err := certificate(s); err != nil {
		return ocs.Mat{}, err
	}
	z, err := ocs.Mul(s.Data.Z, coeffs)
	if err != nil {
		return ocs.Mat{}, err
	}
	rep, err := ocs.CompressVec(s, coeffs)
	if err != nil {
		return ocs.Mat{}, err
	}
	fixed, err := ocs.Mul(s.Data.P, rep)
	if err != nil {
		return ocs.Mat{}, err
	}
	if !fixed.Equal(rep) {
		return ocs.Mat{}, fmt.Errorf("ocz: P(Pz) ≠ Pz")
	}
	delta, err := ocs.Sub(z, rep)
	if err != nil {
		return ocs.Mat{}, err
	}
	in, err := s.InB(delta)
	if err != nil {
		return ocs.Mat{}, err
	}
	if !in {
		return ocs.Mat{}, fmt.Errorf("ocz: z − Pz is not in B")
	}
	same, err := s.SameClass(z, rep)
	if err != nil {
		return ocs.Mat{}, err
	}
	if !same {
		return ocs.Mat{}, fmt.Errorf("ocz: Lemma 3.2: q(Pz) ≠ q(z)")
	}
	return rep, nil
}

// CompressRelation is the relation algorithm on three caller-supplied
// checked systems. Identity (1) is required: the compressed defect equals
// the split minus the compression term.
func CompressRelation(s1, s2, s3 ocs.Checked, a, e, c ocs.Mat) (ocs.Report, error) {
	if err := certificate(s1); err != nil {
		return ocs.Report{}, fmt.Errorf("s1: %w", err)
	}
	if err := certificate(s2); err != nil {
		return ocs.Report{}, fmt.Errorf("s2: %w", err)
	}
	if err := certificate(s3); err != nil {
		return ocs.Report{}, fmt.Errorf("s3: %w", err)
	}
	rep, err := ocs.CompressRelation(s1, s2, s3, a, e, c)
	if err != nil {
		return ocs.Report{}, err
	}
	split, err := ocs.Sub(rep.Split, rep.Term)
	if err != nil {
		return ocs.Report{}, err
	}
	if !split.Equal(rep.Compressed) {
		return ocs.Report{}, fmt.Errorf("ocz: compressed ≠ split − term")
	}
	return rep, nil
}

// RunSpec checks the three systems in spec and compresses the relation.
// A vector, when present, is coefficients on the columns of s1's Z, and the
// returned vector is its compressed representative.
func RunSpec(spec ocs.RelationSpec) (ocs.RelationResult, error) {
	s1, err := ocs.Check(ocs.Data{P: spec.S1.P, Z: spec.S1.Z, B: spec.S1.B})
	if err != nil {
		return ocs.RelationResult{}, fmt.Errorf("s1: %w", err)
	}
	s2, err := ocs.Check(ocs.Data{P: spec.S2.P, Z: spec.S2.Z, B: spec.S2.B})
	if err != nil {
		return ocs.RelationResult{}, fmt.Errorf("s2: %w", err)
	}
	s3, err := ocs.Check(ocs.Data{P: spec.S3.P, Z: spec.S3.Z, B: spec.S3.B})
	if err != nil {
		return ocs.RelationResult{}, fmt.Errorf("s3: %w", err)
	}
	rep, err := CompressRelation(s1, s2, s3, spec.A, spec.E, spec.C)
	if err != nil {
		return ocs.RelationResult{}, err
	}
	out := ocs.RelationResult{
		AP: rep.AP, EP: rep.EP, CP: rep.CP,
		Raw: rep.Raw, Compressed: rep.Compressed, Split: rep.Split, Term: rep.Term,
		AOK: rep.AOK, EOK: rep.EOK, COK: rep.COK,
		S1Cert: s1.Cert, S2Cert: s2.Cert, S3Cert: s3.Cert,
	}
	if len(spec.Vec) > 0 {
		col, err := coeffColumn(spec.Vec)
		if err != nil {
			return ocs.RelationResult{}, err
		}
		v, err := CompressVec(s1, col)
		if err != nil {
			return ocs.RelationResult{}, err
		}
		out.Vector, err = columnStrings(v)
		if err != nil {
			return ocs.RelationResult{}, err
		}
	}
	return out, nil
}

// Tensor is the Theorem 3.11 system S₁ ⊗ S₂. Its observable dimension is
// the product of the two observable dimensions.
func Tensor(s1, s2 ocs.Checked) (ocs.Checked, error) {
	if err := certificate(s1); err != nil {
		return ocs.Checked{}, fmt.Errorf("s1: %w", err)
	}
	if err := certificate(s2); err != nil {
		return ocs.Checked{}, fmt.Errorf("s2: %w", err)
	}
	return ocs.Tensor(s1, s2)
}

// TensorCompress checks (A₁ ⊗ A₂)_P = (A₁)_P ⊗ (A₂)_P.
func TensorCompress(s1, s2 ocs.Checked, a1, a2 ocs.Mat) error {
	if err := certificate(s1); err != nil {
		return fmt.Errorf("s1: %w", err)
	}
	if err := certificate(s2); err != nil {
		return fmt.Errorf("s2: %w", err)
	}
	return ocs.TensorCompress(s1, s2, a1, a2)
}

// BilinearIdentity checks Theorem 3.8, and Corollary 3.9 where the induced
// associator vanishes, for a caller-supplied bilinear map.
func BilinearIdentity(s ocs.Checked, m ocs.Bilinear) error {
	if err := certificate(s); err != nil {
		return err
	}
	return ocs.BilinearIdentity(s, m)
}

func coeffColumn(xs []string) (ocs.Mat, error) {
	rows := make([][]string, len(xs))
	for i, x := range xs {
		rows[i] = []string{x}
	}
	return ocs.Rats(rows)
}

func columnStrings(m ocs.Mat) ([]string, error) {
	if m.Cols() != 1 {
		return nil, fmt.Errorf("ocz: representative is %d×%d, want a column", m.Rows(), m.Cols())
	}
	out := make([]string, m.Rows())
	for i := 0; i < m.Rows(); i++ {
		e, err := m.Entry(i, 0)
		if err != nil {
			return nil, err
		}
		out[i] = e.RatString()
	}
	return out, nil
}
