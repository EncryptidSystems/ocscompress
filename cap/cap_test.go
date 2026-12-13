package cap

import (
	"bytes"
	"encoding/gob"
	"path/filepath"
	"testing"
)

func TestUntrainedChoosesTalk(t *testing.T) {
	m, err := New(`C:\models\hodge-5.2`, 4, 8, nil)
	if err != nil {
		t.Fatal(err)
	}
	name, prompt, err := m.Decide([]float32{1, 0, 0, 0})
	if err != nil || name != Talk || prompt != "" {
		t.Fatalf("%q %q %v", name, prompt, err)
	}
}

func TestCustomCapability(t *testing.T) {
	m, err := New("embed", 2, 3, []Capability{{Name: Talk}, {Name: "notes", Prompt: "Use the notes."}})
	if err != nil {
		t.Fatal(err)
	}
	m.B[1] = 4
	name, prompt, err := m.Decide([]float32{0, 0})
	if err != nil || name != "notes" || prompt != "Use the notes." {
		t.Fatalf("%q %q %v", name, prompt, err)
	}
}

func TestRoundTrip(t *testing.T) {
	m, err := New("checkpoint", 2, 5, nil)
	if err != nil {
		t.Fatal(err)
	}
	m.W[0] = 0.5
	dir := t.TempDir()
	path := filepath.Join(dir, "cap.gob")
	if err := m.SaveFile(path); err != nil {
		t.Fatal(err)
	}
	got, err := LoadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if got.Embed != "checkpoint" || got.Dim != 2 || got.Rows != 5 || len(got.Caps) != 3 || got.W[0] != 0.5 {
		t.Fatalf("%+v", got)
	}
}

func TestNGramIsRefused(t *testing.T) {
	var buf bytes.Buffer
	if err := gob.NewEncoder(&buf).Encode(NGramMagic); err != nil {
		t.Fatal(err)
	}
	_, err := Load(&buf)
	if err == nil || !bytes.Contains([]byte(err.Error()), []byte("no embedding")) {
		t.Fatal(err)
	}
}

func TestPreferKeepsTheLargerMargin(t *testing.T) {
	held, ok := Prefer(Choice{}, false, Choice{Name: Talk, Margin: 0.2})
	held, ok = Prefer(held, ok, Choice{Name: "reasoning", Prompt: "derive", Margin: 1.5})
	held, ok = Prefer(held, ok, Choice{Name: "cyber", Prompt: "defend", Margin: 1.5})
	if !ok || held.Name != "reasoning" || held.Prompt != "derive" {
		t.Fatalf("%+v %v", held, ok)
	}
	held, _ = Prefer(held, true, Choice{Name: "cyber", Prompt: "defend", Margin: 3})
	if held.Name != "cyber" {
		t.Fatalf("%+v", held)
	}
}

func TestWidth(t *testing.T) {
	m, err := New("embed", 2, 3, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := m.Decide([]float32{1}); err == nil {
		t.Fatal("short vector")
	}
}
