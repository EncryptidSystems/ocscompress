package ocs

import (
	"encoding/json"
	"os"
)

func jsonUnmarshal(b []byte, dest any) error { return json.Unmarshal(b, dest) }

func osReadDemo() ([]byte, error) { return os.ReadFile("cmd/ocs/demo.json") }
