package main

import (
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"

	"github.com/EncryptidSystems/ocscompress"
)

//go:embed demo.json
var demoJSON []byte

var errUsage = errors.New("usage: ocs demo | ocs run")

func main() {
	if err := run(os.Args[1:], os.Stdin, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		if errors.Is(err, errUsage) {
			os.Exit(2)
		}
		os.Exit(1)
	}
}

func run(args []string, in io.Reader, out io.Writer) error {
	if len(args) != 1 {
		return errUsage
	}
	switch args[0] {
	case "demo":
		return writeResult(out, demoJSON)
	case "run":
		b, err := io.ReadAll(in)
		if err != nil {
			return err
		}
		return writeResult(out, b)
	default:
		return errUsage
	}
}

func writeResult(out io.Writer, b []byte) error {
	res, err := ocs.RunJSON(b)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(out)
	enc.SetIndent("", "  ")
	return enc.Encode(res)
}
