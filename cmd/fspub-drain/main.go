//go:build unix

// Command fspub-drain runs fspub.Drain once on a directory.
//
//	fspub-drain <dir>
//
// It exits non-zero on any error.
package main

import (
	"errors"
	"fmt"
	"os"

	"github.com/pierluc-codes/llmcapture-go/fspub"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "fspub-drain:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) != 1 {
		return errors.New("usage: fspub-drain <dir>")
	}
	return fspub.Drain(args[0])
}
