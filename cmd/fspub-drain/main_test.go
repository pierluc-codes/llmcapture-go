//go:build unix

package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRunDrainsDir(t *testing.T) {
	dir := t.TempDir()
	d := filepath.Join(dir, "llm.req", "buffer")
	require.NoError(t, os.MkdirAll(d, 0o700))
	require.NoError(t, os.WriteFile(filepath.Join(d, "x.jsonl"), []byte("{\"call_id\":\"a\"}\n{\"call"), 0o600))

	require.NoError(t, run([]string{dir}))

	segs, err := filepath.Glob(filepath.Join(dir, "llm.req", "*.jsonl"))
	require.NoError(t, err)
	require.Len(t, segs, 1)
	got, err := os.ReadFile(segs[0])
	require.NoError(t, err)
	assert.Equal(t, "{\"call_id\":\"a\"}\n", string(got))
}

func TestRunRequiresOneDir(t *testing.T) {
	assert.Error(t, run(nil))
	assert.Error(t, run([]string{"a", "b"}))
}
