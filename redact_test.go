package llmcapture_test

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"reflect"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/pierluc-codes/llmcapture-go"
)

// redactJSON redacts v and returns what a consumer decodes from the message.
func redactJSON(t *testing.T, v any, blobTypes ...reflect.Type) any {
	t.Helper()
	tree, err := llmcapture.Redact(v, blobTypes...)
	require.NoError(t, err)
	b, err := json.Marshal(tree)
	require.NoError(t, err)
	var out any
	require.NoError(t, json.Unmarshal(b, &out))
	return out
}

func digestOf(b []byte) map[string]any {
	sum := sha256.Sum256(b)
	return map[string]any{"sha256": hex.EncodeToString(sum[:]), "size": float64(len(b))}
}

type blob struct {
	MIMEType string `json:"mimeType,omitempty"`
	Data     []byte `json:"data,omitempty"`
}

type part struct {
	Text       string         `json:"text,omitempty"`
	InlineData *blob          `json:"inlineData,omitempty"`
	Signature  []byte         `json:"signature,omitempty"`
	Args       map[string]any `json:"args,omitempty"`
}

func TestRedactFlattensBlobData(t *testing.T) {
	pdf := []byte("%PDF-1.7 not really")
	in := &part{InlineData: &blob{MIMEType: "application/pdf", Data: pdf}}

	got := redactJSON(t, in, reflect.TypeFor[blob]())

	assert.Equal(t, pdf, in.InlineData.Data, "input must not be modified")
	assert.Equal(t, map[string]any{"inlineData": map[string]any{
		"mimeType": "application/pdf",
		"sha256":   digestOf(pdf)["sha256"],
		"size":     float64(len(pdf)),
	}}, got)
}

func TestRedactNestsDigestOutsideBlobTypes(t *testing.T) {
	sig := []byte("sig")

	got := redactJSON(t, &part{Text: "x", Signature: sig}, reflect.TypeFor[blob]())

	assert.Equal(t, map[string]any{"text": "x", "signature": digestOf(sig)}, got)
}

func TestRedactOmitsEmptyByteFields(t *testing.T) {
	got := redactJSON(t, &part{Text: "x", Signature: []byte{}})

	assert.Equal(t, map[string]any{"text": "x"}, got)
}

func TestRedactNestsDigestOfDataInMaps(t *testing.T) {
	data := []byte("x")

	got := redactJSON(t, &part{Args: map[string]any{"data": data, "size": "L"}}, reflect.TypeFor[blob]())

	assert.Equal(t, map[string]any{"args": map[string]any{"data": digestOf(data), "size": "L"}}, got)
}

func TestRedactBytesInsideArrays(t *testing.T) {
	secret := []byte("secret")

	got := redactJSON(t, &part{Args: map[string]any{"a": [1][]byte{secret}}})

	assert.Equal(t, map[string]any{"args": map[string]any{"a": []any{digestOf(secret)}}}, got)
}

func TestRedactKeepsPropertyNamedInlineData(t *testing.T) {
	schema := map[string]any{"type": "object", "properties": map[string]any{
		"inlineData": map[string]any{"type": "object", "properties": map[string]any{"data": map[string]any{"type": "string"}}},
	}}

	assert.Equal(t, schema, redactJSON(t, schema, reflect.TypeFor[blob]()))
}

func TestRedactKeepsLargeIntegers(t *testing.T) {
	tree, err := llmcapture.Redact(map[string]any{"maximum": int64(1<<53 + 1)})
	require.NoError(t, err)

	b, err := json.Marshal(tree)
	require.NoError(t, err)
	assert.Equal(t, `{"maximum":9007199254740993}`, string(b))
}

func TestRedactKeepsSharedValues(t *testing.T) {
	shared := map[string]any{"type": "string"}

	got := redactJSON(t, map[string]any{"a": shared, "b": shared})

	assert.Equal(t, map[string]any{"a": shared, "b": shared}, got)
}

func TestRedactRejectsCyclicValue(t *testing.T) {
	schema := map[string]any{}
	schema["self"] = schema

	_, err := llmcapture.Redact(schema)

	assert.ErrorContains(t, err, "cycle")
}
