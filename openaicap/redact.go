package openaicap

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/url"
	"strings"
)

// redactParams returns the request body as a JSON tree with inline media
// replaced by its digest: image_url.url when it is a data URL becomes
// {mimeType, sha256, size}, file.file_data becomes {mimeType, sha256, size}
// (no mimeType when given as bare base64), input_audio.data becomes
// {sha256, size}.
func redactParams(body []byte) (any, error) {
	tree, err := decodeTree(body)
	if err != nil {
		return nil, err
	}
	if err := redactNode(tree); err != nil {
		return nil, err
	}
	return tree, nil
}

// redactResponse returns the response body as a JSON tree with each
// choices[].message.audio.data replaced by {sha256, size}.
func redactResponse(body []byte) (any, error) {
	tree, err := decodeTree(body)
	if err != nil {
		return nil, err
	}
	root, _ := tree.(map[string]any)
	choices, _ := root["choices"].([]any)
	for _, c := range choices {
		choice, _ := c.(map[string]any)
		msg, _ := choice["message"].(map[string]any)
		if audio, ok := msg["audio"].(map[string]any); ok {
			if err := redactAudioData(audio, "message.audio"); err != nil {
				return nil, err
			}
		}
	}
	return tree, nil
}

// decodeTree keeps numbers as json.Number so large ints survive re-encoding.
func decodeTree(body []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber()
	var tree any
	if err := dec.Decode(&tree); err != nil {
		return nil, fmt.Errorf("json.Decoder.Decode: %w", err)
	}
	return tree, nil
}

func redactNode(node any) error {
	switch n := node.(type) {
	case map[string]any:
		if img, ok := n["image_url"].(map[string]any); ok {
			if err := redactImageURL(img); err != nil {
				return err
			}
		}
		if file, ok := n["file"].(map[string]any); ok {
			if err := redactFile(file); err != nil {
				return err
			}
		}
		if audio, ok := n["input_audio"].(map[string]any); ok {
			if err := redactAudioData(audio, "input_audio"); err != nil {
				return err
			}
		}
		for _, v := range n {
			if err := redactNode(v); err != nil {
				return err
			}
		}
	case []any:
		for _, v := range n {
			if err := redactNode(v); err != nil {
				return err
			}
		}
	}
	return nil
}

func redactImageURL(img map[string]any) error {
	u, _ := img["url"].(string)
	if !strings.HasPrefix(u, "data:") {
		return nil
	}
	mime, raw, err := decodeDataURL(u)
	if err != nil {
		return fmt.Errorf("openaicap: image_url: %w", err)
	}
	delete(img, "url")
	setMIMEType(img, mime)
	addDigest(img, raw)
	return nil
}

// redactFile handles file_data given either as a data URL or as bare base64.
func redactFile(file map[string]any) error {
	data, ok := file["file_data"].(string)
	if !ok {
		return nil
	}
	var mime string
	var raw []byte
	var err error
	if strings.HasPrefix(data, "data:") {
		mime, raw, err = decodeDataURL(data)
	} else {
		raw, err = base64.StdEncoding.DecodeString(data)
	}
	if err != nil {
		return fmt.Errorf("openaicap: file_data: %w", err)
	}
	delete(file, "file_data")
	setMIMEType(file, mime)
	addDigest(file, raw)
	return nil
}

// decodeDataURL returns the media type and bytes of an RFC 2397 data URL.
func decodeDataURL(u string) (string, []byte, error) {
	meta, payload, ok := strings.Cut(strings.TrimPrefix(u, "data:"), ",")
	if !ok {
		return "", nil, fmt.Errorf("data URL without a comma")
	}
	meta, isB64 := strings.CutSuffix(meta, ";base64")
	mime, _, _ := strings.Cut(meta, ";")
	if isB64 {
		raw, err := base64.StdEncoding.DecodeString(payload)
		if err != nil {
			return "", nil, fmt.Errorf("base64.DecodeString: %w", err)
		}
		return mime, raw, nil
	}
	s, err := url.PathUnescape(payload)
	if err != nil {
		return "", nil, fmt.Errorf("url.PathUnescape: %w", err)
	}
	return mime, []byte(s), nil
}

func setMIMEType(m map[string]any, mime string) {
	if mime != "" {
		m["mimeType"] = mime
	}
}

// redactAudioData replaces the base64 data of an audio object; field names it
// in errors.
func redactAudioData(audio map[string]any, field string) error {
	data, ok := audio["data"].(string)
	if !ok {
		return nil
	}
	raw, err := base64.StdEncoding.DecodeString(data)
	if err != nil {
		return fmt.Errorf("openaicap: %s: base64.DecodeString: %w", field, err)
	}
	delete(audio, "data")
	addDigest(audio, raw)
	return nil
}

func addDigest(m map[string]any, raw []byte) {
	sum := sha256.Sum256(raw)
	m["sha256"] = hex.EncodeToString(sum[:])
	m["size"] = len(raw)
}
