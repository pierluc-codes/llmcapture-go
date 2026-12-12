package llmcapture

import (
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"maps"
	"reflect"
)

// Redact returns v as a JSON tree with every []byte replaced by its
// {sha256, size}. The Data field of each of blobTypes is flattened into its
// struct instead: {mimeType, sha256, size}. The bytes are swapped for sentinels
// on a copy before marshaling, so blobs are never base64-encoded and only real
// byte fields are matched.
func Redact(v any, blobTypes ...reflect.Type) (any, error) {
	r := redactor{nonce: rand.Text(), digests: map[string]digest{}, path: map[visit]bool{}, blobTypes: map[reflect.Type]bool{}}
	for _, t := range blobTypes {
		r.blobTypes[t] = true
	}
	cp, err := r.clone(reflect.ValueOf(v))
	if err != nil {
		return nil, err
	}
	b, err := json.Marshal(cp.Interface())
	if err != nil {
		return nil, fmt.Errorf("json.Marshal(%T): %w", v, err)
	}
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	var tree any
	if err := dec.Decode(&tree); err != nil {
		return nil, fmt.Errorf("json.Decoder.Decode(%T): %w", v, err)
	}
	return r.replace(tree), nil
}

var marshalerType = reflect.TypeFor[json.Marshaler]()

type redactor struct {
	nonce string
	// digests maps the base64 of each sentinel to the bytes it stands for.
	digests map[string]digest
	// path holds the references being cloned, to catch cycles.
	path map[visit]bool
	// blobTypes have their Data flattened into them.
	blobTypes map[reflect.Type]bool
}

type digest struct {
	fields map[string]any
	// flatten merges fields into the enclosing object, for a blob's data.
	flatten bool
}

type visit struct {
	ptr uintptr
	typ reflect.Type
	len int
}

// clone deep-copies v, swapping each non-empty []byte for a sentinel.
func (r *redactor) clone(v reflect.Value) (reflect.Value, error) {
	switch v.Kind() {
	case reflect.Pointer, reflect.Map, reflect.Slice:
		if v.IsNil() {
			return v, nil
		}
	case reflect.Interface:
		if v.IsNil() {
			return v, nil
		}
		e, err := r.clone(v.Elem())
		if err != nil {
			return v, err
		}
		i := reflect.New(v.Type()).Elem()
		i.Set(e)
		return i, nil
	case reflect.Struct:
		c := reflect.New(v.Type()).Elem()
		c.Set(v)
		for i := range v.NumField() {
			f := v.Type().Field(i)
			if !f.IsExported() {
				continue
			}
			if r.blobTypes[v.Type()] && f.Name == "Data" {
				c.Field(i).Set(r.sentinel(v.Field(i), true))
				continue
			}
			fc, err := r.clone(v.Field(i))
			if err != nil {
				return v, err
			}
			c.Field(i).Set(fc)
		}
		return c, nil
	case reflect.Array:
		c := reflect.New(v.Type()).Elem()
		for i := range v.Len() {
			e, err := r.clone(v.Index(i))
			if err != nil {
				return v, err
			}
			c.Index(i).Set(e)
		}
		return c, nil
	default:
		return v, nil
	}
	// json.RawMessage and the like are JSON, not bytes.
	if v.Kind() == reflect.Slice && v.Type().Elem().Kind() == reflect.Uint8 && !v.Type().Implements(marshalerType) {
		return r.sentinel(v, false), nil
	}
	key := visit{ptr: v.Pointer(), typ: v.Type()}
	if v.Kind() == reflect.Slice {
		key.len = v.Len()
	}
	if r.path[key] {
		return v, fmt.Errorf("llmcapture: redact: cycle via %s", v.Type())
	}
	r.path[key] = true
	defer delete(r.path, key)
	switch v.Kind() {
	case reflect.Pointer:
		e, err := r.clone(v.Elem())
		if err != nil {
			return v, err
		}
		p := reflect.New(v.Type().Elem())
		p.Elem().Set(e)
		return p, nil
	case reflect.Map:
		c := reflect.MakeMapWithSize(v.Type(), v.Len())
		for it := v.MapRange(); it.Next(); {
			e, err := r.clone(it.Value())
			if err != nil {
				return v, err
			}
			c.SetMapIndex(it.Key(), e)
		}
		return c, nil
	default: // reflect.Slice
		c := reflect.MakeSlice(v.Type(), v.Len(), v.Len())
		for i := range v.Len() {
			e, err := r.clone(v.Index(i))
			if err != nil {
				return v, err
			}
			c.Index(i).Set(e)
		}
		return c, nil
	}
}

// sentinel returns a stand-in for the bytes in v, or v itself when empty so
// omitempty still applies.
func (r *redactor) sentinel(v reflect.Value, flatten bool) reflect.Value {
	raw := v.Bytes()
	if len(raw) == 0 {
		return v
	}
	sum := sha256.Sum256(raw)
	s := fmt.Appendf(nil, "llmcapture:%s:%d", r.nonce, len(r.digests))
	r.digests[base64.StdEncoding.EncodeToString(s)] = digest{
		fields:  map[string]any{"sha256": hex.EncodeToString(sum[:]), "size": len(raw)},
		flatten: flatten,
	}
	return reflect.ValueOf(s).Convert(v.Type())
}

// replace swaps each sentinel in node for its digest.
func (r *redactor) replace(node any) any {
	switch n := node.(type) {
	case string:
		if d, ok := r.digests[n]; ok {
			return d.fields
		}
	case map[string]any:
		for k, v := range n {
			if d, ok := r.digests[asString(v)]; ok && d.flatten {
				delete(n, k)
				maps.Copy(n, d.fields)
				continue
			}
			n[k] = r.replace(v)
		}
	case []any:
		for i, v := range n {
			n[i] = r.replace(v)
		}
	}
	return node
}

func asString(v any) string {
	s, _ := v.(string)
	return s
}
