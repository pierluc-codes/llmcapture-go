// Package genaicap captures Gemini calls made through google.golang.org/genai.
package genaicap

import (
	"context"
	"reflect"

	"google.golang.org/genai"

	"github.com/pierluc-codes/llmcapture-go"
)

// Provider is the provider field of the messages a Capturer publishes.
const Provider = "gemini"

// Generator is the call being captured; *genai.Models satisfies it.
type Generator interface {
	GenerateContent(ctx context.Context, model string, contents []*genai.Content, cfg *genai.GenerateContentConfig) (*genai.GenerateContentResponse, error)
}

// Request is published to llmcapture.SubjectRequest. Contents and Config use genai's JSON
// field names, with every byte field replaced by its {sha256, size}; inline
// data becomes {mimeType, sha256, size}.
type Request struct {
	llmcapture.RequestHeader
	Contents any `json:"contents"`
	Config   any `json:"config,omitempty"`
}

// Result is one captured call.
type Result = llmcapture.Outcome[*genai.GenerateContentResponse]

// genaiBlobTypes have their Data flattened into them: {mimeType, sha256, size}.
var genaiBlobTypes = []reflect.Type{
	reflect.TypeFor[genai.Blob](),
	reflect.TypeFor[genai.FunctionResponseBlob](),
}

// Wrap returns a Capturer that calls next and publishes a message before and
// after each call, to llmcapture.SubjectRequest and SubjectResponse unless
// llmcapture.WithSubjects says otherwise. Both messages are BestEffort; see WithPolicy.
func Wrap(next Generator, pub llmcapture.Publisher, opts ...llmcapture.Option) *Capturer {
	return &Capturer{next: next, core: llmcapture.NewCore(pub, opts...)}
}

// Capturer is a Generator that records each call.
type Capturer struct {
	next Generator
	core llmcapture.Core
}

// WithAttr returns a copy of c whose calls carry key=value in both their
// messages, e.g. the ids that join a call to the caller's records; c is
// unchanged.
func (c *Capturer) WithAttr(key, value string) *Capturer {
	return &Capturer{next: c.next, core: c.core.WithAttr(key, value)}
}

// WithPolicy returns a copy of c whose calls use p; c is unchanged.
func (c *Capturer) WithPolicy(p llmcapture.Policy) *Capturer {
	return &Capturer{next: c.next, core: c.core.WithPolicy(p)}
}

// Generate makes the call and reports how it was captured. Unlike the usual Go
// convention, Result is non-nil alongside an error whenever a call id was
// assigned, so a failed call can still be traced.
func (c *Capturer) Generate(ctx context.Context, model string, contents []*genai.Content, cfg *genai.GenerateContentConfig) (*Result, error) {
	return llmcapture.Capture(ctx, c.core, genaiCall{next: c.next, model: model, contents: contents, cfg: cfg})
}

// GenerateContent is Generate with genai's signature, so a Capturer drops in
// for *genai.Models.
func (c *Capturer) GenerateContent(ctx context.Context, model string, contents []*genai.Content, cfg *genai.GenerateContentConfig) (*genai.GenerateContentResponse, error) {
	r, err := c.Generate(ctx, model, contents, cfg)
	if r == nil {
		return nil, err
	}
	return r.Response, err
}

type genaiCall struct {
	next     Generator
	model    string
	contents []*genai.Content
	cfg      *genai.GenerateContentConfig
}

func (g genaiCall) Provider() string { return Provider }

func (g genaiCall) Model() string { return g.model }

func (g genaiCall) RequestMessage(h llmcapture.RequestHeader) (any, error) {
	msg := Request{RequestHeader: h}
	var err error
	if msg.Contents, err = llmcapture.Redact(g.contents, genaiBlobTypes...); err != nil {
		return nil, err
	}
	if g.cfg != nil {
		cp := *g.cfg
		cp.HTTPOptions = nil // transport settings, may carry auth headers
		if msg.Config, err = llmcapture.Redact(&cp, genaiBlobTypes...); err != nil {
			return nil, err
		}
	}
	return msg, nil
}

func (g genaiCall) Do(ctx context.Context) (*genai.GenerateContentResponse, error) {
	return g.next.GenerateContent(ctx, g.model, g.contents, g.cfg)
}

func (g genaiCall) ResponseBody(resp *genai.GenerateContentResponse) (any, error) {
	if resp == nil {
		return nil, nil
	}
	r := *resp
	r.SDKHTTPResponse = nil // transport headers, not the model's answer
	return llmcapture.Redact(&r, genaiBlobTypes...)
}
