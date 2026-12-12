// Package openaicap captures Chat Completions calls made through
// github.com/openai/openai-go/v3, against OpenAI or a compatible API such as
// DeepSeek.
package openaicap

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"

	"github.com/pierluc-codes/llmcapture-go"
)

// Provider is the provider field of the messages a Capturer publishes.
const Provider = "openai"

// Completer is the call being captured; *openai.ChatCompletionService
// satisfies it.
type Completer interface {
	New(ctx context.Context, params openai.ChatCompletionNewParams, opts ...option.RequestOption) (*openai.ChatCompletion, error)
}

// Request is published to llmcapture.SubjectRequest. Params is the request
// body, extra fields included, with inline images, audio and files replaced by
// their digest. RequestOptions passed to New are not in it.
type Request struct {
	llmcapture.RequestHeader
	Params any `json:"params"`
}

// Result is one captured call.
type Result = llmcapture.Outcome[*openai.ChatCompletion]

// Wrap returns a Capturer that calls next and publishes a message before and
// after each call, to llmcapture.SubjectRequest and SubjectResponse unless
// llmcapture.WithSubjects says otherwise. Both messages are BestEffort; see
// WithPolicy.
func Wrap(next Completer, pub llmcapture.Publisher, opts ...llmcapture.Option) *Capturer {
	return &Capturer{next: next, core: llmcapture.NewCore(pub, opts...)}
}

// Capturer is a Completer that records each call.
type Capturer struct {
	next Completer
	core llmcapture.Core
}

// WithAttr returns a copy of c whose calls carry key=value in both their
// messages, e.g. the vendor behind the base URL; c is unchanged.
func (c *Capturer) WithAttr(key, value string) *Capturer {
	return &Capturer{next: c.next, core: c.core.WithAttr(key, value)}
}

// WithPolicy returns a copy of c whose calls use p; c is unchanged.
func (c *Capturer) WithPolicy(p llmcapture.Policy) *Capturer {
	return &Capturer{next: c.next, core: c.core.WithPolicy(p)}
}

// Complete makes the call and reports how it was captured. Unlike the usual Go
// convention, Result is non-nil alongside an error whenever a call id was
// assigned, so a failed call can still be traced.
func (c *Capturer) Complete(ctx context.Context, params openai.ChatCompletionNewParams, opts ...option.RequestOption) (*Result, error) {
	return llmcapture.Capture(ctx, c.core, chatCall{next: c.next, params: params, opts: opts})
}

// New is Complete with openai-go's signature, so a Capturer drops in for
// *openai.ChatCompletionService.
func (c *Capturer) New(ctx context.Context, params openai.ChatCompletionNewParams, opts ...option.RequestOption) (*openai.ChatCompletion, error) {
	r, err := c.Complete(ctx, params, opts...)
	if r == nil {
		return nil, err
	}
	return r.Response, err
}

type chatCall struct {
	next   Completer
	params openai.ChatCompletionNewParams
	opts   []option.RequestOption
}

func (c chatCall) Provider() string { return Provider }

func (c chatCall) Model() string { return c.params.Model }

func (c chatCall) RequestMessage(h llmcapture.RequestHeader) (any, error) {
	body, err := c.params.MarshalJSON()
	if err != nil {
		return nil, fmt.Errorf("openai.ChatCompletionNewParams.MarshalJSON: %w", err)
	}
	params, err := redactParams(body)
	if err != nil {
		return nil, err
	}
	return Request{RequestHeader: h, Params: params}, nil
}

func (c chatCall) Do(ctx context.Context) (*openai.ChatCompletion, error) {
	return c.next.New(ctx, c.params, c.opts...)
}

func (c chatCall) ResponseBody(resp *openai.ChatCompletion) (any, error) {
	if resp == nil {
		return nil, nil
	}
	// The raw body keeps fields the typed struct drops, e.g. DeepSeek's
	// reasoning_content.
	body := []byte(resp.RawJSON())
	if len(body) == 0 {
		var err error
		if body, err = json.Marshal(resp); err != nil {
			return nil, fmt.Errorf("json.Marshal(openai.ChatCompletion): %w", err)
		}
	}
	return redactResponse(body)
}

// ErrorBody returns the API's error body, which openai.Error's Error() leaves
// out; nil for errors with no response, such as a refused connection.
func (c chatCall) ErrorBody(err error) (any, error) {
	var apiErr *openai.Error
	if !errors.As(err, &apiErr) || apiErr.Response == nil || apiErr.Response.Body == nil {
		return nil, nil
	}
	// The whole body: RawJSON holds only its "error" object.
	body, readErr := io.ReadAll(apiErr.Response.Body)
	// Put it back, so the caller can still DumpResponse.
	apiErr.Response.Body = io.NopCloser(bytes.NewReader(body))
	if readErr != nil {
		return nil, fmt.Errorf("io.ReadAll(openai.Error.Response.Body): %w", readErr)
	}
	if len(body) == 0 {
		return nil, nil
	}
	// A gateway's HTML or plain-text error still comes back as an openai.Error.
	if !json.Valid(body) {
		return string(body), nil
	}
	return redactResponse(body)
}
