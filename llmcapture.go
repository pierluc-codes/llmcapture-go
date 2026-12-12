// Package llmcapture records every LLM call made through a wrapped client as
// two JSON messages, one before the call and one after. It holds what every
// provider shares; the wrappers are in genaicap (Gemini).
package llmcapture

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"time"

	"github.com/google/uuid"
)

const (
	// SubjectRequest is the default subject for the message published before
	// each call, so a call that never returns (hang, crash, OOM kill) is still
	// on record.
	SubjectRequest = "llm.req"
	// SubjectResponse is the default subject for the message published after
	// each call that returned, failed or not.
	SubjectResponse = "llm.resp"
)

var (
	// ErrNotPersisted is wrapped by both errors below.
	ErrNotPersisted = errors.New("llmcapture: not persisted")
	// ErrRequestNotPersisted: a Required request was not stored, or a call
	// with any Required message could not be captured at all, so the LLM was
	// not called and nothing was billed. Safe to retry.
	ErrRequestNotPersisted = fmt.Errorf("%w: request", ErrNotPersisted)
	// ErrResponseNotPersisted: a Required response was not stored, so the
	// answer was withheld. The call was billed; retrying pays again.
	ErrResponseNotPersisted = fmt.Errorf("%w: response", ErrNotPersisted)
)

// WritePolicy decides what a failed publish does to the call.
type WritePolicy int

const (
	// BestEffort logs a failed publish and goes on.
	BestEffort WritePolicy = iota
	// Required fails the call when its message is not persisted: for the
	// request, the LLM is not called; for the response, the answer is
	// withheld (the call is already billed).
	Required
)

// Policy is the write policy of each message of a call.
type Policy struct {
	Request  WritePolicy
	Response WritePolicy
}

type Option func(*Core)

// WithSubjects sets the subjects of the request and response messages.
func WithSubjects(request, response string) Option {
	return func(c *Core) { c.reqSubject, c.respSubject = request, response }
}

// WithBestEffortTimeout bounds each BestEffort publish (default
// DefaultBestEffortTimeout, also used when d <= 0). It is short because a slow
// publish delays the call even though its outcome cannot fail it.
func WithBestEffortTimeout(d time.Duration) Option {
	if d <= 0 {
		d = DefaultBestEffortTimeout
	}
	return func(c *Core) { c.bestEffortTimeout = d }
}

// WithBestEffortPublisher sends BestEffort messages to pub instead of the
// publisher given to Wrap, e.g. an fspub.NoSync one that does not wait for
// fsync, since a BestEffort message may be lost anyway.
func WithBestEffortPublisher(pub Publisher) Option {
	return func(c *Core) { c.bestEffortPub = pub }
}

const (
	// DefaultBestEffortTimeout bounds each BestEffort publish; see
	// WithBestEffortTimeout.
	DefaultBestEffortTimeout = 500 * time.Millisecond
	// requiredTimeout bounds each Required publish.
	requiredTimeout = 5 * time.Second
)

// Kind says which message of a call is published.
type Kind int

const (
	KindRequest Kind = iota + 1 // zero Kind is never a valid kind
	KindResponse
)

// Publisher sends one message; msgID dedupes retries. Required policies are
// only as strong as Publish: it must return nil only once the message is
// stored (e.g. a JetStream publish that waits for the ack).
type Publisher interface {
	Publish(ctx context.Context, kind Kind, subject, msgID string, payload []byte) error
}

// RequestHeader opens every request message; each provider's request type
// embeds it and adds the call's arguments.
type RequestHeader struct {
	CallID    string            `json:"call_id"`
	StartedAt time.Time         `json:"started_at"`
	Provider  string            `json:"provider"`
	Model     string            `json:"model"`
	Attrs     map[string]string `json:"attrs,omitempty"`
}

// Response is published to SubjectResponse, joined to its Request on CallID.
// Provider, Model and Attrs repeat the request's so a response is attributable even when
// its request was lost.
type Response struct {
	CallID     string            `json:"call_id"`
	Provider   string            `json:"provider"`
	Model      string            `json:"model"`
	Attrs      map[string]string `json:"attrs,omitempty"`
	DurationNS int64             `json:"duration_ns"`
	FinishedAt time.Time         `json:"finished_at"`
	Response   any               `json:"response,omitempty"`
	Error      string            `json:"error,omitempty"`
}

// Core is what every provider's capturer shares: where its messages go and
// under which policy.
type Core struct {
	pub               Publisher
	bestEffortPub     Publisher // nil: pub
	reqSubject        string
	respSubject       string
	policy            Policy
	attrs             map[string]string
	bestEffortTimeout time.Duration
}

// NewCore publishes to pub, to SubjectRequest and SubjectResponse unless
// WithSubjects says otherwise. Both messages are BestEffort; see WithPolicy.
func NewCore(pub Publisher, opts ...Option) Core {
	c := Core{pub: pub, reqSubject: SubjectRequest, respSubject: SubjectResponse, bestEffortTimeout: DefaultBestEffortTimeout}
	for _, o := range opts {
		o(&c)
	}
	return c
}

// WithAttr returns a copy of c whose calls carry key=value in both their
// messages; c is unchanged.
func (c Core) WithAttr(key, value string) Core {
	c.attrs = maps.Clone(c.attrs)
	if c.attrs == nil {
		c.attrs = map[string]string{}
	}
	c.attrs[key] = value
	return c
}

// WithPolicy returns a copy of c whose calls use p.
func (c Core) WithPolicy(p Policy) Core {
	c.policy = p
	return c
}

// Call is one LLM call, as a provider adapter sees it. T is the SDK's
// response type.
type Call[T any] interface {
	// Provider names the SDK shape of the messages, e.g. "gemini".
	Provider() string
	// Model is the model the caller asked for.
	Model() string
	// RequestMessage returns the request message: h plus the call's
	// arguments, redacted.
	RequestMessage(h RequestHeader) (any, error)
	// Do makes the call.
	Do(ctx context.Context) (T, error)
	// ResponseBody returns resp, redacted, for Response.Response; nil when
	// there is none.
	ResponseBody(resp T) (any, error)
}

// ErrorBodier is a Call that can also say what a failed call got back, e.g.
// the API's error body, which an SDK error's Error() leaves out. Capture
// publishes it as Response.Response when the call fails.
type ErrorBodier interface {
	// ErrorBody returns the body behind err, redacted; nil when there is none.
	ErrorBody(err error) (any, error)
}

// Outcome is one captured call.
type Outcome[T any] struct {
	// Response is the zero T when the call failed or its answer was withheld.
	Response T
	// CallID joins the call to its messages; empty when the call was not
	// captured (BestEffort and no id could be generated).
	CallID string
	// RequestPersisted and ResponsePersisted report whether Publish returned
	// nil for each message.
	RequestPersisted  bool
	ResponsePersisted bool
}

// Capture makes call and publishes a message before and after it. Unlike the
// usual Go convention, Outcome is non-nil alongside an error whenever a call
// id was assigned, so a failed call can still be traced.
func Capture[T any](ctx context.Context, c Core, call Call[T]) (*Outcome[T], error) {
	id, err := uuid.NewV7()
	if err != nil {
		if c.policy.Request == Required || c.policy.Response == Required {
			return nil, fmt.Errorf("%w: uuid.NewV7: %w", ErrRequestNotPersisted, err)
		}
		slog.Error("llmcapture: uuid.NewV7, call not captured", "err", err)
		resp, callErr := call.Do(ctx)
		return &Outcome[T]{Response: resp}, callErr
	}
	o := &Outcome[T]{CallID: id.String()}
	h := RequestHeader{CallID: o.CallID, StartedAt: wall.now().UTC(), Provider: call.Provider(), Model: call.Model(), Attrs: c.attrs}
	if err := c.publishRequest(ctx, h, call); err != nil {
		if c.policy.Request == Required {
			return o, fmt.Errorf("%w: %w", ErrRequestNotPersisted, err)
		}
		slog.Error("llmcapture: request not persisted", "call_id", o.CallID, "err", err)
	} else {
		o.RequestPersisted = true
	}
	start := wall.now()
	resp, callErr := call.Do(ctx)
	end := wall.now()
	// Detached so a canceled call is still recorded.
	if err := publishResponse(context.WithoutCancel(ctx), c, call, o.CallID, start, end, resp, callErr); err != nil {
		if c.policy.Response == Required {
			return o, errors.Join(callErr, fmt.Errorf("%w: %w", ErrResponseNotPersisted, err))
		}
		slog.Error("llmcapture: response not persisted", "call_id", o.CallID, "err", err)
	} else {
		o.ResponsePersisted = true
	}
	o.Response = resp
	return o, callErr
}

// clock reads the wall clock; tests swap it to step it.
type clock interface{ now() time.Time }

type sysClock struct{}

func (sysClock) now() time.Time { return time.Now() }

var wall clock = sysClock{}

type requestMessager interface {
	RequestMessage(h RequestHeader) (any, error)
}

func (c Core) publishRequest(ctx context.Context, h RequestHeader, m requestMessager) error {
	msg, err := m.RequestMessage(h)
	if err != nil {
		return err
	}
	return c.publish(ctx, c.policy.Request, KindRequest, c.reqSubject, h.CallID+".req", msg)
}

// publishResponse publishes the call that ran from start to end. Sub uses the
// monotonic clock, so a step of the wall clock moves end but not the duration.
func publishResponse[T any](ctx context.Context, c Core, call Call[T], callID string, start, end time.Time, resp T, callErr error) error {
	msg := Response{CallID: callID, Provider: call.Provider(), Model: call.Model(), Attrs: c.attrs, DurationNS: end.Sub(start).Nanoseconds(), FinishedAt: end.UTC()}
	if callErr != nil {
		msg.Error = callErr.Error()
	}
	var err error
	if msg.Response, err = responseBody(call, resp, callErr); err != nil {
		return err
	}
	return c.publish(ctx, c.policy.Response, KindResponse, c.respSubject, callID+".resp", msg)
}

// responseBody is what the call got back: the response, or on failure the
// error's body when the call can say what it is.
func responseBody[T any](call Call[T], resp T, callErr error) (any, error) {
	if eb, ok := call.(ErrorBodier); ok && callErr != nil {
		return eb.ErrorBody(callErr)
	}
	return call.ResponseBody(resp)
}

func (c Core) publish(ctx context.Context, p WritePolicy, kind Kind, subject, msgID string, msg any) error {
	payload, err := json.Marshal(msg)
	if err != nil {
		return fmt.Errorf("json.Marshal(%s): %w", msgID, err)
	}
	pub, timeout := c.pub, c.bestEffortTimeout
	if p == Required {
		timeout = requiredTimeout
	} else if c.bestEffortPub != nil {
		pub = c.bestEffortPub
	}
	pctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	if err := pub.Publish(pctx, kind, subject, msgID, payload); err != nil {
		return fmt.Errorf("Publisher.Publish(%s, %s, %d bytes): %w", subject, msgID, len(payload), err)
	}
	return nil
}
