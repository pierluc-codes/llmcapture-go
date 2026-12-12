package llmcapture_test

import (
	"context"
	"encoding/json"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/pierluc-codes/llmcapture-go"
)

type stubResp struct {
	Text string `json:"text"`
}

// stubCall is a provider adapter whose request message carries one prompt.
type stubCall struct {
	resp   *stubResp
	err    error
	reqErr error
	// published is how many messages were out when the call ran.
	published int
	pub       *recordingPublisher
	called    bool
}

func (s *stubCall) Provider() string { return "stub" }

func (s *stubCall) Model() string { return "stub-model" }

func (s *stubCall) RequestMessage(h llmcapture.RequestHeader) (any, error) {
	if s.reqErr != nil {
		return nil, s.reqErr
	}
	return struct {
		llmcapture.RequestHeader
		Prompt string `json:"prompt"`
	}{h, "hi"}, nil
}

func (s *stubCall) Do(ctx context.Context) (*stubResp, error) {
	s.called = true
	if s.pub != nil {
		s.published = len(s.pub.msgs)
	}
	return s.resp, s.err
}

func (s *stubCall) ResponseBody(resp *stubResp) (any, error) {
	if resp == nil {
		return nil, nil
	}
	return resp, nil
}

func ok() *stubCall { return &stubCall{resp: &stubResp{Text: "answer"}} }

type published struct {
	ctxErr error
	// timeout is how long the publish had until its deadline.
	timeout time.Duration
	kind    llmcapture.Kind
	subject string
	msgID   string
	payload []byte
}

type recordingPublisher struct {
	msgs []published
	err  error
}

func (p *recordingPublisher) Publish(ctx context.Context, kind llmcapture.Kind, subject, msgID string, payload []byte) error {
	deadline, _ := ctx.Deadline()
	p.msgs = append(p.msgs, published{ctxErr: ctx.Err(), timeout: time.Until(deadline), kind: kind, subject: subject, msgID: msgID, payload: payload})
	return p.err
}

type requestMsg struct {
	CallID    string            `json:"call_id"`
	StartedAt time.Time         `json:"started_at"`
	Provider  string            `json:"provider"`
	Model     string            `json:"model"`
	Attrs     map[string]string `json:"attrs"`
	Prompt    string            `json:"prompt"`
}

type responseMsg struct {
	CallID     string            `json:"call_id"`
	Provider   string            `json:"provider"`
	Model      string            `json:"model"`
	Attrs      map[string]string `json:"attrs"`
	FinishedAt time.Time         `json:"finished_at"`
	DurationNS int64             `json:"duration_ns"`
	Response   map[string]any    `json:"response"`
	Error      string            `json:"error"`
}

func decode[T any](t *testing.T, payload []byte) T {
	t.Helper()
	var v T
	require.NoError(t, json.Unmarshal(payload, &v))
	return v
}

func TestCapturePublishesRequestBeforeCallAndResponseAfter(t *testing.T) {
	pub := &recordingPublisher{}
	call := ok()
	call.pub = pub
	core := llmcapture.NewCore(pub).WithAttr("service", "svc").WithAttr("job_id", "job_1")
	before := time.Now()

	o, err := llmcapture.Capture(t.Context(), core, call)

	require.NoError(t, err)
	assert.Same(t, call.resp, o.Response)
	assert.Equal(t, 1, call.published, "llm.req must be out before the call")
	require.Len(t, pub.msgs, 2)

	reqMsg, respMsg := pub.msgs[0], pub.msgs[1]
	assert.Equal(t, llmcapture.SubjectRequest, reqMsg.subject)
	assert.Equal(t, llmcapture.SubjectResponse, respMsg.subject)
	assert.Equal(t, "llm.req", llmcapture.SubjectRequest)
	assert.Equal(t, "llm.resp", llmcapture.SubjectResponse)

	req := decode[requestMsg](t, reqMsg.payload)
	assert.Equal(t, o.CallID, req.CallID)
	assert.Equal(t, req.CallID+".req", reqMsg.msgID)
	assert.WithinDuration(t, before, req.StartedAt, time.Second)
	assert.Equal(t, "stub", req.Provider)
	assert.Equal(t, "stub-model", req.Model)
	assert.Equal(t, map[string]string{"service": "svc", "job_id": "job_1"}, req.Attrs)
	assert.Equal(t, "hi", req.Prompt)

	res := decode[responseMsg](t, respMsg.payload)
	assert.Equal(t, req.CallID, res.CallID)
	assert.Equal(t, req.CallID+".resp", respMsg.msgID)
	assert.GreaterOrEqual(t, res.DurationNS, int64(0))
	assert.Equal(t, "answer", res.Response["text"])
	assert.Empty(t, res.Error)
	assert.True(t, o.RequestPersisted)
	assert.True(t, o.ResponsePersisted)
}

func TestResponseCarriesProviderModelAndAttrs(t *testing.T) {
	pub := &recordingPublisher{}

	_, err := llmcapture.Capture(t.Context(), llmcapture.NewCore(pub).WithAttr("job_id", "job_1"), ok())

	require.NoError(t, err)
	res := decode[responseMsg](t, pub.msgs[1].payload)
	assert.Equal(t, "stub", res.Provider)
	assert.Equal(t, "stub-model", res.Model)
	assert.Equal(t, map[string]string{"job_id": "job_1"}, res.Attrs)
}

func TestCaptureRecordsError(t *testing.T) {
	callErr := errors.New("quota exceeded")
	pub := &recordingPublisher{}

	o, err := llmcapture.Capture(t.Context(), llmcapture.NewCore(pub), &stubCall{err: callErr})

	assert.Same(t, callErr, err)
	require.NotNil(t, o)
	assert.NotEmpty(t, o.CallID)
	assert.Nil(t, o.Response)
	assert.True(t, o.RequestPersisted)
	assert.True(t, o.ResponsePersisted)
	require.Len(t, pub.msgs, 2)
	res := decode[responseMsg](t, pub.msgs[1].payload)
	assert.Equal(t, "quota exceeded", res.Error)
	assert.Nil(t, res.Response)
}

func TestCaptureIgnoresPublishFailure(t *testing.T) {
	pub := &recordingPublisher{err: errors.New("nats down")}
	call := ok()

	o, err := llmcapture.Capture(t.Context(), llmcapture.NewCore(pub), call)

	require.NoError(t, err)
	assert.Same(t, call.resp, o.Response)
	assert.False(t, o.RequestPersisted)
	assert.False(t, o.ResponsePersisted)
	assert.Len(t, pub.msgs, 2, "a failed llm.req must not skip llm.resp")
}

func TestCaptureReportsBestEffortFailures(t *testing.T) {
	call := ok()

	o, err := llmcapture.Capture(t.Context(), llmcapture.NewCore(&failingOn{subject: llmcapture.SubjectResponse}), call)

	require.NoError(t, err)
	assert.Same(t, call.resp, o.Response)
	assert.True(t, o.RequestPersisted)
	assert.False(t, o.ResponsePersisted)
}

func TestCapturePublishesResponseWhenCallContextCanceled(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	pub := &recordingPublisher{}

	_, _ = llmcapture.Capture(ctx, llmcapture.NewCore(pub), &stubCall{err: context.Canceled})

	require.Len(t, pub.msgs, 2)
	assert.ErrorIs(t, pub.msgs[0].ctxErr, context.Canceled, "llm.req honors the caller's deadline")
	assert.NoError(t, pub.msgs[1].ctxErr)
}

func TestWithSubjects(t *testing.T) {
	pub := &recordingPublisher{}
	core := llmcapture.NewCore(pub, llmcapture.WithSubjects("acme.llm.request", "acme.llm.response"))

	_, err := llmcapture.Capture(t.Context(), core, ok())

	require.NoError(t, err)
	require.Len(t, pub.msgs, 2)
	assert.Equal(t, "acme.llm.request", pub.msgs[0].subject)
	assert.Equal(t, "acme.llm.response", pub.msgs[1].subject)
}

// failingOn fails only the publishes to one subject.
type failingOn struct {
	recordingPublisher
	subject string
}

func (p *failingOn) Publish(ctx context.Context, kind llmcapture.Kind, subject, msgID string, payload []byte) error {
	_ = p.recordingPublisher.Publish(ctx, kind, subject, msgID, payload)
	if subject == p.subject {
		return errors.New("nats down")
	}
	return nil
}

var (
	requiredRequest  = llmcapture.Policy{Request: llmcapture.Required}
	requiredResponse = llmcapture.Policy{Response: llmcapture.Required}
)

func TestRequiredRequestBlocksCallWhenNotPersisted(t *testing.T) {
	pub := &failingOn{subject: llmcapture.SubjectRequest}
	call := ok()

	o, err := llmcapture.Capture(t.Context(), llmcapture.NewCore(pub).WithPolicy(requiredRequest), call)

	require.ErrorIs(t, err, llmcapture.ErrRequestNotPersisted)
	assert.ErrorContains(t, err, "nats down")
	assert.False(t, call.called, "the LLM must not be called")
	assert.Len(t, pub.msgs, 1, "no llm.resp for a call that never ran")
	require.NotNil(t, o)
	assert.NotEmpty(t, o.CallID)
	assert.False(t, o.RequestPersisted)
	assert.False(t, o.ResponsePersisted)
	assert.Nil(t, o.Response)
}

func TestRequiredRequestBlocksCallWhenMessageFails(t *testing.T) {
	pub := &recordingPublisher{}
	call := ok()
	call.reqErr = errors.New("llmcapture: redact: cycle via map[string]interface {}")

	_, err := llmcapture.Capture(t.Context(), llmcapture.NewCore(pub).WithPolicy(requiredRequest), call)

	require.ErrorIs(t, err, llmcapture.ErrRequestNotPersisted)
	assert.ErrorContains(t, err, "cycle")
	assert.False(t, call.called)
	assert.Empty(t, pub.msgs)
}

func TestRequiredRequestCallsWhenPersisted(t *testing.T) {
	call := ok()
	core := llmcapture.NewCore(&failingOn{subject: llmcapture.SubjectResponse}).WithPolicy(requiredRequest)

	o, err := llmcapture.Capture(t.Context(), core, call)

	require.NoError(t, err, "llm.resp is best effort by default")
	assert.Same(t, call.resp, o.Response)
}

func TestRequiredResponseWithholdsAnswerWhenNotPersisted(t *testing.T) {
	core := llmcapture.NewCore(&failingOn{subject: llmcapture.SubjectResponse}).WithPolicy(requiredResponse)

	o, err := llmcapture.Capture(t.Context(), core, ok())

	require.ErrorIs(t, err, llmcapture.ErrResponseNotPersisted)
	require.NotNil(t, o)
	assert.NotEmpty(t, o.CallID)
	assert.True(t, o.RequestPersisted)
	assert.False(t, o.ResponsePersisted)
	assert.Nil(t, o.Response, "the answer is withheld")
}

func TestRequiredResponseKeepsCallError(t *testing.T) {
	callErr := errors.New("quota exceeded")
	core := llmcapture.NewCore(&failingOn{subject: llmcapture.SubjectResponse}).WithPolicy(requiredResponse)

	_, err := llmcapture.Capture(t.Context(), core, &stubCall{err: callErr})

	assert.ErrorIs(t, err, callErr)
	assert.ErrorIs(t, err, llmcapture.ErrNotPersisted)
}

func TestRequiredResponseReturnsAnswerWhenPersisted(t *testing.T) {
	call := ok()
	core := llmcapture.NewCore(&recordingPublisher{}).
		WithPolicy(llmcapture.Policy{Request: llmcapture.Required, Response: llmcapture.Required})

	o, err := llmcapture.Capture(t.Context(), core, call)

	require.NoError(t, err)
	assert.Same(t, call.resp, o.Response)
}

func TestNotPersistedErrorsTellWhetherTheCallRan(t *testing.T) {
	ctx := t.Context()
	_, reqErr := llmcapture.Capture(ctx, llmcapture.NewCore(&failingOn{subject: llmcapture.SubjectRequest}).WithPolicy(requiredRequest), ok())
	_, respErr := llmcapture.Capture(ctx, llmcapture.NewCore(&failingOn{subject: llmcapture.SubjectResponse}).WithPolicy(requiredResponse), ok())

	assert.ErrorIs(t, reqErr, llmcapture.ErrRequestNotPersisted)
	assert.NotErrorIs(t, reqErr, llmcapture.ErrResponseNotPersisted)
	assert.ErrorIs(t, reqErr, llmcapture.ErrNotPersisted)
	assert.ErrorIs(t, respErr, llmcapture.ErrResponseNotPersisted)
	assert.NotErrorIs(t, respErr, llmcapture.ErrRequestNotPersisted)
	assert.ErrorIs(t, respErr, llmcapture.ErrNotPersisted)
}

func TestWithPolicyLeavesOriginalBestEffort(t *testing.T) {
	call := ok()
	core := llmcapture.NewCore(&failingOn{subject: llmcapture.SubjectResponse})

	_, strictErr := llmcapture.Capture(t.Context(), core.WithPolicy(requiredResponse), call)
	o, err := llmcapture.Capture(t.Context(), core, call)

	require.ErrorIs(t, strictErr, llmcapture.ErrNotPersisted)
	require.NoError(t, err)
	assert.Same(t, call.resp, o.Response)
}

func TestWithPolicyKeepsSubjects(t *testing.T) {
	pub := &recordingPublisher{}
	core := llmcapture.NewCore(pub, llmcapture.WithSubjects("a.req", "a.resp")).WithPolicy(requiredRequest)

	_, err := llmcapture.Capture(t.Context(), core, ok())

	require.NoError(t, err)
	require.Len(t, pub.msgs, 2)
	assert.Equal(t, "a.req", pub.msgs[0].subject)
	assert.Equal(t, "a.resp", pub.msgs[1].subject)
}

func TestWithAttrLeavesOriginalUnchanged(t *testing.T) {
	pub := &recordingPublisher{}
	base := llmcapture.NewCore(pub).WithAttr("service", "svc")
	a := base.WithAttr("job_id", "a")
	b := base.WithAttr("job_id", "b").WithPolicy(requiredRequest)

	for _, c := range []llmcapture.Core{base, a, b} {
		_, err := llmcapture.Capture(t.Context(), c, ok())
		require.NoError(t, err)
	}

	require.Len(t, pub.msgs, 6)
	assert.Equal(t, map[string]string{"service": "svc"}, decode[requestMsg](t, pub.msgs[0].payload).Attrs)
	assert.Equal(t, map[string]string{"service": "svc", "job_id": "a"}, decode[requestMsg](t, pub.msgs[2].payload).Attrs)
	assert.Equal(t, map[string]string{"service": "svc", "job_id": "b"}, decode[requestMsg](t, pub.msgs[4].payload).Attrs)
}

// slowPublisher makes every publish take d.
type slowPublisher struct {
	recordingPublisher
	d time.Duration
}

func (p *slowPublisher) Publish(ctx context.Context, kind llmcapture.Kind, subject, msgID string, payload []byte) error {
	time.Sleep(p.d)
	return p.recordingPublisher.Publish(ctx, kind, subject, msgID, payload)
}

func TestDurationExcludesRequestPublish(t *testing.T) {
	pub := &slowPublisher{d: 200 * time.Millisecond}

	_, err := llmcapture.Capture(t.Context(), llmcapture.NewCore(pub), ok())

	require.NoError(t, err)
	res := decode[responseMsg](t, pub.msgs[1].payload)
	assert.Less(t, time.Duration(res.DurationNS), 100*time.Millisecond)
}

func TestPublishTimeoutFollowsPolicy(t *testing.T) {
	pub := &recordingPublisher{}

	_, err := llmcapture.Capture(t.Context(), llmcapture.NewCore(pub).WithPolicy(requiredResponse), ok())

	require.NoError(t, err)
	require.Len(t, pub.msgs, 2)
	assert.InDelta(t, 500*time.Millisecond, pub.msgs[0].timeout, float64(100*time.Millisecond), "BestEffort request")
	assert.InDelta(t, 5*time.Second, pub.msgs[1].timeout, float64(100*time.Millisecond), "Required response")
}

func TestWithBestEffortTimeout(t *testing.T) {
	pub := &recordingPublisher{}
	core := llmcapture.NewCore(pub, llmcapture.WithBestEffortTimeout(2*time.Second)).WithPolicy(requiredRequest)

	_, err := llmcapture.Capture(t.Context(), core, ok())

	require.NoError(t, err)
	require.Len(t, pub.msgs, 2)
	assert.InDelta(t, 5*time.Second, pub.msgs[0].timeout, float64(100*time.Millisecond), "Required request")
	assert.InDelta(t, 2*time.Second, pub.msgs[1].timeout, float64(100*time.Millisecond), "BestEffort response")
}

func TestNonPositiveBestEffortTimeoutUsesDefault(t *testing.T) {
	for _, d := range []time.Duration{0, -time.Second} {
		pub := &recordingPublisher{}

		_, err := llmcapture.Capture(t.Context(), llmcapture.NewCore(pub, llmcapture.WithBestEffortTimeout(d)), ok())

		require.NoError(t, err)
		require.Len(t, pub.msgs, 2)
		for _, m := range pub.msgs {
			assert.InDelta(t, llmcapture.DefaultBestEffortTimeout, m.timeout, float64(100*time.Millisecond), "WithBestEffortTimeout(%s)", d)
		}
	}
}

func TestBestEffortMessagesGoToTheBestEffortPublisher(t *testing.T) {
	pub, bestEffort := &recordingPublisher{}, &recordingPublisher{}
	core := llmcapture.NewCore(pub, llmcapture.WithBestEffortPublisher(bestEffort)).WithPolicy(requiredRequest)

	_, err := llmcapture.Capture(t.Context(), core, ok())

	require.NoError(t, err)
	require.Len(t, pub.msgs, 1)
	assert.Equal(t, llmcapture.SubjectRequest, pub.msgs[0].subject)
	require.Len(t, bestEffort.msgs, 1)
	assert.Equal(t, llmcapture.SubjectResponse, bestEffort.msgs[0].subject)
}

func TestPublishPassesTheMessageKind(t *testing.T) {
	pub := &recordingPublisher{}

	_, err := llmcapture.Capture(t.Context(), llmcapture.NewCore(pub), ok())

	require.NoError(t, err)
	require.Len(t, pub.msgs, 2)
	assert.Equal(t, llmcapture.KindRequest, pub.msgs[0].kind)
	assert.Equal(t, llmcapture.KindResponse, pub.msgs[1].kind)
}

func TestBestEffortPublisherGetsTheMessageKind(t *testing.T) {
	pub, bestEffort := &recordingPublisher{}, &recordingPublisher{}
	core := llmcapture.NewCore(pub, llmcapture.WithBestEffortPublisher(bestEffort))

	_, err := llmcapture.Capture(t.Context(), core, ok())

	require.NoError(t, err)
	require.Len(t, bestEffort.msgs, 2)
	assert.Equal(t, llmcapture.KindRequest, bestEffort.msgs[0].kind)
	assert.Equal(t, llmcapture.KindResponse, bestEffort.msgs[1].kind)
}

func TestResponseRecordsWhenTheCallFinished(t *testing.T) {
	pub := &recordingPublisher{}
	before := time.Now()

	_, err := llmcapture.Capture(t.Context(), llmcapture.NewCore(pub), ok())

	after := time.Now()
	require.NoError(t, err)
	require.Len(t, pub.msgs, 2)
	res := decode[responseMsg](t, pub.msgs[1].payload)
	assert.WithinRange(t, res.FinishedAt, before, after)
	assert.Equal(t, time.UTC, res.FinishedAt.Location())
}

// steppingClock returns its times in turn, then the last one.
type steppingClock struct {
	mu    sync.Mutex
	times []time.Time
}

func (c *steppingClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	t := c.times[0]
	if len(c.times) > 1 {
		c.times = c.times[1:]
	}
	return t
}

func TestFinishedAtIsTheWallClockWhenTheCallReturned(t *testing.T) {
	start := time.Date(2000, 1, 2, 0, 0, 30, 0, time.UTC)
	// NTP stepped the clock back during the call.
	end := start.Add(-2 * time.Minute)
	llmcapture.SetClock(t, &steppingClock{times: []time.Time{start, start, end}})
	pub := &recordingPublisher{}

	_, err := llmcapture.Capture(t.Context(), llmcapture.NewCore(pub), ok())

	require.NoError(t, err)
	require.Len(t, pub.msgs, 2)
	assert.Equal(t, end, decode[responseMsg](t, pub.msgs[1].payload).FinishedAt)
}

// errorBodyCall is a stubCall that can say what its failed call returned.
type errorBodyCall struct {
	*stubCall
	body    any
	bodyErr error
	gotErr  error
}

func (c *errorBodyCall) ErrorBody(err error) (any, error) {
	c.gotErr = err
	return c.body, c.bodyErr
}

func TestCaptureRecordsErrorBody(t *testing.T) {
	callErr := errors.New("400 Bad Request")
	pub := &recordingPublisher{}
	call := &errorBodyCall{stubCall: &stubCall{err: callErr}, body: map[string]any{"error": "missing field"}}

	_, err := llmcapture.Capture(t.Context(), llmcapture.NewCore(pub), call)

	assert.Same(t, callErr, err)
	assert.Same(t, callErr, call.gotErr)
	require.Len(t, pub.msgs, 2)
	res := decode[responseMsg](t, pub.msgs[1].payload)
	assert.Equal(t, "400 Bad Request", res.Error)
	assert.Equal(t, "missing field", res.Response["error"])
}

func TestCaptureSkipsErrorBodyWhenCallSucceeds(t *testing.T) {
	pub := &recordingPublisher{}
	call := &errorBodyCall{stubCall: ok(), body: map[string]any{"error": "unused"}}

	_, err := llmcapture.Capture(t.Context(), llmcapture.NewCore(pub), call)

	require.NoError(t, err)
	assert.Nil(t, call.gotErr)
	assert.Equal(t, "answer", decode[responseMsg](t, pub.msgs[1].payload).Response["text"])
}

func TestRequiredResponseFailsWhenErrorBodyFails(t *testing.T) {
	callErr := errors.New("400 Bad Request")
	pub := &recordingPublisher{}
	call := &errorBodyCall{stubCall: &stubCall{err: callErr}, bodyErr: errors.New("bad body")}

	_, err := llmcapture.Capture(t.Context(), llmcapture.NewCore(pub).WithPolicy(llmcapture.Policy{Response: llmcapture.Required}), call)

	assert.ErrorIs(t, err, callErr)
	assert.ErrorIs(t, err, llmcapture.ErrResponseNotPersisted)
	assert.Len(t, pub.msgs, 1)
}
