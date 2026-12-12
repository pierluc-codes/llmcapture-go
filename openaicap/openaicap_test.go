package openaicap_test

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/pierluc-codes/llmcapture-go"
	"github.com/pierluc-codes/llmcapture-go/openaicap"
)

var _ openaicap.Completer = (*openai.ChatCompletionService)(nil)

type stubCompleter struct {
	resp   *openai.ChatCompletion
	err    error
	called bool
	opts   []option.RequestOption
}

func (s *stubCompleter) New(ctx context.Context, params openai.ChatCompletionNewParams, opts ...option.RequestOption) (*openai.ChatCompletion, error) {
	s.called = true
	s.opts = opts
	return s.resp, s.err
}

type published struct {
	subject string
	payload []byte
}

type recordingPublisher struct {
	msgs    []published
	failing string // subject whose publishes fail
}

func (p *recordingPublisher) Publish(ctx context.Context, kind llmcapture.Kind, subject, msgID string, payload []byte) error {
	p.msgs = append(p.msgs, published{subject: subject, payload: payload})
	if subject == p.failing {
		return errors.New("nats down")
	}
	return nil
}

type requestMsg struct {
	CallID   string            `json:"call_id"`
	Provider string            `json:"provider"`
	Model    string            `json:"model"`
	Attrs    map[string]string `json:"attrs"`
	Params   map[string]any    `json:"params"`
}

type responseMsg struct {
	Provider string         `json:"provider"`
	Model    string         `json:"model"`
	Response map[string]any `json:"response"`
	Error    string         `json:"error"`
}

func decode[T any](t *testing.T, payload []byte) T {
	t.Helper()
	var v T
	require.NoError(t, json.Unmarshal(payload, &v))
	return v
}

// deepseekResponse is a Chat Completions body with DeepSeek's extra fields.
const deepseekResponse = `{
  "id": "c1", "object": "chat.completion", "created": 1, "model": "deepseek-reasoner",
  "choices": [{"index": 0, "finish_reason": "stop",
    "message": {"role": "assistant", "content": "4", "reasoning_content": "2+2 is 4"}}],
  "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
    "prompt_cache_hit_tokens": 8, "prompt_cache_miss_tokens": 2,
    "completion_tokens_details": {"reasoning_tokens": 4}}
}`

func deepseekServer(t *testing.T, gotBody *[]byte) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, err := io.ReadAll(r.Body)
		assert.NoError(t, err)
		*gotBody = b
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, deepseekResponse)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestWrapKeepsDeepSeekFields(t *testing.T) {
	var sent []byte
	srv := deepseekServer(t, &sent)
	client := openai.NewClient(option.WithBaseURL(srv.URL), option.WithAPIKey("sk-secret"), option.WithMaxRetries(0))
	pub := &recordingPublisher{}
	params := openai.ChatCompletionNewParams{
		Model:    "deepseek-reasoner",
		Messages: []openai.ChatCompletionMessageParamUnion{openai.UserMessage("2+2?")},
	}
	params.SetExtraFields(map[string]any{"thinking": map[string]any{"type": "enabled"}})

	got, err := openaicap.Wrap(&client.Chat.Completions, pub).WithAttr("vendor", "deepseek").New(t.Context(), params)

	require.NoError(t, err)
	assert.Equal(t, "4", got.Choices[0].Message.Content)
	require.Len(t, pub.msgs, 2)
	assert.NotContains(t, string(pub.msgs[0].payload), "sk-secret")
	req := decode[requestMsg](t, pub.msgs[0].payload)
	assert.Equal(t, "openai", req.Provider)
	assert.Equal(t, "deepseek-reasoner", req.Model)
	assert.Equal(t, map[string]string{"vendor": "deepseek"}, req.Attrs)
	assert.Equal(t, map[string]any{"type": "enabled"}, req.Params["thinking"])
	assert.JSONEq(t, string(sent), string(mustMarshal(t, req.Params)), "request message must hold the body that was sent")
	res := decode[responseMsg](t, pub.msgs[1].payload)
	assert.Equal(t, "openai", res.Provider)
	msg := res.Response["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)
	assert.Equal(t, "2+2 is 4", msg["reasoning_content"])
	usage := res.Response["usage"].(map[string]any)
	assert.EqualValues(t, 8, usage["prompt_cache_hit_tokens"])
	assert.EqualValues(t, 2, usage["prompt_cache_miss_tokens"])
	assert.EqualValues(t, 4, usage["completion_tokens_details"].(map[string]any)["reasoning_tokens"])
}

func mustMarshal(t *testing.T, v any) []byte {
	t.Helper()
	b, err := json.Marshal(v)
	require.NoError(t, err)
	return b
}

func TestWrapPublishesResponseBuiltWithoutRawJSON(t *testing.T) {
	resp := &openai.ChatCompletion{ID: "c1", Model: "m-001"}
	pub := &recordingPublisher{}

	_, err := openaicap.Wrap(&stubCompleter{resp: resp}, pub).New(t.Context(), openai.ChatCompletionNewParams{Model: "m"})

	require.NoError(t, err)
	res := decode[responseMsg](t, pub.msgs[1].payload)
	assert.Equal(t, "m-001", res.Response["model"])
}

func TestWrapRecordsCallError(t *testing.T) {
	pub := &recordingPublisher{}

	_, err := openaicap.Wrap(&stubCompleter{err: errors.New("429")}, pub).New(t.Context(), openai.ChatCompletionNewParams{Model: "m"})

	require.EqualError(t, err, "429")
	res := decode[responseMsg](t, pub.msgs[1].payload)
	assert.Equal(t, "429", res.Error)
	assert.Nil(t, res.Response)
}

func TestWrapPassesRequestOptions(t *testing.T) {
	stub := &stubCompleter{resp: &openai.ChatCompletion{}}

	_, err := openaicap.Wrap(stub, &recordingPublisher{}).New(t.Context(), openai.ChatCompletionNewParams{Model: "m"}, option.WithMaxRetries(1))

	require.NoError(t, err)
	assert.Len(t, stub.opts, 1)
}

func TestNewWithholdsAnswerWhenRequiredResponseFails(t *testing.T) {
	pub := &recordingPublisher{failing: llmcapture.SubjectResponse}
	c := openaicap.Wrap(&stubCompleter{resp: &openai.ChatCompletion{ID: "c1"}}, pub).
		WithPolicy(llmcapture.Policy{Response: llmcapture.Required})

	got, err := c.New(t.Context(), openai.ChatCompletionNewParams{Model: "m"})

	assert.Nil(t, got)
	require.ErrorIs(t, err, llmcapture.ErrResponseNotPersisted)
}

func TestCompleteReturnsCallID(t *testing.T) {
	resp := &openai.ChatCompletion{ID: "c1"}
	pub := &recordingPublisher{}

	r, err := openaicap.Wrap(&stubCompleter{resp: resp}, pub).Complete(t.Context(), openai.ChatCompletionNewParams{Model: "m"})

	require.NoError(t, err)
	assert.Same(t, resp, r.Response)
	assert.Equal(t, decode[requestMsg](t, pub.msgs[0].payload).CallID, r.CallID)
	assert.True(t, r.RequestPersisted)
	assert.True(t, r.ResponsePersisted)
}

func TestWithAttrAndWithPolicyLeaveOriginalUnchanged(t *testing.T) {
	pub := &recordingPublisher{failing: llmcapture.SubjectResponse}
	base := openaicap.Wrap(&stubCompleter{resp: &openai.ChatCompletion{}}, pub)
	params := openai.ChatCompletionNewParams{Model: "m"}

	_, strictErr := base.WithAttr("job_id", "a").WithPolicy(llmcapture.Policy{Response: llmcapture.Required}).New(t.Context(), params)
	_, err := base.New(t.Context(), params)

	require.ErrorIs(t, strictErr, llmcapture.ErrNotPersisted)
	require.NoError(t, err)
	require.Len(t, pub.msgs, 4)
	assert.Equal(t, map[string]string{"job_id": "a"}, decode[requestMsg](t, pub.msgs[0].payload).Attrs)
	assert.Nil(t, decode[requestMsg](t, pub.msgs[2].payload).Attrs)
}

func digestOf(b []byte) (string, float64) {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]), float64(len(b))
}

// firstPart returns the first content part of the first message in a request.
func firstPart(t *testing.T, payload []byte) map[string]any {
	t.Helper()
	req := decode[requestMsg](t, payload)
	return req.Params["messages"].([]any)[0].(map[string]any)["content"].([]any)[0].(map[string]any)
}

func TestWrapRedactsInlineImage(t *testing.T) {
	png := []byte("\x89PNG\r\n\x1a\n not really")
	b64 := base64.StdEncoding.EncodeToString(png)
	pub := &recordingPublisher{}
	params := openai.ChatCompletionNewParams{Model: "m", Messages: []openai.ChatCompletionMessageParamUnion{
		openai.UserMessage([]openai.ChatCompletionContentPartUnionParam{openai.ImageContentPart(
			openai.ChatCompletionContentPartImageImageURLParam{URL: "data:image/png;base64," + b64, Detail: "high"})}),
	}}

	_, err := openaicap.Wrap(&stubCompleter{resp: &openai.ChatCompletion{}}, pub).New(t.Context(), params)

	require.NoError(t, err)
	assert.NotContains(t, string(pub.msgs[0].payload), b64)
	sum, size := digestOf(png)
	assert.Equal(t, map[string]any{"mimeType": "image/png", "sha256": sum, "size": size, "detail": "high"},
		firstPart(t, pub.msgs[0].payload)["image_url"])
}

func TestWrapKeepsRemoteImageURL(t *testing.T) {
	pub := &recordingPublisher{}
	params := openai.ChatCompletionNewParams{Model: "m", Messages: []openai.ChatCompletionMessageParamUnion{
		openai.UserMessage([]openai.ChatCompletionContentPartUnionParam{openai.ImageContentPart(
			openai.ChatCompletionContentPartImageImageURLParam{URL: "https://example.com/cat.png"})}),
	}}

	_, err := openaicap.Wrap(&stubCompleter{resp: &openai.ChatCompletion{}}, pub).New(t.Context(), params)

	require.NoError(t, err)
	assert.Equal(t, map[string]any{"url": "https://example.com/cat.png"}, firstPart(t, pub.msgs[0].payload)["image_url"])
}

func TestWrapRedactsInputAudio(t *testing.T) {
	wav := []byte("RIFF not really")
	b64 := base64.StdEncoding.EncodeToString(wav)
	pub := &recordingPublisher{}
	params := openai.ChatCompletionNewParams{Model: "m", Messages: []openai.ChatCompletionMessageParamUnion{
		openai.UserMessage([]openai.ChatCompletionContentPartUnionParam{openai.InputAudioContentPart(
			openai.ChatCompletionContentPartInputAudioInputAudioParam{Data: b64, Format: "wav"})}),
	}}

	_, err := openaicap.Wrap(&stubCompleter{resp: &openai.ChatCompletion{}}, pub).New(t.Context(), params)

	require.NoError(t, err)
	assert.NotContains(t, string(pub.msgs[0].payload), b64)
	sum, size := digestOf(wav)
	assert.Equal(t, map[string]any{"format": "wav", "sha256": sum, "size": size},
		firstPart(t, pub.msgs[0].payload)["input_audio"])
}

func TestWrapDropsRequestWithUndecodableMedia(t *testing.T) {
	pub := &recordingPublisher{}
	stub := &stubCompleter{resp: &openai.ChatCompletion{}}
	params := openai.ChatCompletionNewParams{Model: "m", Messages: []openai.ChatCompletionMessageParamUnion{
		openai.UserMessage([]openai.ChatCompletionContentPartUnionParam{openai.ImageContentPart(
			openai.ChatCompletionContentPartImageImageURLParam{URL: "data:image/png;base64,not*base64"})}),
	}}

	r, err := openaicap.Wrap(stub, pub).Complete(t.Context(), params)

	require.NoError(t, err)
	assert.True(t, stub.called)
	assert.False(t, r.RequestPersisted)
	require.Len(t, pub.msgs, 1)
	assert.Equal(t, llmcapture.SubjectResponse, pub.msgs[0].subject)
}

func fileParams(fileData string) openai.ChatCompletionNewParams {
	return openai.ChatCompletionNewParams{Model: "m", Messages: []openai.ChatCompletionMessageParamUnion{
		openai.UserMessage([]openai.ChatCompletionContentPartUnionParam{openai.FileContentPart(
			openai.ChatCompletionContentPartFileFileParam{FileData: openai.String(fileData), Filename: openai.String("a.pdf")})}),
	}}
}

func TestWrapRedactsFileDataURL(t *testing.T) {
	pdf := []byte("%PDF-1.7 not really")
	b64 := base64.StdEncoding.EncodeToString(pdf)
	pub := &recordingPublisher{}

	_, err := openaicap.Wrap(&stubCompleter{resp: &openai.ChatCompletion{}}, pub).New(t.Context(), fileParams("data:application/pdf;base64,"+b64))

	require.NoError(t, err)
	assert.NotContains(t, string(pub.msgs[0].payload), b64)
	sum, size := digestOf(pdf)
	assert.Equal(t, map[string]any{"filename": "a.pdf", "mimeType": "application/pdf", "sha256": sum, "size": size},
		firstPart(t, pub.msgs[0].payload)["file"])
}

func TestWrapRedactsPlainBase64FileData(t *testing.T) {
	pdf := []byte("%PDF-1.7 not really")
	b64 := base64.StdEncoding.EncodeToString(pdf)
	pub := &recordingPublisher{}

	_, err := openaicap.Wrap(&stubCompleter{resp: &openai.ChatCompletion{}}, pub).New(t.Context(), fileParams(b64))

	require.NoError(t, err)
	assert.NotContains(t, string(pub.msgs[0].payload), b64)
	sum, size := digestOf(pdf)
	assert.Equal(t, map[string]any{"filename": "a.pdf", "sha256": sum, "size": size},
		firstPart(t, pub.msgs[0].payload)["file"])
}

func TestWrapRedactsResponseAudio(t *testing.T) {
	wav := []byte("RIFF model speech")
	b64 := base64.StdEncoding.EncodeToString(wav)
	var resp openai.ChatCompletion
	require.NoError(t, json.Unmarshal([]byte(`{"id": "c1", "choices": [{"index": 0, "message": {"role": "assistant",
		"audio": {"id": "a1", "data": "`+b64+`", "expires_at": 9, "transcript": "hi"}}}]}`), &resp))
	pub := &recordingPublisher{}

	_, err := openaicap.Wrap(&stubCompleter{resp: &resp}, pub).New(t.Context(), openai.ChatCompletionNewParams{Model: "m"})

	require.NoError(t, err)
	require.Len(t, pub.msgs, 2)
	assert.NotContains(t, string(pub.msgs[1].payload), b64)
	sum, size := digestOf(wav)
	assert.Equal(t, map[string]any{"id": "a1", "expires_at": float64(9), "transcript": "hi", "sha256": sum, "size": size},
		responseAudio(t, pub.msgs[1].payload))
}

func TestWrapRedactsResponseAudioWithoutRawJSON(t *testing.T) {
	wav := []byte("RIFF model speech")
	b64 := base64.StdEncoding.EncodeToString(wav)
	resp := &openai.ChatCompletion{Choices: []openai.ChatCompletionChoice{{
		Message: openai.ChatCompletionMessage{Audio: openai.ChatCompletionAudio{ID: "a1", Data: b64}},
	}}}
	pub := &recordingPublisher{}

	_, err := openaicap.Wrap(&stubCompleter{resp: resp}, pub).New(t.Context(), openai.ChatCompletionNewParams{Model: "m"})

	require.NoError(t, err)
	require.Len(t, pub.msgs, 2)
	assert.NotContains(t, string(pub.msgs[1].payload), b64)
	sum, _ := digestOf(wav)
	assert.Equal(t, sum, responseAudio(t, pub.msgs[1].payload)["sha256"])
}

// responseAudio returns choices[0].message.audio of a published response.
func responseAudio(t *testing.T, payload []byte) map[string]any {
	t.Helper()
	res := decode[responseMsg](t, payload)
	return res.Response["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)["audio"].(map[string]any)
}

// errorServer answers every request with status and body.
func errorServer(t *testing.T, status int, contentType, body string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", contentType)
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestWrapRecordsAPIErrorBody(t *testing.T) {
	srv := errorServer(t, http.StatusBadRequest, "application/json",
		`{"error":{"message":"Missing reasoning_content field","type":"invalid_request_error","code":"invalid_request_error"}}`)
	client := openai.NewClient(option.WithBaseURL(srv.URL), option.WithAPIKey("k"), option.WithMaxRetries(0))
	pub := &recordingPublisher{}

	_, err := openaicap.Wrap(&client.Chat.Completions, pub).New(t.Context(), openai.ChatCompletionNewParams{Model: "m"})

	require.Error(t, err)
	require.Len(t, pub.msgs, 2)
	res := decode[responseMsg](t, pub.msgs[1].payload)
	apiErr, _ := res.Response["error"].(map[string]any)
	assert.Equal(t, "Missing reasoning_content field", apiErr["message"])
	var sdkErr *openai.Error
	require.ErrorAs(t, err, &sdkErr)
	body, readErr := io.ReadAll(sdkErr.Response.Body)
	require.NoError(t, readErr)
	assert.Contains(t, string(body), "Missing reasoning_content field", "body left readable for the caller")
}

func TestWrapRecordsNoBodyForNonAPIError(t *testing.T) {
	srv := errorServer(t, http.StatusOK, "application/json", "")
	srv.Close() // connection refused: no response at all
	client := openai.NewClient(option.WithBaseURL(srv.URL), option.WithAPIKey("k"), option.WithMaxRetries(0))
	pub := &recordingPublisher{}

	_, err := openaicap.Wrap(&client.Chat.Completions, pub).New(t.Context(), openai.ChatCompletionNewParams{Model: "m"})

	require.Error(t, err)
	require.Len(t, pub.msgs, 2)
	res := decode[responseMsg](t, pub.msgs[1].payload)
	assert.NotEmpty(t, res.Error)
	assert.Nil(t, res.Response)
}

func TestWrapRecordsNonJSONErrorBodyAsText(t *testing.T) {
	srv := errorServer(t, http.StatusBadGateway, "text/html", "<html>502 Bad Gateway</html>")
	client := openai.NewClient(option.WithBaseURL(srv.URL), option.WithAPIKey("k"), option.WithMaxRetries(0))
	pub := &recordingPublisher{}

	_, err := openaicap.Wrap(&client.Chat.Completions, pub).New(t.Context(), openai.ChatCompletionNewParams{Model: "m"})

	require.Error(t, err)
	require.Len(t, pub.msgs, 2, "llm.resp published")
	res := decode[struct {
		Response string `json:"response"`
		Error    string `json:"error"`
	}](t, pub.msgs[1].payload)
	assert.Equal(t, "<html>502 Bad Gateway</html>", res.Response)
}
