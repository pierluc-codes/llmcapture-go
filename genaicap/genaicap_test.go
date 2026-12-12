package genaicap_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/genai"

	"github.com/pierluc-codes/llmcapture-go"
	"github.com/pierluc-codes/llmcapture-go/genaicap"
)

var _ genaicap.Generator = (*genai.Models)(nil)

type stubGenerator struct {
	resp   *genai.GenerateContentResponse
	err    error
	called bool
}

func (s *stubGenerator) GenerateContent(ctx context.Context, model string, contents []*genai.Content, cfg *genai.GenerateContentConfig) (*genai.GenerateContentResponse, error) {
	s.called = true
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
	Provider string            `json:"provider"`
	Model    string            `json:"model"`
	Attrs    map[string]string `json:"attrs"`
	Contents []map[string]any  `json:"contents"`
	Config   map[string]any    `json:"config"`
}

type responseMsg struct {
	Provider string         `json:"provider"`
	Response map[string]any `json:"response"`
}

func decode[T any](t *testing.T, payload []byte) T {
	t.Helper()
	var v T
	require.NoError(t, json.Unmarshal(payload, &v))
	return v
}

func digestOf(b []byte) map[string]any {
	sum := sha256.Sum256(b)
	return map[string]any{"sha256": hex.EncodeToString(sum[:]), "size": float64(len(b))}
}

func TestWrapPublishesGeminiRequestAndResponse(t *testing.T) {
	resp := &genai.GenerateContentResponse{
		ModelVersion: "gemini-x-001",
		Candidates:   []*genai.Candidate{{Content: genai.NewContentFromText(`{"title":"T"}`, genai.RoleModel)}},
		UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount: 10, CandidatesTokenCount: 3, TotalTokenCount: 13,
		},
		SDKHTTPResponse: &genai.HTTPResponse{Headers: map[string][]string{"X-Debug": {"1"}}},
	}
	pub := &recordingPublisher{}
	gen := genaicap.Wrap(&stubGenerator{resp: resp}, pub).WithAttr("service", "svc")
	cfg := &genai.GenerateContentConfig{
		SystemInstruction: genai.NewContentFromText("be brief", genai.RoleUser),
		Temperature:       genai.Ptr[float32](0),
	}

	got, err := gen.GenerateContent(t.Context(), "gemini-x", []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)}, cfg)

	require.NoError(t, err)
	assert.Same(t, resp, got)
	require.Len(t, pub.msgs, 2)
	req := decode[requestMsg](t, pub.msgs[0].payload)
	assert.Equal(t, "gemini", req.Provider)
	assert.Equal(t, "gemini-x", req.Model)
	assert.Equal(t, map[string]string{"service": "svc"}, req.Attrs)
	assert.Equal(t, "hi", req.Contents[0]["parts"].([]any)[0].(map[string]any)["text"])
	assert.Equal(t, "be brief", req.Config["systemInstruction"].(map[string]any)["parts"].([]any)[0].(map[string]any)["text"])
	res := decode[responseMsg](t, pub.msgs[1].payload)
	assert.Equal(t, "gemini", res.Provider)
	assert.Equal(t, "gemini-x-001", res.Response["modelVersion"])
	assert.EqualValues(t, 13, res.Response["usageMetadata"].(map[string]any)["totalTokenCount"])
	assert.NotContains(t, res.Response, "sdkHttpResponse")
}

func TestWrapReplacesInlineDataWithDigest(t *testing.T) {
	pdf := []byte("%PDF-1.7 not really")
	pub := &recordingPublisher{}
	gen := genaicap.Wrap(&stubGenerator{resp: &genai.GenerateContentResponse{}}, pub)
	contents := []*genai.Content{genai.NewContentFromParts([]*genai.Part{genai.NewPartFromBytes(pdf, "application/pdf")}, genai.RoleUser)}

	_, err := gen.GenerateContent(t.Context(), "m", contents, nil)

	require.NoError(t, err)
	assert.Equal(t, pdf, contents[0].Parts[0].InlineData.Data, "caller's contents must not be modified")
	inline := decode[requestMsg](t, pub.msgs[0].payload).Contents[0]["parts"].([]any)[0].(map[string]any)["inlineData"]
	assert.Equal(t, map[string]any{"mimeType": "application/pdf", "sha256": digestOf(pdf)["sha256"], "size": float64(len(pdf))}, inline)
}

func TestWrapRedactsEveryByteField(t *testing.T) {
	sample, consent, img, fnImg := []byte("voice sample"), []byte("consent"), []byte("png bytes"), []byte("fn png")
	pub := &recordingPublisher{}
	resp := &genai.GenerateContentResponse{Candidates: []*genai.Candidate{{
		Content: genai.NewContentFromParts([]*genai.Part{genai.NewPartFromBytes(img, "image/png")}, genai.RoleModel),
	}}}
	gen := genaicap.Wrap(&stubGenerator{resp: resp}, pub)
	cfg := &genai.GenerateContentConfig{SpeechConfig: &genai.SpeechConfig{VoiceConfig: &genai.VoiceConfig{
		ReplicatedVoiceConfig: &genai.ReplicatedVoiceConfig{MIMEType: "audio/wav", VoiceSampleAudio: sample, ConsentAudio: consent},
	}}}
	contents := []*genai.Content{genai.NewContentFromParts([]*genai.Part{{FunctionResponse: &genai.FunctionResponse{
		Name:  "f",
		Parts: []*genai.FunctionResponsePart{genai.NewFunctionResponsePartFromBytes(fnImg, "image/png")},
	}}}, genai.RoleUser)}

	_, err := gen.GenerateContent(t.Context(), "m", contents, cfg)

	require.NoError(t, err)
	assert.Equal(t, sample, cfg.SpeechConfig.VoiceConfig.ReplicatedVoiceConfig.VoiceSampleAudio, "caller's config must not be modified")
	assert.Equal(t, img, resp.Candidates[0].Content.Parts[0].InlineData.Data, "caller's response must not be modified")
	req := decode[requestMsg](t, pub.msgs[0].payload)
	voice := req.Config["speechConfig"].(map[string]any)["voiceConfig"].(map[string]any)["replicatedVoiceConfig"].(map[string]any)
	assert.Equal(t, map[string]any{"mimeType": "audio/wav", "voiceSampleAudio": digestOf(sample), "consentAudio": digestOf(consent)}, voice)
	fn := req.Contents[0]["parts"].([]any)[0].(map[string]any)["functionResponse"].(map[string]any)
	assert.Equal(t, map[string]any{"mimeType": "image/png", "sha256": digestOf(fnImg)["sha256"], "size": float64(len(fnImg))},
		fn["parts"].([]any)[0].(map[string]any)["inlineData"])
	out := decode[responseMsg](t, pub.msgs[1].payload).Response["candidates"].([]any)[0].(map[string]any)["content"].(map[string]any)
	assert.Equal(t, map[string]any{"mimeType": "image/png", "sha256": digestOf(img)["sha256"], "size": float64(len(img))},
		out["parts"].([]any)[0].(map[string]any)["inlineData"])
}

func TestWrapOmitsEmptyThoughtSignature(t *testing.T) {
	pub := &recordingPublisher{}
	gen := genaicap.Wrap(&stubGenerator{resp: &genai.GenerateContentResponse{}}, pub)
	contents := []*genai.Content{{Parts: []*genai.Part{{Text: "x", ThoughtSignature: []byte{}}}}}

	_, err := gen.GenerateContent(t.Context(), "m", contents, nil)

	require.NoError(t, err)
	assert.Equal(t, map[string]any{"text": "x"}, decode[requestMsg](t, pub.msgs[0].payload).Contents[0]["parts"].([]any)[0])
}

func TestWrapDropsHTTPOptionsFromConfig(t *testing.T) {
	pub := &recordingPublisher{}
	gen := genaicap.Wrap(&stubGenerator{resp: &genai.GenerateContentResponse{}}, pub)
	cfg := &genai.GenerateContentConfig{
		Temperature: genai.Ptr[float32](0),
		HTTPOptions: &genai.HTTPOptions{Headers: http.Header{"Authorization": {"Bearer secret"}}},
	}

	_, err := gen.GenerateContent(t.Context(), "m", nil, cfg)

	require.NoError(t, err)
	assert.NotContains(t, string(pub.msgs[0].payload), "secret")
	assert.NotContains(t, decode[requestMsg](t, pub.msgs[0].payload).Config, "httpOptions")
	assert.NotNil(t, cfg.HTTPOptions, "caller's config must not be modified")
}

func TestWrapRejectsCyclicConfig(t *testing.T) {
	schema := map[string]any{}
	schema["self"] = schema
	stub := &stubGenerator{resp: &genai.GenerateContentResponse{}}
	gen := genaicap.Wrap(stub, &recordingPublisher{}).WithPolicy(llmcapture.Policy{Request: llmcapture.Required})

	_, err := gen.GenerateContent(t.Context(), "m", nil, &genai.GenerateContentConfig{ResponseJsonSchema: schema})

	require.ErrorIs(t, err, llmcapture.ErrRequestNotPersisted)
	assert.ErrorContains(t, err, "cycle")
	assert.False(t, stub.called)
}

func TestGenerateContentWithholdsAnswerWhenRequiredResponseFails(t *testing.T) {
	pub := &recordingPublisher{failing: llmcapture.SubjectResponse}
	gen := genaicap.Wrap(&stubGenerator{resp: &genai.GenerateContentResponse{ModelVersion: "v"}}, pub).
		WithPolicy(llmcapture.Policy{Response: llmcapture.Required})

	got, err := gen.GenerateContent(t.Context(), "m", nil, nil)

	assert.Nil(t, got)
	require.ErrorIs(t, err, llmcapture.ErrResponseNotPersisted)
}

func TestGenerateReturnsCallID(t *testing.T) {
	resp := &genai.GenerateContentResponse{ModelVersion: "v"}
	pub := &recordingPublisher{}

	r, err := genaicap.Wrap(&stubGenerator{resp: resp}, pub).Generate(t.Context(), "m", nil, nil)

	require.NoError(t, err)
	assert.Same(t, resp, r.Response)
	var req struct {
		CallID string `json:"call_id"`
	}
	require.NoError(t, json.Unmarshal(pub.msgs[0].payload, &req))
	assert.Equal(t, req.CallID, r.CallID)
	assert.True(t, r.RequestPersisted)
	assert.True(t, r.ResponsePersisted)
}

func TestWithAttrAndWithPolicyLeaveOriginalUnchanged(t *testing.T) {
	pub := &recordingPublisher{failing: llmcapture.SubjectResponse}
	base := genaicap.Wrap(&stubGenerator{resp: &genai.GenerateContentResponse{}}, pub)

	_, strictErr := base.WithAttr("job_id", "a").WithPolicy(llmcapture.Policy{Response: llmcapture.Required}).
		GenerateContent(t.Context(), "m", nil, nil)
	_, err := base.GenerateContent(t.Context(), "m", nil, nil)

	require.ErrorIs(t, strictErr, llmcapture.ErrNotPersisted)
	require.NoError(t, err)
	require.Len(t, pub.msgs, 4)
	assert.Equal(t, map[string]string{"job_id": "a"}, decode[requestMsg](t, pub.msgs[0].payload).Attrs)
	assert.Nil(t, decode[requestMsg](t, pub.msgs[2].payload).Attrs)
}
