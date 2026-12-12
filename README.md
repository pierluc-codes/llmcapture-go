# llmcapture-go

Go implementation of llmcapture. The core is package `llmcapture`; each
provider has its own wrapper package: `genaicap` for Gemini, `openaicap` for
OpenAI Chat Completions and compatible APIs such as DeepSeek.

```sh
go get github.com/pierluc-codes/llmcapture-go
```

Wraps an LLM client so every call is published as two JSON messages, `llm.req`
before the call and `llm.resp` after it.

## Usage

```go
import (
	"github.com/pierluc-codes/llmcapture-go"
	"github.com/pierluc-codes/llmcapture-go/fspub"
	"github.com/pierluc-codes/llmcapture-go/genaicap"
	"google.golang.org/genai"
)

client, err := genai.NewClient(ctx, nil) // reads GEMINI_API_KEY
if err != nil {
	return err
}

// 1. A publisher: local files here, or jspub.New(js) for JetStream (below).
pub := fspub.New("/var/lib/my-service/llm")
defer pub.Close() // seals its open files into segments

// 2. Wrap the client once.
gen := genaicap.Wrap(client.Models, pub).WithAttr("service", "my-service")

// 3. Per call site: attrs to join on, and what a failed publish does.
r, err := gen.WithAttr("user_id", "u-42").
	WithPolicy(llmcapture.Policy{Request: llmcapture.Required}).
	Generate(ctx, "gemini-2.5-flash", genai.Text("Hello"), nil)
if errors.Is(err, llmcapture.ErrRequestNotPersisted) {
	return err // not captured, so not called: nothing billed, safe to retry
}
if err != nil {
	if r != nil {
		log.Printf("call %s failed", r.CallID) // the failure is on record under this id
	}
	return err
}
fmt.Println(r.CallID, r.Response.Text())
```

Code that takes a `*genai.Models`-shaped interface can keep calling
`gen.GenerateContent(ctx, model, contents, cfg)` instead of `Generate`.

### DeepSeek (OpenAI Chat Completions)

```go
import (
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/pierluc-codes/llmcapture-go"
	"github.com/pierluc-codes/llmcapture-go/fspub"
	"github.com/pierluc-codes/llmcapture-go/openaicap"
)

client := openai.NewClient(
	option.WithBaseURL("https://api.deepseek.com"),
	option.WithAPIKey(os.Getenv("DEEPSEEK_API_KEY")),
)

pub := fspub.New("/var/lib/my-service/llm")
defer pub.Close()

chat := openaicap.Wrap(&client.Chat.Completions, pub).
	WithAttr("service", "my-service").
	WithAttr("vendor", "deepseek") // provider is "openai" (the SDK), not the host

params := openai.ChatCompletionNewParams{
	Model:    "deepseek-flash",
	Messages: []openai.ChatCompletionMessageParamUnion{openai.UserMessage("Hello")},
}
// DeepSeek-only request fields: set them on params, not as per-call
// RequestOptions, or the capture misses them.
params.SetExtraFields(map[string]any{"thinking": map[string]any{"type": "enabled"}})

r, err := chat.WithAttr("user_id", "u-42").
	WithPolicy(llmcapture.Policy{Request: llmcapture.Required}).
	Complete(ctx, params)
// handle err as in the Gemini example
fmt.Println(r.CallID, r.Response.Choices[0].Message.Content)
```

`New` has openai-go's signature, so a `Capturer` drops in for
`*openai.ChatCompletionService`; `Complete` returns a `Result` like
`Generate`. Policies, attrs and options work the same in both packages.

To publish to NATS JetStream instead (a stream must bind `llm.>`):

```go
nc, err := nats.Connect(nats.DefaultURL)
if err != nil {
	return err
}
js, err := jetstream.New(nc)
if err != nil {
	return err
}
pub := jspub.New(js)
```

The publisher is anything with `Publish(ctx, kind, subject, msgID, payload)`:
`jspub` (NATS JetStream) and `fspub` (local files) ship with the module.
`kind` is `llmcapture.KindRequest` or `llmcapture.KindResponse`, so a sink can
store the two messages apart without parsing the subject; `jspub` and `fspub`
ignore it.

`GenerateContent` has genai's signature, so a `Capturer` drops in for
`*genai.Models`. `Generate` takes the same arguments and returns a `Result`:
the response, the `call_id`, and whether each message was persisted. Unlike the
usual Go convention, the `Result` comes back alongside an error whenever a
`call_id` was assigned, so a failed call can still be traced.

## Options

- `WithSubjects(request, response)`: where the two messages go (default
  `llm.req`, `llm.resp`).
- `WithBestEffortPublisher(pub)`: send `BestEffort` messages to `pub`
  instead, e.g. `fspub.New(dir, fspub.NoSync())`, which does not wait for
  fsync. `Required` messages still go to the publisher given to `Wrap`.
  `defer` its `Close()` as for the main publisher, or its last file stays
  unsealed until `Drain`.
- `WithBestEffortTimeout(d)`: how long a `BestEffort` publish may take (default
  500 ms, also used for `<= 0`). It is short because a slow publish delays the
  call even though it cannot fail it.

Attrs and write policy are set per call site on a copy of the generator:
`gen.WithAttr(key, value)` adds a key/value to both messages' `attrs` (e.g. ids
that join the call to your records), and
`gen.WithPolicy(llmcapture.Policy{Request: llmcapture.Required})` sets the
policy. Both leave `gen` unchanged and chain. Each message is `BestEffort`
(default) or `Required`:

- `BestEffort`: a failed publish is logged with `slog` and the call goes on.
- `Required` request: if it is not persisted, the LLM is not called and
  `GenerateContent` returns an error wrapping `ErrRequestNotPersisted`. Nothing
  was billed, so retrying is safe.
- `Required` response: if it is not persisted, the answer is withheld (`nil`
  plus an error wrapping `ErrResponseNotPersisted`, joined with the call's own
  error if any). The call was billed, so retrying pays again.

Both errors wrap `ErrNotPersisted`.

`Required` is only as strong as `Publish`: it must return nil only once the
message is stored. `jspub.New(js)` is a JetStream publisher that waits for the
PubAck and fails when no stream binds the subject; a core NATS publish returns
before anything is stored. `fspub.New(dir)` returns once the line is fsynced.

## Filesystem sink

`fspub.New(dir)` appends each message as one compact JSON line to its own
buffer file, `<dir>/<subject>/buffer/<random>.jsonl`, and fsyncs it before
returning. Each `Publisher` writes its own files, so any number of processes
can publish to the same dir without sharing a file.

After a minute, or on `pub.Close()`, a `Publisher` seals its file: it fsyncs
it and renames it to a segment, `<dir>/<subject>/<random>.jsonl`, and starts
a new file at its next publish. A segment never changes once it exists, so
upload or read every segment and delete what you took; there is no day or
other boundary to wait for. Partition downstream on `started_at` (`llm.req`)
or `finished_at` (`llm.resp`). Dedupe on `call_id`:

```sh
duckdb -c "SELECT DISTINCT ON (call_id) call_id, model FROM 'dir/llm.req/*.jsonl'"
```

`fspub.Drain(dir)` handles the files a `Publisher` leaves behind when it
crashes or a write fails. Run it from the upload job before it lists
segments (`pub.Drain()` does the same on the publisher's dir), or with the
CLI:

```sh
go install github.com/pierluc-codes/llmcapture-go/cmd/fspub-drain@latest
fspub-drain <dir>   # exits 1 on error
```

- A `Publisher` holds its file's `flock` until it seals it (the kernel drops
  it when the process dies). `Drain` takes only files nobody holds, without
  waiting, writes their lines to a new segment per subject, one per 256
  files so a large backlog stays under the open-file limit (none if there is
  nothing to keep), and removes them. `Drain` and `Publish` never wait on
  each other.
- A crash mid-append, or a failed write or fsync, can leave a torn line, and
  a crash can leave a line whose middle came back zeroed. Its publish never
  returned nil, so nothing acknowledged is lost. `Drain` drops every line
  that is not complete, valid JSON.
- `Drain` writes a segment under a hidden temp name, fsyncs it and renames it
  into place, so a power loss mid-`Drain` loses nothing. A crash after the
  segment is in place but before its files are removed makes the next run
  copy those lines again: dedupe on `call_id`.
- Several `Drain`s may run at once; each skips files another holds. `Drain`
  fails if `dir` does not exist, so a mistyped path in a cron job is an
  error, not a silent no-op. A `Publisher` creates `dir` only on its first
  publish, so create it at deploy time (`0700`, owned by the service user)
  or a scheduled `Drain` fails until the first LLM call. Symlinks are skipped. A subject or file that
  fails does not stop the others; their errors are joined.
- A seal that fails, on the timer, is logged with `slog`; the file is
  released and `Drain` moves its lines.
- `fspub.New(dir, fspub.NoSync())` skips the fsync on each publish: a line
  survives the process crashing but not the OS, and `Publish` takes
  microseconds instead of a disk flush. Use it for `BestEffort` messages
  only, through `WithBestEffortPublisher`. After a power loss, any line since
  the OS last flushed can be corrupt, not just the last one; `Drain` drops
  them. Sealing fsyncs the file all the same.
- A retried publish appends a second line: dedupe on `call_id`.
- Publishes from one `Publisher` are serialized. One waiting for another
  returns when its context ends; the one writing cannot be interrupted, so on
  a stalled disk it alone overruns its timeout.
- After a failed write or fsync, the `Publisher` releases the file unsealed,
  since its tail is unknown, and moves to a new one.
- `Publish` after `Close` fails.
- Subjects starting with `.` are rejected. Files are `0600` and dirs `0700`
  (they hold prompts), so publishers and `Drain` must run as the same user.

## Messages

Subjects below are the defaults. Both messages carry `call_id` (UUIDv7); join
on it. Message ids are `<call_id>.req` and `<call_id>.resp`, so JetStream
dedupes a retried publish without dropping one of the pair.

- `llm.req` (`genaicap.Request` or `openaicap.Request`): `call_id`,
  `started_at`, `provider`, `model`, `attrs`, then `contents` and `config`
  (Gemini) or `params`, the request body (OpenAI). Published before the call, so a call that never returns (hang,
  crash, OOM kill) still has a record: a request with no response.
- `llm.resp` (`llmcapture.Response`): `call_id`, `provider`, `model`, `attrs`,
  `duration_ns`, `finished_at`, `response`, `error`. Published for every call
  that returns, failed ones included. `provider`, `model` and `attrs` repeat
  the request's, so a response can be attributed even when its request was
  lost. `duration_ns` times the LLM call only, not the `llm.req` publish;
  `finished_at` is when that call returned (UTC).

`provider` is the SDK shape of the call (`gemini` or `openai`), so one stream
can hold several providers. It does not record the host: a DeepSeek call is
`openai`, so tag it with an attr such as `vendor`. `model` is the model the
caller asked for.

`contents`, `config` and `response` keep genai's JSON field names. Every byte
field becomes `{sha256, size}` (an `inlineData` blob becomes
`{mimeType, sha256, size}`), so raw bytes (inline media, voice samples, thought
signatures) are never published; the sha256 is of the raw bytes.
`config.httpOptions` (transport settings, which may carry auth headers) and
`response.sdkHttpResponse` (transport headers) are dropped.

OpenAI `params` is the marshaled `ChatCompletionNewParams`, fields set with
`SetExtraFields` included. Inline media is base64 there, so it is decoded and
replaced the same way: an `image_url.url` data URL and `file.file_data` become
`{mimeType, sha256, size}` (no `mimeType` for bare base64), and
`input_audio.data` becomes `{sha256, size}`. `response` is the raw response
body, so fields the typed struct drops survive (DeepSeek's
`reasoning_content`, `prompt_cache_hit_tokens`, `prompt_cache_miss_tokens`),
except that `choices[].message.audio.data` becomes `{sha256, size}`. A call the API rejected (an `openai.Error`, e.g. a 400) has the API's whole error body in `response`, redacted the same way (a body that is not JSON, such as a gateway's HTML 502, as a string), since the error's `Error()` gives only the status; an error with no HTTP response (a refused connection) has none.

Each `Required` publish has a 5 s timeout, each `BestEffort` one the
`WithBestEffortTimeout` value. `llm.req` honors the call's context; `llm.resp`
uses a context detached from it, so a canceled call is still recorded.

## Limits

- **Message size.** NATS rejects messages over its `max_payload` (1 MiB by
  default). A prompt or response that large after redaction (long text; byte
  fields are only a digest) fails to publish every time: under `Required` the
  call fails on every attempt, so retrying does not help. Raise `max_payload`
  or keep those calls `BestEffort`.
- **Timeouts are ambiguous.** A publish that times out may still have been
  stored. Under `Required` the call fails anyway: a stored request then has no
  response, and a stored response's answer is withheld.
- **OpenAI per-call `RequestOption`s are not captured.** Options passed to
  `New`/`Complete` (e.g. `option.WithJSONSet`) change the body after `params`
  is marshaled. Use `params.SetExtraFields` for extra fields.
- **fspub is Unix-only** (`syscall.Flock`; it builds only for Unix targets).

## Scope

- Gemini (`google.golang.org/genai`): `GenerateContent`.
- OpenAI (`github.com/openai/openai-go/v3`): `Chat.Completions.New`, against
  OpenAI or a compatible API such as DeepSeek.

Streaming (`GenerateContentStream`, `Chat.Completions.NewStreaming`), the
OpenAI Responses API and other providers are not captured.

With `jspub`, nothing is stored unless a JetStream stream binds the subjects.

## Development

```sh
go test -race ./...
```

## Deferred Work

### OpenAI Responses API
- **Where:** `openaicap/openaicap.go`
- **Simplified:** only Chat Completions is wrapped, since it is DeepSeek's documented OpenAI-format endpoint.
- **Failure scenario:** a caller using `client.Responses.New` gets no capture at all.
- **Path to solution:** a second wrapper over `ResponseService.New` in `openaicap`, publishing the raw body as for Chat Completions. DeepSeek's support for it is unverified (its docs sidebar links a Responses page we have not read).
- **Added:** 2026-12-11

### Streaming
- **Where:** `genaicap`, `openaicap`
- **Simplified:** only non-streaming calls are wrapped.
- **Failure scenario:** calls through `GenerateContentStream` or `Chat.Completions.NewStreaming` are not captured.
- **Path to solution:** wrap the stream, publish `llm.req` before it opens and `llm.resp` once it ends (accumulated chunks, or an error if the caller stops early).
- **Added:** 2026-12-11

### OpenAI per-call RequestOptions
- **Where:** `openaicap/openaicap.go` (`chatCall.RequestMessage`)
- **Simplified:** the request is published from `params.MarshalJSON()`; the `opts` passed to `New` are forwarded but not applied to the capture.
- **Failure scenario:** `chat.New(ctx, params, option.WithJSONSet("thinking", ...))` sends `thinking` to the API but `llm.req` lacks it.
- **Path to solution:** capture the final body with an `option.WithMiddleware` that reads the outgoing request, at the cost of publishing `llm.req` from inside the HTTP call.
- **Added:** 2026-12-11

### openaicap: one llm.resp can span several HTTP attempts
- **Where:** `openaicap/openaicap.go` (`chatCall.Do`); openai-go `internal/requestconfig/requestconfig.go:286` (`MaxRetries: 2`), `:416-419` (retried statuses)
- **Simplified:** the capture wraps the SDK call, so the SDK's own retries happen inside one captured call.
- **Failure scenario:** a 429 that succeeds on the third attempt is recorded as one successful call, and its `duration_ns` includes both backoff waits; the two 429s are not on record.
- **Path to solution:** either document `option.WithMaxRetries(0)` and let the caller retry around `Complete`, or capture at the HTTP layer (an `http.RoundTripper`, one message pair per attempt, an `attempt` attr to group them). Check whether `option.WithMiddleware` runs once per attempt, which would make middleware an alternative for SDK users.
- **Added:** 2026-12-12

### genaicap: API error details are text, not JSON
- **Where:** `genaicap/genaicap.go`; genai `api_client.go:599-603` (`APIError.Error()`)
- **Simplified:** a rejected Gemini call is recorded only through `error`, genai's formatted string, which already holds code, message, status and details. No `ErrorBody` was added since nothing is lost.
- **Failure scenario:** finding every call rejected with reason `API_KEY_INVALID` means matching text in `error` (`Details: [map[... reason:API_KEY_INVALID]]`) instead of querying a JSON field.
- **Path to solution:** implement `llmcapture.ErrorBodier` in genaicap: `errors.As(err, &genai.APIError{})` and publish its fields as `{"error": {code, message, status, details}}`. Rebuild it from the struct: genai reads the body and does not put it back (`api_client.go:576`).
- **Added:** 2026-12-12
