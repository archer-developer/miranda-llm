# miranda-llm — project notes for Claude Code

Shared LLM plumbing for a family of home-infra services — a Go library
module (no `cmd/`, no HTTP server, no MCP tools of its own) providing a
provider-agnostic chat interface, multi-provider fallback/escalation
routing, API-key rotation, request/response tracing, schema-constrained
structured output, and text embeddings, so this logic lives in one place
instead of being copy-pasted into every service that needs an LLM
integration.

## Conventions

Same as every service in this family (see
[miranda-service-skeleton](../miranda-service-skeleton)'s `CLAUDE.md`):
write explanatory comments (doc-comments on exported symbols, comments on
non-obvious logic and *why* a decision was made) — this is a small
home-infra codebase maintained intermittently, and future-you benefits more
from carried-forward reasoning than terse code. No Docker, no CI: `make
check` run locally before every commit is the actual quality gate. Module
path convention: `github.com/archer-developer/<repo-name>`.

Unlike the services built from the skeleton, this repo is a **library**,
not a deployable: no `cmd/`, no `config.Load`, no HTTP server, no
`scripts/deploy.sh`. Every constructor (`gemini.New`, `anthropic.New`,
`router.New`, ...) takes plain Go values — a consuming service owns
mapping its own YAML config into them.

## Package-by-package

- **root (`llm`)** — `Provider` (streaming `Chat`), `StructuredProvider`
  (single-shot schema-constrained `Structured`, optional — see below),
  `Tracer`, and the shared `Message`/`ChatRequest`/`StreamChunk`/`ToolDef`
  types every provider adapter speaks. No provider-specific or
  consumer-specific concept lives here.
- **`router`** — `Router.Chat` (streaming, with reliability fallback +
  opt-in per-provider escalation) and `Router.Structured` (single-shot,
  fallback-only, no escalation — see "Structured output" below for why
  these two differ). `EscalationConfig` lives here — it's this package's
  own concept.
- **`keyrotation`** — the generic "try N keys, cool down, retry" loop, plus
  `Banlist` (cross-request ban state) and two independent guards against a
  key that's overloaded rather than outright erroring: `FirstStepTimeout`
  (abort/retry before anything forwards, if the backend never sends a first
  byte) and `BanIfSlow` (post-hoc — ban a key whose call *did* complete but
  took too long end-to-end). All three providers (`gemini`, `anthropic`,
  `openaicompat`) rotate across `api_key_envs` and share this package;
  `anthropic`/`openaicompat` just only ever use their first configured key
  for `Structured` (that call has no streaming granularity to time-box the
  same way). Each provider's own `RotationConfig.MaxCallSeconds` is a third,
  harder guard `attempt()` applies directly (not through `Banlist`/`Run`):
  a hard ceiling on total attempt duration that cancels and rotates even
  after content has been forwarded — see each provider's `errMaxCallTimeout`
  doc comment for why that's an accepted exception to the
  forwarded-then-error rule the other two guards must obey.
- **`llmtrace`** — writes one framed block per provider call to an
  `io.Writer` (typically a log file the consuming service opens). A `nil
  *Logger` is a valid no-op, so tracing is fully optional. `ContextTracer`
  tees an extra, `ctx`-scoped tracer (`WithTracer`) alongside whatever
  `Default` tracer is installed once, globally, at startup — lets a caller
  scope something (e.g. `llmtrace/anomaly.Recorder`) to a single turn/request
  despite `Router`/`Provider` wiring being process-wide.
  - **`llmtrace/analyze`** — the reader/analyzer counterpart: parses
    `llmtrace`'s own block format back into `Block`s (`ParseAll`/
    `Accumulator`, whole-file or incremental), decodes Gemini/Anthropic
    request/response shapes into human-readable summaries, and groups blocks
    by conversation. Shared by both consuming services' own diagnostic CLIs
    (`medical-dev llm-trace`, `miranda llm-trace`) and Miranda's web UI
    backend, so none of them maintain their own copy of this parsing logic.
  - **`llmtrace/anomaly`** — per-turn anomaly detection built on `analyze`:
    `Recorder` (an `llm.Tracer` a caller attaches to one turn via
    `ContextTracer`/`WithTracer` above) accumulates that turn's blocks;
    `Detect` flags a slow call, a repeated tool call with identical
    arguments, a call to a nonexistent tool, malformed tool arguments, a tool
    execution error, or (via the caller-supplied `Outcome`, since the trace
    text alone can't disambiguate the two) hitting an iteration cap or a
    timeout. Both `internal/ask` (medical-card) and `internal/agent_loop`
    (Miranda) wire this in to route a flagged turn's blocks to its own file
    for manual review, rather than only being visible by chance in the
    middle of `llm.log`'s normal traffic — see each service's own `CLAUDE.md`
    for its "Reviewing `logs/anomalies/`" section.
- **`gemini`, `anthropic`, `openaicompat`** — one `Provider` implementation
  each. `gemini.ToolsConfig`/`gemini.RotationConfig` and
  `anthropic.ToolsConfig` are this package's own config types.
- **`claudecode`** — the headless Claude Code CLI (`claude -p`, stream-json
  in/out) as a backend, spending a claude.ai subscription login instead of
  API keys. Three pieces: `Process` (one CLI process + its wire protocol —
  ported from miranda's `internal/claudecode`, where the isolation flag set
  was proven against the real CLI; adds PDF/image attachments and
  `--json-schema`), `Provider` (`llm.Provider` + `llm.StructuredProvider` for
  one-shot calls: every `Chat`/`Structured` starts a fresh process and closes
  it once it has answered — no tool calling (`ErrToolsUnsupported`), no
  temperature, no streaming), and `TraceBuilder` (renders a multi-step,
  tool-calling `Turn` into Anthropic-shaped `llmtrace` blocks, one per model
  call, split by assistant message id). A caller that wants Claude Code to
  drive its own tools exposes them over a loopback MCP server and drives a
  `Process` itself — see miranda-medical-card's
  `docs/adr/010-claude-code-engine.md` and `internal/ask/claude_code_engine.go`.
  Tests run the package's own test binary as a fake CLI (`TestMain`).
- **`embedding`** — `Embedder` interface + `GeminiEmbedder` and
  `OpenAICompatEmbedder` (any `/v1/embeddings` server), and `Rotating`
  (one embedder per API key, rotated through `keyrotation`). Deliberately
  independent of the root `llm` package's chat types — an embedding call is
  a different shape (one text in, one vector out) with no conversation or
  tools.
- **`llmtest`** — `FakeProvider` (scriptable `Chat` + `Structured`),
  `ChatOnlyProvider` (implements `Provider` but deliberately not
  `StructuredProvider`, for testing fallback-skip behavior), and
  `FakeEmbedder`.

## Structured output

`llm.StructuredProvider` (optional — implemented by every provider package
here) and `router.Router.Structured` give single-shot,
schema-constrained JSON output, for services that need Extraction/Planner/
Summary-style calls rather than open-ended chat.

Each provider implements it differently, per what its own API actually
offers:
- **`gemini`**: native `GenerateContentConfig.ResponseMIMEType =
  "application/json"` + `ResponseJsonSchema` (a raw JSON Schema passthrough
  field — same pattern as `ParametersJsonSchema` on function
  declarations), one non-streaming `GenerateContent` call.
- **`openaicompat`**: native `response_format: json_schema` (OpenAI itself
  supports this; not every OpenAI-*compatible* backend does — an
  unsupported backend just returns its own error, wrapped and returned,
  with no local fallback).
- **`claudecode`**: the CLI's own `--json-schema` — it makes the model
  answer through a validated `StructuredOutput` tool call and returns the
  value as the result event's `structured_output`.
- **`anthropic`**: the Messages API has no native equivalent, so this
  forces the model to call a single synthetic tool whose input schema *is*
  `req.Schema`, via `ToolChoice`, then reads the tool call's `Input` back —
  the standard workaround for schema-constrained output on this API.

`router.Router.Structured` deliberately does **not** walk the escalation
chain `Chat` does: a one-shot structured call has no open conversation for
a model to reasonably self-assess as "too hard for me" mid-generation, and
escalating a structured task defeats the point of pinning it to a specific,
tested model/schema pairing. It does still do plain reliability fallback
(try the next configured provider on failure), and skips — rather than
hard-fails on — a provider that doesn't implement `StructuredProvider` at
all, so a mixed chain (e.g. a structured-capable primary with a chat-only
backup) still works for `Chat`.

## Embeddings

`embedding.Embedder` with `embedding.GeminiEmbedder` or
`embedding.OpenAICompatEmbedder` gives services embedding generation without
depending on the root `llm` package's chat types at all. The OpenAI-compatible
one requires an explicit base URL and ignores the SDK's `OPENAI_*` environment
defaults, so a config gap can't send private text or a key to the wrong place.

## Escalation is opt-in, not a required feature

`router.Router`'s tool-based escalation (a provider can be configured to
expose an `escalate_to_X` tool the model may call mid-conversation, and a
hard provider failure reroutes through the same mechanism) is useful for a
service running an open-ended agent loop, and almost certainly **not** what
a single-shot-call service wants for its own `Chat` calls (if it uses
`Chat` at all, rather than `Structured` for everything) — there's no open
conversation for a model to reasonably decide "hand this off to a smarter
model" mid-generation. This requires no code change to opt out: pass `nil`
(or an empty map) as `router.New`'s `escalations` argument, and every
provider falls back only via the plain reliability chain (try the next
configured provider if the current one's `Chat` call fails outright) — see
`router`'s package doc comment.

## Testing

```bash
make test    # go test ./... -race
```

- `testify` (`require`), matching every other service in this family.
- `keyrotation`, `llmtrace`, and `router` (including the `Structured` path)
  have full test coverage.
- `anthropic_test.go` covers the pure `toAnthropicTools`/`requiredFields`
  logic.
- `gemini_test.go` covers both the pure-function tests (`isRetryable`,
  `toLLMToolCall`, `toGeminiContents`, `buildTools`, `New`'s fail-fast
  paths) and an `httptest.Server`-backed end-to-end suite driving
  `Chat`/`pump`/`attempt` (key rotation, live streaming, thought-signature
  round-tripping) via the package's `apiBaseURL` override.
- No CI configured, matching this family — `make check` before every
  commit is the actual gate.

## Code quality

```bash
make fmt     # gofmt + goimports
make lint    # golangci-lint run ./...
make check   # fmt + lint + test
```

`.golangci.yml` uses the same deliberately minimal linter set as every
sibling service (`errcheck`, `govet`, `ineffassign`, `staticcheck`,
`unused`).

## Consuming this module

See `README.md` for wiring examples. Two operational details worth
repeating here:

- **Private module**: `GOPRIVATE=github.com/archer-developer/*` needs to be
  set wherever `go get`/`go mod tidy`/`go build` runs against this module,
  or the toolchain will try (and fail) to resolve it through the public
  module proxy and checksum database.
- **Local multi-repo development**: use a `go.work` file (see README), not
  a committed `replace` directive — a workspace file stays a personal/local
  override that can't accidentally ship and break the build for a fresh
  clone.

## What's deliberately not here

- **YAML config loading of any kind** — every constructor takes plain Go
  values; a consuming service owns its own config schema entirely. This
  module has no opinion on config file format, merge order, or defaults.
- **A network LLM-gateway service** — the whole point of this being a
  library instead of a microservice is to avoid the extra network hop,
  availability dependency, and deployment surface for a single-host
  home-infra setup. If a future service genuinely can't be Go (a rare case
  in this family), that's the point to revisit this decision, not before.
- **Vision/OCR as a distinct capability** — image input already flows
  through `llm.ContentPart`/`Message.Parts` as part of the normal chat
  interface (Gemini and Anthropic both consume it that way); there's no
  separate "OCR mode."