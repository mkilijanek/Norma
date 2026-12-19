# ADR 0001: Context engine contract and baseline inventory (NCE-001)

- Status: Proposed (contract only; no runtime change; the owner accepts it by merging)
- Issue: mkilijanek/Norma#99 (NCE-001). Follow-ups: #100–#109 (NCE-002 … NCE-011).
- Source inspected: `origin/main` at `1c0238e9da0e925313961e8b589138bc31dd8d3c`
- Related: mkilijanek/ARTEX#562

## Context

The NCE series adds an optional context engine: stable request segmentation,
provider capability discovery, backend checkpoints, a bounded per-session
cache, reuse telemetry and, later, an optional native GGML backend. Before any
of that lands, this ADR records what exists today, which contracts the series
must keep, and a reproducible baseline that later PRs must not regress while
their features are off.

### Inventory at the inspected SHA

**Provider boundary (`llm/provider.go`, `llm/types.go`).**

- `llm.Provider` has exactly two methods: `Stream(ctx, CompletionRequest)
  iter.Seq2[StreamEvent, error]` and `Complete(ctx, CompletionRequest)
  (Message, string, Usage, error)`. Hosts implement it for private backends
  (`examples/custom-llm`).
- `llm.NewProvider(Config)` builds three adapters, selected by `Config.Format`:
  `anthropic` (Messages API), `openai` (Chat Completions; also the path for
  every OpenAI-compatible gateway: DeepSeek, Gemini's compatibility endpoint,
  local servers), and `openai-responses` (Responses API, `store:false`, full
  history each call, no `previous_response_id`).
- `CompletionRequest` is provider-neutral: `System []string`,
  `DynamicBoundary`, `CacheBreakpoints []int`, `Messages`, `Tools`,
  `MaxTokens`, `Temperature`, `Stop`, `Thinking`. `DynamicBoundary` and
  `CacheBreakpoints` are cache hints; only the Anthropic adapter acts on them,
  and only on the system prompt.
- `Usage` has four additive billing counters (`InputTokens` = total input
  including cached, `CacheReadTokens` and `CacheWriteTokens` = cached subsets,
  `OutputTokens`) plus `ContextTokens`, a non-additive footprint that no
  built-in adapter sets. It exists for host retry adapters. `Usage.Add` sums;
  `Usage.MergeEcho` deduplicates Anthropic's echoed input side.
- Retry: `doStream` retries only before the stream is established. The
  OpenAI adapter additionally re-sends the whole prompt on an empty completion
  (`EmptyResponseRetries`). That retry re-sends the full prefix, which matters
  for any future reuse accounting.

**Harness loop (`harness/query.go`).**

- `Query(ctx, QueryInput, QueryDeps)` owns the turn loop. Every model request
  is built in one place, `loop.streamAndExecute`: `requestMessages()` (a
  `ContextView` if the compactor implements it, otherwise
  `llm.MessagesForAPI`), then `SystemReminder` prepended as a fresh user
  message, then `CompletionRequest{System, DynamicBoundary, CacheBreakpoints
  (copied), Messages, Tools (deferred/settlement-filtered), MaxTokens,
  Temperature}`. `Stop` and `Thinking` are never set by the loop.
- `QueryDeps.CallModel` / `CallModelSync` are the injectable model boundaries
  used by every scripted test. They default to `Provider.Stream` /
  `Provider.Complete`.
- Tool pairing: tool_use blocks are executed while the stream arrives. Their
  results are appended as one user message in tool_use order. Synthetic
  results are created on denial or abort. On the default request path, the
  pairing guarantee from #12 is enforced on the read side by
  `llm.PairToolBlocks` (inside `MessagesForAPI`). `llm.NormalizeToolExchanges`
  is applied only by the noa projection (`noaadapter/project.go`).
- The compaction gate's `lastInputTokens` is the previous turn's input+output,
  or `ContextTokens` when a provider reports it.

**Compaction (`compaction/compaction.go`, `compaction/summarizer.go`,
`noaadapter`).**

- `harness.Compactor` (`Pre`, `Reactive`, `IsOverflow`) is the only context
  manager hook. Compaction is non-destructive. Boundary markers stay in
  history, and `MessagesForAPI` slices after the last one.
- `harness.ContextView` is the optional, pure, per-request projection.
  `noaadapter.Compactor` implements it. `View` must not write back to history,
  because the identity of the history's messages must stay stable.
- The built-in summarizer (`ProviderSummarizer`) calls the same `Provider`
  with `Thinking:"disabled"`.
- Overflow detection (`compaction.IsOverflow`) matches error strings.

**Entry points.**

- `agentcore.Session` builds `QueryInput` in a single place (the `harness.Query`
  call in `agentcore/agentcore.go`). It holds exactly one context manager:
  `Options.Compactor` takes precedence over `Options.Compaction`.
- `subagent` builds its own `QueryInput` and calls `harness.Query` with
  default deps.
- `transcript` persists the raw history (`Recorder`), and boundaries are
  re-recorded so that resume works (see #98).

## Decision

### 1. Shape: an optional, pure-Go engine layered behind existing seams

The context engine is a Go package with no cgo and no new third-party
dependency. It is opt-in per session. When it is not configured, every request
byte, usage number and tool pairing stays identical to the baseline below.

It plugs in only through seams that already exist:

| Concern | Seam it uses | Rule |
|---|---|---|
| Request projection / segmentation (NCE-002) | Wraps or follows `loop.requestMessages()` and the `CompletionRequest` built in `streamAndExecute` | Segments the request after all provider-neutral transformations (boundary slice, pairing, SystemReminder, tool filtering). It never replaces the `Compactor`. A `ContextView` keeps its purity contract. |
| Provider capabilities and checkpoints (NCE-003) | New optional interfaces in `llm`, discovered by type assertion on the `Provider` value | `llm.Provider` keeps its two methods unchanged. A provider that does not implement the interface reports "unsupported", and the caller takes the current path. |
| Cache (NCE-004) | Owned by the engine instance, which is scoped to one session | No package-level state. Released on session close or revocation. |
| Telemetry (NCE-005) | Additive fields or events next to `llm.Usage` and `KindUsage` | The four billing counters keep their current meaning. A new figure is never folded into them. |
| Native backend (NCE-006+) | A separate `llm.Provider` implementation that also implements the optional interfaces | Lives outside the default build (see 5). |

### 2. Ownership and authority

- **The transcript is authoritative.** The message history (`loop.messages`,
  persisted by `Recorder` / `transcript`) is the source of truth. Segments,
  cached prefixes and backend checkpoints are derived and disposable. Losing
  any of them may cost latency, never correctness. Resume (#98) rebuilds from
  the transcript alone.
- **Physical reuse requires exact identity.** A prefix may be reused only when
  the provider-relevant bytes and tokens are identical: model or revision,
  tokenizer, chat template, adapter or format, the system segments up to the
  reuse point, the tool schemas, and every message up to the reuse point.
  Semantic anchors (for example noa summaries) are hints for where to cut,
  never proof of equality.
- **Tool groups are atomic.** A segment boundary never splits a tool_use from
  its tool_result, and a compaction boundary is always a segment boundary. The
  baseline's pairing section is the regression oracle for this.
- **Checkpoints are owned by the backend.** A checkpoint handle is opaque and
  belongs to the backend that issued it. The handle carries the identity tuple
  above and is invalid under any other tuple. Create, restore, fork and
  release are the whole lifecycle. Unsupported, stale, cancelled or failed
  operations fall back to sending the full request and never re-execute a
  tool.
- **No authorization is cached.** Permission decisions, hook outcomes and tool
  results are never served from a context cache. Cache keys bind tenant, task,
  session and policy/schema revision, and nothing sensitive is shared across
  tasks. Persisting the cache needs its own threat review and is off by
  default.

### 3. Capability model (contract for NCE-003 / NCE-005)

Capabilities are reported per provider instance as tri-state values: `yes`,
`no` or `unknown`. A capability is never inferred from a base URL. A
capability is `yes` only when the wire protocol actually exposes it and the
adapter parses it. `unknown` stays `unknown`. Telemetry must keep three things
apart: provider-reported counters (for example cache read and write), local
estimates (for example `compaction.EstimateTokens`), and timing (prefill or
TTFT and decode), which is measured, not billed.

### 4. Compatibility matrix (current behaviour at the inspected SHA)

"Adapter" means the built-in `llm.NewProvider` format. Local and self-hosted
servers (Ollama, vLLM, llama.cpp server) are reachable today only through
`FormatOpenAI`. Their columns describe what Norma does with them, not what the
server could support. Anything not verified against the adapter code is marked
`unknown`.

| Capability | `anthropic` | `openai` (Chat Completions) | `openai-responses` | OpenAI-compatible local server (Ollama / vLLM / llama.cpp) via `openai` | Host `llm.Provider` |
|---|---|---|---|---|---|
| Streaming (`Stream`) | yes (SSE) | yes (SSE, `stream_options.include_usage`) | yes (named SSE events) | yes, if the server streams | host-defined |
| Atomic (`Complete`) | yes | yes | yes | yes | host-defined |
| System prompt on the wire | `system[]` text blocks | one `role:system` message (segments joined with blank lines) | `instructions` string | as `openai` | host-defined |
| `DynamicBoundary` / `CacheBreakpoints` | yes. `cache_control:ephemeral` on system blocks only, at most 4 endpoints. No message-level or tool-level breakpoints | ignored | ignored | ignored | receives the fields |
| Prompt-cache read counter | yes (`cache_read_input_tokens` → `CacheReadTokens`) | yes (`prompt_tokens_details.cached_tokens`) | yes (`input_tokens_details.cached_tokens`) | unknown (only if the server emits the OpenAI field) | host-defined |
| Prompt-cache write counter | yes (`cache_creation_input_tokens` → `CacheWriteTokens`) | no (always 0) | no (always 0) | no | host-defined |
| `InputTokens` semantics | total input = uncached + cache read + cache write | `prompt_tokens` (total) | `input_tokens` (total) | as reported by the server | host-defined |
| Usage echo handling | `MergeEcho` (message_start and message_delta both echo input) | last usage chunk of the final attempt | `response.completed` usage | as `openai` | host-defined |
| `Usage.ContextTokens` | not set | not set | not set | not set | optional (retry adapters) |
| Tool result `is_error` on the wire | yes (`is_error`) | no (`role:tool` text only; the flag is dropped) | no (`function_call_output` text only) | no | host-defined |
| Parallel tool calls | yes | yes (indexed `tool_calls`) | yes | server-dependent | host-defined |
| Adjacent same-role merge | yes (`mergeAdjacentSameRole`) | no (separate messages) | no (separate input items) | no | host-defined |
| Thinking replay | thinking or redacted_thinking with signature, only when thinking is enabled | `reasoning_content` echoed when in thinking mode | dropped | as `openai` | host-defined |
| Provider-scoped opaque state | thinking signatures, redacted data | Gemini `thought_signature` on tool calls | none (`store:false`) | none | host-defined |
| Server-side conversation state | no | no | no (`store:false`) | no | host-defined |
| Checkpoint create/restore/fork | no | no | no | no (not exposed by the adapter; server KV reuse, if any, is opaque) | optional `llm.Checkpointer`, reported via `llm.CapabilityReporter` (`llm.CapabilitiesOf`); used by the harness through `segment.Checkpoints`, bounded per session by `segment.Cache` (NCE-004) |
| Tokenizer or template identity | no | no | no | no | optional `llm.IdentityReporter` (`llm.ModelIdentity`, `llm.IdentityOf`) |
| Retry re-sends full prefix | pre-stream only | pre-stream, plus empty-response retry | pre-stream only | as `openai` | host-defined |

**Addendum (NCE-005, #103).** The matrix above stays as inspected. The
built-in adapters now report it through `llm.CapabilityReporter`
(`llm/adapter_capabilities.go`, pinned by `TestBuiltinCapabilityMatrix`):

- `Checkpoints`, `CheckpointFork` and `ContextTokens` are `no` everywhere.
- `CacheBreakpoints` is `yes` only for `anthropic`.
- `CacheWriteTokens` is `yes` only for `anthropic`.
- `CacheReadTokens`:
  - `yes` for `anthropic` and `openai-responses`. Their usage objects define
    the counter as a field, and the adapter parses it.
  - `unknown` for `openai`. The matrix above says **yes** for the read counter
    on this format; NCE-005 deliberately downgrades it. `prompt_tokens_details`
    is an optional part of the Chat Completions usage object, so the adapter
    cannot tell "0 hits" from "not reported".

A compatible server or emulation on any format may still omit a field its
format defines. `TestCapabilitiesUnknownByDefault` now checks only providers
without a report. Built-ins are pinned by the matrix test instead.

The opt-in `llm.Config.Telemetry` sink (`llm.CallTelemetry`) tells the two cases
apart per call with `CacheReadReported` / `CacheWriteReported`: was the key
present? The sink also records the following, kept apart from the provider
counters in `Usage`:

- Client-observed timing:
  - time to headers
  - time to first content event
  - generation
  - consumer time, meaning time the pull-iterator consumer held the stream,
    which is subtracted from the two figures before it
  - wall-clock duration
- Attempts and empty-response retries.
- The last HTTP status.
- A closed outcome.

Server-side prefill and decode times are not part of these three formats. The
one exception is llama.cpp's `llama-server`, which adds a `timings` object to
its OpenAI-compatible responses. When it is present the OpenAI adapter records
it as `CallTelemetry.ServerTimings`, labelled server-reported. Everywhere else
these times stay unknown. The other gaps listed under Consequences are
unchanged.

### 5. Native backend stays out of the default build

The NCE-006 and later native work (GGML / llama.cpp) lives behind an
isolation boundary chosen by the NCE-006 ADR: either a separate Go module or a
build-tagged package that the default `go build ./...` never compiles, or an
out-of-process service reached through an `llm.Provider` adapter. With the
default build tags, the main module's `go.mod` requirements, the dependency
graph, cgo-freedom and the consumer-parity check (#61) do not change. Model
files are never downloaded implicitly and are loaded only from explicit,
validated paths.

### 6. Opt-in and acceptance

Every NCE feature is off by default and stays off until NCE-011 measures it
and the owner accepts it. "Off" means the baseline below is byte-identical.

**Addendum (NCE-011, #109, partial).** `eval/ctxbench` is the measurement
and gate harness, but it records no measurements yet:

- It runs scripted 10/50/100-round workloads over 4k/16k/32k-token-scale
  contexts in five cases: cold, warm, edited, compacted and branched.
- Each workload runs under the all-off baseline and under a candidate
  configuration, for repeated samples with p50/p95.
- Every metric is tagged `measured`, `provider_reported`, `estimated` or
  `unknown`. An unknown metric is `null`, never `0`.
- Release gates, deterministic in CI:
  - compatible manifests;
  - an all-off baseline;
  - per-request SHA-256 identity;
  - identical tool_use/tool_result pairing;
  - identical tool runs, permission checks and approvals;
  - identical terminal state;
  - metric provenance.
- Live runs need explicit opt-in through `NORMA_CTXBENCH_*` and are skipped
  in CI.

Acceptance still needs measured prefill, TTFT, decode, memory, cache hits and
cost on real hardware and models, plus the owner's decision. Until then every
feature stays off.

## Baseline (reproducible)

`harness/nce_baseline_test.go` (`TestNCEBaseline`) and the golden file
`harness/testdata/nce_baseline.golden.json` pin the current behaviour for
one fixed, offline, scripted session. The session has:

- a history with a compaction boundary whose cut left an orphan tool_result
  (dropped by `PairToolBlocks`);
- a three-segment system prompt with `DynamicBoundary:2` and
  `CacheBreakpoints:[1]`, and a `SystemReminder`;
- turn 1: text plus two parallel read-only tool calls; turn 2: one call whose
  tool returns `IsError`; turn 3: a final text answer;
- two deterministic test-only tools (no filesystem, clock or process), with
  scripted usage that includes cache read and write.

The golden file records:

1. `neutral.requests`: each `llm.CompletionRequest` the loop built, as JSON.
   It is captured on the scripted `QueryDeps.CallModel` path. The test also
   asserts that each built-in adapter's `Stream` received byte-identical
   neutral requests, so the request does not depend on the provider.
2. `neutral.pairing`: per request, every tool_use with the index of its
   tool_result message and its `is_error` flag. It is also checked
   structurally: no orphan, no duplicate, and each result sits in the next
   message.
3. `neutral.turn_usage` / `neutral.terminal`: per-turn usage as attributed by
   the `Recorder`, plus the terminal reason, turns, text and usage.
4. `wire.<format>`: for `anthropic`, `openai` and `openai-responses`, each
   HTTP request's path, byte length, SHA-256 of the exact body and the body
   itself. Each turn's usage was scripted in that format's own shape, so the
   recorded usage shows the normalization gaps in the matrix (for example,
   cache write is 0 on the OpenAI formats).

Run it with `go test ./harness -run TestNCEBaseline`. After a deliberate,
reviewed change to the default request shape, regenerate the golden file with
`NORMA_UPDATE_GOLDEN=1 go test ./harness -run TestNCEBaseline` and explain the
diff in the PR. A golden diff in a PR whose feature is supposed to be off is a
regression.

Not covered yet (later issues should extend the baseline, not replace it):
the non-streaming (`Complete`) wire bodies, thinking-enabled requests, the
built-in compaction summarizer request, and noa `ContextView` projections.

## Consequences

- No public API is added or changed by this ADR. The baseline is test-only
  code.
- NCE-002 through NCE-005 must show an unchanged golden file with their
  features off, and must add their own opt-in cases alongside it.
- Adding a method to `llm.Provider` is ruled out. Capability growth goes
  through optional interfaces only.
- Known gaps recorded for later decisions, not changed here:
  - `is_error` is lost on the OpenAI wire formats.
  - Anthropic breakpoints cover the system prompt only.
  - No adapter reports `ContextTokens`.
  - Overflow detection matches error strings.

## Follow-up map

| Issue | Builds on this ADR by |
|---|---|
| NCE-002 (#100) | Segmenting the request at the `streamAndExecute` build point, using the tool-group and boundary rules in 2 |
| NCE-003 (#101) | Optional capability and checkpoint interfaces with the tri-state semantics in 3, and the identity tuple in 2 |
| NCE-004 (#102) | A session-scoped bounded cache under the ownership rules in 2 |
| NCE-005 (#103) | Filling in the matrix in 4 from verified wire behaviour, plus telemetry that keeps the categories in 3 apart |
| NCE-006 – NCE-010 (#104–#108) | A native backend behind the isolation boundary in 5 |
| NCE-011 (#109) | Benchmarks and release gates that include this baseline as the correctness oracle |
