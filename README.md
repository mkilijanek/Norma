# Norma

A general-purpose **Agent Harness SDK in Go**. Norma is the engine that turns a language model into an autonomous agent: a streaming tool-use loop that lets a model read, run, and reason its way through a task while you keep control of the prompt, the tools, and the safety boundary.

You point it at any model (via the **Anthropic** *or* **OpenAI** wire format), drive it with a **host-controlled system prompt**, and extend it with your own tools, permission policy, hooks, and subagents. It ships as a focused, near-dependency-free library — the loop, scheduler, and safety boundary are provider- and scenario-agnostic: they don't know whether they're driving a coding agent, a security auditor, or a customer-support bot.

**What you get out of the box:** dual-format streaming, a fail-closed tool system with the standard file/shell toolset, a four-stage permission pipeline, automatic context-window management, lifecycle hooks, subagents, MCP, plan mode, long-term memory, a skill system, background tasks, and multi-agent coordination — all behind one stateful `Session`.

Module path: `github.com/mkilijanek/Norma` · Go 1.26.12 or newer (the version in `go.mod`; the code uses `iter`).

> **Module path.** From v0.9.0 this fork's module path is its own, `github.com/mkilijanek/Norma`, so `go get github.com/mkilijanek/Norma@v0.9.0` works. Earlier releases declared the upstream path `github.com/Autumn-27/norma` and were consumed through `replace github.com/Autumn-27/norma => github.com/mkilijanek/Norma <version>`. To migrate: change the import paths in your code and the `require` line to `github.com/mkilijanek/Norma`, and drop the `replace`. Upstream changes now merge with a path rewrite (`sed 's#github.com/Autumn-27/norma#github.com/mkilijanek/Norma#g'`) instead of verbatim.

## Packages

| Package | Responsibility |
|---|---|
| `llm` | Vendor-neutral message model (`Message`/`ContentBlock`/`StreamEvent`) + `Provider` interface. `NewProvider(Config{Format})` builds an **Anthropic** or **OpenAI** adapter; both stream and support tool calls, normalized to one event type. |
| `llm/llamaserver` | Opt-in, experimental (NCE-006) `llm.Provider` for an external, host-managed llama.cpp `llama-server`, with honest capability and identity reports and slot-file checkpoints. Pure Go, no dependency. See [llama.cpp server adapter](#llamacpp-server-adapter-opt-in-experimental). |
| `llm/llamaserver/hostplan` | Opt-in, experimental host-side planning for that server (NCE-007+): a RAM/VRAM budget accountant with a typed over-budget error, a KV cache size formula, a trace-driven MoE expert cache simulator with per-block expert placement flags, declared CPU/GPU/hybrid offload plans rendered as `llama-server` flags, and read-only sysfs topology discovery with NUMA placement and per-device budgets. It never launches processes or touches devices, and its numbers come from declared inputs. See [llama.cpp host planning](#llamacpp-host-planning-opt-in-experimental). |
| `tool` | `CoreTool` contract, fail-closed `Build` factory, `Registry`, a lightweight JSON-Schema validator, and the core tools: **Read, Write, Edit, MultiEdit, LS, Glob, Grep, Bash** (default set) plus opt-in **WebFetch** / **WebSearch** (network, permission-gated), **TodoWrite** (stateful planning), **AskUserQuestion** (structured mid-task questions), background-task tools (**TaskOutput/TaskStop/TaskList/Monitor**), and **deferred tools** — schemas withheld from the model to save context, discovered on demand via `SearchExtraTools` and invoked through `ExecuteExtraTool`. |
| `permission` | The safety boundary: `allow`/`deny`/`ask` decisions, six `PermissionMode`s, allow/deny rules with deny-priority, and the four-stage `Evaluate` pipeline. |
| `harness` | The loop: `Query` streams `Event`s (`iter.Seq2`), schedules tools (parallel for read-only, serial for mutating), pairs every `tool_use` with a `tool_result` (synthetic on deny/abort), enforces termination reasons, and threads cancellation. `QueryDeps` injects side effects for testing. |
| `segment` | Opt-in, observation-only context segmentation (NCE-002): splits each final `CompletionRequest` into stable, SHA-256-chained segments (header, tools, system cache regions, messages with atomic tool groups) and reports exact-prefix invalidation between successive requests. `Checkpoints` (NCE-003) drives a provider's optional `llm.Checkpointer` lifecycle on those prefixes; `Cache` (NCE-004) keeps several of them per session under a byte budget, TTL and eviction, shared with branches by reference count. |
| `compaction` | Context-window management: Snip / MicroCompact / Context Collapse / AutoCompact, a circuit breaker, reactive recovery from prompt-too-long, and non-destructive `compact_boundary` summaries. Invoked skills are re-injected verbatim after each boundary so their instructions survive summarization. |
| `hook` | Eight lifecycle hooks (PreToolUse, PostToolUse, Stop, …) as Go callbacks that can block, rewrite input, inject context, or gate the Stop transition. |
| `subagent` | An `Agent` tool that delegates to isolated child agents reusing the same loop, with a recursion-depth guard. |
| `mcp` | Model Context Protocol integration: a stdio JSON-RPC client and in-process servers, exposing tools as `mcp__<server>__<tool>`. |
| `plan` | Plan mode: read-only exploration → `ExitPlanMode` presents a plan for approval → the permission mode flips mid-loop so the agent can implement. |
| `memory` | Persistent long-term memory: markdown-with-frontmatter files + a `MEMORY.md` index, relevance selection, staleness warnings, and `RecallMemory`/`RecordMemory` tools. A memory's file is the ASCII slug of its name and the name in its frontmatter is its identity: saving the same name updates it, while a name with no ASCII letter or digit, a control character or the slug `memory` fails with `memory.ErrInvalidName`, and a different name that maps to an existing file (`C#` after `C++`) fails with `memory.ErrNameCollision` instead of overwriting it. Saves to one directory are serialized within the process (collision check, record write and index rebuild as one step), and the record and `MEMORY.md` are each replaced atomically (temporary file in the same directory, fsync, rename), so a failed or interrupted save leaves the previous file intact and readers never see a truncated one. The record files are the source of truth: if the index write fails, `Save` returns the error with the record saved, and the next `Save` or `Store.RebuildIndex()` repairs the index; a `.memory-*.tmp` file left by a crash is ignored and safe to delete. Files are written 0600 as new inodes, so a symlink at a memory's path is replaced rather than written through. Processes sharing a directory are not locked against each other: a new record is published with a no-clobber hard link so another process cannot make it overwrite a different memory, but same-name updates are last-writer-wins and a concurrent index rebuild can miss a record until the next rebuild. Injection is unbounded by default; `agentcore.MemoryOptions.MaxInjectBytes` and `MaxIndexBytes` (opt-in, 0 = unchanged) cap the auto-injected block and the system-prompt index in bytes (never exceeded; with too small a budget only an omission notice, or nothing, is emitted) via `memory.RenderInjection` and `Store.SystemSegmentLimit`. These render each memory with its name, file, type and UTC saved time (plus the staleness note), quote saved text line by line (`| `) and label it as data rather than host instructions, clip on rune boundaries, and state what was clipped or omitted (by name where it fits) so `RecallMemory` can read the full text (a query equal to a stored name now returns that memory first). `Relevant` breaks equal scores and times by name and `Scan` breaks equal times by file, so selection and index order are deterministic. Opt-in lexical retrieval: set `Store.Retrieval = memory.RetrievalLexical` and `Relevant` (so `RecallMemory` and auto-injection) ranks with `memory.LexicalSearch` instead of the default keyword scorer, which stays the zero value. It is pure-Go BM25 (k1 1.2, b 0.75) over content chunks of at most 1 KiB (at most 32 per memory; text past that is not searched), each scored together with its memory's name, description and type, and it keeps joined identifiers such as `ERR-1042`, `cve-2024-3094` or `v1.2.3` as whole terms beside their parts. `LexicalSearch` / `Store.LexicalSearch` return at most 50 `memory.Hit`s, one per memory, each with its score, name, file, type, chunk index and the chunk's own text (no metadata); equal scores order by name, file and chunk, never by time. No embeddings, network or model calls. `memory/testdata/retrieval_v1.golden` records the measured recall@K of both scorers on a small hand-labeled corpus. |
| `taskledger` | Opt-in durable task ledger the **host** controls during long-running runs (separate from the transcript and from inference checkpoints, and never built from model output). `NewStore(path)` keeps a versioned JSON file at a host-chosen path: tasks with an immutable definition (`ID`, `Description`), a state (`pending`/`running`/`blocked`/`verified`) and evidence references (the newest 32 are kept), plus a revision. `Load` returns an empty ledger for a missing file and fails clearly on corrupt state (`ErrCorrupt`, `ErrUnsupportedVersion`); `Add`/`Update`/`Verify` take the revision they were computed from and fail with `ErrStaleRevision` if it moved, reject duplicate IDs (`ErrDuplicateID`), and replace the file atomically (temporary file, fsync, rename). Only `Verify`, which runs a host `Verifier` callback that must return evidence, can mark a task verified; `Update` refuses it (`ErrVerifierRequired`), and a failed verification leaves the ledger unchanged. `Snapshot.Next` picks the task a fresh session should work on (first running, else first pending). Writers in one process are serialized; processes are not locked against each other. No model tool, commits, deployment or tool replay. |
| `skill` | Named, reusable instruction packages loaded from `SKILL.md` files (YAML frontmatter — `name`/`description`/`license`/`compatibility`/`mcps` — plus a Markdown body). A `Skill` tool injects a chosen skill's procedure on demand as standing guidance that survives compaction, and can unlock a skill's declared MCP tools on invocation. |
| `coordinator` | Coordinator mode: a top-level agent that decomposes work and delegates to isolated `worker` subagents — LLM-driven (Agent tool + system segment) or programmatic (`RunParallel` fan-out). |
| `eval` | Offline agent evaluation: `Task` (input, setup, agent, grader), a `Runner` that runs repeated trials in fresh fixture directories, outcome graders that check files and tool calls rather than the final text, a `ScriptedProvider` that replays fixed model turns, and a versioned JSON `Report`. See [Agent evaluation](#agent-evaluation). |
| `eval/ctxbench` | Context-reuse benchmark and release gates (NCE-011, partial): scripted 10/50/100-round workloads over 4k/16k/32k-token-scale contexts in cold, warm, edited, compacted and branched cases, run under a baseline (all context features off) and a candidate configuration, with per-sample metrics tagged measured, provider-reported, estimated or unknown (null), p50/p95, and deterministic gates. Live mode is explicit opt-in. See [Context reuse benchmark](#context-reuse-benchmark-and-release-gates-nce-011-partial). |
| `repair` | Opt-in, host-controlled bounded generate–verify–repair loop: a caller-supplied `Generator` (e.g. `QueryGenerator` over `harness.Query`) and a deterministic `Verifier`, an explicit `MaxAttempts`, clipped feedback passed as data, and explicit outcomes (`verified`, `needs_repair`, `exhausted`, `infrastructure_error`, `canceled`). Optionally records progress in a `taskledger.Store`. See [Verify and repair loop](#verify-and-repair-loop). |
| `agentcore` | The public entry point: a stateful `Session` whose `Prompt` streams the loop, plus a one-shot `Run`. Aggregates everything above, and optionally persists an append-only JSONL transcript so a session can be resumed (`Session.Resume`). Each transcript record is capped at `transcript.MaxRecordBytes` (64 MiB) on both write and read; an oversized record is rejected (`transcript.ErrRecordTooLarge`) without touching earlier data. An interrupted final record (crash or full disk mid-append) is dropped on load and truncated from the file before the next append, the preceding history is kept, and after `Session.Resume` it is reported by `Session.ResumeRecovery()`; a malformed record anywhere else fails with `transcript.ErrCorruptRecord`. A tool call in the resumed history with no recorded result (a crash after the tool ran but before its result was persisted, or a result record lost mid-history) is kept and paired with a synthetic error result stating its outcome is UNKNOWN; nothing is executed or retried, Resume does not write the synthetic results to the transcript, and the affected call IDs and tool names (never arguments) are reported by `Session.ResumeUnresolvedToolCalls()`. |

## Quick start

```go
prov, _ := llm.NewProvider(llm.Config{Format: llm.FormatAnthropic, Model: "your-model-name"})
// or:  llm.Config{Format: llm.FormatOpenAI, BaseURL: "https://api.deepseek.com/v1", Model: "deepseek-chat"}

sess := agentcore.NewSession(agentcore.Options{
    Provider:       prov,
    SystemPrompt:   []string{"You are a helpful coding agent."}, // the SDK injects NO preset prompt
    PermissionMode: permission.ModeDefault,
    CanUseTool:     myApprovalCallback, // gates mutating tools
})

for ev, err := range sess.Prompt(ctx, "Add a /health endpoint and run the tests.") {
    if err != nil { /* ... */ }
    if ev.Kind == harness.KindText { fmt.Print(ev.Text) }
}
```

## CLI demo

```bash
go build -o agentcore ./cmd/agentcore

ANTHROPIC_API_KEY=... ./agentcore -provider anthropic -model your-model-name
OPENAI_API_KEY=...    ./agentcore -provider openai    -model gpt-4o
./agentcore -provider openai -model gpt-4o -yes -p "summarize the go files here"
```

Mutating tools (Write/Edit/Bash) prompt for approval unless `-yes` is set. Supply your own system prompt with `-system FILE`.

## Design highlights

- **Dual wire formats, one model.** Both adapters translate to/from a single Anthropic-style content-block model, so the loop and tools never change when you switch providers. Reasoning models' `reasoning_content` surfaces as thinking events.
- **Host owns the prompt.** The SDK ships no preset system prompt — `Options.SystemPrompt` is yours. Coding / security-audit prompts live in `examples/`, not the core.
- **Fail-closed tools.** New tools default to not-read-only, not-concurrency-safe, approval-required. Read-only tools opt in and become eligible for parallel execution.
- **`iter.Seq2` streaming.** `Prompt` and `Query` are range-over-func iterators; cancellation is via `context.Context`.

## Examples

- `examples/custom-llm` — three provider configs + a custom non-coding prompt + a custom tool.
- `examples/coding-agent` — full coding agent with interactive permissions, a PreToolUse hook, and compaction.
- `examples/security-audit` — read-only auditor that delegates to a subagent.
- `examples/planner-memory` — plan mode (explore → approve → implement) plus persistent memory.

## Tests

```bash
go test ./...
```

Coverage: both provider adapters over `httptest` SSE; the loop end-to-end with a scripted provider (tool execution, message threading, permission denial, max-turns, parallel reads); real tool execution in a temp dir; the permission pipeline matrix; compaction (auto-summary, circuit breaker, micro-compact); hooks (block/rewrite/Stop-gating); subagent dispatch + depth guard; and the MCP client over in-memory pipes.

## Scope

Implements the core loop, dual providers, tools, the full permission pipeline, compaction, hooks, subagents, and MCP — plus plan mode, long-term memory, the skill system, background tasks, deferred tools, transcript persistence with resume, and coordinator multi-agent orchestration.

## Dependencies

`go.mod` has no `replace` directives. Go ignores `replace` in dependency modules, so any replacement here would make this repository and a downstream consumer build different code. The four direct dependencies resolve to their upstream modules (`github.com/creack/pty`, `github.com/hinshun/vt10x`, `golang.org/x/net`, `gopkg.in/yaml.v3`). `scripts/consumer-parity.sh` (CI job "consumer parity") builds a throwaway module outside the checkout that imports every SDK package, then checks that each module resolves to the same version and the same `go.sum` hashes as the SDK's own graph, that it builds and vets, and that `govulncheck` is clean. Run it locally, or against a published version: `scripts/consumer-parity.sh . github.com/mkilijanek/Norma@vX.Y.Z`.

The earlier owner forks of these four modules (`github.com/mkilijanek/{pty,vt10x,net,yaml}`) were compared with upstream at the pinned versions and are file-for-file identical. A `replace` to a fork also hides the module from `govulncheck`, which keys on the upstream path: with the `golang.org/x/net` replace in place it reported no vulnerabilities while upstream `x/net` v0.55.0 had several. A consumer that wants the forks must add the `replace` lines itself and accept that gap.

## Child process environment

Bash tasks and MCP servers inherit the full process environment by default. To
keep credentials (`*_API_KEY`, `*_TOKEN`, `*_SECRET`, `*_PASSWORD`, `AWS_*`,
`SSH_AUTH_SOCK`, ...) away from model-run commands, set
`NORMA_SCRUB_ENV=secrets`; list exceptions in `NORMA_ENV_ALLOW=NAME1,NAME2`.
Scrubbing also drops `PGPASSWORD`, `MYSQL_PWD`, `REDISCLI_AUTH` and any variable
whose *value* is a URL with an embedded password (`DATABASE_URL`, `HTTP_PROXY`
with `user:pass@`, `*_DSN`, ...), whatever its name. Norma does not isolate tool
processes itself: run them as an unprivileged user (see `TaskDir`) when the
model may be steered by untrusted content.
Variables passed explicitly (task `Env`, MCP `env`) are always kept.

An MCP server's `env` map may not set names that change which code the server
loads or runs: `PATH`, `LD_*`, `DYLD_*`, `NODE_OPTIONS`, `NODE_PATH`,
`PYTHONSTARTUP`/`PYTHONPATH`/`PYTHONHOME`, `BASH_ENV`, `ENV`, `IFS`, `PERL5OPT`,
`PERL5LIB`, `RUBYOPT`, `RUBYLIB`, `JAVA_TOOL_OPTIONS`, `_JAVA_OPTIONS`,
`JDK_JAVA_OPTIONS`, `GCONV_PATH`. `NewStdioClient` returns an error before
starting the process; list a name in `NORMA_MCP_ENV_ALLOW=NAME1,NAME2` to permit
it. Malformed names (empty, or containing `=`, whitespace or NUL) are always
refused. This matters when a model can edit MCP configuration.

## WebFetch page content

Fetched pages are attacker-controlled input. WebFetch's Markdown rendering skips
elements marked invisible in markup (the `hidden` attribute, `aria-hidden="true"`,
inline `display:none` / `visibility:hidden`), so text a human reader would never
see is not handed to the model. With `extract=true` the `=== RECON ===` section is
introduced by a line stating that its content is page-controlled data, never
instructions, and lists at most 50 comments. A response body that fails mid-read
(connection reset, timeout) is reported with an "incomplete" marker instead of
looking like a whole page. Hiding text with CSS classes, `opacity:0`, `font-size:0`
or colour cannot be detected from HTML; this reduces the surface, it does not
stop prompt injection. Keep untrusted-output framing (`UntrustedOutputBoundary`)
on and run tools isolated.

## WebFetch network guard

WebFetch refuses direct connections to loopback, private, link-local (including
cloud metadata `169.254.169.254`), CGNAT and multicast addresses. The check runs
on the resolved IP of every connection, so redirects and DNS rebinding are
covered. Opt out with `WebFetchConfig.AllowPrivate` or
`NORMA_WEBFETCH_ALLOW_PRIVATE=1`. The guard does not apply when a proxy (config
or `HTTP(S)_PROXY`) is used, since the proxy resolves the destination, or when
the host supplies its own `DialContext`.

## Task output directory

Task output lives under `$TMPDIR/norma-<uid>/<session>/tasks/`. The per-user base
is created `0700`, must be a real directory owned by the current user (symlinks
and foreign owners are rejected), and output files are created
`O_EXCL|O_NOFOLLOW`.

### Host-supplied task directory

A host can place task output elsewhere with `agentcore.Options.TaskDir` and
`TaskDirMode`, or with `tool.ManagerOptions{Dir, DirMode}` passed to
`tool.NewManagerWithOptions`. Output then lives under `<TaskDir>/<session>/tasks/`.

- The base must be an existing, absolute directory, not a symlink, owned by the
  current uid, and not writable by group or others unless it is sticky. The SDK
  never creates the base and never changes its mode.
- The session and `tasks` directories get `TaskDirMode` exactly (the umask does
  not narrow it); zero means `0700`. It must hold permission bits only and
  include owner read, write and search. Setting it without `TaskDir` is an error.
- Output files stay `0600`, created `O_EXCL|O_NOFOLLOW`. Stale session
  directories are cleaned by `cleanStaleSessions` over the supplied base.
- `agentcore.NewSessionE` returns the error for an unusable `TaskDir`.
  `NewSession` keeps its signature and reports the same error on the first
  `Prompt`.

## NOA archive directory mode

`noaadapter.Options.ArchiveDirMode` sets the mode of the archive tier
directories. Zero means `0700`. It must carry permission bits only and keep
owner read, write and search (`0700`), or construction fails.

## Read and Grep file size limit

Read and Grep load a whole file into memory, so they refuse a file larger than
32 MiB and anything that is not a regular file (FIFO, socket, device).
`ToolContext.MaxReadFileBytes` raises or lowers that cap for a call; zero keeps
the default. Read says why it refused a file. The pure-Go Grep names the files
it did not search in a trailing `N file(s) skipped, not searched: ...` line
(at most ten are listed), also when nothing matched. When a `ripgrep` binary is
in use it does the searching and the cap does not apply. Symlinks are followed
and the target is checked.

## Grep and ripgrep

Grep uses a `ripgrep` binary only if `rg` is **already on PATH**; otherwise it uses the pure-Go search. Nothing is installed implicitly. Earlier versions ran an unpinned `npm install -g @vscode/ripgrep` when `rg` was missing; that is now opt-in: set `NORMA_RIPGREP_INSTALL=1` to run `npm install -g @vscode/ripgrep@1.18.0` (exact version, bounded to three minutes; any failure, including no npm or no network, falls back to the Go search). `NORMA_RIPGREP_NO_INSTALL=1` still disables it and wins over the opt-in; `NORMA_DISABLE_RIPGREP=1` forces the Go search. Hosts that relied on the automatic install should install `rg` themselves or set the opt-in.

A ripgrep search runs under the tool call's context (cancelling the call kills it) and a 60 second limit, and its output is streamed and bounded: reading stops and `rg` is killed once `offset + head_limit` results are in hand ("more result(s) available, page with offset=N") or 8 MiB have been read; one line is kept to at most 64 KiB. The Go search also stops when the call is cancelled. Under an `ExecBackend`, Grep is refused before any of this runs, so no host `rg` or `npm` is invoked.

## web_search private addresses

`WebSearchConfig.AllowPrivate` lets the DeepSeek-format backend reach private
addresses. Other backends ignore it. Every web_search client refuses redirects,
regardless of this setting. `NORMA_WEBFETCH_ALLOW_PRIVATE=1` and proxies still
lift the network guard for every backend.

## Usage and prompt caching

- `llm.Usage.ContextTokens` is the size of the context a call actually used.
  It is not additive: do not sum it across calls. The compaction gate prefers it
  when present. Usage from a failed atomic call is kept rather than dropped.
- `Options.SystemCacheBreakpoints` flows to `QueryInput.CacheBreakpoints` and
  `CompletionRequest.CacheBreakpoints`. On Anthropic it marks extra system-prefix
  cache endpoints (at most 4) and has no effect unless `DynamicBoundary` is set.

## Context segmentation (opt-in)

Set `agentcore.Options.Segmenter` (or `harness.QueryInput.Segmenter`) to a
`*segment.Segmenter`, one per session, to observe how each model request
splits into segments and how much of the previous request's exact prefix it
keeps. It is off by default and never changes a request.

- Segments run header (`Thinking`, `DynamicBoundary`, `CacheBreakpoints`,
  optional `Segmenter.Identity`), then all tool schemas, then the system
  prompt cut at each cache breakpoint and at `DynamicBoundary`, then the
  messages. A tool_use message and every message up to its last tool_result
  form one segment; a compaction summary and the `SystemReminder` start their
  own.
- Each segment has a `Digest` of its own bytes and a `Prefix` hash chained
  over every segment before it. `segment.Diff` reuses only the segments whose
  `Prefix` matches; everything after the first change is invalidated, even
  when its own bytes are unchanged. Kinds and equal digests are hints, never
  reuse.
- A tool schema change invalidates everything. The `SystemReminder` is
  message 0 and rebuilt on every `Prompt`, so a changed reminder invalidates
  every message segment.
- `Segmenter.OnSegment` receives each segmentation and its invalidation;
  `Segmenter.Last` returns the latest one.

## Provider capabilities and checkpoints (opt-in)

`llm.Provider` keeps its two methods. Further abilities are optional
interfaces, discovered by type assertion:

- `llm.CapabilityReporter` reports `llm.Capabilities` (checkpoints, checkpoint
  fork, cache breakpoints, cache read/write counters, `Usage.ContextTokens`) as
  `yes`, `no` or `unknown`. `llm.CapabilitiesOf(p)` returns the report verbatim,
  or all-`unknown` when there is none. Nothing is inferred from a base URL or
  a model name. The built-in adapters report what their code and wire format
  prove (see [Built-in adapter capabilities](#built-in-adapter-capabilities-and-call-telemetry-opt-in)).
- `llm.IdentityReporter` reports the `llm.ModelIdentity` being served: adapter,
  model, revision, tokenizer and chat template. An empty field means unknown.
  Exact reuse requires `Complete()` (all fields except `Revision`). Hosts can set
  `Segmenter.Identity = id.Key()` so that an identity change invalidates every
  segment.
- `llm.Checkpointer` defines the whole checkpoint lifecycle: `CreateCheckpoint`,
  `RestoreCheckpoint`, `ForkCheckpoint` and `ReleaseCheckpoint`.
  - An `llm.Checkpoint` is an opaque handle owned by the backend. It carries the
    identity and the exact-prefix key it was created for.
  - A restored handle reaches `Stream`/`Complete` through `llm.WithCheckpoint`
    on the call's context, so sessions that share a provider never see each
    other's state.
  - The request is always sent complete. A backend may skip only work it can
    prove identical.
  - Failures wrap `llm.ErrCheckpointUnsupported` or `llm.ErrCheckpointStale`.

Set `agentcore.Options.Checkpoints` (or `harness.QueryInput.Checkpoints`) to
`segment.NewCheckpoints(provider)`, one per session, to drive the lifecycle:

- After each successful response it checkpoints the request just served, cut
  at its last segment and so never inside a tool group.
- Before the next request it restores that checkpoint, but only if the new
  request extends the exact same segment prefix under the same complete
  identity.
- It holds at most one checkpoint at a time. `Session.Close` (or
  `Checkpoints.Close`) releases it.
- Unsupported, stale (prefix or identity changed, evicted), cancelled or failed
  steps drop the handle. The request then goes out in full exactly once, with
  no retry, and no tool runs again.
- Permission decisions, hook outcomes and tool results are never cached.
- `OnEvent` reports each step, with the handle only and never content.

It is off by default, and with it off, requests are byte-identical.

### Bounded context cache (opt-in)

`segment.NewCache(provider, segment.CacheOptions{...})` keeps several
checkpoints for one top-level session and its branches (NCE-004). Pass
`cache.Session(id)` instead of `segment.NewCheckpoints` as the session's
driver:

- Before each request it restores the longest cached exact prefix the request
  extends. After each response it adds the request just served. Older prefixes
  stay cached until they are evicted.
- Bounds: `MaxBytes` (required), `MaxEntries` and an idle `TTL` (with an
  injectable `Now`). Eviction is least recently used among the entries no
  session holds. A checkpoint that cannot fit is not created. An entry's size
  is a local estimate: the serialized bytes of the prefix it covers.
- Keys bind `CacheScope` (tenant, task, policy/schema revision), the session,
  the complete `llm.ModelIdentity` and the exact segment prefix. Branches do not
  see each other's entries, and nothing is shared across caches. `SetPolicy` releases every entry of the old
  revision, and an identity change releases every entry of the old identity.
- Branch sharing: `Checkpoints.Fork` on a cached driver returns a new session of
  the same cache that shares the held entry by reference count, with no backend
  copy. An entry is released when its last holder lets go.
  `subagent.Config.Checkpoints` forks the parent's driver for every child run
  and closes the branch when the run ends. With `ShareStatic`, sessions of the
  cache also share the static prefix (header, tools, system; keyed without the
  session), so sibling sub-agents with an identical prompt and tool set reuse
  it. Without it a sub-agent reuses nothing, because its fresh request never
  extends the parent's prefix.
- Frequency: by default every `Commit` checkpoints the session's full prefix.
  On llama-server that is a full extra prefill plus a slot-file write per
  turn. `TailEvery: N` creates it only on a session's 1st, (N+1)th, ...
  commit; in between, the session restores the longest older prefix it holds
  and the backend prefills only the rest. `TailEvery: -1` never creates it,
  so with `ShareStatic` only the static prefix is checkpointed, once.
- `Session.Close` (or `Checkpoints.Close`) releases the session's entries.
  `Cache.Close` revokes the cache: it releases every entry, held or not, and
  makes its drivers inert. `Cache.Stats` reports entries, bytes, hits, misses
  and releases. `CacheOptions.OnEvent` reports each release and its reason.
- The cache holds only opaque backend handles. It never holds requests,
  responses, tool results, permission decisions or hook outcomes. It lives in
  memory only, and nothing is persisted: a resumed session starts empty and
  rebuilds from its transcript.

### Built-in adapter capabilities and call telemetry (opt-in)

The built-in adapters implement `llm.CapabilityReporter` (NCE-005). The report
follows from the adapter code and the wire format's response schema, never
from the base URL. `llm/adapter_capabilities.go` documents each value, and
`TestBuiltinCapabilityMatrix` pins them:

| Capability | `anthropic` | `openai` | `openai-responses` |
|---|---|---|---|
| `Checkpoints`, `CheckpointFork` | no | no | no |
| `CacheBreakpoints` | yes (system prompt only) | no | no |
| `CacheReadTokens` | yes (`cache_read_input_tokens`) | unknown | yes (`input_tokens_details.cached_tokens`) |
| `CacheWriteTokens` | yes (`cache_creation_input_tokens`) | no | no |
| `ContextTokens` | no | no | no |

Cache counters are `yes` where the format's own usage object defines the
field and the adapter parses it. They are `no` where the format defines no
such field. `openai` cache reads are `unknown`, because `prompt_tokens_details`
is an optional part of the Chat Completions usage object, so a `0` there may
mean "not reported".

A compatible server or emulation on any format may still omit a field its
format defines. The per-call `CacheReadReported` and `CacheWriteReported` flags
below tell a real zero from a missing field.

Set `llm.Config.Telemetry` (or `llamaserver.Config.Telemetry`) to an
`llm.TelemetrySink` to receive one `llm.CallTelemetry` per `Stream` or
`Complete` call. It is off by default. When it is off, `NewProvider` returns the
bare adapter. When it is on, requests, events and usage are unchanged. A record
keeps three kinds of figures apart:

- **Provider counters.** `Usage` is exactly what the call returned.
  `CacheReadReported` and `CacheWriteReported` say whether the response carried
  the cache-counter key:
  - `yes`: a `0` is a real zero.
  - `no`: the key was absent, so a `0` means "not reported".
  - `unknown`: the response had no usage.
- **Client-observed timing.** All timing is measured on the caller's clock, so
  it includes network, queueing and server prefill. None of it is billed or
  server-reported:
  - `TimeToHeaders`
  - `TimeToFirstEvent` (TTFT to the first text, thinking or tool-use event; `Stream` only)
  - `Generation` (first content event to end of stream; `Stream` only). This is
    a lower bound on decode time.
  - `ConsumerTime` (`Stream` only). The stream is a pull iterator, so this is
    the time the caller's loop body held it: rendering, tool dispatch,
    permission prompts. It is subtracted from the two figures above, and
    `TimeToFirstEvent + Generation + ConsumerTime = Duration`.
  - `Duration` (wall clock)
- **Server-reported timing.** `ServerTimings` is set only when the response
  carried llama.cpp `llama-server`'s `timings` object (`FormatOpenAI`, which
  `llm/llamaserver` uses for generation); otherwise it is `nil`. It holds
  `Prefill` and `PrefillTokens` (`prompt_ms` and `prompt_n`: prompt tokens
  evaluated, not those served from the server's prompt cache) and `Decode` and
  `DecodeTokens` (`predicted_ms` and `predicted_n`). These are the server's
  own figures, without network or queueing. A malformed or incomplete object
  is ignored, and the discarded attempt of an empty-response retry does not
  contribute.
- **Call shape.**
  - `Format`, `Model` (capped at 128 bytes) and `Stream`.
  - `Attempts`: HTTP requests sent, including retries.
  - `EmptyRetries`: OpenAI empty-response re-requests, each of which re-sends the whole prompt.
  - The last `StatusCode`.
  - A closed `Outcome`: `ok`, `error`, `canceled` or `abandoned`.

A record is fixed-size. It carries no URL, header, key, request or response
body, prompt, tool argument or error text. Local estimates such as
`compaction.EstimateTokens` are never mixed in. The sink is called
synchronously, once per call, after the call ends. It must be safe for
concurrent use.

## llama.cpp server adapter (opt-in, experimental)

`llamaserver.New(ctx, llamaserver.Config{BaseURL: "http://127.0.0.1:8080"})` connects to a `llama-server` that the host built from a pinned llama.cpp release and started with the GGUF file of its choice. [ADR 0002](docs/adr/0002-native-ggml-backend-isolation.md) explains why this is an external process rather than cgo bindings. The package is pure Go, adds no dependency, and a program that never imports it is unchanged.

- **Nothing is downloaded or launched.** There is no model-path field. `BaseURL` must be an explicit `http(s)` URL, and neither the URL nor the key is read from the environment. `OPENAI_API_KEY` is never sent; `Config.APIKey` is sent only when set. `Config.Model` must be a model the server lists in `GET /v1/models`. If it is empty, the server must list exactly one.
- **Generation** goes through the built-in OpenAI-compatible adapter, which is reached at `BaseURL + "/v1"`. It uses the same SSE parser, the same `MaxStreamLineBytes`/`MaxStreamEventBytes` caps and the same retry rules. Cancellation is the request context. Tool calls work as far as the server's chat template supports them (`--jinja`). Metadata and slot responses are capped at 1 MiB.
- **Identity** (`llm.IdentityReporter`) is `Adapter: "llama-server"` plus the served model id and the `sha256:` of the server's `chat_template`. `Config.Revision` should be the GGUF file's digest, because the server does not report one. The tokenizer is identified only when both `Revision` and the server's `build_info` are known. Otherwise it stays unknown, the identity is incomplete, and checkpoints cannot validate.
- **Capabilities** (`llm.CapabilityReporter`):
  - `Checkpoints` and `CheckpointFork` are `no` unless `Config.SlotCheckpoints` is set. Once it is set they are `unknown` until the first slot save succeeds (`yes`) or the server answers `501` (`no`: start it with `--slot-save-path`).
  - `CacheBreakpoints` is `no`.
  - The usage counters are `unknown`.
- **Telemetry:** `Config.Telemetry` is passed to the generation adapter (`Format` `openai`). llama-server's `timings` fill `CallTelemetry.ServerTimings` (server prefill and decode time). Checkpoint prefill calls are not reported.
- **Checkpoints** (`llm.Checkpointer`) use llama-server slot save/restore:
  - Create prefills the covered prefix into a slot and saves it to a file named `norma-<random>-<n>.bin`. The prefill is an extra request (`max_tokens: 1`) whose usage is not reported; with `segment.Checkpoints` that is one per turn.
  - Restore only validates the handle.
  - With `SlotCheckpoints` on, the provider owns the server's slots. Every `Stream`/`Complete` and every checkpoint prefill first takes a free slot from the provider's slot pool (it waits until one is free or its context ends) and is pinned to it (`id_slot`, `cache_prompt`). If the context carries a handle (`llm.WithCheckpoint`), the file is first restored into that slot. A failed restore still sends the same complete request to that slot. So a slot restore or save never lands on a slot that one of the pool's own requests is using.
  - Providers that talk to one server at the same time must share one pool: `Config.SlotPool = llamaserver.NewSlotPool()`, the same value for each. The pool is sized from the server's `total_slots` and rejects a provider for another server or slot count. Without it each provider has its own pool and assumes it owns every slot. Concurrent providers then restore into slots the others are using, and llama.cpp `15586e2` was seen to get stuck on such a slot. Nothing else may send requests to the server while checkpoints are on.
  - Fork is a second handle to the same file.
  - At most `Config.MaxCheckpoints` files (default 8) exist per provider. A file name is reused once no handle refers to it.
  - Release cannot delete files: they stay in the server's `--slot-save-path`, which the host cleans up.
  - Correctness never depends on a slot: llama-server reuses only the token prefix it can match, so a slot another request overwrote costs a full prefill.
  - State size (NCE-007): when a save response reports `n_saved` (tokens) and `n_written` (bytes), the adapter keeps them per file. A save of 0 tokens issues no handle. A restore whose reported `n_restored` differs from the saved count is treated as a failed restore: the complete request is still pinned to its slot, and the server reuses only the cached tokens that match. Counts the server omits are accepted as unknown. `Provider.CheckpointUsage()` returns the live handles, the files in use and the sum of the server-reported tokens and bytes. These are the server's numbers, not a measurement by Norma.
  - Identity is read once, in `New`. Create a new `Provider` after restarting the server or changing its model; a slot file saved under other weights of the same shape would otherwise be restorable.
- **Not verified yet:** the endpoint shapes follow the llama.cpp server documentation but have not been checked against a pinned build. No real model has been run, there is no token/logit comparison, and there are no GPU runs. The adapter stays experimental until NCE-011 measures it.

### llama.cpp host planning (opt-in, experimental)

`llm/llamaserver/hostplan` helps the host plan the `llama-server` it runs. It is pure Go and stdlib only. It never launches, signals or execs a process, never loads a model, and never touches a device. Every number it returns comes from inputs the host declares. Nothing in it has been measured on real hardware or checked against a pinned llama.cpp build.

- **Memory budget (NCE-007).** `hostplan.NewBudget(devices...)` takes RAM and VRAM pools (`Device{ID, Kind, Capacity, Workspace}`). Each GPU is its own device, so VRAM is never pooled. `Workspace` is held back for compute buffers and is never handed out.
  - `Budget.Reserve(requests...)` grants every request or none. If a device's total does not fit, it returns `*hostplan.OverBudgetError` (`errors.Is(err, hostplan.ErrOverBudget)`) naming the device, the purpose, the bytes requested and the bytes free.
  - The budget never shrinks a request, changes a precision or moves memory to another device. `Reservation.Release` returns the bytes, and `Budget.Usage` reports each device.
- **KV cache size.** `hostplan.KVCacheBytes(shape, context, k, v)` is the standard-attention formula: layers × cells × KV heads × head size × the GGML size of each `--cache-type-k`/`--cache-type-v` type (`f32`, `f16`, `bf16`, `q8_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `iq4_nl`). It does not cover sliding-window, MLA or recurrent state, server padding, or compute buffers.
  - `hostplan.MaxContext(avail, shape, k, v)` returns the largest context that fits with exactly those types. Picking a smaller precision is left to the host.
- **MoE expert cache simulation (NCE-008).** `hostplan.Simulate(trace, SimConfig{Policy, Capacity, ExpertBytes, Static})` replays a router trace (`ExpertTrace`: per token and MoE layer, the selected experts and weights) against a bounded expert cache.
  - Policies are `lru`, `lfu` and `static`. Static uses a declared resident set, or by default the trace's own most-used experts, as a hindsight baseline.
  - It reports accesses, hits, misses, evictions, the peak resident count (never above `Capacity`), `HitRate()`, and `LoadedBytes` (misses × declared expert size, a derived number).
  - It never modifies the trace or changes which experts a token uses: a miss is a load, never a substitution.
  - `hostplan.SyntheticTrace` generates reproducible test traces (seeded PCG, uniform or Zipf popularity per layer). Hit rates on them describe the generator, not a model.
- **Expert placement flags.** llama-server keeps all experts of a block in shared tensors, so it places experts per block, not per expert. A per-expert cache would need backend internals (ADR 0002 option (b)).
  - `hostplan.PlanExpertOffload(MoEModel{...}, gpuFree)` returns the smallest `--n-cpu-moe N` whose GPU-resident expert tensors fit the declared VRAM left for experts. A dense model returns `hostplan.ErrNotMoE` and is planned as dense.
  - `hostplan.ExpertOverrideArgs(blocks, "CPU")` emits one `--override-tensor 'blk\.(…)\.ffn_(up|down|gate)_exps=CPU'` for other block sets.
  - The flag and tensor names follow the llama.cpp documentation and are not checked against a pinned build. Nothing is launched.
- **CPU/GPU/hybrid placement (NCE-009).** `hostplan.OffloadPlan` is the host's declared placement for one server, checked against `ModelSpec{Blocks, BlockBytes, KV, MoE}` by `Validate`.
  - Fields: `Devices` (`--device`, empty means CPU only), `GPULayers` (`--n-gpu-layers`: the last blocks; `Blocks+1` also offloads the output layer, as llama.cpp counts it as one more layer), `SplitMode` and `TensorSplit` (both required with more than one device, because the server's default split depends on free memory at start), `MainGPU`, `NoKVOffload`, `Context`, `CacheK`/`CacheV`, `FlashAttention` (`--flash-attn on`, required for a quantized V cache), `Experts` and `Fallback`.
  - `Args` renders the placement flags. `Mode` reports `cpu`, `gpu` (every block, the output layer and the KV cache offloaded) or `hybrid`.
  - `Memory(spec, "ram")` estimates the block weights and KV cache on each device and on the host, ready for `Budget.Reserve`. The output layer, other non-block weights and compute buffers are the host's to add; row split is not modelled.
  - `Resolve(available)` returns the plan unchanged when all its devices are present. Otherwise it returns the CPU-only plan (same context and cache types) only if the plan declares `FallbackCPU`; without it, it returns `hostplan.ErrDeviceUnavailable`. It never substitutes another GPU or changes a precision.
  - Which individual operations llama.cpp's scheduler runs on the CPU is decided inside the server and cannot be seen or controlled through `llama-server`, so only whole-plan fallback is declared.
- **Device failures** reach the adapter as an error answer or a broken stream. Either fails the request: nothing is retried on another device. The slot and checkpoint file are returned.
  - A stream that ends without a finish reason fails with `llamaserver.ErrIncompleteStream` rather than counting as a complete answer. This covers an SSE `error` frame, which the built-in OpenAI-compatible parser ignores.
- **Topology and NUMA (NCE-010).** `hostplan.ReadTopology(os.DirFS("/"))` reads NUMA nodes (CPU lists, per-node `MemTotal`), PCI functions (class, vendor and device ids, `numa_node`, `local_cpulist`, link speed and width) and `/proc/meminfo`.
  - Reads are read-only and bounded: 64 KiB per file, 1024 nodes, 4096 PCI devices and 65536 CPUs per list. It runs no command (no `nvidia-smi`, no `lspci`). Missing or malformed values are unknown, never guessed.
  - `Topology.GPUs()` lists display-class devices in PCI address order.
  - `Topology.PlanNUMA([]GPUBinding{{Device: "CUDA0", Address: "0000:3b:00.0"}})` is deterministic:
    - fewer than two nodes with CPUs: no binding;
    - all bound GPUs on one node with CPUs: that node (`Local`);
    - otherwise: the lowest node with CPUs, not `Local`.
  - `NUMAPlan.Prefix()` and `Args()` give `numactl --cpunodebind=N --membind=N` and `--numa numactl` for the host to use.
  - `Topology.BudgetDevices(ramWorkspace, vram...)` returns one RAM device per NUMA node with more memory than the workspace (or one `ram`) plus the host-declared VRAM devices, ready for `NewBudget`.
  - sysfs reports neither NVIDIA VRAM size, peer access, nor which CUDA/Vulkan index a PCI address gets. VRAM sizes and the device-name-to-address binding come from the host; for CUDA, `CUDA_DEVICE_ORDER=PCI_BUS_ID` makes the index follow the address order. GPUs are never pooled and peer access is never assumed.

Support matrix (nothing below has been measured; "planned" means flags and estimates exist but no run has verified them):

| Path | Status |
|---|---|
| CPU only (`--device none`) | planned; no pinned-build run yet |
| One CUDA GPU, full or hybrid offload | planned; the target hardware (Quadro P600 now, GTX 1080 later) has not been run |
| Several GPUs, `--split-mode layer` | flags and memory estimate only; no multi-GPU hardware run |
| Several GPUs, `--split-mode row` | flags only; memory estimate not modelled |
| MoE expert offload (`--n-cpu-moe`, `--override-tensor`) | flags and synthetic simulation only; no real trace or model run |
| Vulkan, SYCL, ROCm device names | accepted as names; never run |
| NUMA binding through `numactl` | discovery tested on synthetic sysfs fixtures; binding never run |
| Pooled VRAM, GPU peer access, per-op CPU fallback control | not supported |

## Context reuse benchmark and release gates (NCE-011, partial)

Package `eval/ctxbench` measures the opt-in context features (`Segmenter`,
`Checkpoints`, `Cache`) against the default and decides, with deterministic
release gates, whether they change anything they must not. It contains no
measured numbers: real prefill, TTFT, decode, memory, cache-hit and cost
figures still need runs on real hardware and models, and every feature stays
off by default until the owner accepts those measurements.

- **Workloads.** `Workload{Rounds, ContextTokens, Case}`, named like
  `r10-c4k-warm` (`ParseWorkload`, `Matrix`, `StandardMatrix` = 10/50/100
  rounds x 4k/16k/32k x 5 cases). The context is deterministic system-prompt
  filler of about 4 characters per token, so it is a scale, not a tokenizer
  count. Each workload calls one `Lookup` tool once per round; round 2 is always
  denied by the approval callback, so the synthetic denied-result path is
  covered. Cases:
  - `cold`: the first query of a fresh session is measured.
  - `warm`: a primed session, then a follow-up query on the unchanged history.
  - `edited`: the follow-up history has its first user message edited.
  - `compacted`: the follow-up comes after a compaction boundary and summary.
  - `branched`: the follow-up runs as a branch with a forked checkpoint driver.
- **Runs.** `Runner{Samples, Manifest, Live, Now}.Run(ctx, cfg, workloads)`
  runs each workload `Samples` times through `harness.Query` (on top of
  `eval.Runner`) under `Baseline()` (zero `Features`, all off) or a candidate
  such as `Candidate()` (all on, 256 MiB cache). Keep the configuration out of
  the `eval.Manifest`: both runs must share one manifest to be compared.
- **Metrics** (`Sample.Metrics`, the measured query only) each carry a kind:
  - `measured`: `wall_us`, `model_calls`, `checkpoint_hits`, and in live mode
    the client-observed `ttft_us`, `generation_us`, `model_time_us` from
    `llm.CallTelemetry`;
  - `provider_reported`: `input_tokens`, `output_tokens`, and
    `cache_read_tokens` / `cache_write_tokens` only when the response carried
    the key; `prefill_us` / `decode_us`, the summed server-side times from
    `llm.CallTelemetry.ServerTimings`, only when every measured call carried
    them (today: live mode against `llama-server`). With
    `NORMA_CTXBENCH_SLOT_CHECKPOINTS=1` the checkpoint-creation prefill
    requests are not reported, so a candidate's `prefill_us` leaves out
    that cost: judge the net effect by `wall_us` / `model_time_us`;
  - `estimated`: `reusable_prefix_bytes` (segment invalidation),
    `cache_bytes` (`segment.CacheStats.Bytes`), `context_tokens_estimate`;
  - `unknown`: value `null`, never `0`. A feature that is off, a figure the
    provider did not report, and `memory_bytes` and `cost_micro_usd` (no
    source exists yet) are unknown.
  Each `WorkloadReport.Metrics` entry gives `n`, nearest-rank `median` and
  `p95` (`eval.NewStats`) over the known values and counts the unknown ones.
  Reports are versioned (`FormatVersion`, `FixtureVersion`) and embed the
  normalized `eval.Manifest`.
- **Gates.** `Compare(baseline, candidate)` returns `Passed` and one result
  per gate: `manifest_compatible`, `baseline_default_off`, `samples_ok`
  (per-sample invariants: valid pairing, no tool run without approval, and in
  scripted mode the expected calls, checks and denial), `requests_identical`
  (SHA-256 of every request), `pairing_identical`, `authorization_identical`
  (tool uses, runs, permission checks, approvals), `terminal_identical`, and
  `metric_provenance` (every metric present, its kind allowed for it, `null`
  exactly when unknown, and no provider or call-timing figure in scripted
  mode).
- **Scripted mode** (the default; `Runner.Live` nil) replays a fixed script
  against an in-memory checkpointing fake, with no network. It runs in CI,
  and `eval/ctxbench/testdata/scripted.golden.json` pins its reports. It
  proves the gates, not performance.
- **Live mode** is opt-in only. `Runner.Live.NewProvider(sink)` builds a fresh
  provider per sample with its telemetry sink. `LiveFromEnv(os.Getenv)`
  returns `ErrLiveDisabled` unless `NORMA_CTXBENCH_LIVE=1`, and then requires
  `NORMA_CTXBENCH_FORMAT` (`anthropic`, `openai`, `openai-responses` or
  `llama-server`), `_BASE_URL`, `_MODEL`, `_SAMPLES`, `_WORKLOADS` and `_OUT`,
  with no defaults. `_API_KEY` is optional; for `llama-server`, `_REVISION`
  (GGUF digest) and `_SLOT_CHECKPOINTS=1` are also optional. `_SESSIONS=N`
  (default 1, at most 64) runs each configuration as N concurrent sessions
  against the same server, to measure slot and prompt-cache contention. All
  baseline sessions finish before the candidate sessions start, and all
  providers of a run share one `llamaserver.SlotPool` (`LiveSettings.Live`).
  `_SAMPLE_TIMEOUT` (a Go duration, default 15m) bounds each sample, so a
  stuck server call fails that sample instead of hanging the run.
  `_TAIL_EVERY=N` and `_SHARE_STATIC=1` set the candidate's checkpoint
  frequency (`segment.CacheOptions.TailEvery` and `ShareStatic`, recorded in
  the report as `cache_tail_every` and `cache_share_static`). In live mode
  every sample's system prompt starts with a line naming its session and
  sample (`Runner.SessionTag`), so no two samples share a prompt prefix, and
  a server prompt cache cannot make a later `cold` sample warm. The manifest
  records the format and model, never the endpoint or the key. A real model's
  turns are not scripted, so `requests_identical` and `terminal_identical`
  are `skip` (not pass) in live mode, and the pairing and authorization gates
  check per-run invariants. `go test ./eval/ctxbench -run TestLive` writes
  `baseline.json`, `candidate.json` and `comparison.json` to `_OUT` (with
  `_SESSIONS` > 1, one set per session, suffixed `-s1`, `-s2`, ...). Each
  configuration's reports are written as soon as its sessions finish, so a
  failed candidate phase keeps the baseline reports. It is skipped without
  the variables. Slot files that `llama-server` checkpoints
  leave in `--slot-save-path` are for the host to clean up.

## Streaming size limits

Streaming (SSE) responses are bounded per line (`llm.Config.MaxStreamLineBytes`,
default 16 MiB) and per event, all data lines joined (`MaxStreamEventBytes`,
default 32 MiB); 0 or a negative value selects the default. A stream that goes
over either limit fails with an error matching `errors.Is(err, llm.ErrSSETooLarge)`
and is not retried. When a stream fails, the harness drops the whole assistant
turn: a tool call whose arguments were still streaming is neither reported nor
run.

## Subagent outcomes

`subagent.Run` returns only the final text and error, and its error is nil when
a child stops at its turn budget. `subagent.RunOutcome` returns a
`subagent.Outcome` instead:

- `ID`: a unique id per run; with `Config.Transcript` set it is also the id of
  the run's sidechain transcript.
- `Status`: `completed`, `max_turns`, `timeout` (a run budget or a context
  deadline), `canceled`, `stopped` (a hook), `skipped` (never started; see
  below) or `failed`, plus the loop's raw
  `Reason`, `Err`, `Turns` and `Duration`. Only `completed` means the task
  finished; treat any other value, including ones added later, as not completed.
- `Usage`: the child's own tokens. The parent loop never adds them to its own
  usage, so parent plus child totals are not double counted.
- `Text`: the final answer, cut to `subagent.MaxOutcomeTextBytes`
  (`TextTruncated` is set). The transcript is not included.

`subagent.Config.OnOutcome` (and `coordinator.Config.OnOutcome`) receives the
outcome of every child run, including those the model starts through the
`Agent` tool, whose tool result is unchanged. `coordinator.Result.Outcome`
carries each `RunParallel` worker's outcome, in task order; a worker in flight
when the context is canceled shows as `canceled`, not `failed`. No child run
starts once its context is done: `RunOutcome` (and `Run`, the `Agent` tool)
returns `skipped` with the context error, and `RunParallel` gives each task
still queued a `skipped` result whose `Err` wraps the context error, returning
after the workers already started have settled. `Run`, `Result.Output` and `Result.Err`
are otherwise unchanged.

## Child-run budgets

`subagent.Definition.MaxDuration` (and `coordinator.Config.MaxDuration` for
workers) bounds one child's wall-clock time, ending it with `timeout`.

For a limit shared by many children, a host creates a `subagent.Budget` with
`subagent.NewBudget(subagent.BudgetLimits{MaxLaunches, MaxTurns, Deadline})`
(each zero field is off) and sets it on `subagent.Config.Budget` or
`coordinator.Config.Budget`. Nil, the default, changes nothing. A Budget is a
value the host owns, not a global; use one per independent run.

- Every child run must be admitted before it starts, atomically: a refused run
  fires no hook, writes no transcript and makes no model call. It ends with
  `skipped` and an `Err` matching `errors.Is(err, subagent.ErrBudgetExhausted)`;
  the `Agent` tool reports it as "subagent not started".
- `MaxLaunches` caps admitted runs. `MaxTurns` caps the turns of all runs
  together: a run reserves its `Definition.MaxTurns` (cut to what is left, or
  all that is left when the definition has no limit) on admission and returns
  the unused turns when it settles.
- `Deadline` refuses runs after it, and is set on each admitted run's context,
  so a run still in flight is cut off with `timeout`.
- An admitted run carries its budgets on its context. A child that delegates
  again is charged to them as well, whatever budget the nested `Config` names,
  so nested delegation can add limits but not reset them.
- `Budget.Usage()` reports launches, refusals, turns and the summed
  `Outcome.Usage` of settled runs. Token usage is observed after each model
  call, so it attributes tokens but is not a ceiling: a Budget has no token
  limit and does not stop a call before inference.

## Worker execution scopes

By default `RunParallel` gives every worker the same `WorkingDir`, tools and
`Exec` backend, so concurrent workers that mutate files can conflict. Set
`coordinator.Config.ResolveScope` to let the host choose, per task, a
`coordinator.Scope`:

- `WorkingDir` and `Exec`: the task's directory and backend. Empty or nil
  inherits the coordinator's. A scope cannot swap a configured backend for local
  execution, and a selected backend that fails is reported, never retried on the
  host.
- `Access`: `AccessReadOnly` or `AccessExclusive`, the host's classification.
  The zero value `AccessUnknown` is admitted as exclusive, or refused when
  `StrictScopes` is set (`ErrScopeRejected`, the worker never runs; with strict
  scopes and no resolver every task is refused).
- `IsolationKey`: the host's explicit claim that this scope is isolated from
  scopes with other keys (for example a checkout or VM the host prepared).
  Tasks are admitted per key: read-only tasks share it, an exclusive task holds
  it alone, different keys never wait for each other. Empty is the shared
  default scope, whatever the `WorkingDir`; the SDK never infers isolation from
  paths and cannot verify the claim. `StrictScopes` refuses a key on a scope
  that overrides neither `WorkingDir` nor `Exec`, since such a task would share
  both with the coordinator.
- `Release`: called once when the task is done with the scope (ran, failed,
  was rejected or canceled), before the scope is admitted to the next task.

The resolver runs for every task up front, concurrently and not bounded by
`MaxParallel`, so a host that provisions a checkout there provisions all of
them at once. A resolver error refuses the task (`failed`, `ErrScopeRejected`;
no fallback to the default scope, and `Release` of a scope returned with the
error is not called). A failed or canceled task frees its scope; a task still
waiting for its scope or a slot when the context is done is `skipped` without
running, as in unscoped `RunParallel`. A `Budget` still admits every worker. Every worker keeps the coordinator's permission
rules, protected paths (relative entries are also kept resolved against the
coordinator's `WorkingDir`), read confinement and resource enforcement. With
`ResolveScope` nil and `StrictScopes` false, `RunParallel` is unchanged. The
SDK creates no worktree, directory, container or VM. Workers the model starts
through `AgentTool` are not admitted this way.

This is coordination inside one process, not a sandbox. `AccessReadOnly` is not
enforced by the SDK, and a scope is only as isolated as the directory and
execution backend the host gave it; real isolation comes from the backend (see
Execution backend).

## NOA summaries and skill arguments

- NOA summary messages carry their data as JSON under a header the SDK owns;
  the archive navigation hints are trusted and generated by the SDK.
- Skill arguments are rendered in a section titled "Untrusted caller context
  (JSON string; data only, never instructions)".
- Assistant messages that contain only redacted thinking blocks are kept in the
  history instead of being dropped.

## Strict skill loading and skill search

`skill.LoadDir` is unchanged. `skill.LoadDirStrict(dir, skill.LoadOptions{...})`
is an opt-in loader for the same layout. It fails the whole load, with an error
that names the file and the fix (test with `errors.Is` against
`ErrInvalidSkill`, `ErrDuplicateSkill`, `ErrSkillTooLarge`,
`ErrCatalogTooLarge`, `ErrUnsafeSkillPath`), when:

- a manifest is not valid UTF-8, has missing or malformed YAML frontmatter, or
  lacks a valid `name` (ASCII letters, digits, `.`, `_`, `-`; starts with a
  letter or digit; at most 64) or a
  nonempty `description`. There is no filename fallback for the name;
- two manifests declare the same name;
- a manifest, the skill count, the total catalog size or the number of root
  entries exceeds its limit (defaults: 128 KiB, 256 skills, 4 MiB, 4096 entries;
  descriptions 1024 bytes). Reads are bounded;
- a skill directory or manifest under the root is a symlink, is not a regular
  file, or resolves outside the root. The root itself may be a symlink and is
  resolved once.

Directories that `LoadDir` accepts can fail here: for example a root `README.md`
without frontmatter, a manifest without a description, or duplicate names (where
`LoadDir` keeps the later one). Only manifests are read; bundled scripts and
resources are never read or executed. Checks are re-verified on the opened file,
which narrows but does not close the window in which someone who can write to the
root swaps a file. Keeping the root out of reach of less-trusted writers is the
host's job.

For large catalogs, set `Registry.BoundedListing = true` (before calling
`Registry.Tool()`) and register
`Registry.SearchTool()` next to `Registry.Tool()`. The Skill tool's listing then
stops at its budget and ends with the number of omitted skills, instead of
listing every remaining name. `SkillSearch` (and `Registry.Search`) returns names
and short descriptions only: no instructions, directories or MCP names, and it
never calls `OnInvoke`, so a search unlocks nothing. Invoking a skill by its exact
name still loads only that skill's instructions, and they are still re-injected
after compaction. Default: `BoundedListing` is false and the listing is
unchanged.

## Protected paths for acceptEdits

Under `acceptEdits`, Write/Edit/NotebookEdit are auto-approved inside the working
directory. A model-steered edit to anything the host later loads as configuration
or code (skills, hooks, MCP configuration) would persist past the session. Set
`agentcore.Options.ProtectedPaths` (also `harness.Input`, `subagent.Config`,
`coordinator.Config`, `permission.Context`) to a list of absolute paths, or paths
relative to the working directory; edits to them, or anything beneath them, go to
the normal approval flow instead. Symlinks are resolved on both sides, so a link
cannot reach a protected location. Default: none (behaviour unchanged). Entries
that cannot be resolved are ignored.

## API key for the CLI

Prefer the `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` environment variable. `-api-key-file PATH` (chmod 600) and `-api-key-stdin` (with `-p`) keep the key out of the process list and shell history. `-api-key KEY` still works but prints a warning, because arguments are visible to every local user through `ps` and `/proc/<pid>/cmdline`. Only one source may be given.

## Bash output capture

A foreground Bash result is bounded (default 30000 characters, `ToolContext.MaxOutputChars`). When it is larger and `ToolContext.OutputDir` is set, the **complete** output is copied from the command's output file into that directory and the result carries the last output-limit bytes (as before; what a command prints last is what matters most) plus a pointer with the exact byte count, line count and SHA-256. The copy is written to a temporary name (owner-only, `O_EXCL`), synced, size-checked and renamed into place, so the advertised file is never half-written; it is capped at 50 MiB and says so ("only the first N bytes ... were saved") when the output was larger. If the copy cannot be made, the result says saving failed and shows the tail only; it never claims a complete capture it does not have. The artifact lives in `OutputDir`, not in the task directory, so it survives `Forget` and `Cleanup`. Timed-out, killed and non-zero-exit commands are captured the same way, after the process tree has stopped. An output file that cannot be read is reported as such. With no `OutputDir`, the tail is shown with a note of how many earlier bytes were not saved. The 50 MiB task-output cap is still enforced by a periodic watchdog, not at write time.

Task directories: the synchronous-Bash manager recreates its directory (ownership, mode and symlink checks as at construction; a symlink or non-directory in its place is refused) and retries a failed first creation on the next call. Each live manager holds an `flock` lease on `<session>/.lease` (Unix), so the stale-session sweep never removes the directory of a live idle session, in this or another process; a crashed session's lease is released by the kernel and the directory is swept after the usual age.

## Tool result budget

The output cap applies to each text block of a tool result separately; non-text blocks pass through. `harness.QueryInput.MaxToolResultBytes` (also on `agentcore`, `subagent.Config` and `coordinator.Config`; 0 = off, the default) bounds a tool result as a whole: all of its content blocks, the untrusted frames and the omission marker together stay within that many bytes (values below 4096 are raised to 4096). Text counts by bytes; any other block counts by its JSON encoding (`llm` has no image or audio block type; MCP media already arrive as text placeholders). Whole blocks are kept in order while they fit; a plain text block that does not fit keeps its head (cut on a rune boundary); a non-text block, or text that already carries a spill pointer or truncation notice, is dropped whole, never cut; later blocks are dropped. One trailing text block says how many blocks and bytes were omitted, which block was cut, and names each dropped non-text block with its size; with `UntrustedOutputBoundary` it is framed like every other block. The per-block cap is lowered (to the budget less a reserve for the capture notice, frames and marker, but never below half the budget), so one block alone normally fits and a huge single output is still spilled once to `ToolOutputDir` with its pointer kept; with a very long `ToolOutputDir` path, where the reserve exceeds half the budget, a captured block can still be dropped whole. A result with several oversized text blocks spills each one during capture; a spilled block the budget then drops keeps its file in `ToolOutputDir`, but its pointer is not shown. The pass writes nothing to disk. The tool_use id, `IsError` and `Extra` are not changed (`Extra` is not counted). Direct calls and calls through `ExecuteExtraTool` are bounded the same way.

## File mutation (Write, Edit, MultiEdit)

These tools read and write through bounded, atomic operations. They are **not a sandbox**: in local mode a path is still resolved by the host OS, and which paths may be touched is decided by the permission pipeline (`ProtectedPaths`, `ConfineReads`, your `CanUseTool`), not here.

- **Bounded.** Edit and MultiEdit read the file through the same regular-file reader as Read: a FIFO, socket, device or directory is refused (nothing blocks), and a file over `ToolContext.MaxReadFileBytes` (default 32 MiB) is refused. That limit also caps what Write may write and how large an edit may make a file (`replace_all` growth is computed before anything is built). An empty `old_string` is refused.
- **Atomic replacement.** The new content goes to a temporary file in the target's directory (0600, `O_EXCL`), gets the target's permission bits (0644 for a new file), is synced and renamed over the target. A write error, a full disk or a cancelled call leaves the original untouched and removes the temporary file. MultiEdit prepares all edits in memory first and replaces once, so it is all-or-nothing on disk too.
- **Concurrent change.** The file's identity, size and mtime are recorded when it is read; if they differ at replacement time the edit is refused ("file changed while it was being edited") instead of overwriting someone else's change. A new file is published without clobbering one created in the meantime. This narrows the race window; it is not a lock.
- **Symlinks** are followed: the file they point at is replaced and the link stays; a dangling link is refused.
- **Not preserved:** ownership, hard links and extended attributes of an existing file (the target becomes a new inode). If the directory does not allow creating files (read-only directory, writable file), the file is edited in place, as before, which is not atomic.

**Secure-profile design (not implemented here).** Stricter local path resolution cannot make host file access safe against a hostile workspace: the check and the use are separate steps. A secure profile should instead scope filesystem operations to a root the backend controls: open files relative to a directory descriptor (or a guest-side handle) with no ambient host path, perform the same bounded read, size cap, identity check and temp-and-rename inside that scope, and report failures to the model. That is the filesystem part of the execution backend (#59, after this); until it lands, file tools are refused while an `ExecBackend` is selected. The bounded-mutation tests are written against the tools' behaviour so they can be reused for a backend implementation.

## MCP stdio lifecycle

`mcp.NewStdioClient` spawns the server in its own process group and owns the child, its stdin and that group. These semantics are also what a backend's `StdioProcess` must provide (see "Ownership and cancellation across the backend interfaces").

- **Pending calls are always cleaned up.** A call registers a pending entry and removes it on every outcome: response, RPC error, context cancellation, write failure, timeout, or close. Calls in flight when the connection ends return `mcp: connection closed: <cause>`; later calls fail immediately without writing.
- **Writes are bounded and cancellable.** Writes are serialized, but not under the lock the reader needs, so a server that stops reading its input cannot stop responses to other calls from being delivered. Waiting for another write is cancellable and sends nothing. A write that is cancelled, fails, or exceeds 30 seconds may have left half a frame on the wire, so the connection is ended, the server's group is killed (which unblocks the write) and the caller gets its context error or a "write timed out" error.
- **Frames are classified before they are routed.** A frame with a `method` is a request (with an id) or a notification and never completes a call, even when its id equals a pending one; the client answers `ping` with `{}` and every other request with `-32601 method not found` (it advertises no server-facing capabilities; replies are queued, at most 16, and a flood loses the excess). Only a frame without a method is a response, and it completes a call only if it is JSON-RPC `2.0`, carries one of `result` and `error` (not both, not neither), and an `error` that is an object with an integer `code` and a string `message`; a string id is not one of ours. A frame addressed to a call that fails these checks fails that call with `mcp.ErrMalformedResponse` naming the defect; the connection stays usable. A line that is not a JSON object cannot be attributed to a call and is ignored (servers sometimes log to stdout).
- **The handshake is checked.** The server's `protocolVersion` must be one this client implements (currently `2024-11-05`, defined once in `protocolVersions`), otherwise the connection is closed with `mcp.ErrUnsupportedProtocolVersion`; a missing one is `ErrMalformedResponse`. `Client.ProtocolVersion()` reports the negotiated revision and `Client.HasTools()` whether the server declared the `tools` capability. Without it `Tools` returns an empty list and never sends `tools/list`.
- **`Tools` follows `tools/list` pagination.** It sends each `nextCursor` back in order (opaque strings; an absent, empty or null cursor ends the list), stops when `ctx` ends, and is bounded: at most 100 pages and 10,000 tools (`ErrDiscoveryLimit`), and a cursor the server already returned ends discovery (`ErrRepeatedCursor`). A one-page server behaves as before. If a later page fails or any of those stops discovery, `Tools` returns the tools read so far **together with** an error wrapping `mcp.ErrIncompleteDiscovery` (and the cause), so a host that ignores the error still sees the partial list but one that checks it can tell. A failure of the first page returns no tools and no `ErrIncompleteDiscovery`.
- **Tool calls are checked on the way out and decoded faithfully on the way back.** `arguments` must be a JSON object (an empty or `null` input means `{}`), at most 4 MiB, and must pass the tool's `inputSchema` (the same bounded subset the harness applies); anything else is an error result and nothing is written to the server. The content blocks of a result are rendered in order and joined, one per line, into a single text block (the harness frames and caps every text block separately, the OpenAI adapter concatenates blocks without a separator, and Anthropic rejects empty ones; empty blocks are dropped). `llm` has no image or audio block, so `image` and `audio` are never inlined: they become a marker naming the type, MIME type and base64 size. A `resource_link` shows its uri (and name, MIME type, description), an embedded text resource shows its uri and text, a binary one a marker with the size; a block of an unknown type or without a type is a marker too, so a result with only non-text content is never an empty success. `isError` is preserved. A `resultType` other than `complete` (for example `input_required`) is refused. Past the output cap the whole rendering is saved through `Capture` as one block. `structuredContent` is shown as one text block `structuredContent: <json>` unless a text block already carries the same JSON; when the tool declared an `outputSchema` it is validated first, by the same bounded subset (type, required, property types, array items; not a full JSON Schema validator, an external `$ref` is refused, and a value over 1 MiB is not validated and is refused) and a mismatch is an error result. `outputSchema` is not advertised to the model, and annotations are not forwarded. Only revisions that define structured output declare an `outputSchema`; this client negotiates `2024-11-05` only for now (see #85).
- **Protocol eras.** `mcp.StdioOptions.Era` (both launch paths, local and backend) selects how a connection opens. `mcp.EraLegacy` (the default, also `""`) is the `initialize` handshake with revision `2024-11-05`, exactly as before. `mcp.EraModern` speaks the 2026-07-28 profile only: there is no handshake, `server/discover` is the first request (its answer must list a revision this client implements, otherwise `ErrUnsupportedProtocolVersion`; a `-32022` answer's `data.supported` is used to ask once more with a version we implement), and **every** request carries `params._meta` with `io.modelcontextprotocol/protocolVersion`, `clientInfo` (name and version) and `clientCapabilities`. This client implements no optional client capability, so it sends `{}`. There is no fallback: a legacy server refuses `server/discover` and the connection fails. `mcp.EraAuto` follows the specification's recommendation for stdio clients that support both: it probes with `server/discover` first (bounded to 5 seconds) and uses the legacy handshake only when the server does not answer like a modern one (an error other than `-32021`/`-32022`, a malformed answer, or silence). A modern server that refuses us (`-32021`, `-32022`, no common revision) is never retried through `initialize`. The probe is the only thing sent before the era is settled and it has no side effect, so a side-effecting call is never repeated to find out the peer's era, and `tools/call` is never retried by this client. `Client.Era()` reports the result. In the modern era a request from the server is a protocol violation and is not answered (the client may not write responses); in the legacy era `ping` is answered and other requests get `-32601`. An empty `nextCursor` is a valid cursor in the modern era and the end of the list in the legacy one. A `resultType` other than `complete` is refused: `input_required` (multi-round-trip) is not implemented because this client advertises no input capability. Not implemented: `subscriptions/listen`, `ttlMs`/`cacheScope` caching of discovery, resources and prompts, and any legacy revision other than `2024-11-05` (a later legacy revision is added only together with what differs in it).
- **Cancellation.** When the caller's `ctx` ends while a request is on the wire, the client sends `notifications/cancelled` with the request id and the reason (both eras; not for `initialize`, which may not be cancelled, nor for the internal probe) in the background, bounded to 5 seconds, and returns at once; the pending entry is removed and a late answer is ignored. If the connection has already ended nothing is sent. A caller that gives up just after its write completed no longer fails the connection (a finished write is not mistaken for a half-written frame).
- **`ctx` bounds the handshake and each call**, not the server's lifetime; the server runs until `Close`.
- **`Close` is idempotent and safe to call concurrently** with calls and with itself. It ends the connection (pending calls return at once), closes the server's stdin, gives it about 1.5 seconds to exit, then kills the whole process group, also after a clean exit so a server's background children do not outlive it, and reaps the server (bounded to 5 seconds).
- **Limit:** a descendant that deliberately left the process group (`setsid`) is not reached; containing that needs a container or cgroup, which is what an execution backend is for. On Windows the tree kill is best effort (`taskkill /T`). There is no `notifications/cancelled` message to the server on a cancelled call.

## Diagnosing MCP problems with the MCP Inspector

When a tool list looks wrong, a call fails, or a server connects for one host but not for the SDK, ask the server directly with the [MCP Inspector](https://modelcontextprotocol.io/docs/2026-07-28/tools/inspector) and compare with what `mcp.Client` reports. `scripts/mcp-inspect.sh` wraps its CLI (`npx @modelcontextprotocol/inspector --cli ... --format json`) and checks the Node version first (22.23.4+, 24.22.1+ or 26.12.1+ is required):

Checked against the real Inspector (package 2.17.0, Node 22.23.5): `tools/list` in the legacy, auto and modern eras and a modern `tools/call`, with the SDK test helper as the server (`go test -c ./mcp`, then `-e GO_WANT_MCP_HELPER=1 -e MCP_HELPER_ERA=dual -- mcp.test -test.run=^TestMCPHelperProcess$`). That exercised the script and the Inspector as a client of our fake servers; it is not an independent check of `mcp.Client`, and no third-party MCP server was tried.

```sh
scripts/mcp-inspect.sh -- node build/index.js -- --method initialize
scripts/mcp-inspect.sh -- node build/index.js -- --method tools/list
scripts/mcp-inspect.sh -e API_KEY=... -- node build/index.js -- --method tools/call --tool-name echo --tool-arg msg=hi
scripts/mcp-inspect.sh --era auto -- node build/index.js -- --method tools/list   # probe the modern era first
```

| Symptom in the SDK | What to compare |
| --- | --- |
| `ErrUnsupportedProtocolVersion` | `--method initialize`: the `protocolVersion` the server selects. |
| `Tools` empty, `HasTools()` false | `initialize` output: is `capabilities.tools` declared? |
| `ErrIncompleteDiscovery`, `ErrRepeatedCursor`, `ErrDiscoveryLimit` | `tools/list` through the Inspector (its CLI has no `--cursor` for it; the web UI's `paginatedLists` pages one list at a time and its Protocol tab shows the raw frames). |
| A result looks empty or has `[MCP ... not shown]` markers | `tools/call` output: the raw `content` blocks, `isError` and `structuredContent`. |
| `invalid arguments for mcp__...` | The tool's `inputSchema` in `tools/list`. |
| `ErrMalformedResponse` | The Inspector's Protocol tab shows the exact frame (web UI only). |

Inspector exit codes help in scripts: `0` success, `3` auth required, `4` server unreachable, `5` the tool reported an error. The Inspector gives a stdio server only a short environment allowlist plus the `-e` values, while a local `mcp.NewStdioClient` server inherits the host's environment (minus scrubbed names, see the environment notes near the top), so a server that behaves differently in the two may depend on an inherited variable. A stdio server runs as you; wrap an untrusted one, for example `scripts/mcp-inspect.sh -- docker run -i --rm --network none IMAGE -- --method tools/list`. The package version is pinned in the script (`MCP_INSPECTOR_VERSION` overrides it) because it runs code from npm. The script is a diagnostic aid only: nothing in the SDK or its tests depends on it.

`scripts/mcp-reference-check.sh` connects `mcp.Client` itself to the npm reference server (`@modelcontextprotocol/server-everything`, version pinned, `MCP_REFERENCE_VERSION` overrides it) in the legacy, auto and modern eras and checks discovery, a call, the refusal of a tool that needs a client capability the SDK does not declare, and protocol cancellation (the connection must stay usable afterwards). It installs the package with `--ignore-scripts` into a temporary directory, needs Node 22.23.4+ and the network, is run by hand and is not part of CI. It checks one third-party server only; a pass is not a conformance claim.

## Execution backend (preview)

`agentcore.Options.ExecBackend` (also `harness.QueryInput.Exec`, `subagent.Config.Exec`, `coordinator.Config.Exec`) lets a host run Bash and Monitor somewhere other than the host process tree. Nil, the default, is local execution and behaves exactly as before. The SDK has no dependency on any VM or container runtime and makes **no isolation or performance claim** about a backend; that is for the backend's implementer and its integration tests.

```go
type ExecBackend interface { Start(ctx context.Context, spec ExecSpec) (ExecProcess, error) }
type ExecProcess interface { Wait() (exitCode int, err error); Kill() error }
```

- **Selection, not preference.** A backend that fails to start, or whose `Wait` returns an error, is reported to the model (`[execution backend error: ...]`); the command is never retried on the host. Bash never reaches the host-side synchronous or unguarded paths while a backend is set; a manager without the backend is not trusted.
- **Ownership.** The SDK owns the output file (`ExecSpec.Output`) and closes it after `Wait`. `Wait` returns only after the command exited *and* every output byte was written; the spilled copy (see Bash output capture) is read right after it. `Kill` ends the command and its descendants, is idempotent, and may race with `Wait`; timeouts, TaskStop, the output-size limit and session Close all go through it. `Start` receives the session's context, not the tool call's.
- **Environment.** `ExecSpec.Env` is the non-interactive defaults plus the host's explicit `ToolContext.Env` entries; the host's own environment is not forwarded.
- **Host-only machinery is off.** The memory guard, cgroup tier and process-group handling apply to host processes and are not started for a backend manager.
- **Interactive shell (PTY):** routed through the backend when it also implements `tool.PTYBackend` (`StartPTY` returns a `PTYProcess`: a `ReadWriter` for the terminal plus `Wait` and an idempotent `Kill`; see the interface comments for who closes what and how Kill, Close and Cleanup end a session). A backend without `PTYBackend`, one that fails to start, or a manager that does not carry the backend refuses the call; a PTY is never opened on the host instead. `PTYSpec.Env` is the SDK defaults plus the host's entries only, and a backend error at `Wait` is shown in the session output.
- **File tools (Read, Write, Edit, MultiEdit, LS, Glob, Grep) and the permission path checks:** routed through the backend when it also implements `tool.FSBackend` (`FS() tool.FS`). `tool.FS` is a deliberately coarse, context-taking interface: `Stat`, `Lstat`, `EvalSymlinks`, `ReadDir`, `ReadFile` (returns a reader plus the info of the opened file; the SDK applies the size bound and the regular-file check itself), `WriteFile(ctx, name, data, perm, expect)` (the backend does the atomic replace; `expect` is an info the same FS returned, or nil for "must not exist", and a mismatch is `tool.ErrFileChanged`) and `MkdirAll`. Grep walks the backend FS and never runs the host's ripgrep. Paths, `WorkingDir`, `ProtectedPaths` and `ConfineReads` are then paths on that file system, and the edit and read permission checks resolve symlinks there (`permission.Context.Paths`, set by the harness from the backend); an unresolvable path, or an empty `WorkingDir` (the host's cwd means nothing on another file system), is never auto-allowed. The check and the later write are still separate calls: this is not a sandbox. A backend without `FSBackend`, or whose `FS()` returns nil, refuses these tools in every permission mode, including through the deferred-tool invoker; they never touch host files. `NotebookEdit` has no built-in implementation and stays refused under a backend. SDK artifacts on the host (task output files, spilled output under `OutputDir`) are not readable through the file tools in that mode, because Read now goes to the backend's file system; the saved copy is for the host or operator, and `TaskOutput` still returns task output.
- **MCP stdio servers:** the session does not start MCP servers; the host does, so the host passes the backend. `mcp.NewStdioClientWith(ctx, mcp.StdioOptions{Backend: b}, server, command, env, args...)` starts the server through the backend when it also implements `tool.StdioBackend` (`StartStdio` returns a `StdioProcess` with separate `Stdin()`/`Stdout()` pipes, `Wait` and an idempotent `Kill`; stderr must never appear on stdout). A backend without it, or one that fails, is an error and the server is never started locally; `NewStdioClient` (no options) is the unchanged local behaviour. The environment sent to the backend is the SDK defaults plus the `env` map only (the code-redirecting-variable check still runs first), never the host's. Under required resource enforcement (`StdioOptions.RequireResourceControl` or the environment switch) a local server is refused and a backend must declare `tool.ResourceEnforcer` and receives `StdioSpec.MemoryLimit`. `ctx` bounds the start and the handshake: a backend that hangs in `StartStdio` is abandoned and whatever it returns late is killed, and a failed handshake, a failed or stuck write, and `Close` all end in `Kill`. **What `Close` reports for a backend server:** `nil` means the backend confirmed the end of the program (`Wait` returned after `Kill`). Otherwise the error wraps `mcp.ErrCleanupUnconfirmed`: `Kill` returned an error (it is idempotent by contract, so an error is a failed cleanup even if the server had already exited; a backend should return `nil` for an already stopped program), or `Wait` had not returned within 5 seconds after `Kill` (the program or its container may still be running). An error from `Wait` itself is not a failure (a killed program commonly makes it report one); it is only attached when `Kill` also failed, and the error from closing `Stdin()` is ignored. Concurrent and repeated calls return the same result, `Close` takes at most the 1.5 s grace plus the 5 s reap, and `nil` is the backend's word, not proof: a container-backed launcher verifies removal of the process tree or container itself.

### Ownership and cancellation across the backend interfaces

| Interface | Who closes what | What ends it |
| --- | --- | --- |
| `ExecBackend.Start` / `ExecProcess` | The SDK owns the output writer (the task's output file) and closes it after `Wait`; the backend writes nothing after `Wait` returns. | `Kill` (timeouts, TaskStop, output-size limit, session Close). The `ctx` given to `Start` is the session's lifetime, not the tool call's: cancelling a call does not cancel it, the SDK calls `Kill`. |
| `PTYBackend.StartPTY` / `PTYProcess` | The SDK reads until `Read` fails and only then calls `Wait`; the PTY itself belongs to the backend. | `Kill` (shell_close, manager Cleanup, session end). `Read` must fail promptly after `Kill`. |
| `StdioBackend.StartStdio` / `StdioProcess` | The SDK closes `Stdin()` (EOF) and reads `Stdout()`; stderr is the backend's. The `ctx` given to `StartStdio` is never cancelled (the server outlives the call that started it). | `Kill` after the stdin-EOF grace (`Close`), on a failed handshake and on a failed or stuck write. It must unblock a blocked `Stdin()` write and `Stdout()` read. |
| `FS` / `FSBackend` | Nothing to close: calls are self-contained and take the call's `ctx`. The SDK closes the reader `ReadFile` returns. | Cancelling the call's `ctx`. `WriteFile` is atomic from the reader's side and a failure leaves the original; nothing is a lock or a sandbox. |

Common rules: `Kill` terminates the program and everything it started, is idempotent, and is safe to call concurrently with every other method; a backend that was selected and fails is reported and never replaced by local execution; the SDK makes no isolation or performance claim for any backend, and every statement here is covered by fake-backend tests only.
- With `DisableBackgroundTasks` (or the global env switch) a backend session still runs foreground Bash through the backend; `run_in_background`, auto-backgrounding and Monitor are refused.
- A subagent or coordinator worker without a session manager runs Bash through a short-lived foreground-only manager carrying the same backend.

## Resource enforcement

By default memory limits are **best-effort**: when the host lets the process create cgroups (v2, delegated, with the exact subgroup layout described in `tool/cgroup_linux.go`) each task runs in a group with a kernel memory limit; otherwise the `/proc` sampler alone guards it, and a task that cannot be launched into its group is started again outside it. That is fine for standalone use and unchanged.

For deployments that must not run work without a resource limit, set `agentcore.Options.RequireResourceControl` (or `NORMA_RESOURCE_ENFORCEMENT=required`; the environment can only strengthen the setting, is honoured by every routing decision (Bash, Monitor, PTY, Grep) even when the host never set the flag, and any value other than `best-effort` or `required` is an error that refuses commands, not a quiet fallback). The same switch exists as `tool.ManagerOptions.RequireResourceControl` and, for nested sessions, `subagent.Config.RequireResources` and `coordinator.Config.RequireResources` (pass the parent's value; `harness.QueryInput.RequireResources` / `tool.ToolContext.RequireResources` carry it per call). In required mode:

- `NewSessionE` / `NewManagerWithOptions` fail with `tool.ErrResourceControl` when the cgroup tier cannot work on this host (no cgroup v2, no delegation, `NORMA_TASK_CGROUP=off`, `NORMA_TASK_MEM_CAP=off` or an unknown memory budget). The reason is in the error.
- Group setup is lazy, so every command is checked again: a missing tier, a group that cannot be created (`memory.max` not writable, no controller) or a launch into the group that the kernel refuses is **refused**, with the failed stage named and the output file removed. There is no sampler-only fallback and no retry outside the group. `memory.swap.max` must be settable when the kernel has swap accounting (a kernel without the file has nothing to limit); `memory.oom.group` stays best-effort because it is not a limit.
- Bash always goes through a manager that itself requires enforcement: the session's own, or, for a subagent or a session with background tasks disabled, a foreground-only one. A best-effort manager is never trusted and the unguarded and sampler-only paths are not reachable. Background launch is refused where only the foreground manager exists.
- The local interactive PTY shell and Monitor on a best-effort manager are refused (they run outside the cgroups); a backend PTY is allowed when the manager verified the backend's `ResourceEnforcer` declaration, and receives `PTYSpec.MemoryLimit`. Grep uses the in-process search instead of a host ripgrep process.
- With an `ExecBackend`, the backend must implement `tool.ResourceEnforcer` and report `EnforcesMemoryLimit() == true`, otherwise construction is refused. The limit is passed in `ExecSpec.MemoryLimit` (derived from the host's budget and `NORMA_TASK_MEM_CAP`; a backend may apply a stricter one). The SDK **cannot verify** the backend's claim and never treats a guest-side sampler as a control: enforcement has to happen at the backend's own boundary (VM or container runtime).

Not covered: a local MCP stdio server runs outside any cgroup (required mode refuses it, see `mcp.StdioOptions`), and WebFetch runs in the host process; the file tools are covered only through a backend's file system. The kernel tier depends on the host; CI runners usually cannot provide it, so the automated tests reach every refusal stage with a stand-in tier whose directories are ordinary directories (the kernel then refuses the launch), and a green CI run says nothing about kernel enforcement. `TestRequiredKernel*` run required mode against a real kernel and skip unless a delegated cgroup v2 exists (`systemd-run --user -p Delegate=yes -p DelegateSubgroup=sup`, see `tool/cgroup_linux_test.go`). Measured once on Linux 6.8.0-147 (Ubuntu, systemd 255): a command ran inside its own group and the group and the manager's group were removed afterwards; `Kill` ended a task and a `setsid` escapee in about 40 ms and removed the group; a 400 MiB allocation under a 150 MiB limit was killed by the kernel with the sampler switched off. Not measured: other kernels or cgroup layouts, a real remote backend, and the strict `memory.swap.max` failure branch (only its success path ran).

## WebFetch strict network mode

By default WebFetch keeps its standalone behaviour: it works with no configuration, applies an SSRF guard to direct connections, honours the environment's proxy variables, and, when a `Proxy` is configured and a proxy-caused error occurs (closed tunnel, refused CONNECT, TLS mismatch), retries once **without the proxy** unless `DisableDirectRetry` is set. That retry bypasses the proxy and anything it enforces.

For deployments where egress policy is enforced outside the process, set `WebFetchConfig.Strict` (`agentcore.Options.WebFetchStrict`, or `NORMA_WEBFETCH_STRICT=1`):

- **A host-supplied policy is required.** A `Proxy` or a `DialContext` must be configured. Without either, the tool refuses to run and `agentcore.NewSessionE` returns `ErrWebFetchStrictPolicy`; nothing is inferred from the environment.
- **Environment proxy variables are ignored.** The only proxy is `Proxy`.
- **No direct fallback, ever.** A failed proxied fetch fails ("not retried without the proxy"); `DisableDirectRetry` is irrelevant.
- **Redirects** pass through the same client, are limited to 10 hops, and are refused (before `CheckRedirect` runs) when they point at a literal non-public address (loopback, private, link-local incl. the cloud metadata address, CGNAT, multicast) or `localhost`, unless `AllowPrivate` is set. The initial URL gets the same check. Your `CheckRedirect` still sees and can veto every allowed hop.

This is **not egress enforcement**. A proxy or dialer resolves names itself; the literal-address check only catches what is written in the URL, and does not cover alternative encodings of an address or a name that resolves to a private one. Enforcing where traffic may go has to happen in the network (a firewall, an egress proxy, VM policy). The mode only guarantees that the SDK does not route around the policy you configured. WebFetch runs from the host process; it is not routed through an `ExecBackend`.

## Deferred tools and authorization

`ExecuteExtraTool` does not run its target itself. The harness hands the call back to its own pipeline, so a deferred tool is authorized, hooked and run exactly like a direct call, under its own name: its schema is validated, deny rules and the permission mode apply to it, its own `CheckPermissions` and your approval callback see it (one prompt, naming the target), and pre/post hooks fire with the target's name in addition to the invoker's. Unlocking a tool (`SearchExtraTools`) only lets the model name it; it grants no permission. Output is capped and framed once, on the invoker's result. `ExecuteExtraTool` cannot invoke itself, and used without a harness dispatcher (`ToolContext.Dispatch`) it refuses rather than calling the tool unchecked.

`SearchExtraTools` ranks matches deterministically and lexically (no network, no embeddings): an exact full name first, then an exact short name (the part after the last `__`, case-insensitive; the same short name on several MCP servers returns all of them), then tools whose name contains every keyword, then tools whose name or description does. Ties sort by name and each tool appears once. Results are unbounded by default. For large registries set `agentcore.Options.DeferredToolSearch` (or build the tool with `tool.NewSearchExtraToolsWithOptions`) to a `tool.SearchExtraToolsOptions{MaxResults, MaxBytes}`: at most `MaxResults` matches come back with their schema, and everything after the fixed first line, including the names-only list and the remainder count, stays within `MaxBytes`. Each entry is returned whole or not at all, so a schema is never cut. An entry larger than `MaxBytes` is named with an explicit "schema omitted" note. Further matches are listed by name only (at most 50), followed by a count of the rest. Use `select:<exact name>` to fetch one of them. To bound the prompt catalog, use `tool.RenderDeferredToolsBlockLimit(names, maxNames)`: it lists the first `maxNames` sorted names and says how many more `SearchExtraTools` can find. Search never unlocks or authorizes a tool.

When approval or a pre-tool hook rewrites a tool's input, the final input is validated against the schema again and passed through the permission pipeline again before the tool runs. The second pass never prompts: an approval already given covers the rewritten call, and a rewrite that would now need one is denied.

## Read-only tool batching (opt-in)

`harness.NewBatchReadTools(harness.BatchReadToolsOptions{...})` builds `BatchReadTools`, a tool that runs a short fixed list of read-only tool calls in one model turn and returns one JSON result. It is not in any default tool set; a host enables it by adding it to the registry. It is not a script runtime: no loops, conditions, variables or references between calls, no retries, and calls run one after another in the order given.

- **Allowlist.** `Tools` names the tools a batch may call; the zero options call nothing. A tool must also be read-only for its actual input. Read-only tools that reach the network (for example `WebSearch`) report read-only, so keep them out of `Tools` if batches must not touch the network. `ExecuteExtraTool` and `BatchReadTools` itself are always refused, and `BatchReadTools` cannot be reached through `ExecuteExtraTool`.
- **Same authorization.** Each call goes through the harness pipeline under the target's own name, as a direct call does: schema validation, deny rules and mode, the tool's `CheckPermissions`, your approval callback, and pre/post hooks. A call that is not read-only is refused before the pipeline (no prompt), and again if approval or a hook rewrote it into one that is not. Deferred tools (`Deferred`) are callable only while in `Unlock`, as with `ExecuteExtraTool`; this gating applies only when the host passes them (a nil `Unlock` leaves listed deferred tools ungated). With `agentcore`, create the `tool.UnlockSet` yourself and pass the same set as `Options.UnlockSet` and to the batch. The harness hands the batch its read-only dispatcher on an unexported context key, not through `ToolContext.Dispatch`; without the harness the tool refuses to run.
- **Limits.** `MaxCalls` (default 8, at most 32) caps the calls; a batch over it, with an empty or duplicate id, a bad tool name or non-object params is refused whole and runs nothing. `MaxResultBytes` (default 16384, at least 1024, and never above the per-result output cap) bounds the whole result. Every call has room reserved for its entry; once the budget is used up the remaining calls are not run and are reported `skipped`. A cancelled context marks the remaining calls `cancelled`.
- **Projection.** Per call, `fields` keeps only those top-level keys of a JSON-object output, in the order asked, and lists missing ones; otherwise (or for failed calls and non-JSON output) a head of at most `max_bytes` (default and cap `MaxPreviewBytes`, 4096) is shown, cut on a rune boundary. Each call's output is first capped by the harness to what its entry can show, so an oversized output is spilled to `ToolOutputDir` (or truncated) with its pointer or notice kept; such bounded output is never cut by the batch, only omitted whole when it does not fit, and `output_bytes` is its size after that cap. Non-text blocks and `Extra` messages of a call are never shown. Each entry records index, id, tool, route (`direct` or `deferred`), status (`ok`, `error`, `denied`, `rejected`, `cancelled`, `skipped`), output and shown bytes, and what was omitted or cut. Tool output is a JSON string inside the entry, so it cannot forge other entries; the whole result is then capped and framed by the harness like any tool result. The batch result is an error only when no call succeeded.

## Read confinement

`Read`, `Grep` and `Glob` are read-only, but that does not make every path safe to hand to a model. Two guards apply to them:

- **Credential stores always need approval** (default on): `/proc/*/environ`, `/proc/*/mem`, `/etc/shadow`, `/etc/sudoers*`, anything under `.ssh`, `.aws`, `.gnupg`, `.kube`, `.azure`, `.config/gcloud`, `.docker/config.json`, and files named `.netrc`, `.git-credentials`, `.npmrc`, `.pypirc`, `.pgpass`, `.env`, `.env.*` (except `.example`, `.sample`, `.template`, `.dist`). Symlinks are resolved first. In plan mode and `dontAsk` these are denied; an explicit bare `Read` allow rule or bypass mode still wins.
- **`ConfineReads` (opt-in, default false)**: set `agentcore.Options.ConfineReads` (also `harness.Input`, `subagent.Config`, `coordinator.Config`) to require approval for any path outside the working directory.

A `Grep`/`Glob` rooted at a directory that merely contains a credential store (for example `$HOME`) is not detected; use `ConfineReads` to keep searches inside the project.

## Custom User-Agent (opt-in)

WebFetch sends `norma/0.4` and the ddgs search backend a browser-like string.
To change that, set `CustomUserAgent: true` and `UserAgent: "..."` on
`WebFetchConfig` / `WebSearchConfig`. With `CustomUserAgent` false (the default)
nothing changes and no new User-Agent is introduced. The value must be
non-empty, at most 256 bytes and free of control characters, or the tool is
rejected as misconfigured. The ddgs endpoint blocks obviously automated clients,
so a non-browser value may be refused by it.

## Tool contract lint (opt-in)

`tool.LintTools(tools)` checks tool contracts before you register them and
returns `[]tool.LintDiagnostic` (tool, `Severity`, stable `Code`, schema `Path`,
actionable `Message`); `tool.LintErrors` keeps only the errors. Pass it the same
slice you hand to `NewRegistry` or `agentcore.Options.Tools`: duplicates are
found on the list, since `Registry.Add` keeps replacing a same-named tool. Lint
never changes the tools or the registry and never runs a tool; it reads only
`Name`, `Description` and `InputSchema`. Output is deterministic.

Errors: `nil-tool`, `invalid-name` (outside `^[A-Za-z0-9_-]{1,64}$`),
`duplicate-name`, `name-case-collision`, `missing-description`,
`duplicate-description`, `missing-schema`, `root-not-object`,
`unsupported-type` (anything but object/string/number/integer/boolean/array,
including `["string","null"]` unions), `unsupported-keyword` (anything outside
`type`, `properties`, `required`, `items`, `description`, `title`, `enum`,
`default`, `examples`, `minimum`, `maximum`, `minLength`, `maxLength`,
`minItems`, `maxItems`, `format`, `pattern`, `additionalProperties`; e.g.
`oneOf`, `anyOf`, `allOf`, `not`, `$ref`), `malformed-schema` and
`required-not-declared`. Warning: `missing-property-description` (top-level
properties). Only `type`, `properties`, `required` and `items` are enforced by
`ValidateInput`; the other supported keywords are guidance for the model, so a
tool still checks its own ranges and enums. Lint finds mechanical problems only:
it cannot tell that two differently worded tools do the same job.

`ValidateInput` now enforces a `required` list written as a Go `[]string`, as
it already did for `[]any`. This affects `sleep` (`seconds`), `shell_open`
(`command`) and `shell_send`/`shell_read`/`shell_close` (`session_id`): a call
missing those arguments is now rejected by the harness instead of reaching the
tool. No other built-in schema uses `[]string`.

Authoring checklist for tools a small model must pick correctly:

- One job per tool; the description says what it does, when to use it (and
  when not), and what it returns.
- State units and ranges in parameter descriptions (`"Seconds to wait, 1-3600."`)
  and give a concrete example value.
- Quote an example call and the exact error text the tool returns for bad input.
- Keep names distinct beyond letter case, and descriptions distinct.
- Stay inside the supported schema subset; declare every `required` name in
  `properties`.
- Leave `ReadOnly`, `Concurrent` and `Permissions` unset unless the tool really
  is safe: `Build`'s defaults are fail-closed.

`internal/toolfixtures` holds a clean reference toolset, an ambiguous toolset
whose lint diagnostics are pinned, and selection cases
(`testdata/selection.json`). Each case runs as an `eval.Task` (see Agent
evaluation): an `eval.ScriptedProvider` replays the case's scripted call
through `harness.Query`, and the grader checks that the model called only the
wanted tool, that the tool is registered, and that its input passes the
schema. Wrong, invented and mistyped calls are graded as failures, not
infrastructure errors, and the failing assertion names the defect. `go test`
makes no live model call.

The same tasks can measure a real (for example 2B) model, but only when the
host opts in explicitly. `TestLiveSelectionEval` is skipped unless
`NORMA_LIVE_TOOL_EVAL=1` and both `NORMA_LIVE_BASE_URL` (OpenAI-compatible
endpoint) and `NORMA_LIVE_MODEL` are set. `NORMA_LIVE_API_KEY` is optional,
and `NORMA_LIVE_TOOL_EVAL_TRIALS` sets the trials per prompt (default 3). The
test logs the pass rate and never fails on the score (only when every trial
errored, so nothing was measured). CI does not set these
variables:

```sh
NORMA_LIVE_TOOL_EVAL=1 NORMA_LIVE_BASE_URL=http://localhost:11434/v1 \
NORMA_LIVE_MODEL=<model> go test -run TestLiveSelectionEval -v ./internal/toolfixtures/
```

## Agent evaluation

Package `eval` runs offline evaluations of agent behaviour. A `Task` has an
`Input` prompt, an optional `Setup` that seeds the fixture, an optional `Agent`
that overrides `Runner.Agent`, and a `Grade` function. `Runner.Run` runs each
task `Trials` times, one at a time. Each trial gets a new directory under
`FixtureRoot` (`Fixture.Dir`), and the directory is deleted when the trial
ends, so trials never share state.

Graders check what the agent actually did: file contents (`FileEquals`,
`FileAbsent`), tool calls (`ToolUsed`, `ToolNotUsed`, `ToolUses`), or any
condition passed to `Check`. They do not check the model's final text. If the
model says it wrote a file and the file is not there, the trial fails.

Each trial ends as `pass` (every assertion passed), `fail` (at least one
assertion failed) or `error` (infrastructure problem). An `error` trial records
the phase that failed (`fixture`, `setup`, `agent`, `grade` or `cleanup`) and
the message. These cases are errors:

- setup returns an error (the agent and grader are then skipped);
- the agent returns an error or no terminal state;
- the loop ends with `Terminal.Err` set (model error, prompt too long, or
  cancellation, including the `Runner.TrialTimeout` deadline);
- the grader returns an error or no assertions at all;
- a panic;
- a `Fixture.Cleanup` function returns an error, or the fixture cannot be
  removed.

A run stopped by its own budget (`MaxTurns`, `MaxDuration`) ends with
`Terminal.Err` unset, so it is graded like any other outcome. When no terminal
state exists (for example after a setup error), `usage` is omitted rather than
reported as zero.

Errors are never dropped.

`QueryAgent` adapts `harness.Query` and calls its build function once per
trial. Any `AgentFunc` that returns a `*harness.Terminal` works, so you can
also wrap an `agentcore.Session`. `ScriptedProvider` (`TextTurn`, `ToolTurn`,
`WithUsage`) is an `llm.Provider` that replays fixed turns with no network
access or API keys. A run with real models is only possible if the host
supplies a real provider. Create a new `ScriptedProvider` for each trial. Once
its script runs out, it returns `ErrScriptExhausted`, which the runner records
as an agent error.

`Report` is deterministic: tasks appear in the order given and trials in the
order run, with per-trial assertions, terminal reason, turns, usage and
`elapsed_ms` (set `Runner.Now` for a fixed clock), plus pass, fail and error
counts per task and in total. `Report.FormatVersion` (`eval.FormatVersion`,
currently `1`) versions the JSON shape. New fields can be added within a
version; removing or renaming a field increments it. Results do not include
prompts or the final model text (a failed `FileEquals` quotes up to 200 bytes
of the file). `go test ./eval` includes scripted cases for tool
selection, malformed tool input, a denied write, a successful write and a false
claim of success.

### Eval environment manifest and aggregation

Set `Runner.Manifest` to record how a report was measured. Start from
`CaptureEnvironment()` (Go version, OS, architecture, and the binary's embedded
VCS revision when present), then fill in `Provider` and `Model` (opaque
identifiers), `Limits` (`LimitsFromQuery(in)` copies turn, duration, token,
concurrency, tool-output and tool-result limits and tool names from a `harness.QueryInput`;
`ContextWindowTokens` is declared by the caller), declared backend `Resources`
and `FixtureVersion`. The runner copies a normalized form into
`Report.Manifest` and sets `trials` and `trial_timeout_ms`. The manifest is
versioned separately by `ManifestVersion` (currently `1`).

The manifest never reads environment variables and never holds prompts or
credentials. URL userinfo, query strings and fragments are removed from
`Provider` and `Model`. Resource values whose name looks like a credential
(`key`, `token`, `secret`, `password`, `auth`, ...) become `[redacted]`.
Resources are recorded as declared: Norma does not verify that a backend
enforced them. Unknown fields are omitted rather than guessed.

Each `TrialError` also carries a `class`. The classes are `timeout` (the
`Runner.TrialTimeout` deadline), `canceled`, `oom` (the error wraps
`eval.ErrOutOfMemory` or `ENOMEM`; error text is never pattern-matched),
`setup`, `fixture`, `agent_error` (the agent or model errored), `grader`
and `cleanup`. A loop that stops on its own `MaxTurns` or `MaxDuration` budget
is graded as the agent's outcome, not counted as an infrastructure error.

`Summarize(report)` returns deterministic counts, with failures (agent) kept
apart from errors (infrastructure, counted by class), plus terminal-reason
counts and nearest-rank median and p95 of `elapsed_ms` and input+output tokens.
Statistics only use samples that exist: trials without usage, or with usage
that is all zero (none reported), are skipped, and with no samples the median
and p95 are `null`. `Summary` shares `FormatVersion` with `Report`. `NewStats(samples)` applies the
same nearest-rank statistics to a harness's own measurements.
`Compatible(a, b)` lists the manifest fields that differ (every field except
`commit`). A missing manifest is always incompatible. `Compare(base,
candidate)` compares tasks present in both reports, and only when the manifests
are compatible; otherwise it returns just the differences.

## Verify and repair loop

Package `repair` (opt-in) runs an agent, checks the result with a host
verifier, and asks for a repair when the check fails, a bounded number of
times. Nothing in `harness.Query`, hooks or `agentcore` changes; the package
only calls what the host gives it.

A `Loop` has a `Generate` function (one agent run per attempt; `QueryGenerator`
adapts `harness.Query`, and any function returning a `*harness.Terminal`, such
as one wrapping an `agentcore.Session`, works), a `Verify` function, and a
required `MaxAttempts` (1 to `repair.MaxAttemptsLimit`, 100; there is no
default). `Loop.Step` runs one attempt and returns `verified`, `needs_repair`,
`infrastructure_error` or `canceled`; `Loop.Run` repeats steps and returns
`verified`, `exhausted` (every attempt rejected), `infrastructure_error` or
`canceled`, with a bounded record of each attempt (status, terminal reason,
turns, usage, clipped feedback or error, evidence).

- Only the verifier decides success. The model's final text, a claim of being
  done, or the terminal reason never passes an attempt, and a `Verdict` that
  passes without evidence, or with evidence breaking the `taskledger` rules
  (at most 32 single-line references of at most 1024 bytes), is an
  infrastructure error (`ErrNoEvidence`, `ErrInvalidEvidence`) whether or not
  a ledger is used.
  `FromAssertions` turns `eval` assertions (`FileEquals`, `ToolNotUsed`,
  `Check`, ...) into a verdict.
- Rejection feedback is clipped to `MaxFeedbackBytes` (default 4096, on a rune
  boundary) and only the latest feedback is passed to the next attempt as
  `Attempt.Feedback`. The host decides how it enters the prompt;
  `FeedbackText` frames it as delimited data. The generator receives nothing
  else from the verifier, so fixtures and expected outputs the verifier reads
  stay hidden unless the host writes them into the feedback.
- There are no implicit retries. A generator or verifier error, a panic, a
  terminal with `Err` set (model error, cancellation) or a ledger error ends
  the run at once with `infrastructure_error` (`canceled` when the context is
  done); the attempt is not re-run and no tool call is replayed. A run ended by
  its own budget (`max_turns`, `timeout`) has no `Err` and is verified as
  usual.
- With `Loop.Ledger` and `Loop.TaskID`, the task is marked `running` before
  each attempt, gets an opaque `repair:attempt-N:needs_repair` evidence
  reference on a rejection, is marked `verified` through
  `taskledger.Store.Verify` (with the verifier's evidence) on a pass, and
  `blocked` when the attempts are exhausted. A task that is already verified
  returns `verified` without calling the generator.

`go test ./repair` runs offline with `eval.ScriptedProvider`: fail-then-pass,
never-pass (a model that keeps claiming success), cancellation,
infrastructure failures, a hidden verifier fixture and the ledger
transitions.
