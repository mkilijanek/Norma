# ADR 0002: Native GGML backend isolation (NCE-006)

- Status: Proposed (the owner accepts it by merging). The feature stays opt-in
  until NCE-011 measures it.
- Issue: mkilijanek/Norma#104 (NCE-006). Depends on NCE-003 (#101, the
  `llm.CapabilityReporter`, `llm.IdentityReporter` and `llm.Checkpointer`
  interfaces). Related: mkilijanek/ARTEX#562.
- Builds on: [ADR 0001](0001-context-engine-contract.md), section 5 ("Native
  backend stays out of the default build").

## Context

NCE-006 asks for an optional native inference backend on GGML / llama.cpp
that can load a GGUF model on the CPU, tokenize, prefill, decode, stream,
cancel, and save and restore prompt state, all behind the existing
`llm.Provider` interface. ADR 0001 section 5 fixes the constraints:

- the default `go build ./...` stays pure Go and cgo-free;
- the main module's `go.mod` requirements and dependency graph do not change,
  and the consumer-parity check (#61, `scripts/consumer-parity.sh`) keeps
  passing;
- model files are never downloaded implicitly and are loaded only from
  explicit, validated paths.

This ADR picks the isolation boundary. It does not claim any measured
accuracy or speed: no real model has been run for it.

## Options

### (a) Isolated native service: a pinned `llama-server` over HTTP

llama.cpp ships `llama-server`, an HTTP server around the same library. The
host builds or installs a pinned release, chooses the GGUF file, starts the
process and gives Norma its base URL. Norma speaks to it with a pure-Go
adapter:

- generation through the OpenAI-compatible `POST /v1/chat/completions`
  (streamed SSE), which the built-in `llm` OpenAI adapter already parses with
  its bounded SSE scanner. llama.cpp extensions are added to that body:
  `id_slot` (which server slot serves the request) and `cache_prompt`
  (reuse the slot's KV cache for the longest common token prefix);
- metadata through `GET /props` (`chat_template`, `total_slots`,
  `build_info`) and `GET /v1/models` (served model id);
- prompt state through `POST /slots/{id}?action=save|restore` with a
  `{"filename": ...}` body. The server only accepts a bare file name inside the
  directory given by its own `--slot-save-path` flag and answers
  `501 Not Implemented` when that flag is absent;
- `POST /tokenize` and `/detokenize` for later token comparisons (NCE-007+).

These endpoint shapes are what the adapter assumes. They were written from the
llama.cpp server documentation, not checked against a running pinned build;
the adapter parses them leniently and treats anything missing as unknown.
Verifying them against a pinned release is listed as remaining work.

Properties:

- **Default build:** unchanged. The adapter is a normal Go package
  (`llm/llamaserver`) that uses only the standard library and `llm`. No cgo,
  no new module requirement, nothing to vendor.
- **Licences:** llama.cpp and ggml are MIT. Nothing of them is linked into the
  Go binary, so the SDK's licence and SBOM are unaffected. The host that
  ships `llama-server` carries its MIT notice. Model weights have their own
  licences (often not MIT); choosing and complying with them is the host's
  job.
- **SBOM:** the Go module's SBOM is unchanged. The host's deployment SBOM
  lists the pinned `llama-server` build (tag plus commit) and the GGUF file
  by SHA-256.
- **Consumer parity:** unchanged; the package is imported blank by
  `scripts/consumer-parity.sh` like any other and adds no module.
- **Security:**
  - The adapter never downloads, launches or names a model file. It has no
    field for a model path. The host chooses the file when it starts the
    server, so an untrusted model path cannot reach Norma's API.
  - The server must not be started with flags that fetch models (`-hf`,
    `--model-url` and similar) in deployments that require "no implicit
    downloads"; that is a host deployment rule, recorded here, and the
    adapter cannot enforce it.
  - In router or multi-model setups a request's `model` field can select a
    model. The adapter only sends a model id the server itself listed in
    `/v1/models` at construction time.
  - Slot files are named by the adapter from `crypto/rand` hex, never from
    caller input, and the server confines them to `--slot-save-path`.
  - Bounded loading: model size, context and thread limits are server flags
    (`-c`, `-t`, `--mlock`, memory limits of the process or container), set
    by the host. On the Go side every metadata response is read with a 1 MiB
    cap and every stream with the `llm` SSE line and event caps.
  - Process isolation: a crash or out-of-memory in GGML kills the server, not
    the agent. The host can sandbox the server (no network, read-only model
    directory, its own user).
  - No API key is taken from the environment. A key is sent only when the
    host sets one (`llama-server --api-key`).
- **Cost:** one local HTTP hop and JSON encoding per request; process
  management is the host's. Slot save and restore write and read files on the
  server's disk.
- **Limits:** state lives in server slots, which `llama-server` schedules
  itself; Norma can pin a request to a slot but cannot reserve one. A slot
  that another request overwrote only costs a full prefill (the server
  compares tokens before reusing a cached prefix), never a wrong answer.
  There is no HTTP call to delete a saved slot file.

### (b) cgo bindings to a pinned llama.cpp / GGML

A Go package that links llama.cpp with cgo and calls `llama_model_load`,
`llama_tokenize`, `llama_decode`, `llama_state_seq_get_data` directly.

- **Default build:** must never see it. It would have to live in a separate Go
  module (its own `go.mod`, e.g. `github.com/mkilijanek/Norma/native/ggml`)
  and also sit behind a build tag (`norma_ggml`), so that neither
  `go build ./...` in this module nor a consumer that imports only the SDK
  compiles C or resolves it. A build tag in the main module alone is not
  enough: `go mod tidy` and the consumer-parity graph would still have to
  carry any Go-side dependency of that package.
- **Licences / SBOM:** MIT, but now statically linked into the host binary.
  The vendored or submoduled C/C++ sources, their exact commit, compiler and
  BLAS/CUDA backends all enter the host's SBOM, and the notice must ship with
  the binary.
- **Consumer parity:** a second module with its own graph and its own parity
  check; a C toolchain in CI.
- **Security:** GGUF parsing and GGML kernels run in the agent's address
  space. A malformed model file or a kernel bug becomes memory corruption in
  the agent process. Bounded loading must be done in Go before handing a path
  to C (size limits, allowlisted directory, no symlinks out), and cgo calls
  cannot be preempted, so cancellation is only between decode steps.
- **Cost:** no HTTP hop, direct token and logit access (useful for NCE-007+
  comparisons), but a large, fast-moving C API to track and per-platform
  builds (CPU, CUDA, Metal).

### (c) Other

- **A pure-Go GGUF inference engine:** keeps cgo out, but means writing and
  maintaining quantized kernels in Go, with performance far from GGML. Not a
  proof-of-concept-sized task.
- **Ollama or another wrapper server:** another moving layer on top of
  llama.cpp with its own model store and download behaviour (pull on demand),
  which conflicts with "no implicit downloads". It is already reachable
  through the plain `openai` format for hosts that want it.
- **gRPC or a custom RPC to a sidecar:** the same isolation as (a) but a
  protocol Norma would own. `llama-server` already exposes what is needed.
- **WebAssembly build of llama.cpp:** isolates memory safety, but needs a
  Wasm runtime dependency and gives up SIMD/GPU performance.

## Decision

1. **(a) is the default-build-safe path.** NCE-006 ships `llm/llamaserver`, a
   pure-Go, opt-in `llm.Provider` for an external, host-managed
   `llama-server`. It adds no dependency and no cgo, and nothing changes for a
   program that does not construct it.
2. **(b) only if (a) is measured to be insufficient**, and then only in a
   separate Go module behind the `norma_ggml` build tag, with its own CI and
   parity check. This ADR does not create that module.
3. (c) options are not pursued.

### Adapter contract (`llm/llamaserver`)

- `New(ctx, Config)` requires an explicit `http://` or `https://` base URL.
  There is no default URL and no environment fallback for URL or key.
- It probes `GET /props` and `GET /v1/models` once, with bounded reads.
  Malformed or missing metadata fails construction only when nothing usable
  is left (no served model id). Any other missing field stays unknown.
- `Stream` / `Complete` delegate to the built-in OpenAI-compatible adapter
  (same SSE parser, same `MaxStreamLineBytes` / `MaxStreamEventBytes` caps,
  same retry rules), so tool calls work exactly as far as the server's chat
  template supports them (`llama-server --jinja`). Cancellation is the
  request context.
- `ModelIdentity`:
  - `Adapter` is `llama-server`;
  - `Model` is the served model id;
  - `Revision` comes only from the host (`Config.Revision`, e.g. the GGUF
    file's SHA-256), because the server does not report a weights digest;
  - `Template` is `sha256:` of the server-reported `chat_template`;
  - `Tokenizer` is derived only when both the host-pinned `Revision` and
    the server-reported `build_info` are known (the tokenizer is embedded in
    the GGUF file and run by that llama.cpp build); otherwise it is empty.

  The identity is read once, in `New`. A host that restarts the server or
  changes its model must create a new `Provider`; otherwise a slot file
  saved under the old weights could be restored under new ones of the same
  shape.

  Without a pinned revision the identity is incomplete and every checkpoint
  is stale by `llm.Checkpoint.ValidFor`. This is deliberate: an unpinned
  model file can change under the same name.
- `Capabilities`:
  - `Checkpoints` and `CheckpointFork` are `no` unless the host opts in
    (`Config.SlotCheckpoints`). After opting in they are `unknown` until a
    slot save succeeds (`yes`) or the server answers `501` (`no`).
  - `CacheBreakpoints` is `no` (the adapter ignores the hints).
  - The cache counters and `ContextTokens` are `unknown`: llama-server's
    usage reporting was not verified.
- `Checkpointer`:
  - **Create** prefills the covered prefix into a slot (`max_tokens: 1`,
    `cache_prompt: true`, pinned `id_slot`) and saves the slot to a file
    named by the adapter. That prefill is an extra request whose usage is
    not reported.
  - **Restore** only validates the handle (identity, prefix, liveness) and
    changes no server state.
  - **Stream / Complete**: with checkpoints on, every request takes a free
    slot from the provider's slot pool, waiting if none is free, and is
    pinned to it. With a checkpoint in the context the file is first
    restored into that slot. A failed restore still sends the full request
    to the same slot. Providers that use one server concurrently share one
    pool (`Config.SlotPool`). With a pool each, they restored into each
    other's busy slots, and a 4-session live run on llama.cpp `15586e2` got
    stuck on such a slot.
  - **Fork** returns a second handle to the same immutable file
    (reference-counted).
  - **Release** drops the handle. The file name is reused by a later create
    once no handle refers to it, so at most `Config.MaxCheckpoints` files
    exist per provider instance. The adapter cannot delete them: the host
    owns `--slot-save-path` and cleans it up.

## Consequences

- No change to the default build, `go.mod`, cgo-freedom or consumer parity.
- The NCE-006 acceptance items that need a real model are not met by this
  ADR's code. They are tracked as remaining work:
  - a reproducible CPU GGUF fixture (pinned small model, pinned `llama-server`
    tag and commit, SHA-256 of both);
  - token and logit comparison against a pinned reference within a documented
    tolerance;
  - verification of the assumed endpoint shapes against that pinned build;
  - GPU runs;
  - option (b).
- The adapter remains opt-in until NCE-011 measures it.
