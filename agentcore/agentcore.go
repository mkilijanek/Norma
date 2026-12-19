// Package agentcore is the public entry point of the SDK. It aggregates the
// provider, tools, permission policy, and hooks into a stateful Session whose
// Prompt method streams the agent loop as a range-over-func iterator. The SDK
// injects no preset system prompt: the host controls it entirely via
// Options.SystemPrompt (design decision 1).
package agentcore

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"net"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/mkilijanek/Norma/compaction"
	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/memory"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/plan"
	"github.com/mkilijanek/Norma/segment"
	"github.com/mkilijanek/Norma/skill"
	"github.com/mkilijanek/Norma/tool"
	"github.com/mkilijanek/Norma/transcript"
)

// Options configures a Session (FR-07).
type Options struct {
	// Provider is the LLM backend (any Anthropic- or OpenAI-format endpoint, or
	// a custom implementation).
	Provider llm.Provider

	// SystemPrompt is the host-controlled system prompt, in segments. The SDK
	// injects nothing of its own. AppendSystemPrompt is added after it (e.g. for
	// SDK-managed dynamic context). DynamicBoundary marks the cacheable prefix.
	SystemPrompt       []string
	AppendSystemPrompt []string
	DynamicBoundary    int
	// SystemCacheBreakpoints adds earlier system-prefix endpoints without
	// changing DynamicBoundary or the ordering of any system instructions.
	SystemCacheBreakpoints []int

	// Tools the agent may call. Defaults to tool.DefaultTools().
	Tools []tool.CoreTool

	// DeferredTools names tools whose schemas are withheld from the model (only
	// their names surface, e.g. via tool.RenderDeferredToolsBlock placed in the
	// system prompt). They stay callable through the auto-added ExecuteExtraTool
	// after discovery via SearchExtraTools. When non-empty the SDK auto-adds those
	// two access tools. Empty = classic behavior (all tool schemas sent).
	DeferredTools []string
	// UnlockSet gates which deferred tools are currently callable via
	// ExecuteExtraTool. Nil + non-empty DeferredTools → the SDK seeds one with all
	// DeferredTools unlocked. Hosts doing skill-gated disclosure pass their own set
	// (seeded with the globally-available subset) and Add() to it when a skill loads.
	UnlockSet *tool.UnlockSet
	// DeferredToolSearch bounds what the auto-added SearchExtraTools returns per
	// call (see tool.SearchExtraToolsOptions). Zero value = unbounded.
	DeferredToolSearch tool.SearchExtraToolsOptions

	// Permission policy.
	CanUseTool      permission.CanUseTool
	AllowedTools    []string
	DisallowedTools []string
	// ConfineReads makes Read/Grep/Glob outside the working directory require
	// approval (credential stores always do). Off by default.
	ConfineReads bool
	// ProtectedPaths (absolute or relative to WorkingDir) always need approval for
	// Write/Edit/NotebookEdit, even under acceptEdits. Default none.
	ProtectedPaths []string
	// ExecBackend, when set, runs Bash and Monitor through it instead of on the
	// host. It is a selection, not a preference: a backend that fails is reported
	// and the command is never run locally; built-in tools that would still act on
	// the host (file tools, Grep) are refused until they are routed through the
	// backend. The interactive shell runs through it when it implements
	// tool.PTYBackend and is refused otherwise. Subagents and coordinator workers inherit it.
	// Nil (the default) is local execution, unchanged.
	ExecBackend tool.ExecBackend
	// RequireResourceControl makes memory enforcement mandatory (also
	// NORMA_RESOURCE_ENFORCEMENT=required; the environment can only strengthen it).
	// The default is best-effort: kernel cgroup limits when the host allows them,
	// otherwise the /proc sampler alone. Required mode never falls back: NewSessionE
	// fails when the cgroup tier cannot work on this host (or the ExecBackend does
	// not implement tool.ResourceEnforcer and report true), and every command whose
	// task group cannot be set up, or whose launch into it fails, is refused. Bash
	// always goes through a manager that requires it (also with background tasks
	// disabled and inside subagents; pass the same flag in subagent.Config and
	// coordinator.Config), and the local PTY shell is refused (a backend PTY needs a declared ResourceEnforcer). Grep uses the in-process
	// search. A local MCP stdio server starts from host code outside any cgroup: required
	// mode refuses it in mcp.NewStdioClientWith, which also starts it through the
	// backend (tool.StdioBackend). See the README, "Resource enforcement".
	RequireResourceControl bool
	PermissionMode         permission.Mode

	// Hooks is optional lifecycle instrumentation (Phase 3).
	Hooks harness.HookRunner

	// Compaction, when non-nil, enables automatic context-window management,
	// summarizing with the same Provider. Ignored when Compactor is set.
	Compaction *compaction.Config

	// Compactor lets the host take over context management entirely. Setting it
	// means "I manage the context myself": the built-in Compaction is IGNORED.
	// The two are mutually exclusive — the session holds a single compactor, so
	// they can never both run.
	//
	// A Compactor that also implements harness.ContextView builds the request
	// message array itself, replacing llm.MessagesForAPI.
	Compactor harness.Compactor

	// Segmenter, when non-nil, observes every model request of the session and
	// reports its stable segments and exact-prefix invalidation against the
	// previous request (see package segment). Observation only: requests are
	// unchanged. Nil = off.
	Segmenter *segment.Segmenter

	// Checkpoints, when non-nil, drives the provider's optional checkpoint
	// lifecycle for every model request of the session (see
	// harness.QueryInput.Checkpoints and segment.Checkpoints). Build it with
	// segment.NewCheckpoints, or with segment.Cache.Session for a bounded
	// multi-checkpoint cache, for the same Provider. Session.Close closes it,
	// releasing what the session holds. Requests are unchanged. Nil = off.
	Checkpoints *segment.Checkpoints

	// OnWarn, when set, receives configuration warnings raised while building the
	// session — misconfigurations the SDK works around rather than rejecting. The
	// SDK writes nothing to stdout/stderr on its own, so a host that wants to see
	// these must wire them somewhere (log.Printf, a structured logger, a test
	// buffer). Called synchronously during NewSession.
	OnWarn func(string)

	// Plan, when non-nil, enables plan mode (read-only exploration → approval →
	// implementation) with EnterPlanMode/ExitPlanMode tools.
	Plan *PlanOptions

	// Memory, when non-nil, enables persistent long-term memory with
	// RecallMemory/RecordMemory tools and optional auto-injection.
	Memory *MemoryOptions

	// Skills, when non-nil, exposes a Skill tool for invoking named procedures.
	Skills *skill.Registry

	// EnableWebFetch adds the network-facing WebFetch tool (permission-gated).
	EnableWebFetch bool
	// WebFetchProxy, when set, routes WebFetch requests through this http(s) proxy
	// URL (e.g. a recording/intercepting proxy). Empty = direct connection.
	WebFetchProxy string
	// WebFetchCACert is a path to a PEM CA cert WebFetch adds to the system trust
	// pool — verifies HTTPS through a MITM proxy without disabling TLS (preferred
	// over WebFetchInsecureTLS).
	WebFetchCACert string
	// WebFetchInsecureTLS skips TLS verification for WebFetch (curl -k). Blunt
	// fallback when no CA cert is available; prefer WebFetchCACert.
	WebFetchInsecureTLS bool
	// WebFetchCheckRedirect, when set, sees every redirect hop of WebFetch (on
	// the proxied path and on the direct retry); returning an error stops the
	// fetch. nil keeps net/http's default redirect policy.
	WebFetchCheckRedirect func(req *http.Request, via []*http.Request) error
	// WebFetchDialContext, when set, opens every WebFetch connection (proxied
	// path and direct retry); a dial error fails the fetch. nil = default dialer.
	WebFetchDialContext func(ctx context.Context, network, addr string) (net.Conn, error)
	// WebFetchDisableDirectRetry turns off WebFetch's direct (no-proxy) retry
	// after a proxy-caused failure. false keeps the retry.
	WebFetchDisableDirectRetry bool
	// WebFetchStrict selects WebFetch's strict network mode (also
	// NORMA_WEBFETCH_STRICT=1): a WebFetchProxy or WebFetchDialContext is
	// required (NewSessionE returns an error otherwise), environment proxy
	// variables are ignored, there is never a direct retry, and redirects are
	// hop-limited and refused toward literal non-public addresses. Not a
	// substitute for egress enforcement outside the process.
	WebFetchStrict bool
	// EnableWebSearch adds the network-facing web_search tool (permission-gated).
	EnableWebSearch bool
	// WebSearchBackend selects the search backend: "ddgs" (DuckDuckGo, no key),
	// "brave-free" (Brave Search API), "tavily" (Tavily Search API),
	// "keenable" (Keenable Search; keyless, or keyed via KeenableSearchAPIKey),
	// or "deepseek" (DeepSeek's server-side search). Empty defaults to "ddgs".
	// Keenable is opt-in only — it is never selected by an empty backend.
	WebSearchBackend string
	// BraveSearchAPIKey authenticates the "brave-free" backend. Required only when
	// WebSearchBackend == "brave-free".
	BraveSearchAPIKey string
	// TavilySearchAPIKey authenticates the "tavily" backend. Required only when
	// WebSearchBackend == "tavily".
	TavilySearchAPIKey string
	// KeenableSearchAPIKey optionally authenticates the "keenable" backend.
	// Empty uses Keenable's keyless public endpoint. Only used when
	// WebSearchBackend == "keenable".
	KeenableSearchAPIKey string
	// KeenableSearchTitle is sent as X-Keenable-Title (required on the keyless
	// path). Empty defaults to "Norma" in the tool. Only used when
	// WebSearchBackend == "keenable".
	KeenableSearchTitle string
	// DeepSeekSearch* configure the "deepseek" backend, which has no search API
	// of its own: it spends one call on DeepSeek's Anthropic-format messages
	// endpoint per search (the web_search_20250305 server tool). BaseURL must be
	// the Anthropic-format root — DeepSeek's OpenAI-format endpoint rejects
	// server tools. All three are required when WebSearchBackend == "deepseek".
	DeepSeekSearchBaseURL string
	DeepSeekSearchAPIKey  string
	DeepSeekSearchModel   string
	// WebSearchProxy, when set, routes web_search requests through this http(s)
	// proxy URL — useful when the search endpoint is only reachable via a proxy.
	WebSearchProxy string
	// WebSearchCACert / WebSearchInsecureTLS mirror the WebFetch TLS options for
	// web_search when it runs through a MITM/recording proxy (prefer the CA cert).
	WebSearchCACert      string
	WebSearchInsecureTLS bool
	// Todos, when non-nil, adds the TodoWrite tool backed by this store, letting
	// the host observe the agent's plan/progress via Todos.List().
	Todos *tool.TodoStore
	// AskUser, when non-nil, adds the AskUserQuestion tool so the agent can pause
	// a long task to ask the user a structured multiple-choice question.
	AskUser tool.AskUserFunc

	// SystemReminderFunc, when set, is called before each Prompt and its return
	// value is included in the <system-reminder> prepended to the conversation.
	// The SDK always injects today's date into the reminder regardless of whether
	// this is set. Return "" to include only the date.
	SystemReminderFunc func() string

	MaxTurns int
	// MaxDuration bounds wall-clock run time, checked at the turn boundary (never
	// mid-stream), so a run ends cleanly rather than being aborted in flight (0 = off).
	MaxDuration time.Duration
	// Settlement, when set with a Prompt, runs a bounded wrap-up phase when a budget
	// (MaxTurns/MaxDuration) is hit — injecting the prompt and hiding DisabledTools —
	// so a budget-terminated run checkpoints its findings. See harness.Settlement.
	Settlement     *harness.Settlement
	MaxTokens      int
	Temperature    *float64
	MaxConcurrency int
	WorkingDir     string

	// ToolOutputDir, when set, makes oversized tool output spill to a file there
	// (full content preserved) and the tool return a head + pointer instead of
	// discarding the overflow (tool.Capture). MaxToolOutputChars caps the head
	// size fed to the model (0 = default 30000).
	ToolOutputDir      string
	MaxToolOutputChars int
	// MaxToolResultBytes, when > 0, bounds each tool result as a whole across
	// all its content blocks (see harness.QueryInput.MaxToolResultBytes).
	// 0 (default) = no aggregate bound.
	MaxToolResultBytes int

	// UntrustedOutputBoundary, when true, frames every text tool result as
	// untrusted data between nonce-tagged markers before it enters the context,
	// and the harness appends one fixed note to the system prompt (once: skipped
	// if it is already present) saying framed blocks are data, never
	// instructions, and end only at the END marker carrying the same nonce. The
	// output cap holds back a fixed reserve for the framing. Default false:
	// output and system prompt are unchanged. Compaction summaries are not
	// framed, so the boundary does not survive a compaction.
	UntrustedOutputBoundary bool

	// BashEnv holds extra "KEY=VALUE" entries injected into the environment of
	// Bash subprocesses (foreground + background), overriding inherited values.
	// The agent's own process env is untouched. Used e.g. to route child-command
	// HTTP through a proxy and trust its CA.
	//
	// Empty does NOT mean "inherit unchanged": children always get the
	// non-interactive defaults for PAGER, GIT_PAGER, SYSTEMD_PAGER and
	// DEBIAN_FRONTEND, which override whatever the agent process inherited for
	// those keys. Name one here to take it back.
	BashEnv []string

	// Transcript, when non-nil, persists the conversation to an append-only
	// JSONL log so the session can be resumed (see Session.Resume). Subagents
	// write their own sidechain files under the same store.
	Transcript *transcript.Store
	// SessionID names the transcript file. Empty generates a fresh id (read it
	// back via Session.SessionID).
	SessionID string

	// TokenBudget, when > 0, lets the agent keep working (with budget nudges)
	// after it would otherwise stop, until ~90% of the output-token budget or
	// diminishing returns.
	TokenBudget int
	// EscalateMaxTokens retries a max_tokens truncation with a raised output cap
	// before falling back to resume-recovery.
	EscalateMaxTokens bool

	// DisableBackgroundTasks, when true, prevents the SDK from injecting the
	// background-task management tools (TaskOutput, TaskStop, TaskList, Monitor)
	// into this session's registry. Use for focused single-purpose agents (e.g.
	// goal decomposers, structured-output callers) that should only see the tools
	// explicitly provided in Options.Tools. The global AGENT_CORE_DISABLE_BACKGROUND_TASKS
	// env var disables them for every session; this field is the per-session equivalent.
	DisableBackgroundTasks bool

	// TaskDir, when set, is a host-supplied base directory for this session's
	// background-task output: files go under <TaskDir>/<SessionID>/tasks instead
	// of the default per-user $TMPDIR/norma-<uid> (which is forced to 0700). It
	// must be an absolute path to an existing directory that is not a symlink and
	// is owned by the current user; the SDK neither creates it nor changes its
	// mode. Use it when tool processes run as another user and must read task
	// output. An unusable TaskDir is an error: NewSessionE returns it, and a
	// session from NewSession reports it on the first Prompt. Empty keeps the
	// default.
	TaskDir string
	// TaskDirMode is the mode of the <SessionID> and <SessionID>/tasks directories
	// created under TaskDir (applied exactly; zero means 0700). Output files stay
	// 0600. Setting it without TaskDir is an error.
	TaskDirMode os.FileMode

	// NonStreaming runs every model call as a single non-streaming request
	// (Provider.Complete) instead of a token stream. The host still receives the
	// same event sequence (text/thinking/tool_use/usage), just delivered when the
	// full response arrives rather than incrementally. Zero value = streaming.
	NonStreaming bool

	// Deps optionally overrides side-effect boundaries (testing/advanced use).
	Deps harness.QueryDeps
}

// PlanOptions configures plan mode.
type PlanOptions struct {
	// Approver decides whether a presented plan is accepted. Nil does NOT
	// auto-approve: ExitPlanMode then refuses and the session stays in plan mode
	// (set AutoApprove for the old unattended behaviour).
	Approver plan.Approver
	// AutoApprove, when true and Approver is nil, approves every plan
	// (plan.AutoApprove). Opt-in only: it lets the model, including via prompt
	// injection, leave read-only plan mode on its own.
	AutoApprove bool
	// StartInPlanMode begins the session read-only (the agent must ExitPlanMode
	// to implement). If false, the agent enters plan mode itself via EnterPlanMode.
	StartInPlanMode bool
	// TargetMode is the permission mode after approval (default acceptEdits).
	TargetMode permission.Mode
}

// MemoryOptions configures long-term memory.
type MemoryOptions struct {
	Store *memory.Store
	// AutoInject prepends memories relevant to each prompt into the conversation.
	AutoInject bool
	// MaxInject caps auto-injected memories (default 3).
	MaxInject int
	// IncludeIndexInPrompt adds the memory index to the system prompt.
	IncludeIndexInPrompt bool
	// MaxInjectBytes, when > 0, caps the auto-injected memory block at this
	// many bytes (never exceeded) and renders it with memory.RenderInjection: each record carries its name,
	// file, type and saved time, its content is quoted as data, and clipped or
	// omitted records are named so RecallMemory can read them in full. 0 keeps
	// the unbounded memory.RenderForInjection block.
	MaxInjectBytes int
	// MaxIndexBytes, when > 0, caps the memory index segment of the system
	// prompt (with IncludeIndexInPrompt) at this many bytes via
	// memory.Store.SystemSegmentLimit, which also quotes the index as data.
	// 0 keeps the unbounded memory.Store.SystemSegment.
	MaxIndexBytes int
}

// Session is a long-lived conversation. Call Prompt repeatedly; state
// (messages, usage) persists across calls (FR-07.1/2). Not safe for concurrent
// Prompt calls on the same Session.
type Session struct {
	opts      Options
	registry  *tool.Registry
	compactor harness.Compactor
	planCtrl  *plan.Controller
	messages  []llm.Message
	usage     llm.Usage

	sessionID  string
	store      *transcript.Store
	writer     *transcript.Writer
	recovery   transcript.LoadReport // what the last Resume recovered
	unresolved []UnresolvedToolCall  // tool calls the last Resume found without a result
	tasks      *tool.Manager
	requireRes bool            // effective required resource enforcement (option or env)
	initErr    error           // construction error, reported by Prompt (see NewSession)
	unlock     *tool.UnlockSet // deferred-tool call gate (nil when no deferred tools)
}

// NewSession builds a Session, applying defaults. It cannot return an error, so
// a host that sets TaskDir should use NewSessionE; with NewSession an unusable
// TaskDir makes the first Prompt fail with that error.
func NewSession(opts Options) *Session {
	s, _ := newSession(opts)
	return s
}

// NewSessionE is NewSession for hosts that need construction errors. It returns
// the error from an unusable Options.TaskDir (or TaskDirMode) and no session.
func NewSessionE(opts Options) (*Session, error) {
	s, err := newSession(opts)
	if err != nil {
		s.Close()
		return nil, err
	}
	return s, nil
}

// newSession always returns a non-nil Session; the error, when set, is also
// kept in s.initErr so Prompt can report it.
func newSession(opts Options) (*Session, error) {
	tools := opts.Tools
	if tools == nil {
		tools = tool.DefaultTools()
	}
	if opts.PermissionMode == "" {
		opts.PermissionMode = permission.ModeDefault
	}
	s := &Session{opts: opts}
	// Exactly one context manager. Compactor (host-supplied) wins over the
	// built-in Compaction: a session holds a single compactor, so the two can
	// never both run — which matters because they have incompatible contracts
	// (Compaction rewrites l.messages in place; a ContextView must not).
	if opts.Compactor != nil {
		if opts.Compaction != nil {
			s.warn("both Compactor and Compaction are set — Compaction is IGNORED. " +
				"They are mutually exclusive context managers; set only one.")
		}
		s.compactor = opts.Compactor
	} else if opts.Compaction != nil {
		s.compactor = compaction.New(*opts.Compaction, compaction.ProviderSummarizer(opts.Provider, opts.MaxTokens, opts.NonStreaming))
	}
	if opts.Plan != nil {
		start := opts.PermissionMode
		if opts.Plan.StartInPlanMode {
			start = permission.ModePlan
		}
		s.planCtrl = plan.NewController(start, opts.Plan.TargetMode)
		approver := opts.Plan.Approver
		if approver == nil && opts.Plan.AutoApprove {
			approver = plan.AutoApprove
		}
		tools = append(tools, plan.Tools(s.planCtrl, approver)...)
	}
	if opts.Memory != nil && opts.Memory.Store != nil {
		tools = append(tools, memory.Tools(opts.Memory.Store)...)
	}
	if opts.Skills != nil {
		tools = append(tools, opts.Skills.Tool())
	}
	if opts.EnableWebFetch {
		wf := tool.WebFetchConfig{Proxy: opts.WebFetchProxy, CACert: opts.WebFetchCACert, InsecureTLS: opts.WebFetchInsecureTLS, CheckRedirect: opts.WebFetchCheckRedirect, DialContext: opts.WebFetchDialContext, DisableDirectRetry: opts.WebFetchDisableDirectRetry, Strict: opts.WebFetchStrict}
		if err := tool.ValidateWebFetchConfig(wf); errors.Is(err, tool.ErrWebFetchStrictPolicy) && s.initErr == nil {
			// Strict mode with no policy is a configuration error, not something to
			// discover on first use. Other config problems keep their tool-time error.
			s.initErr = fmt.Errorf("agentcore: %w", err)
		}
		tools = append(tools, tool.NewWebFetch(wf))
	}
	if opts.EnableWebSearch {
		// A misconfigured backend (unknown name, or brave-free without a key)
		// drops the tool rather than failing the whole session — the rest of the
		// agent stays usable and the missing tool surfaces the misconfig.
		if ws, err := tool.NewWebSearch(tool.WebSearchConfig{Backend: opts.WebSearchBackend, BraveAPIKey: opts.BraveSearchAPIKey, TavilyAPIKey: opts.TavilySearchAPIKey, KeenableAPIKey: opts.KeenableSearchAPIKey, KeenableTitle: opts.KeenableSearchTitle, DeepSeekBaseURL: opts.DeepSeekSearchBaseURL, DeepSeekAPIKey: opts.DeepSeekSearchAPIKey, DeepSeekModel: opts.DeepSeekSearchModel, Proxy: opts.WebSearchProxy, CACert: opts.WebSearchCACert, InsecureTLS: opts.WebSearchInsecureTLS}); err == nil {
			tools = append(tools, ws)
		}
	}
	if opts.Todos != nil {
		tools = append(tools, opts.Todos.Tool())
	}
	if opts.AskUser != nil {
		tools = append(tools, tool.NewAskUserQuestion(opts.AskUser))
	}
	// A session id is always needed (it names the background-task temp dir, and
	// the transcript file when persistence is on).
	s.sessionID = opts.SessionID
	if s.sessionID == "" {
		s.sessionID = transcript.NewSessionID()
	}
	// Background task execution: a per-session manager plus the tools that read and
	// control it. Disabled by the global AGENT_CORE_DISABLE_BACKGROUND_TASKS env var
	// or by setting Options.DisableBackgroundTasks for this session only.
	if opts.TaskDir == "" && opts.TaskDirMode != 0 {
		s.initErr = errors.New("agentcore: TaskDirMode is set without TaskDir")
	}
	bgOff := tool.BackgroundTasksDisabled() || opts.DisableBackgroundTasks
	requireRes, rerr := tool.ResourceControlRequired(opts.RequireResourceControl)
	if rerr != nil && s.initErr == nil {
		s.initErr = fmt.Errorf("agentcore: %w", rerr)
	}
	s.requireRes = requireRes
	if (!bgOff || opts.ExecBackend != nil || requireRes) && s.initErr == nil {
		mgr, err := tool.NewManagerWithOptions(s.sessionID, tool.ManagerOptions{Dir: opts.TaskDir, DirMode: opts.TaskDirMode, Backend: opts.ExecBackend, ForegroundOnly: bgOff, RequireResourceControl: requireRes})
		switch {
		case err == nil:
			s.tasks = mgr
			if !bgOff {
				tools = append(tools, tool.NewTaskOutput(), tool.NewTaskStop(), tool.NewTaskList(), tool.NewMonitor())
			}
		case errors.Is(err, tool.ErrResourceControl):
			s.initErr = fmt.Errorf("agentcore: %w", err)
		case requireRes:
			s.initErr = fmt.Errorf("agentcore: task manager (required resource enforcement): %w", err)
		case opts.ExecBackend != nil:
			s.initErr = fmt.Errorf("agentcore: execution backend task directory: %w", err)
		case opts.TaskDir != "":
			// The host chose this directory: running without background tasks
			// would silently move Bash output elsewhere, so report it.
			s.initErr = fmt.Errorf("agentcore: task directory: %w", err)
		}
		// With the default directory a failure is unchanged from v0.7.0: the
		// session runs without a task manager.
	}
	s.registry = tool.NewRegistry(tools...)
	// Deferred tools: withhold their schemas (harness filters by opts.DeferredTools)
	// but keep them callable via the two always-loaded access tools. Both close over
	// the registry (which already holds the deferred tools) and are added to it.
	if len(opts.DeferredTools) > 0 {
		s.unlock = opts.UnlockSet
		if s.unlock == nil {
			s.unlock = tool.NewUnlockSet(opts.DeferredTools...)
		}
		s.registry.Add(tool.NewSearchExtraToolsWithOptions(s.registry, opts.DeferredTools, opts.DeferredToolSearch))
		s.registry.Add(tool.NewExecuteExtraTool(s.registry, s.unlock))
	}
	if opts.Transcript != nil {
		s.store = opts.Transcript
		s.writer = s.store.NewWriter(s.sessionID, "")
	}
	return s, s.initErr
}

// Close releases session resources, killing any background tasks and removing
// their temporary output directory. Safe to call multiple times. Hosts running a
// long-lived Session should defer Close; Run does so automatically.
func (s *Session) Close() error {
	if s.tasks != nil {
		s.tasks.Cleanup()
		s.tasks = nil
	}
	return s.opts.Checkpoints.Close()
}

// Messages returns the conversation history.
func (s *Session) Messages() []llm.Message { return s.messages }

// Usage returns cumulative token usage.
func (s *Session) Usage() llm.Usage { return s.usage }

// Reset clears the conversation.
func (s *Session) Reset() { s.messages = nil; s.usage = llm.Usage{} }

// SessionID returns the transcript session id (empty if persistence is off).
func (s *Session) SessionID() string { return s.sessionID }

// UnlockSet returns the session's deferred-tool call gate (nil when no deferred
// tools). Hosts Add() to it to unlock skill-gated tools at runtime.
func (s *Session) UnlockSet() *tool.UnlockSet { return s.unlock }

// Resume reloads a prior conversation from the transcript store, rebuilding the
// message history and cumulative usage so the next Prompt continues it. Requires
// Options.Transcript to be set. Subsequent messages append to the same file.
//
// An interrupted final record (e.g. a crash mid-append) is dropped and
// truncated from the file so new records start on a clean line; the records
// before it are restored. ResumeRecovery reports whether that happened.
// Corruption anywhere else fails Resume with transcript.ErrCorruptRecord.
//
// A tool call with no recorded result (a crash after the tool ran but before
// its result was persisted, or a result record lost mid-history) is kept and
// given a synthetic error result stating its outcome is UNKNOWN, so the model
// neither assumes it succeeded or failed nor silently loses it. Nothing is
// executed or retried during Resume, and Resume does not write the synthetic
// results to the transcript (each Resume derives them again from the same
// records; a later compaction may persist them as part of its kept tail).
// ResumeUnresolvedToolCalls lists those calls.
func (s *Session) Resume(sessionID string) error {
	if s.store == nil {
		return errors.New("agentcore: Resume requires Options.Transcript")
	}
	recs, rep, err := s.store.Recover(s.store.MainPath(sessionID))
	if err != nil {
		return err
	}
	msgs, usage := transcript.Messages(recs)
	s.messages, s.unresolved = repairToolCalls(msgs)
	s.usage = usage
	s.sessionID = sessionID
	s.recovery = rep
	s.writer = s.store.ResumeWriter(sessionID, transcript.LastUUID(recs))
	return nil
}

// ResumeRecovery reports what the most recent successful Resume recovered from
// the transcript file, such as an interrupted final record that was dropped
// (TruncatedTail). It is the zero value before any Resume.
func (s *Session) ResumeRecovery() transcript.LoadReport { return s.recovery }

// ResumeUnresolvedToolCalls lists the tool calls the most recent successful
// Resume found without a recorded result, in history order; each was given a
// synthetic outcome-UNKNOWN result. It holds IDs and tool names only, never
// arguments. It is nil before any Resume and when none were found.
func (s *Session) ResumeUnresolvedToolCalls() []UnresolvedToolCall {
	return append([]UnresolvedToolCall(nil), s.unresolved...)
}

// UnresolvedToolCall identifies a tool call found in a resumed transcript with
// no recorded result (see Session.Resume). It carries the call ID and tool name
// only, never the call's arguments.
type UnresolvedToolCall struct {
	ID   string
	Name string
}

// unknownOutcomeText is the synthetic tool_result body Resume gives a tool call
// whose result was never recorded. It states the outcome is unknown: the call
// was neither confirmed to succeed nor to fail, and was not run again.
func unknownOutcomeText(name string) string {
	return "Tool outcome UNKNOWN: the session was interrupted after this " + name +
		" call was issued and before its result was recorded. The tool may or may not " +
		"have run, fully or partially; it has NOT been run again on resume. Do not " +
		"assume it succeeded or failed: check the current state before deciding " +
		"whether to repeat it."
}

// repairToolCalls gives every assistant tool_use that has no tool_result after
// it a synthetic error tool_result stating the outcome is UNKNOWN (a crash
// between a tool's side effect and the persisting of its result, or a dropped
// record mid-history, leaves such calls). The whole history is scanned, not
// just its tail. Each synthetic result goes into the user message directly
// after the assistant turn when that message already carries tool results
// (after them, before any other content); otherwise a new user message holding
// them is inserted directly after the assistant turn. Recorded results are
// kept, nothing is executed, and the input is not mutated. It returns the
// repaired history and the unresolved calls in history order.
func repairToolCalls(msgs []llm.Message) ([]llm.Message, []UnresolvedToolCall) {
	lastResult := map[string]int{} // tool_use id -> index of its last result
	for i, m := range msgs {
		for _, b := range m.Content {
			if b.Type == llm.BlockToolResult {
				lastResult[b.ToolUseID] = i
			}
		}
	}
	var unresolved []UnresolvedToolCall
	out := make([]llm.Message, 0, len(msgs))
	for i := 0; i < len(msgs); i++ {
		m := msgs[i]
		out = append(out, m)
		if m.Role != llm.RoleAssistant {
			continue
		}
		var synth []llm.ContentBlock
		seen := map[string]bool{}
		for _, u := range m.ToolUses() {
			if seen[u.ID] {
				continue
			}
			seen[u.ID] = true
			if j, ok := lastResult[u.ID]; ok && j > i {
				continue
			}
			unresolved = append(unresolved, UnresolvedToolCall{ID: u.ID, Name: u.Name})
			synth = append(synth, llm.ToolResultText(u.ID, unknownOutcomeText(u.Name), true))
		}
		if len(synth) == 0 {
			continue
		}
		if i+1 < len(msgs) && carriesToolResults(msgs[i+1]) {
			out = append(out, withResults(msgs[i+1], synth))
			i++
			continue
		}
		out = append(out, llm.Message{Role: llm.RoleUser, Content: synth})
	}
	return out, unresolved
}

// carriesToolResults reports whether m is a user message with tool results.
func carriesToolResults(m llm.Message) bool {
	if m.Role != llm.RoleUser || llm.IsBoundaryMarker(m) {
		return false
	}
	for _, b := range m.Content {
		if b.Type == llm.BlockToolResult {
			return true
		}
	}
	return false
}

// withResults returns a copy of m with extra inserted after its last
// tool_result block.
func withResults(m llm.Message, extra []llm.ContentBlock) llm.Message {
	last := -1
	for k, b := range m.Content {
		if b.Type == llm.BlockToolResult {
			last = k
		}
	}
	content := make([]llm.ContentBlock, 0, len(m.Content)+len(extra))
	content = append(content, m.Content[:last+1]...)
	content = append(content, extra...)
	content = append(content, m.Content[last+1:]...)
	return llm.Message{Role: m.Role, Content: content}
}

// buildSystemReminder assembles the <system-reminder> content. Today's date is
// always included; extra is appended when non-empty.
func buildSystemReminder(extra string) string {
	date := time.Now().Format("2006-01-02")
	var b strings.Builder
	b.WriteString("<system-reminder>\n# currentDate\nToday's date is ")
	b.WriteString(date)
	b.WriteString(".")
	if extra != "" {
		b.WriteString("\n")
		b.WriteString(extra)
	}
	b.WriteString("\n</system-reminder>")
	return b.String()
}

// warn reports a configuration warning to the host, if it asked for them.
func (s *Session) warn(msg string) {
	if s.opts.OnWarn != nil {
		s.opts.OnWarn("agentcore: " + msg)
	}
}

func (s *Session) system() []string {
	out := append([]string(nil), s.opts.SystemPrompt...)
	out = append(out, s.opts.AppendSystemPrompt...)
	if s.opts.Memory != nil && s.opts.Memory.Store != nil && s.opts.Memory.IncludeIndexInPrompt {
		if s.opts.Memory.MaxIndexBytes > 0 {
			if seg := s.opts.Memory.Store.SystemSegmentLimit(s.opts.Memory.MaxIndexBytes); seg != "" {
				out = append(out, seg)
			}
		} else {
			out = append(out, s.opts.Memory.Store.SystemSegment())
		}
	}
	return out
}

// hookFirer is the optional host-fired subset of the hook system.
type hookFirer interface {
	FireSessionStart(context.Context)
	FireUserPromptSubmit(context.Context, string) string
}

// Prompt appends a user message and streams the agent loop to completion. The
// final event is KindResult; Session state is updated when the consumer reaches
// it (FR-07.3).
func (s *Session) Prompt(ctx context.Context, input string) iter.Seq2[harness.Event, error] {
	if s.initErr != nil {
		err := s.initErr
		return func(yield func(harness.Event, error) bool) { yield(harness.Event{}, err) }
	}
	// Auto-inject memories relevant to this prompt (Phase 4).
	if s.opts.Memory != nil && s.opts.Memory.AutoInject && s.opts.Memory.Store != nil {
		max := s.opts.Memory.MaxInject
		if max <= 0 {
			max = 3
		}
		if mems := s.opts.Memory.Store.Relevant(input, max); len(mems) > 0 {
			if s.opts.Memory.MaxInjectBytes > 0 {
				if block, _ := memory.RenderInjection(mems, time.Now(), s.opts.Memory.MaxInjectBytes); block != "" {
					input = input + "\n\n" + block
				}
			} else {
				input = input + "\n\n" + memory.RenderForInjection(mems, time.Now())
			}
		}
	}

	// UserPromptSubmit hooks may inject additional context (FR-08.2).
	if hf, ok := s.opts.Hooks.(hookFirer); ok {
		if len(s.messages) == 0 {
			hf.FireSessionStart(ctx)
		}
		if extra := hf.FireUserPromptSubmit(ctx, input); extra != "" {
			input = input + "\n\n" + extra
		}
	}
	// Surface any background-task completions that landed since the previous turn
	// returned, before the new user message.
	if s.tasks != nil {
		if notes := s.tasks.DrainNotifications(); len(notes) > 0 {
			var b strings.Builder
			for i, n := range notes {
				if i > 0 {
					b.WriteString("\n")
				}
				b.WriteString(n.String())
			}
			nm := llm.UserText(b.String())
			s.messages = append(s.messages, nm)
			if s.writer != nil {
				s.writer.RecordMessage(nm, llm.Usage{})
			}
		}
	}
	userMsg := llm.UserText(input)
	s.messages = append(s.messages, userMsg)
	if s.writer != nil {
		s.writer.RecordMessage(userMsg, llm.Usage{})
		ctx = transcript.WithSessionID(ctx, s.sessionID)
	}
	var reminderExtra string
	if s.opts.SystemReminderFunc != nil {
		reminderExtra = s.opts.SystemReminderFunc()
	}
	in := harness.QueryInput{
		Provider:                s.opts.Provider,
		System:                  s.system(),
		DynamicBoundary:         s.opts.DynamicBoundary,
		CacheBreakpoints:        append([]int(nil), s.opts.SystemCacheBreakpoints...),
		Messages:                s.messages,
		SystemReminder:          buildSystemReminder(reminderExtra),
		Tools:                   s.registry,
		DeferredTools:           s.opts.DeferredTools,
		MaxTokens:               s.opts.MaxTokens,
		Temperature:             s.opts.Temperature,
		MaxTurns:                s.opts.MaxTurns,
		MaxDuration:             s.opts.MaxDuration,
		Settlement:              s.opts.Settlement,
		MaxConcurrency:          s.opts.MaxConcurrency,
		WorkingDir:              s.opts.WorkingDir,
		Todos:                   s.opts.Todos,
		ToolOutputDir:           s.opts.ToolOutputDir,
		MaxToolOutputChars:      s.opts.MaxToolOutputChars,
		MaxToolResultBytes:      s.opts.MaxToolResultBytes,
		UntrustedOutputBoundary: s.opts.UntrustedOutputBoundary,
		Tasks:                   s.tasks,
		BashEnv:                 s.opts.BashEnv,
		PermissionMode:          s.opts.PermissionMode,
		Allowed:                 s.opts.AllowedTools,
		Disallowed:              s.opts.DisallowedTools,
		ConfineReads:            s.opts.ConfineReads,
		ProtectedPaths:          s.opts.ProtectedPaths,
		Exec:                    s.opts.ExecBackend,
		RequireResources:        s.requireRes,
		CanUseTool:              s.opts.CanUseTool,
		Hooks:                   s.opts.Hooks,
		Compactor:               s.compactor,
		Segmenter:               s.opts.Segmenter,
		Checkpoints:             s.opts.Checkpoints,
		TokenBudget:             s.opts.TokenBudget,
		EscalateMaxTokens:       s.opts.EscalateMaxTokens,
		NonStreaming:            s.opts.NonStreaming,
	}
	if s.writer != nil {
		in.Recorder = s.writer
	}
	if s.planCtrl != nil {
		in.PermissionModeFunc = s.planCtrl.Mode
	}
	inner := harness.Query(ctx, in, s.opts.Deps)
	return func(yield func(harness.Event, error) bool) {
		for ev, err := range inner {
			if ev.Kind == harness.KindResult && ev.Terminal != nil {
				s.messages = ev.Terminal.Messages
				s.usage = ev.Terminal.Usage
			}
			if !yield(ev, err) {
				return
			}
		}
	}
}

// Run is a one-shot convenience: it creates a Session, runs a single prompt to
// completion, and returns the assistant's final text (FR-07.4).
func Run(ctx context.Context, opts Options, input string) (string, error) {
	s := NewSession(opts)
	defer s.Close()
	var text string
	var rerr error
	for ev, err := range s.Prompt(ctx, input) {
		if err != nil {
			return "", err
		}
		if ev.Kind == harness.KindResult && ev.Terminal != nil {
			text = ev.Terminal.Text
			if ev.Terminal.Err != nil {
				rerr = ev.Terminal.Err
			}
		}
	}
	return text, rerr
}
