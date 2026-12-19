// Package subagent lets the agent delegate to isolated child agents (FR-09).
// A subagent reuses the same harness loop with its own prompt, tool subset, and
// permission mode, giving context isolation. It is exposed to the parent as an
// "Agent" CoreTool; recursion is bounded by a depth guard carried on the
// context.
package subagent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/segment"
	"github.com/mkilijanek/Norma/tool"
	"github.com/mkilijanek/Norma/transcript"
)

// Definition configures a named subagent (FR-09.1).
type Definition struct {
	Description    string          // shown to the parent model in the Agent tool prompt
	Prompt         []string        // the subagent's system prompt
	Tools          []string        // tool names it may use (empty = inherit all)
	PermissionMode permission.Mode // its permission mode (default: parent's)
	MaxTurns       int
	// MaxDuration bounds the child's wall-clock time (harness.QueryInput.MaxDuration):
	// checked at the turn boundary and interrupting an overrunning tool, it ends
	// the run with StatusTimeout. Zero, the default, is no limit.
	MaxDuration time.Duration
}

// Config wires the Agent tool.
type Config struct {
	Provider    llm.Provider
	ParentTools *tool.Registry
	Agents      map[string]Definition
	MaxDepth    int // default 3
	CanUseTool  permission.CanUseTool
	// Allowed / Disallowed are the parent's permission rules. They are applied
	// inside every subagent so a deny rule cannot be sidestepped by delegating.
	Allowed    []string
	Disallowed []string
	// ConfineReads is the parent's read confinement, applied to every subagent.
	ConfineReads bool
	// ProtectedPaths is the parent's protected-path list, applied to every subagent.
	ProtectedPaths []string
	// Exec is the parent's execution backend, applied to every subagent so a
	// subagent cannot run commands on the host the parent was kept off.
	Exec tool.ExecBackend
	// RequireResources is the parent's required resource enforcement, applied to
	// every subagent so it cannot run a command without the mandatory controls.
	RequireResources bool
	// ParentMode reports the parent's current permission mode. A subagent whose
	// definition sets no mode inherits it, and a parent in plan mode confines
	// every subagent to plan mode. Nil means the default mode.
	ParentMode func() permission.Mode
	Hooks      harness.HookRunner
	// Transcript, when non-nil, persists each subagent run to its own sidechain
	// file under the parent session (whose id is read from the context). Subagent
	// tokens are recorded there, separate from the parent's totals.
	Transcript *transcript.Store
	// ToolOutputDir, MaxToolOutputChars, MaxToolResultBytes and
	// UntrustedOutputBoundary are passed to the subagent's loop unchanged (see harness.QueryInput), so its tool
	// output is spilled, capped and framed the same way as the parent's.
	ToolOutputDir           string
	MaxToolOutputChars      int
	MaxToolResultBytes      int
	UntrustedOutputBoundary bool
	// OnOutcome, when non-nil, receives the structured Outcome of every child
	// run, including runs started by the model through the Agent tool, whose
	// tool result carries only the final text. It is called synchronously on
	// the goroutine that ran the child, so it must be safe for concurrent use
	// when children run in parallel. Nil, the default, changes nothing.
	OnOutcome func(Outcome)
	// Budget, when non-nil, is a shared work budget every child run must be
	// admitted by before it starts (see Budget). A run refused by it, or by a
	// budget inherited from an enclosing run, ends with StatusSkipped. Nil, the
	// default, adds no limit, though budgets inherited through the context
	// still apply.
	Budget *Budget
	// Checkpoints, when non-nil, is the parent session's checkpoint driver
	// (built for the same Provider). Every child run that is admitted gets a
	// branch of it (segment.Checkpoints.Fork) as its own
	// harness.QueryInput.Checkpoints, closed when the run ends. With a driver
	// from segment.Cache.Session the branch is a new session of the same
	// cache: it shares the parent's held entry by reference count and, with
	// CacheOptions.ShareStatic, the static prefix (identical system prompt and
	// tool schemas) of earlier children. With a plain segment.NewCheckpoints
	// driver the branch is a backend ForkCheckpoint of the parent's handle,
	// which the child's first request (a different prefix) releases as stale.
	// A fork that fails starts the child without checkpoints. Requests are unchanged either way. Nil, the
	// default, changes nothing.
	Checkpoints *segment.Checkpoints
}

type ctxKey int

const depthKey ctxKey = 0

func depth(ctx context.Context) int {
	v, _ := ctx.Value(depthKey).(int)
	return v
}

// NewTool builds the "Agent" CoreTool that dispatches to a named subagent.
func NewTool(cfg Config) tool.CoreTool {
	if cfg.MaxDepth <= 0 {
		cfg.MaxDepth = 3
	}
	var names string
	for n, d := range cfg.Agents {
		names += fmt.Sprintf("\n- %s: %s", n, d.Description)
	}
	return tool.Build(tool.Spec{
		Name:        "Agent",
		Description: "Delegates a self-contained sub-task to an isolated subagent that runs with its own prompt and tools, returning only its final answer. Use it to parallelize independent work or to keep large intermediate output out of the main context.",
		Prompt:      "Available agent_type values:" + names,
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"agent_type": map[string]any{"type": "string", "description": "Which subagent to run."},
				"prompt":     map[string]any{"type": "string", "description": "The task for the subagent."},
			},
			"required": []any{"agent_type", "prompt"},
		},
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed() // the subagent's own tool calls are gated internally
		},
		Run: func(ctx context.Context, input json.RawMessage, tc *tool.ToolContext) (tool.Result, error) {
			var in struct {
				AgentType string `json:"agent_type"`
				Prompt    string `json:"prompt"`
			}
			if err := json.Unmarshal(input, &in); err != nil {
				return tool.Result{}, err
			}
			if depth(ctx) >= cfg.MaxDepth {
				return tool.Errorf(fmt.Sprintf("Error: subagent recursion depth %d exceeded", cfg.MaxDepth)), nil
			}
			def, ok := cfg.Agents[in.AgentType]
			if !ok {
				return tool.Errorf(fmt.Sprintf("Error: unknown agent_type %q", in.AgentType)), nil
			}
			o, text := run(ctx, cfg, def, in.AgentType, in.Prompt, tc.WorkingDir)
			if o.Status == StatusSkipped {
				return tool.Errorf("Error: subagent not started: " + o.Err.Error()), nil
			}
			if o.Err != nil {
				return tool.Errorf("Error: subagent failed: " + o.Err.Error()), nil
			}
			return tool.Text(text), nil
		},
	})
}

// Run executes the named agent from cfg.Agents to completion and returns its
// final text. It is the programmatic entry point (the Agent tool uses the same
// machinery); callers like the coordinator use it to fan out work directly.
// Run returns a nil error when the child stopped at a budget (for example
// max turns) without a final answer; use RunOutcome to tell such a stop from
// a completed run.
func Run(ctx context.Context, cfg Config, agentType, prompt, workDir string) (string, error) {
	def, ok := cfg.Agents[agentType]
	if !ok {
		return "", fmt.Errorf("subagent: unknown agent_type %q", agentType)
	}
	o, final := run(ctx, cfg, def, agentType, prompt, workDir)
	return final, o.Err
}

// run executes a subagent to completion. It returns the structured Outcome and,
// separately, the child's full final text, which Run and the Agent tool return
// unchanged (Outcome.Text is bounded). When cfg.OnOutcome is set it receives
// the Outcome before run returns.
func run(ctx context.Context, cfg Config, def Definition, agentType, prompt, workDir string) (Outcome, string) {
	start := time.Now()
	o := Outcome{ID: transcript.NewAgentID(), AgentType: agentType}
	// Admission comes before any side effect: a refused run fires no hook,
	// writes no transcript and makes no model call.
	adm, err := admit(ctx, cfg.Budget, def.MaxTurns)
	if err != nil {
		o.Status, o.Err = StatusSkipped, err
		if cfg.OnOutcome != nil {
			cfg.OnOutcome(o)
		}
		return o, ""
	}
	ctx, cancel := adm.context(ctx)
	defer cancel()
	if cfg.Hooks != nil {
		if hs, ok := cfg.Hooks.(interface {
			FireSubagentStart(context.Context, string)
		}); ok {
			hs.FireSubagentStart(ctx, agentType)
		}
	}
	registry := filterTools(cfg.ParentTools, def.Tools)
	childCtx := context.WithValue(ctx, depthKey, depth(ctx)+1)

	seed := llm.UserText(prompt)
	in := harness.QueryInput{
		Provider:                cfg.Provider,
		System:                  def.Prompt,
		Messages:                []llm.Message{seed},
		Tools:                   registry,
		MaxTurns:                adm.turns,
		MaxDuration:             def.MaxDuration,
		WorkingDir:              workDir,
		AgentID:                 agentType,
		ToolOutputDir:           cfg.ToolOutputDir,
		MaxToolOutputChars:      cfg.MaxToolOutputChars,
		MaxToolResultBytes:      cfg.MaxToolResultBytes,
		UntrustedOutputBoundary: cfg.UntrustedOutputBoundary,
		PermissionMode:          childMode(cfg, def),
		Allowed:                 cfg.Allowed,
		Disallowed:              cfg.Disallowed,
		ConfineReads:            cfg.ConfineReads,
		ProtectedPaths:          cfg.ProtectedPaths,
		Exec:                    cfg.Exec,
		RequireResources:        cfg.RequireResources,
		CanUseTool:              cfg.CanUseTool,
		Hooks:                   cfg.Hooks,
	}
	if cfg.Checkpoints != nil {
		if br, err := cfg.Checkpoints.Fork(ctx); err == nil {
			in.Checkpoints = br
			defer br.Close() // the branch never outlives the child run
		}
	}
	// Persist this run to its own sidechain under the parent session.
	if cfg.Transcript != nil {
		parentSID := transcript.SessionIDFrom(ctx)
		if parentSID == "" {
			parentSID = transcript.NewSessionID()
		}
		w := cfg.Transcript.NewWriter(parentSID, o.ID)
		w.RecordMessage(seed, llm.Usage{})
		in.Recorder = w
	}
	var final string
	var term *harness.Terminal
	for ev, err := range harness.Query(childCtx, in, harness.QueryDeps{}) {
		if err != nil {
			o.Err = err
			break
		}
		if ev.Kind == harness.KindResult && ev.Terminal != nil {
			term = ev.Terminal
		}
	}
	if o.Err == nil && term != nil {
		final = term.Text
		o.Reason, o.Err, o.Usage, o.Turns = term.Reason, term.Err, term.Usage, term.Turns
	}
	if o.Err == nil && term == nil {
		o.Err = errors.New("subagent: run ended without a terminal result")
	}
	o.Status = classify(o.Reason, o.Err)
	o.Text, o.TextTruncated = boundText(final, MaxOutcomeTextBytes)
	o.Duration = time.Since(start)
	adm.settle(o.Turns, o.Usage)
	if cfg.OnOutcome != nil {
		cfg.OnOutcome(o)
	}
	return o, final
}

// filterTools returns a registry with only the named tools (all if names empty).
func filterTools(parent *tool.Registry, names []string) *tool.Registry {
	if parent == nil {
		return tool.NewRegistry()
	}
	if len(names) == 0 {
		return parent
	}
	keep := map[string]bool{}
	for _, n := range names {
		keep[n] = true
	}
	var sel []tool.CoreTool
	for _, t := range parent.List() {
		if keep[t.Name()] {
			sel = append(sel, t)
		}
	}
	return tool.NewRegistry(sel...)
}

// childMode picks a subagent's permission mode: its own, else the parent's; a
// parent in plan mode always wins so delegation cannot escape read-only.
func childMode(cfg Config, def Definition) permission.Mode {
	var parent permission.Mode
	if cfg.ParentMode != nil {
		parent = cfg.ParentMode()
	}
	if parent == permission.ModePlan {
		return permission.ModePlan
	}
	if def.PermissionMode != "" {
		return def.PermissionMode
	}
	return parent
}
