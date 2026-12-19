// Package coordinator implements coordinator mode: a top-level agent that
// decomposes work and delegates each unit to isolated "worker" subagents
// instead of doing the work itself. It offers two paths:
// an LLM-driven one (expose AgentTool + SystemSegment so the model spawns
// workers via the Agent tool) and a programmatic one (RunParallel fans tasks
// out to workers concurrently and returns their results).
package coordinator

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/subagent"
	"github.com/mkilijanek/Norma/tool"
	"github.com/mkilijanek/Norma/transcript"
)

// DefaultWorkerPrompt is the default system prompt for worker subagents.
const DefaultWorkerPrompt = `You are a worker agent spawned by a coordinator. Complete the task described in the prompt thoroughly and report back a concise summary of what you did and found.

Guidelines:
- Complete the task fully — don't leave it half-done, but don't gold-plate either.
- Use tools proactively: read files, search code, run commands, edit files.
- Be thorough in research: check multiple locations and naming conventions.
- For implementation: make targeted changes and run tests to verify.
- Report back with actionable findings — the coordinator will synthesize your results.
- If you hit errors, investigate and try to fix them before reporting failure.`

// Config configures coordinator mode.
type Config struct {
	Provider       llm.Provider
	WorkerTools    *tool.Registry  // tools available to workers (e.g. the core toolset)
	WorkerPrompt   []string        // worker system prompt (default DefaultWorkerPrompt)
	PermissionMode permission.Mode // workers' permission mode (default acceptEdits)
	WorkingDir     string
	MaxTurns       int // per-worker turn cap
	MaxDepth       int // subagent recursion cap (default 3)
	MaxParallel    int // bounded concurrency for RunParallel (default 4)
	CanUseTool     permission.CanUseTool
	// Allowed / Disallowed are the coordinator's permission rules, applied to workers.
	Allowed, Disallowed []string
	ConfineReads        bool
	ProtectedPaths      []string
	Exec                tool.ExecBackend // the parent's execution backend, applied to every worker
	RequireResources    bool             // the parent's required resource enforcement, applied to every worker
	Hooks               harness.HookRunner
	// ToolOutputDir, MaxToolOutputChars, MaxToolResultBytes and
	// UntrustedOutputBoundary are passed to every worker unchanged (see subagent.Config), so worker tool output is
	// spilled, capped and framed the same way as the coordinator's.
	ToolOutputDir           string
	MaxToolOutputChars      int
	MaxToolResultBytes      int
	UntrustedOutputBoundary bool
	// OnOutcome, when non-nil, receives the structured outcome of every worker
	// run, both RunParallel's and those the coordinator model starts through
	// AgentTool (see subagent.Config.OnOutcome). It must be safe for concurrent
	// use. Nil, the default, changes nothing.
	OnOutcome func(subagent.Outcome)
	// Budget, when non-nil, is a shared work budget (launches, cumulative turns,
	// deadline) every worker must be admitted by before it starts, for both
	// RunParallel and workers the coordinator model starts through AgentTool;
	// a refused worker ends with subagent.StatusSkipped. Workers' own nested
	// delegations are charged to it too. Nil, the default, changes nothing.
	Budget *subagent.Budget
	// MaxDuration is a per-worker wall-clock cap (subagent.Definition.MaxDuration);
	// zero, the default, is no limit.
	MaxDuration time.Duration
	// ResolveScope, when non-nil, gives each RunParallel task its own working
	// directory, execution backend and access class (see Scope), and RunParallel
	// then admits tasks per scope: read-only tasks share a scope, an exclusive
	// one runs alone in it, and unclassified tasks are admitted as exclusive
	// (or refused, under StrictScopes).
	// Every worker keeps the coordinator's permission rules, protected paths,
	// read confinement and resource enforcement. Nil, the default, changes
	// nothing. This is coordination inside one process, not a sandbox: the
	// isolation a scope has is the isolation its directory and backend provide.
	ResolveScope ScopeResolver
	// StrictScopes makes RunParallel refuse (ErrScopeRejected, never run) a task
	// whose access is unclassified, instead of admitting it as exclusive. With
	// no ResolveScope every task is unclassified and refused. A ResolveScope
	// error refuses its task in either mode.
	StrictScopes bool
}

func (c *Config) workerPrompt() []string {
	if len(c.WorkerPrompt) > 0 {
		return c.WorkerPrompt
	}
	return []string{DefaultWorkerPrompt}
}

func (c *Config) mode() permission.Mode {
	if c.PermissionMode != "" {
		return c.PermissionMode
	}
	return permission.ModeAcceptEdits
}

// subagentConfig wires a subagent.Config with a single "worker" definition.
func (c *Config) subagentConfig() subagent.Config {
	return subagent.Config{
		Provider:       c.Provider,
		ParentTools:    c.WorkerTools,
		MaxDepth:       c.MaxDepth,
		CanUseTool:     c.CanUseTool,
		Allowed:        c.Allowed,
		Disallowed:     c.Disallowed,
		ConfineReads:   c.ConfineReads,
		ProtectedPaths: c.ProtectedPaths,
		Exec:           c.Exec,

		RequireResources: c.RequireResources,
		Hooks:            c.Hooks,

		ToolOutputDir:           c.ToolOutputDir,
		MaxToolOutputChars:      c.MaxToolOutputChars,
		MaxToolResultBytes:      c.MaxToolResultBytes,
		UntrustedOutputBoundary: c.UntrustedOutputBoundary,
		OnOutcome:               c.OnOutcome,
		Budget:                  c.Budget,
		Agents: map[string]subagent.Definition{
			"worker": {
				Description:    "Executes a research, implementation, or verification task autonomously and reports back.",
				Prompt:         c.workerPrompt(),
				PermissionMode: c.mode(),
				MaxTurns:       c.MaxTurns,
				MaxDuration:    c.MaxDuration,
			},
		},
	}
}

// AgentTool returns the Agent tool the coordinator LLM uses to spawn workers.
// Add it (and nothing else mutating) to the coordinator session's tools.
func (c *Config) AgentTool() tool.CoreTool {
	return subagent.NewTool(c.subagentConfig())
}

// SystemSegment returns coordinator guidance to append to the system prompt.
func (c *Config) SystemSegment() string {
	var names []string
	if c.WorkerTools != nil {
		for _, t := range c.WorkerTools.List() {
			names = append(names, t.Name())
		}
	}
	return "# Coordinator mode\n" +
		"You orchestrate work by delegating to worker subagents — you do NOT implement directly. " +
		"Break the request into independent units and spawn a worker for each via the Agent tool " +
		"(agent_type \"worker\"), then synthesize their reports into a final answer. " +
		"Prefer parallel, independent units. Workers have these tools: " + strings.Join(names, ", ") + "."
}

// Result is the outcome of one programmatic worker run.
type Result struct {
	Task   string
	Output string // the worker's full final text
	Err    error
	// Outcome is the worker's structured outcome: a unique run id, its status
	// and terminal reason, token usage and turns. Outcome.Status tells a
	// completed task from a budget stop, a timeout, a cancellation of ctx
	// (subagent.StatusCanceled) or a failure; Err alone does not, since it is
	// nil for a budget stop.
	Outcome subagent.Outcome
}

// RunParallel fans tasks out to workers concurrently (bounded by MaxParallel)
// and returns results in task order. Each worker's usage is its own: summing
// Outcome.Usage across results gives the workers' total without counting any
// token twice.
//
// Once ctx is done no further worker is started: every task still queued gets
// a result with subagent.StatusSkipped and an Err wrapping ctx.Err(), and
// RunParallel returns after the workers already started have settled. A task
// refused by Budget is likewise StatusSkipped, with subagent.ErrBudgetExhausted.
//
// With ResolveScope or StrictScopes set, tasks are admitted per scope (see
// Scope): conflicting mutators never overlap, compatible tasks still run
// concurrently up to MaxParallel, and a task that fails, is rejected or is
// canceled frees its scope for the next one. A task whose scope is refused is
// StatusFailed with ErrScopeRejected; one still waiting for its scope or a
// slot when ctx is done is StatusSkipped, as above.
func (c *Config) RunParallel(ctx context.Context, tasks []string) []Result {
	cfg := c.subagentConfig()
	limit := c.MaxParallel
	if limit <= 0 {
		limit = 4
	}
	if c.ResolveScope != nil || c.StrictScopes {
		return c.runScoped(ctx, cfg, tasks, limit)
	}
	results := make([]Result, len(tasks))
	sem := make(chan struct{}, limit)
	var wg sync.WaitGroup
	for i, task := range tasks {
		// Wait for a slot, but stop queuing as soon as ctx is done. select picks
		// at random when both are ready, so check ctx again after acquiring.
		acquired := false
		select {
		case sem <- struct{}{}:
			acquired = true
		case <-ctx.Done():
		}
		if err := ctx.Err(); err != nil {
			if acquired {
				<-sem
			}
			for j := i; j < len(tasks); j++ {
				results[j] = c.skipped(tasks[j], err)
			}
			break
		}
		wg.Add(1)
		go func(i int, task string) {
			defer wg.Done()
			defer func() { <-sem }()
			results[i] = c.runWorker(ctx, cfg, task, c.WorkingDir)
		}(i, task)
	}
	wg.Wait()
	return results
}

// skipped is the result of a task RunParallel never started because ctx was
// done; it is reported to OnOutcome like any other worker outcome.
func (c *Config) skipped(task string, cause error) Result {
	o := subagent.Outcome{
		ID:        transcript.NewAgentID(),
		AgentType: "worker",
		Status:    subagent.StatusSkipped,
		Err:       fmt.Errorf("coordinator: task not started: %w", cause),
	}
	if c.OnOutcome != nil {
		c.OnOutcome(o)
	}
	return Result{Task: task, Err: o.Err, Outcome: o}
}

// runWorker runs one worker in dir and captures its outcome through a per-run
// copy of cfg, still forwarding it to the host's OnOutcome.
func (c *Config) runWorker(ctx context.Context, cfg subagent.Config, task, dir string) Result {
	var outcome subagent.Outcome
	wcfg := cfg
	wcfg.OnOutcome = func(o subagent.Outcome) {
		outcome = o
		if c.OnOutcome != nil {
			c.OnOutcome(o)
		}
	}
	out, err := subagent.Run(ctx, wcfg, "worker", task, dir)
	return Result{Task: task, Output: out, Err: err, Outcome: outcome}
}
