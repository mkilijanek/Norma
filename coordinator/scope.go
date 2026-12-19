package coordinator

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"sync"

	"github.com/mkilijanek/Norma/subagent"
	"github.com/mkilijanek/Norma/tool"
	"github.com/mkilijanek/Norma/transcript"
)

// Access is the host's classification of what a worker task does inside its
// scope. It is a claim the host makes, not something the SDK enforces: what a
// worker can actually do is still decided by its permission rules and its
// execution backend.
type Access int

const (
	// AccessUnknown is the zero value: the host did not classify the task.
	// StrictScopes rejects it; otherwise it is admitted as AccessExclusive.
	AccessUnknown Access = iota
	// AccessReadOnly: the task only reads its scope. Read-only tasks in the
	// same scope run concurrently.
	AccessReadOnly
	// AccessExclusive: the task may mutate its scope. It runs alone in its
	// scope: no other task with the same IsolationKey overlaps it.
	AccessExclusive
)

// String returns the access class's name.
func (a Access) String() string {
	switch a {
	case AccessReadOnly:
		return "read-only"
	case AccessExclusive:
		return "exclusive"
	}
	return "unknown"
}

// Scope is the host's decision about where and how one RunParallel task runs.
// The SDK creates nothing for it: no git worktree, directory, container or VM.
// It only runs the worker in the working directory and backend the host chose,
// and admits it according to Access and IsolationKey.
type Scope struct {
	// WorkingDir is the task's working directory. Empty means Config.WorkingDir.
	WorkingDir string
	// Exec is the task's execution backend. Nil means Config.Exec (which may be
	// nil, meaning local execution); a scope cannot replace a configured backend
	// with local execution. A selected backend that fails reports its failure;
	// the command is never retried on another backend or on the host.
	Exec tool.ExecBackend
	// Access classifies the task (see Access).
	Access Access
	// IsolationKey is the host's explicit claim that this scope (its working
	// directory and backend) is isolated from every scope with a different key,
	// for example because the host prepared a separate checkout or VM for it.
	// Tasks are admitted per key: read-only tasks share a key, an exclusive task
	// holds it alone, and tasks with different keys never wait for each other.
	// Empty is the shared default scope: every task without a claim conflicts
	// with every other one there, whatever its WorkingDir. The SDK never infers
	// isolation from paths and cannot verify the claim.
	IsolationKey string
	// Release, when non-nil, is called exactly once when the task is done with
	// the scope: after the worker returns, or when the scope is refused or the
	// task is skipped before it ran. It runs before the scope's admission is
	// freed, so a host can clean up a scope before another task is admitted to
	// it. A Scope returned together with a ScopeResolver error is discarded and
	// its Release is not called.
	Release func()
}

// ScopeResolver returns the scope for tasks[index]. It is called once per task,
// for every task at once (concurrently, not bounded by MaxParallel), before the
// task is admitted; a host that provisions resources here provisions them for
// all tasks up front. An error fails that task (its Result.Err wraps
// ErrScopeRejected) and the worker never runs; there is no fallback to the
// default scope.
type ScopeResolver func(ctx context.Context, index int, task string) (Scope, error)

// ErrScopeRejected is wrapped by Result.Err for a task that was never run
// because its scope could not be resolved or was refused by StrictScopes.
var ErrScopeRejected = errors.New("coordinator: worker scope rejected")

// admission is a per-key reader/writer gate whose waits can be canceled.
type admission struct {
	mu      sync.Mutex
	readers map[string]int
	writer  map[string]bool
	changed chan struct{} // closed and replaced on every release
}

func newAdmission() *admission {
	return &admission{readers: map[string]int{}, writer: map[string]bool{}, changed: make(chan struct{})}
}

// acquire blocks until the task can hold key (alone when exclusive) or ctx ends.
func (a *admission) acquire(ctx context.Context, key string, exclusive bool) error {
	for {
		a.mu.Lock()
		ok := !a.writer[key] && (!exclusive || a.readers[key] == 0)
		if ok {
			if exclusive {
				a.writer[key] = true
			} else {
				a.readers[key]++
			}
			a.mu.Unlock()
			return nil
		}
		ch := a.changed
		a.mu.Unlock()
		select {
		case <-ch:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

func (a *admission) release(key string, exclusive bool) {
	a.mu.Lock()
	if exclusive {
		delete(a.writer, key)
	} else if a.readers[key]--; a.readers[key] <= 0 {
		delete(a.readers, key)
	}
	close(a.changed)
	a.changed = make(chan struct{})
	a.mu.Unlock()
}

// runScoped is RunParallel with per-task scopes and admission. Each task takes
// exactly one scope key and then one MaxParallel slot, always in that order, so
// waiting cannot form a cycle; a task waiting for its key holds no slot.
func (c *Config) runScoped(ctx context.Context, cfg subagent.Config, tasks []string, limit int) []Result {
	results := make([]Result, len(tasks))
	adm := newAdmission()
	sem := make(chan struct{}, limit)
	var wg sync.WaitGroup
	for i, task := range tasks {
		wg.Add(1)
		go func(i int, task string) {
			defer wg.Done()
			results[i] = c.runScopedTask(ctx, cfg, adm, sem, i, task)
		}(i, task)
	}
	wg.Wait()
	return results
}

func (c *Config) runScopedTask(ctx context.Context, cfg subagent.Config, adm *admission, sem chan struct{}, i int, task string) Result {
	var sc Scope
	if err := ctx.Err(); err != nil {
		return c.skipped(task, err)
	}
	if c.ResolveScope != nil {
		var err error
		if sc, err = c.ResolveScope(ctx, i, task); err != nil {
			return c.notRun(task, fmt.Errorf("%w: task %d: %w", ErrScopeRejected, i, err))
		}
	}
	exclusive, admitted := true, false
	// Cleanup runs on every path: the host's Release first, then the scope's
	// admission, so the next task in the scope starts after the cleanup.
	defer func() {
		if sc.Release != nil {
			sc.Release()
		}
		if admitted {
			adm.release(sc.IsolationKey, exclusive)
		}
	}()
	switch sc.Access {
	case AccessReadOnly:
		exclusive = false
	case AccessExclusive:
	case AccessUnknown:
		if c.StrictScopes {
			return c.notRun(task, fmt.Errorf("%w: task %d: access not classified (strict scopes)", ErrScopeRejected, i))
		}
	default:
		return c.notRun(task, fmt.Errorf("%w: task %d: invalid access %d", ErrScopeRejected, i, int(sc.Access)))
	}
	// An isolation claim for a scope that overrides neither the directory nor
	// the backend has nothing behind it: the task would share both with the
	// coordinator. Strict mode refuses it (a structural check; paths are never
	// compared).
	if c.StrictScopes && sc.IsolationKey != "" && sc.WorkingDir == "" && sc.Exec == nil {
		return c.notRun(task, fmt.Errorf("%w: task %d: isolation key %q without its own working directory or backend (strict scopes)", ErrScopeRejected, i, sc.IsolationKey))
	}
	if err := adm.acquire(ctx, sc.IsolationKey, exclusive); err != nil {
		return c.skipped(task, err)
	}
	admitted = true
	select {
	case sem <- struct{}{}:
	case <-ctx.Done():
		return c.skipped(task, ctx.Err())
	}
	defer func() { <-sem }()
	// select picks at random when both are ready: start nothing once ctx is done.
	if err := ctx.Err(); err != nil {
		return c.skipped(task, err)
	}
	wcfg := cfg
	dir := c.WorkingDir
	if sc.WorkingDir != "" {
		dir = sc.WorkingDir
		wcfg.ProtectedPaths = c.scopedProtectedPaths(dir)
	}
	if sc.Exec != nil {
		wcfg.Exec = sc.Exec
	}
	return c.runWorker(ctx, wcfg, task, dir)
}

// scopedProtectedPaths keeps the protected-path list binding in a task whose
// working directory differs from Config.WorkingDir: relative entries apply to
// the task's directory and are also kept resolved against Config.WorkingDir,
// so the coordinator's own protected locations stay protected.
func (c *Config) scopedProtectedPaths(dir string) []string {
	out := append([]string(nil), c.ProtectedPaths...)
	if c.WorkingDir == "" || filepath.Clean(dir) == filepath.Clean(c.WorkingDir) {
		return out
	}
	for _, p := range c.ProtectedPaths {
		if p != "" && !filepath.IsAbs(p) {
			out = append(out, filepath.Join(c.WorkingDir, p))
		}
	}
	return out
}

// notRun is the Result of a task whose scope was refused: its worker never
// started. Its Outcome has a fresh run id and StatusFailed, and it is passed to
// OnOutcome like any other worker's.
func (c *Config) notRun(task string, err error) Result {
	o := subagent.Outcome{ID: transcript.NewAgentID(), AgentType: "worker", Status: subagent.StatusFailed, Err: err}
	if c.OnOutcome != nil {
		c.OnOutcome(o)
	}
	return Result{Task: task, Err: err, Outcome: o}
}
