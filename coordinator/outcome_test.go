package coordinator

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
	"strings"
	"sync"
	"testing"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/subagent"
	"github.com/mkilijanek/Norma/tool"
)

var workerUsage = llm.Usage{InputTokens: 7, OutputTokens: 3}

// taskProvider answers by the task text: "fail ..." is a provider error,
// "loop ..." always calls a tool (so the worker hits MaxTurns), "block ..."
// waits for its context, anything else echoes the task. Every call reports
// workerUsage.
type taskProvider struct{}

func (taskProvider) Stream(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	task := req.Messages[0].Text()
	return func(yield func(llm.StreamEvent, error) bool) {
		if !yield(llm.StreamEvent{Type: llm.SEMessageStart, Usage: workerUsage}, nil) {
			return
		}
		var evs []llm.StreamEvent
		switch {
		case strings.HasPrefix(task, "fail"):
			yield(llm.StreamEvent{}, errors.New("provider down"))
			return
		case strings.HasPrefix(task, "block"):
			<-ctx.Done()
			yield(llm.StreamEvent{}, ctx.Err())
			return
		case strings.HasPrefix(task, "loop"):
			evs = []llm.StreamEvent{
				{Type: llm.SEToolUseStart, ToolID: "c", ToolName: "Ping"},
				{Type: llm.SEToolInputJSON, Text: `{}`},
				{Type: llm.SEMessageDelta, StopReason: "tool_use"},
			}
		default:
			evs = []llm.StreamEvent{
				{Type: llm.SETextDelta, Text: "did: " + task},
				{Type: llm.SEMessageDelta, StopReason: "end_turn"},
			}
		}
		for _, ev := range append(evs, llm.StreamEvent{Type: llm.SEMessageStop}) {
			if !yield(ev, nil) {
				return
			}
		}
	}
}

func (p taskProvider) Complete(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	return accumulateStream(ctx, p, req)
}

func pingTool() tool.CoreTool {
	return tool.Build(tool.Spec{
		Name: "Ping", Description: "Ping", Schema: map[string]any{"type": "object"},
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(context.Context, json.RawMessage, *tool.ToolContext) (tool.Result, error) {
			return tool.Text("pong"), nil
		},
	})
}

func TestRunParallelOutcomes(t *testing.T) {
	var mu sync.Mutex
	var hooked []subagent.Outcome
	c := &Config{
		Provider:       taskProvider{},
		WorkerTools:    tool.NewRegistry(pingTool()),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
		MaxTurns:       2,
		MaxParallel:    2,
		OnOutcome: func(o subagent.Outcome) {
			mu.Lock()
			hooked = append(hooked, o)
			mu.Unlock()
		},
	}
	tasks := []string{"task A", "fail B", "loop C", "task D"}
	want := []struct {
		status subagent.Status
		err    bool
		calls  int
	}{
		{subagent.StatusCompleted, false, 1},
		{subagent.StatusFailed, true, 1},
		{subagent.StatusMaxTurns, false, 2},
		{subagent.StatusCompleted, false, 1},
	}
	results := c.RunParallel(context.Background(), tasks)
	if len(results) != len(tasks) {
		t.Fatalf("results=%d", len(results))
	}
	ids := map[string]bool{}
	var total llm.Usage
	for i, r := range results {
		w := want[i]
		if r.Task != tasks[i] {
			t.Fatalf("result %d is for task %q, want %q (order not kept)", i, r.Task, tasks[i])
		}
		if r.Outcome.Status != w.status || (r.Err != nil) != w.err || (r.Outcome.Err != nil) != w.err {
			t.Fatalf("task %q: status %q err %v, want status %q err=%v", r.Task, r.Outcome.Status, r.Err, w.status, w.err)
		}
		if wantUsage := (llm.Usage{InputTokens: 7 * w.calls, OutputTokens: 3 * w.calls}); r.Outcome.Usage != wantUsage {
			t.Fatalf("task %q: usage %+v, want %+v", r.Task, r.Outcome.Usage, wantUsage)
		}
		if r.Outcome.ID == "" || ids[r.Outcome.ID] {
			t.Fatalf("task %q: id %q missing or reused", r.Task, r.Outcome.ID)
		}
		ids[r.Outcome.ID] = true
		if r.Outcome.Completed() && (r.Output != r.Outcome.Text || !strings.Contains(r.Output, tasks[i])) {
			t.Fatalf("task %q: output %q, outcome text %q", r.Task, r.Output, r.Outcome.Text)
		}
		total.Add(r.Outcome.Usage)
	}
	if total != (llm.Usage{InputTokens: 7 * 5, OutputTokens: 3 * 5}) {
		t.Fatalf("summed worker usage %+v, want 5 model calls' worth", total)
	}
	if len(hooked) != len(tasks) {
		t.Fatalf("OnOutcome called %d times, want %d", len(hooked), len(tasks))
	}
	for _, o := range hooked {
		if !ids[o.ID] {
			t.Fatalf("OnOutcome saw id %q not in results", o.ID)
		}
	}
}

// Canceling ctx is reported as StatusCanceled for a worker in flight; workers
// still queued behind the full semaphore are never started and come back as
// StatusSkipped, in task order, with the context error.
func TestRunParallelCanceled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	// Cancel once "block A" is in its model call, holding the only slot.
	p := &countingProvider{onCall: cancel}
	var mu sync.Mutex
	var hooked []subagent.Outcome
	c := &Config{
		Provider:       p,
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
		MaxParallel:    1,
		OnOutcome: func(o subagent.Outcome) {
			mu.Lock()
			hooked = append(hooked, o)
			mu.Unlock()
		},
	}
	tasks := []string{"block A", "task B", "task C"}
	results := c.RunParallel(ctx, tasks)
	want := []subagent.Status{subagent.StatusCanceled, subagent.StatusSkipped, subagent.StatusSkipped}
	for i, r := range results {
		if r.Task != tasks[i] || r.Outcome.Status != want[i] || !errors.Is(r.Err, context.Canceled) || !errors.Is(r.Outcome.Err, context.Canceled) {
			t.Fatalf("result %d: task %q status %q err %v, want %q canceled", i, r.Task, r.Outcome.Status, r.Err, want[i])
		}
	}
	if n := p.count(); n != 1 {
		t.Fatalf("model calls = %d, want 1 (no worker may start after cancel)", n)
	}
	if len(hooked) != len(tasks) {
		t.Fatalf("OnOutcome called %d times, want %d", len(hooked), len(tasks))
	}
}

// A context already done starts nothing.
func TestRunParallelCanceledBeforeStart(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	p := &countingProvider{}
	c := &Config{Provider: p, PermissionMode: permission.ModeBypass, WorkingDir: t.TempDir()}
	for _, r := range c.RunParallel(ctx, []string{"task A", "task B"}) {
		if r.Outcome.Status != subagent.StatusSkipped || !errors.Is(r.Err, context.Canceled) {
			t.Fatalf("task %q: status %q err %v", r.Task, r.Outcome.Status, r.Err)
		}
	}
	if p.count() != 0 {
		t.Fatalf("model calls = %d, want 0", p.count())
	}
}

// A shared budget caps worker launches; refused tasks are skipped, not run,
// and results stay in task order.
func TestRunParallelBudgetExhausted(t *testing.T) {
	p := &countingProvider{}
	b := subagent.NewBudget(subagent.BudgetLimits{MaxLaunches: 2})
	c := &Config{Provider: p, PermissionMode: permission.ModeBypass, WorkingDir: t.TempDir(), MaxParallel: 4, Budget: b}
	tasks := []string{"task A", "task B", "task C", "task D"}
	results := c.RunParallel(context.Background(), tasks)
	var done, skipped int
	for i, r := range results {
		if r.Task != tasks[i] {
			t.Fatalf("result %d is for %q (order not kept)", i, r.Task)
		}
		switch r.Outcome.Status {
		case subagent.StatusCompleted:
			done++
		case subagent.StatusSkipped:
			if !errors.Is(r.Err, subagent.ErrBudgetExhausted) || r.Output != "" {
				t.Fatalf("task %q: skipped with err %v output %q", r.Task, r.Err, r.Output)
			}
			skipped++
		default:
			t.Fatalf("task %q: status %q", r.Task, r.Outcome.Status)
		}
	}
	if done != 2 || skipped != 2 || p.count() != 2 {
		t.Fatalf("completed %d skipped %d model calls %d, want 2/2/2", done, skipped, p.count())
	}
	if u := b.Usage(); u.Launches != 2 || u.Skipped != 2 || u.Usage != (llm.Usage{InputTokens: 14, OutputTokens: 6}) {
		t.Fatalf("budget usage %+v", u)
	}
}

// Two coordinator runs with their own budgets, at the same time, are
// independent: each admits exactly its own limit.
func TestRunParallelIndependentBudgets(t *testing.T) {
	limits := []int{1, 3}
	tasks := []string{"task A", "task B", "task C", "task D"}
	var wg sync.WaitGroup
	got := make([][]Result, len(limits))
	providers := make([]*countingProvider, len(limits))
	for i, n := range limits {
		providers[i] = &countingProvider{}
		c := &Config{
			Provider: providers[i], PermissionMode: permission.ModeBypass, WorkingDir: t.TempDir(), MaxParallel: 2,
			Budget: subagent.NewBudget(subagent.BudgetLimits{MaxLaunches: n}),
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			got[i] = c.RunParallel(context.Background(), tasks)
		}()
	}
	wg.Wait()
	for i, n := range limits {
		done := 0
		for _, r := range got[i] {
			if r.Outcome.Completed() {
				done++
			}
		}
		if done != n || providers[i].count() != n {
			t.Fatalf("run %d: completed %d, model calls %d, want %d", i, done, providers[i].count(), n)
		}
	}
}

// countingProvider is taskProvider with a count of model calls.
// onCall, when set, runs at the start of every call.
type countingProvider struct {
	taskProvider
	onCall func()
	mu     sync.Mutex
	calls  int
}

func (p *countingProvider) Stream(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	p.mu.Lock()
	p.calls++
	p.mu.Unlock()
	if p.onCall != nil {
		p.onCall()
	}
	return p.taskProvider.Stream(ctx, req)
}

func (p *countingProvider) Complete(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	return accumulateStream(ctx, p, req)
}

func (p *countingProvider) count() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.calls
}

// Outcomes of workers the coordinator model starts through AgentTool reach
// OnOutcome too.
func TestAgentToolForwardsOnOutcome(t *testing.T) {
	var got []subagent.Outcome
	c := &Config{
		Provider:       taskProvider{},
		PermissionMode: permission.ModeBypass,
		OnOutcome:      func(o subagent.Outcome) { got = append(got, o) },
	}
	res, err := c.AgentTool().Call(context.Background(), []byte(`{"agent_type":"worker","prompt":"task Z"}`), &tool.ToolContext{})
	if err != nil || !strings.Contains(res.Flatten(), "task Z") {
		t.Fatalf("Agent tool: %q, %v", res.Flatten(), err)
	}
	if len(got) != 1 || !got[0].Completed() || got[0].AgentType != "worker" || got[0].Usage != workerUsage {
		t.Fatalf("outcomes = %+v", got)
	}
}
