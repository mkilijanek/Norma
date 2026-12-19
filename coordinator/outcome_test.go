package coordinator

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
	"strings"
	"sync"
	"testing"
	"time"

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

// Canceling ctx is reported as StatusCanceled, distinct from a failure, for
// workers in flight and for workers started after the cancel.
func TestRunParallelCanceled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	c := &Config{
		Provider:       taskProvider{},
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
		MaxParallel:    1,
	}
	// With one slot, "block A" is in flight when ctx is canceled and
	// "block B" starts only afterwards.
	time.AfterFunc(20*time.Millisecond, cancel)
	results := c.RunParallel(ctx, []string{"block A", "block B"})
	for _, r := range results {
		if r.Outcome.Status != subagent.StatusCanceled || !errors.Is(r.Err, context.Canceled) {
			t.Fatalf("task %q: status %q err %v, want canceled", r.Task, r.Outcome.Status, r.Err)
		}
	}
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
