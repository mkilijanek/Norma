package subagent

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
	"github.com/mkilijanek/Norma/transcript"
)

// turnUsage is what every scripted model call reports.
var turnUsage = llm.Usage{InputTokens: 10, OutputTokens: 5}

// stepProvider answers each model call with step(n, req), where n counts
// calls from 1. Every call reports turnUsage. It is safe for concurrent use.
type stepProvider struct {
	mu    sync.Mutex
	calls int
	step  func(ctx context.Context, n int, req llm.CompletionRequest) ([]llm.StreamEvent, error)
}

func (p *stepProvider) Stream(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	p.mu.Lock()
	p.calls++
	n := p.calls
	p.mu.Unlock()
	return func(yield func(llm.StreamEvent, error) bool) {
		if !yield(llm.StreamEvent{Type: llm.SEMessageStart, Usage: turnUsage}, nil) {
			return
		}
		evs, err := p.step(ctx, n, req)
		for _, ev := range evs {
			if !yield(ev, nil) {
				return
			}
		}
		if err != nil {
			yield(llm.StreamEvent{}, err)
		}
	}
}

func (p *stepProvider) Complete(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	acc := llm.NewAccumulator()
	for ev, err := range p.Stream(ctx, req) {
		if err != nil {
			return llm.Message{}, "", llm.Usage{}, err
		}
		acc.Add(ev)
	}
	return acc.Message(), acc.StopReason, acc.Usage, nil
}

func (p *stepProvider) count() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.calls
}

func textTurn(text string) []llm.StreamEvent {
	return []llm.StreamEvent{
		{Type: llm.SETextDelta, Text: text},
		{Type: llm.SEMessageDelta, StopReason: "end_turn"},
		{Type: llm.SEMessageStop},
	}
}

func toolTurn(id, name, input string) []llm.StreamEvent {
	return []llm.StreamEvent{
		{Type: llm.SEToolUseStart, ToolID: id, ToolName: name},
		{Type: llm.SEToolInputJSON, Text: input},
		{Type: llm.SEMessageDelta, StopReason: "tool_use"},
		{Type: llm.SEMessageStop},
	}
}

func outcomeConfig(p llm.Provider, maxTurns int) Config {
	return Config{
		Provider:    p,
		ParentTools: tool.NewRegistry(namedTool("Ping")),
		Agents: map[string]Definition{
			"a": {Prompt: []string{"p"}, PermissionMode: permission.ModeBypass, MaxTurns: maxTurns},
		},
	}
}

func usageTimes(n int) llm.Usage {
	return llm.Usage{InputTokens: turnUsage.InputTokens * n, OutputTokens: turnUsage.OutputTokens * n}
}

func TestRunOutcome(t *testing.T) {
	boom := errors.New("provider exploded")
	cases := []struct {
		name       string
		maxTurns   int
		timeout    time.Duration
		cancel     bool
		step       func(ctx context.Context, n int, req llm.CompletionRequest) ([]llm.StreamEvent, error)
		wantStatus Status
		wantReason harness.TerminalReason
		wantText   string
		wantErr    error // matched with errors.Is; nil means Err must be nil
		wantTurns  int   // harness.Terminal.Turns counts the model turn in progress
		wantCalls  int
	}{
		{
			name: "completed",
			step: func(context.Context, int, llm.CompletionRequest) ([]llm.StreamEvent, error) {
				return textTurn("all done"), nil
			},
			wantStatus: StatusCompleted, wantReason: harness.ReasonCompleted, wantText: "all done", wantTurns: 1, wantCalls: 1,
		},
		{
			name: "completed after a tool turn",
			step: func(_ context.Context, n int, _ llm.CompletionRequest) ([]llm.StreamEvent, error) {
				if n == 1 {
					return toolTurn("c1", "Ping", `{}`), nil
				}
				return textTurn("pinged"), nil
			},
			wantStatus: StatusCompleted, wantReason: harness.ReasonCompleted, wantText: "pinged", wantTurns: 2, wantCalls: 2,
		},
		{
			// A budget stop has a nil error and no final text, so the old Run
			// API cannot tell it from success; the outcome must not say completed.
			name:     "max turns",
			maxTurns: 2,
			step: func(_ context.Context, n int, _ llm.CompletionRequest) ([]llm.StreamEvent, error) {
				return toolTurn(fmt.Sprintf("c%d", n), "Ping", `{}`), nil
			},
			wantStatus: StatusMaxTurns, wantReason: harness.ReasonMaxTurns, wantTurns: 2, wantCalls: 2,
		},
		{
			name: "provider error",
			step: func(context.Context, int, llm.CompletionRequest) ([]llm.StreamEvent, error) {
				return nil, boom
			},
			wantStatus: StatusFailed, wantReason: harness.ReasonModelError, wantErr: boom, wantTurns: 1, wantCalls: 1,
		},
		{
			name:    "timeout",
			timeout: 20 * time.Millisecond,
			step: func(ctx context.Context, _ int, _ llm.CompletionRequest) ([]llm.StreamEvent, error) {
				<-ctx.Done()
				return nil, ctx.Err()
			},
			wantStatus: StatusTimeout, wantReason: harness.ReasonAbortedStreaming, wantErr: context.DeadlineExceeded, wantTurns: 1, wantCalls: 1,
		},
		{
			name:   "canceled",
			cancel: true,
			step: func(ctx context.Context, _ int, _ llm.CompletionRequest) ([]llm.StreamEvent, error) {
				<-ctx.Done()
				return nil, ctx.Err()
			},
			wantStatus: StatusCanceled, wantReason: harness.ReasonAbortedStreaming, wantErr: context.Canceled, wantTurns: 1, wantCalls: 1,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			p := &stepProvider{step: c.step}
			ctx := context.Background()
			if c.timeout > 0 {
				var cancel context.CancelFunc
				ctx, cancel = context.WithTimeout(ctx, c.timeout)
				defer cancel()
			}
			if c.cancel {
				var cancel context.CancelFunc
				ctx, cancel = context.WithCancel(ctx)
				time.AfterFunc(20*time.Millisecond, cancel)
			}
			var hooked []Outcome
			cfg := outcomeConfig(p, c.maxTurns)
			cfg.OnOutcome = func(o Outcome) { hooked = append(hooked, o) }

			o := RunOutcome(ctx, cfg, "a", "go", t.TempDir())

			if o.Status != c.wantStatus || o.Reason != c.wantReason {
				t.Fatalf("status/reason = %q/%q, want %q/%q (err %v)", o.Status, o.Reason, c.wantStatus, c.wantReason, o.Err)
			}
			if o.Completed() != (c.wantStatus == StatusCompleted) {
				t.Fatalf("Completed() = %v for status %q", o.Completed(), o.Status)
			}
			if c.wantErr == nil && o.Err != nil {
				t.Fatalf("err = %v, want nil", o.Err)
			}
			if c.wantErr != nil && !errors.Is(o.Err, c.wantErr) {
				t.Fatalf("err = %v, want %v", o.Err, c.wantErr)
			}
			if o.Text != c.wantText || o.TextTruncated {
				t.Fatalf("text = %q (truncated %v), want %q", o.Text, o.TextTruncated, c.wantText)
			}
			if o.Turns != c.wantTurns {
				t.Fatalf("turns = %d, want %d", o.Turns, c.wantTurns)
			}
			if got := p.count(); got != c.wantCalls {
				t.Fatalf("model calls = %d, want %d", got, c.wantCalls)
			}
			if want := usageTimes(c.wantCalls); o.Usage != want {
				t.Fatalf("usage = %+v, want %+v", o.Usage, want)
			}
			if o.ID == "" || o.AgentType != "a" || o.Duration <= 0 {
				t.Fatalf("id=%q agentType=%q duration=%v", o.ID, o.AgentType, o.Duration)
			}
			if len(hooked) != 1 || hooked[0].ID != o.ID || hooked[0].Status != o.Status {
				t.Fatalf("OnOutcome got %+v, want exactly the returned outcome", hooked)
			}
		})
	}
}

// Run keeps its old contract on top of the outcome: final text and error.
func TestRunWrapperUnchanged(t *testing.T) {
	ok := &stepProvider{step: func(context.Context, int, llm.CompletionRequest) ([]llm.StreamEvent, error) {
		return textTurn("answer"), nil
	}}
	if out, err := Run(context.Background(), outcomeConfig(ok, 0), "a", "go", t.TempDir()); out != "answer" || err != nil {
		t.Fatalf("Run = %q, %v", out, err)
	}
	boom := errors.New("boom")
	bad := &stepProvider{step: func(context.Context, int, llm.CompletionRequest) ([]llm.StreamEvent, error) {
		return nil, boom
	}}
	if out, err := Run(context.Background(), outcomeConfig(bad, 0), "a", "go", t.TempDir()); out != "" || !errors.Is(err, boom) {
		t.Fatalf("Run = %q, %v; want the provider error", out, err)
	}
	if _, err := Run(context.Background(), outcomeConfig(ok, 0), "nope", "go", t.TempDir()); err == nil {
		t.Fatal("Run with an unknown agent_type: want an error")
	}
}

func TestRunOutcomeUnknownAgentType(t *testing.T) {
	p := &stepProvider{step: func(context.Context, int, llm.CompletionRequest) ([]llm.StreamEvent, error) {
		return textTurn("x"), nil
	}}
	o := RunOutcome(context.Background(), outcomeConfig(p, 0), "nope", "go", t.TempDir())
	if o.Status != StatusFailed || o.Err == nil || o.ID == "" || o.Reason != "" || o.AgentType != "nope" {
		t.Fatalf("outcome = %+v", o)
	}
	if p.count() != 0 {
		t.Fatalf("an unknown agent_type must not call the model")
	}
}

// The outcome's text is bounded; Run and the Agent tool still return it whole.
func TestRunOutcomeBoundsText(t *testing.T) {
	long := strings.Repeat("é", MaxOutcomeTextBytes) // 2 bytes per rune: twice the bound
	p := &stepProvider{step: func(context.Context, int, llm.CompletionRequest) ([]llm.StreamEvent, error) {
		return textTurn(long), nil
	}}
	cfg := outcomeConfig(p, 0)
	o := RunOutcome(context.Background(), cfg, "a", "go", t.TempDir())
	if !o.TextTruncated || len(o.Text) > MaxOutcomeTextBytes || !strings.HasPrefix(long, o.Text) || !strings.HasSuffix(o.Text, "é") {
		t.Fatalf("text not bounded on a rune boundary: len=%d truncated=%v", len(o.Text), o.TextTruncated)
	}
	if out, _ := Run(context.Background(), cfg, "a", "go", t.TempDir()); out != long {
		t.Fatalf("Run text was cut: len=%d, want %d", len(out), len(long))
	}
	res, err := NewTool(cfg).Call(context.Background(), []byte(`{"agent_type":"a","prompt":"go"}`), &tool.ToolContext{})
	if err != nil || res.Flatten() != long {
		t.Fatalf("Agent tool text was cut: len=%d err=%v", len(res.Flatten()), err)
	}
}

// Parallel children get distinct ids, and each id names its sidechain transcript.
func TestRunOutcomeUniqueIDsAndTranscriptCorrelation(t *testing.T) {
	p := &stepProvider{step: func(context.Context, int, llm.CompletionRequest) ([]llm.StreamEvent, error) {
		return textTurn("ok"), nil
	}}
	store := transcript.NewStore(t.TempDir())
	cfg := outcomeConfig(p, 0)
	cfg.Transcript = store
	ctx := transcript.WithSessionID(context.Background(), "parent")

	const n = 16
	ids := make([]string, n)
	var wg sync.WaitGroup
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ids[i] = RunOutcome(ctx, cfg, "a", "go", t.TempDir()).ID
		}()
	}
	wg.Wait()
	seen := map[string]bool{}
	for _, id := range ids {
		if id == "" || seen[id] {
			t.Fatalf("ids not unique: %v", ids)
		}
		seen[id] = true
		if _, err := os.Stat(store.AgentPath("parent", id)); err != nil {
			t.Fatalf("no sidechain transcript for outcome id %s: %v", id, err)
		}
	}
}

// A parent loop's usage holds only its own model calls; the child's usage is
// reported once, in its outcome, so adding the two does not double count.
func TestParentUsageExcludesChildUsage(t *testing.T) {
	p := &stepProvider{step: func(_ context.Context, _ int, req llm.CompletionRequest) ([]llm.StreamEvent, error) {
		if len(req.System) > 0 && req.System[0] == "child" {
			return textTurn("child answer"), nil
		}
		// Parent: delegate once, then finish after the tool result.
		if last := req.Messages[len(req.Messages)-1]; len(last.Content) > 0 && last.Content[0].Type == llm.BlockToolResult {
			return textTurn("parent done"), nil
		}
		return toolTurn("p1", "Agent", `{"agent_type":"a","prompt":"go"}`), nil
	}}
	var child []Outcome
	agentTool := NewTool(Config{
		Provider:  p,
		Agents:    map[string]Definition{"a": {Prompt: []string{"child"}, PermissionMode: permission.ModeBypass}},
		OnOutcome: func(o Outcome) { child = append(child, o) },
	})
	var term *harness.Terminal
	for ev, err := range harness.Query(context.Background(), harness.QueryInput{
		Provider:       p,
		System:         []string{"parent"},
		Messages:       []llm.Message{llm.UserText("start")},
		Tools:          tool.NewRegistry(agentTool),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
	}, harness.QueryDeps{}) {
		if err != nil {
			t.Fatal(err)
		}
		if ev.Kind == harness.KindResult {
			term = ev.Terminal
		}
	}
	if term == nil || term.Reason != harness.ReasonCompleted || term.Text != "parent done" {
		t.Fatalf("parent terminal = %+v", term)
	}
	if len(child) != 1 || !child[0].Completed() || child[0].Text != "child answer" {
		t.Fatalf("child outcomes = %+v", child)
	}
	if p.count() != 3 {
		t.Fatalf("model calls = %d, want 3 (2 parent + 1 child)", p.count())
	}
	if term.Usage != usageTimes(2) || child[0].Usage != usageTimes(1) {
		t.Fatalf("parent usage %+v (want %+v), child usage %+v (want %+v)",
			term.Usage, usageTimes(2), child[0].Usage, usageTimes(1))
	}
}

func TestClassify(t *testing.T) {
	boom := errors.New("boom")
	for _, c := range []struct {
		reason harness.TerminalReason
		err    error
		want   Status
	}{
		{harness.ReasonCompleted, nil, StatusCompleted},
		{harness.ReasonCompleted, boom, StatusFailed},
		{harness.ReasonMaxTurns, nil, StatusMaxTurns},
		{harness.ReasonTimeout, nil, StatusTimeout},
		{harness.ReasonAbortedStreaming, context.Canceled, StatusCanceled},
		{harness.ReasonAbortedTools, context.DeadlineExceeded, StatusTimeout},
		{harness.ReasonModelError, fmt.Errorf("wrapped: %w", context.DeadlineExceeded), StatusTimeout},
		{harness.ReasonModelError, boom, StatusFailed},
		{harness.ReasonPromptTooLong, boom, StatusFailed},
		{harness.ReasonBlockingLimit, nil, StatusFailed},
		{harness.ReasonImageError, nil, StatusFailed},
		{harness.ReasonHookStopped, nil, StatusStopped},
		{harness.ReasonStopHookPrevented, nil, StatusStopped},
		{"", boom, StatusFailed},
	} {
		if got := classify(c.reason, c.err); got != c.want {
			t.Errorf("classify(%q, %v) = %q, want %q", c.reason, c.err, got, c.want)
		}
	}
}
