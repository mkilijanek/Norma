package subagent

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

func loopForever(_ context.Context, n int, _ llm.CompletionRequest) ([]llm.StreamEvent, error) {
	return toolTurn(fmt.Sprintf("c%d", n), "Ping", `{}`), nil
}

func answer(context.Context, int, llm.CompletionRequest) ([]llm.StreamEvent, error) {
	return textTurn("done"), nil
}

// A refused run never starts: no model call, StatusSkipped, ErrBudgetExhausted,
// and OnOutcome still hears about it.
func TestBudgetLaunchLimit(t *testing.T) {
	p := &stepProvider{step: answer}
	var hooked []Outcome
	cfg := outcomeConfig(p, 0)
	cfg.Budget = NewBudget(BudgetLimits{MaxLaunches: 2})
	cfg.OnOutcome = func(o Outcome) { hooked = append(hooked, o) }

	want := []Status{StatusCompleted, StatusCompleted, StatusSkipped, StatusSkipped}
	for i, w := range want {
		o := RunOutcome(context.Background(), cfg, "a", "go", t.TempDir())
		if o.Status != w {
			t.Fatalf("run %d: status %q (err %v), want %q", i, o.Status, o.Err, w)
		}
		if w == StatusSkipped && (!errors.Is(o.Err, ErrBudgetExhausted) || o.ID == "" || o.Turns != 0 || o.Usage != (llm.Usage{})) {
			t.Fatalf("run %d: skipped outcome %+v", i, o)
		}
	}
	if p.count() != 2 {
		t.Fatalf("model calls = %d, want 2", p.count())
	}
	if len(hooked) != len(want) {
		t.Fatalf("OnOutcome called %d times, want %d", len(hooked), len(want))
	}
	if u := cfg.Budget.Usage(); u.Launches != 2 || u.Skipped != 2 || u.Turns != 2 || u.Usage != usageTimes(2) {
		t.Fatalf("budget usage = %+v", u)
	}
}

// Cumulative turns are a hard cap: each run reserves its allowance on
// admission, gets at most what is left, and returns what it did not use.
func TestBudgetTurnLimit(t *testing.T) {
	cases := []struct {
		name      string
		budget    int
		defTurns  int
		steps     []func(context.Context, int, llm.CompletionRequest) ([]llm.StreamEvent, error)
		want      []Status
		wantTurns []int
		wantUsed  int
	}{
		{
			name: "remainder is cut", budget: 3, defTurns: 2,
			steps:     []func(context.Context, int, llm.CompletionRequest) ([]llm.StreamEvent, error){loopForever, loopForever, loopForever},
			want:      []Status{StatusMaxTurns, StatusMaxTurns, StatusSkipped},
			wantTurns: []int{2, 1, 0}, wantUsed: 3,
		},
		{
			name: "unused turns are refunded", budget: 4, defTurns: 3,
			steps:     []func(context.Context, int, llm.CompletionRequest) ([]llm.StreamEvent, error){answer, loopForever, answer},
			want:      []Status{StatusCompleted, StatusMaxTurns, StatusSkipped},
			wantTurns: []int{1, 3, 0}, wantUsed: 4,
		},
		{
			name: "unlimited definition takes the remainder", budget: 2, defTurns: 0,
			steps:     []func(context.Context, int, llm.CompletionRequest) ([]llm.StreamEvent, error){loopForever, answer},
			want:      []Status{StatusMaxTurns, StatusSkipped},
			wantTurns: []int{2, 0}, wantUsed: 2,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			b := NewBudget(BudgetLimits{MaxTurns: c.budget})
			calls := 0
			for i, step := range c.steps {
				p := &stepProvider{step: step}
				cfg := outcomeConfig(p, c.defTurns)
				cfg.Budget = b
				o := RunOutcome(context.Background(), cfg, "a", "go", t.TempDir())
				if o.Status != c.want[i] || o.Turns != c.wantTurns[i] {
					t.Fatalf("run %d: status %q turns %d (err %v), want %q turns %d", i, o.Status, o.Turns, o.Err, c.want[i], c.wantTurns[i])
				}
				calls += p.count()
			}
			if u := b.Usage(); u.Turns != c.wantUsed || calls != c.wantUsed || u.Usage != usageTimes(calls) {
				t.Fatalf("budget usage %+v after %d model calls, want %d turns", u, calls, c.wantUsed)
			}
		})
	}
}

func TestBudgetDeadline(t *testing.T) {
	block := func(ctx context.Context, _ int, _ llm.CompletionRequest) ([]llm.StreamEvent, error) {
		<-ctx.Done()
		return nil, ctx.Err()
	}
	t.Run("passed", func(t *testing.T) {
		p := &stepProvider{step: answer}
		cfg := outcomeConfig(p, 0)
		cfg.Budget = NewBudget(BudgetLimits{Deadline: time.Now().Add(-time.Second)})
		o := RunOutcome(context.Background(), cfg, "a", "go", t.TempDir())
		if o.Status != StatusSkipped || !errors.Is(o.Err, ErrBudgetExhausted) || p.count() != 0 {
			t.Fatalf("status %q err %v calls %d", o.Status, o.Err, p.count())
		}
	})
	t.Run("expires in flight", func(t *testing.T) {
		p := &stepProvider{step: block}
		cfg := outcomeConfig(p, 0)
		cfg.Budget = NewBudget(BudgetLimits{Deadline: time.Now().Add(200 * time.Millisecond)})
		o := RunOutcome(context.Background(), cfg, "a", "go", t.TempDir())
		if o.Status != StatusTimeout || !errors.Is(o.Err, context.DeadlineExceeded) {
			t.Fatalf("status %q err %v, want timeout", o.Status, o.Err)
		}
	})
	t.Run("definition MaxDuration", func(t *testing.T) {
		slow := &stepProvider{step: func(ctx context.Context, n int, req llm.CompletionRequest) ([]llm.StreamEvent, error) {
			time.Sleep(20 * time.Millisecond)
			return loopForever(ctx, n, req)
		}}
		cfg := outcomeConfig(slow, 0)
		def := cfg.Agents["a"]
		def.MaxDuration = 30 * time.Millisecond
		cfg.Agents["a"] = def
		o := RunOutcome(context.Background(), cfg, "a", "go", t.TempDir())
		if o.Status != StatusTimeout || o.Err != nil {
			t.Fatalf("status %q err %v, want a graceful timeout", o.Status, o.Err)
		}
	})
	t.Run("canceled context without budget", func(t *testing.T) {
		p := &stepProvider{step: answer}
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		o := RunOutcome(ctx, outcomeConfig(p, 0), "a", "go", t.TempDir())
		if o.Status != StatusSkipped || !errors.Is(o.Err, context.Canceled) || p.count() != 0 {
			t.Fatalf("status %q err %v calls %d", o.Status, o.Err, p.count())
		}
	})
	t.Run("canceled context", func(t *testing.T) {
		p := &stepProvider{step: answer}
		cfg := outcomeConfig(p, 0)
		cfg.Budget = NewBudget(BudgetLimits{MaxLaunches: 5})
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		o := RunOutcome(ctx, cfg, "a", "go", t.TempDir())
		if o.Status != StatusSkipped || !errors.Is(o.Err, context.Canceled) || p.count() != 0 {
			t.Fatalf("status %q err %v calls %d", o.Status, o.Err, p.count())
		}
		if u := cfg.Budget.Usage(); u.Launches != 0 || u.Skipped != 1 {
			t.Fatalf("budget usage = %+v", u)
		}
	})
}

// A child that delegates again is still bound by the enclosing budget, even
// when the nested Agent tool's Config names no budget or a larger one.
func TestBudgetCannotBeResetByNestedDelegation(t *testing.T) {
	for _, name := range []string{"no budget", "fresh larger budget"} {
		t.Run(name, func(t *testing.T) {
			p := &stepProvider{step: func(_ context.Context, n int, _ llm.CompletionRequest) ([]llm.StreamEvent, error) {
				if n == 1 {
					return toolTurn("d1", "Agent", `{"agent_type":"a","prompt":"nested"}`), nil
				}
				return textTurn("parent done"), nil
			}}
			var inner []Outcome
			innerCfg := Config{
				Provider:    p,
				ParentTools: tool.NewRegistry(namedTool("Ping")),
				Agents:      map[string]Definition{"a": {Prompt: []string{"p"}, PermissionMode: permission.ModeBypass}},
				OnOutcome:   func(o Outcome) { inner = append(inner, o) },
			}
			if name == "fresh larger budget" {
				innerCfg.Budget = NewBudget(BudgetLimits{MaxLaunches: 10})
			}
			outer := Config{
				Provider:    p,
				ParentTools: tool.NewRegistry(NewTool(innerCfg)),
				Agents:      map[string]Definition{"a": {Prompt: []string{"p"}, PermissionMode: permission.ModeBypass}},
				Budget:      NewBudget(BudgetLimits{MaxLaunches: 1}),
			}
			o := RunOutcome(context.Background(), outer, "a", "go", t.TempDir())
			if !o.Completed() || o.Text != "parent done" {
				t.Fatalf("outer outcome %+v", o)
			}
			if len(inner) != 1 || inner[0].Status != StatusSkipped || !errors.Is(inner[0].Err, ErrBudgetExhausted) {
				t.Fatalf("nested outcomes %+v, want one skipped run", inner)
			}
			if p.count() != 2 {
				t.Fatalf("model calls = %d, want 2 (the nested child must not run)", p.count())
			}
			if u := outer.Budget.Usage(); u.Launches != 1 || u.Skipped != 1 {
				t.Fatalf("outer budget usage %+v", u)
			}
		})
	}
}

// Admission is atomic under concurrency, and two budgets used at the same
// time do not affect each other.
func TestBudgetConcurrentIndependent(t *testing.T) {
	const perBudget, runs = 3, 8
	budgets := []*Budget{NewBudget(BudgetLimits{MaxLaunches: perBudget}), NewBudget(BudgetLimits{MaxLaunches: perBudget})}
	providers := []*stepProvider{{step: answer}, {step: answer}}
	var wg sync.WaitGroup
	var mu sync.Mutex
	completed := map[int]int{}
	for bi := range budgets {
		cfg := outcomeConfig(providers[bi], 0)
		cfg.Budget = budgets[bi]
		for range runs {
			wg.Add(1)
			go func() {
				defer wg.Done()
				o := RunOutcome(context.Background(), cfg, "a", "go", t.TempDir())
				if o.Completed() {
					mu.Lock()
					completed[bi]++
					mu.Unlock()
				}
			}()
		}
	}
	wg.Wait()
	for bi, b := range budgets {
		if u := b.Usage(); completed[bi] != perBudget || u.Launches != perBudget || u.Skipped != runs-perBudget || providers[bi].count() != perBudget {
			t.Fatalf("budget %d: completed %d, usage %+v, calls %d", bi, completed[bi], u, providers[bi].count())
		}
	}
}
