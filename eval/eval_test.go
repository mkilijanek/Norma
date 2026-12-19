package eval

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
)

// doneAgent returns a completed terminal without touching the fixture.
func doneAgent(context.Context, *Fixture, string) (*harness.Terminal, error) {
	return &harness.Terminal{Reason: harness.ReasonCompleted, Turns: 1}, nil
}

func passGrade(context.Context, *Fixture, *harness.Terminal) ([]Assertion, error) {
	return []Assertion{Check("ok", true, "")}, nil
}

func runOne(t *testing.T, r *Runner, task Task) TrialResult {
	t.Helper()
	if r.FixtureRoot == "" {
		r.FixtureRoot = t.TempDir()
	}
	rep, err := r.Run(context.Background(), task)
	if err != nil {
		t.Fatal(err)
	}
	if len(rep.Tasks) != 1 || len(rep.Tasks[0].Results) != 1 {
		t.Fatalf("report shape: %+v", rep)
	}
	return rep.Tasks[0].Results[0]
}

func wantError(t *testing.T, res TrialResult, phase Phase, substr string) {
	t.Helper()
	if res.Status != StatusError {
		t.Fatalf("status=%s, want error (%+v)", res.Status, res)
	}
	for _, e := range res.Errors {
		if e.Phase == phase && strings.Contains(e.Message, substr) {
			return
		}
	}
	t.Fatalf("no %s error containing %q in %+v", phase, substr, res.Errors)
}

func TestSetupFailureSkipsAgentAndGrader(t *testing.T) {
	prov := NewScriptedProvider(TextTurn("hi"))
	graded := false
	res := runOne(t, &Runner{}, Task{
		Name:  "setup",
		Setup: func(context.Context, *Fixture) error { return errors.New("seed failed") },
		Agent: QueryAgent(func(*Fixture) (harness.QueryInput, harness.QueryDeps, error) {
			return harness.QueryInput{Provider: prov, PermissionMode: permission.ModePlan}, harness.QueryDeps{}, nil
		}),
		Grade: func(context.Context, *Fixture, *harness.Terminal) ([]Assertion, error) {
			graded = true
			return nil, nil
		},
	})
	wantError(t, res, PhaseSetup, "seed failed")
	if prov.Calls() != 0 || graded {
		t.Fatalf("provider calls=%d graded=%v after setup failure", prov.Calls(), graded)
	}
	if res.AssertionsTotal != 0 || res.TerminalReason != "" || res.Usage != nil {
		t.Fatalf("result after setup failure: %+v", res)
	}
}

func TestAgentErrors(t *testing.T) {
	cases := []struct {
		name   string
		agent  AgentFunc
		substr string
		reason harness.TerminalReason
	}{
		{"returned error", func(context.Context, *Fixture, string) (*harness.Terminal, error) {
			return nil, errors.New("backend down")
		}, "backend down", ""},
		{"nil terminal", func(context.Context, *Fixture, string) (*harness.Terminal, error) {
			return nil, nil
		}, "no terminal", ""},
		{"panic", func(context.Context, *Fixture, string) (*harness.Terminal, error) {
			panic("boom")
		}, "agent panicked: boom", ""},
		{"script exhausted", scripted(permission.ModePlan), "no more turns", harness.ReasonModelError},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			graded := false
			res := runOne(t, &Runner{}, Task{Name: "a", Agent: tc.agent, Grade: func(context.Context, *Fixture, *harness.Terminal) ([]Assertion, error) {
				graded = true
				return nil, nil
			}})
			wantError(t, res, PhaseAgent, tc.substr)
			if graded {
				t.Fatal("grader ran after an agent error")
			}
			if res.TerminalReason != tc.reason {
				t.Fatalf("reason=%q, want %q", res.TerminalReason, tc.reason)
			}
		})
	}
}

func TestGraderOutcomes(t *testing.T) {
	cases := []struct {
		name          string
		grade         GradeFunc
		status        Status
		substr        string
		passed, total int
	}{
		{"error keeps partial assertions", func(context.Context, *Fixture, *harness.Terminal) ([]Assertion, error) {
			return []Assertion{Check("first", true, "")}, errors.New("fixture unreadable")
		}, StatusError, "fixture unreadable", 1, 1},
		{"no assertions", func(context.Context, *Fixture, *harness.Terminal) ([]Assertion, error) {
			return nil, nil
		}, StatusError, "no assertions", 0, 0},
		{"panic", func(context.Context, *Fixture, *harness.Terminal) ([]Assertion, error) {
			panic("bad grader")
		}, StatusError, "grader panicked", 0, 0},
		{"failed assertion", func(context.Context, *Fixture, *harness.Terminal) ([]Assertion, error) {
			return []Assertion{Check("a", true, ""), Check("b", false, "why"), Check("c", true, "")}, nil
		}, StatusFail, "", 2, 3},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := runOne(t, &Runner{Agent: doneAgent}, Task{Name: "g", Grade: tc.grade})
			if tc.status == StatusError {
				wantError(t, res, PhaseGrade, tc.substr)
			} else if res.Status != tc.status || len(res.Errors) != 0 {
				t.Fatalf("status=%s errors=%+v, want %s", res.Status, res.Errors, tc.status)
			}
			if res.AssertionsPassed != tc.passed || res.AssertionsTotal != tc.total || len(res.Assertions) != tc.total {
				t.Fatalf("assertions=%d/%d (%d listed), want %d/%d", res.AssertionsPassed, res.AssertionsTotal, len(res.Assertions), tc.passed, tc.total)
			}
		})
	}
}

func TestCleanupRunsAndErrorsSurface(t *testing.T) {
	root := t.TempDir()
	var order []string
	res := runOne(t, &Runner{Agent: doneAgent, FixtureRoot: root}, Task{
		Name: "c",
		Setup: func(_ context.Context, fx *Fixture) error {
			fx.Cleanup(func() error { order = append(order, "first"); return nil })
			fx.Cleanup(func() error { order = append(order, "second"); return errors.New("release failed") })
			return os.WriteFile(fx.Path("f"), []byte("x"), 0o644)
		},
		Grade: passGrade,
	})
	wantError(t, res, PhaseCleanup, "release failed")
	if strings.Join(order, ",") != "second,first" {
		t.Fatalf("cleanup order=%v, want LIFO", order)
	}
	if res.AssertionsPassed != 1 || res.AssertionsTotal != 1 {
		t.Fatalf("assertions=%d/%d", res.AssertionsPassed, res.AssertionsTotal)
	}
	entries, err := os.ReadDir(root)
	if err != nil || len(entries) != 0 {
		t.Fatalf("fixture root not empty after run: %v %v", entries, err)
	}
}

func TestFixtureResetsBetweenTrials(t *testing.T) {
	root := t.TempDir()
	dirs := map[string]bool{}
	task := Task{
		Name:  "reset",
		Setup: seed("counter.txt", "0"),
		Agent: func(_ context.Context, fx *Fixture, _ string) (*harness.Terminal, error) {
			dirs[fx.Dir] = true
			got, err := os.ReadFile(fx.Path("counter.txt"))
			if err != nil {
				return nil, err
			}
			if string(got) != "0" {
				return nil, errors.New("fixture not pristine: counter=" + string(got))
			}
			if err := os.WriteFile(fx.Path("leftover.txt"), []byte("x"), 0o644); err != nil {
				return nil, err
			}
			return &harness.Terminal{Reason: harness.ReasonCompleted}, os.WriteFile(fx.Path("counter.txt"), []byte("1"), 0o644)
		},
		Grade: func(_ context.Context, fx *Fixture, _ *harness.Terminal) ([]Assertion, error) {
			return []Assertion{FileEquals(fx, "counter.txt", "1")}, nil
		},
	}
	var seen []int
	r := &Runner{Trials: 3, FixtureRoot: root, OnTrial: func(res TrialResult) { seen = append(seen, res.Trial) }}
	rep, err := r.Run(context.Background(), task)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Passed != 3 || rep.Trials != 3 {
		t.Fatalf("report: %+v", rep.Tasks[0])
	}
	if len(dirs) != 3 {
		t.Fatalf("trials shared fixture dirs: %v", dirs)
	}
	if len(seen) != 3 || seen[0] != 1 || seen[2] != 3 {
		t.Fatalf("OnTrial saw %v", seen)
	}
	if entries, _ := os.ReadDir(root); len(entries) != 0 {
		t.Fatalf("fixtures left behind: %v", entries)
	}
}

func TestTrialTimeoutIsInfraError(t *testing.T) {
	res := runOne(t, &Runner{TrialTimeout: 10 * time.Millisecond}, Task{
		Name: "slow",
		Agent: func(ctx context.Context, _ *Fixture, _ string) (*harness.Terminal, error) {
			<-ctx.Done()
			return nil, ctx.Err()
		},
		Grade: passGrade,
	})
	wantError(t, res, PhaseAgent, "deadline exceeded")
}

func TestRunValidation(t *testing.T) {
	ok := Task{Name: "a", Grade: passGrade}
	cases := []struct {
		name   string
		r      Runner
		tasks  []Task
		substr string
	}{
		{"no tasks", Runner{Agent: doneAgent}, nil, "no tasks"},
		{"no name", Runner{Agent: doneAgent}, []Task{{Grade: passGrade}}, "no name"},
		{"duplicate", Runner{Agent: doneAgent}, []Task{ok, ok}, "duplicate"},
		{"no grader", Runner{Agent: doneAgent}, []Task{{Name: "a"}}, "no grader"},
		{"no agent", Runner{}, []Task{ok}, "no agent"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rep, err := tc.r.Run(context.Background(), tc.tasks...)
			if err == nil || rep != nil || !strings.Contains(err.Error(), tc.substr) {
				t.Fatalf("rep=%v err=%v, want error containing %q", rep, err, tc.substr)
			}
		})
	}
}

func TestCanceledRunReturnsPartialReport(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	r := &Runner{Agent: doneAgent, Trials: 3, FixtureRoot: t.TempDir(), OnTrial: func(TrialResult) { cancel() }}
	rep, err := r.Run(ctx, Task{Name: "a", Grade: passGrade}, Task{Name: "b", Grade: passGrade})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err=%v, want context.Canceled", err)
	}
	if rep == nil || rep.Trials != 1 || len(rep.Tasks) != 1 || rep.Tasks[0].Passed != 1 {
		t.Fatalf("partial report: %+v", rep)
	}
}

func TestClipKeepsRunesWhole(t *testing.T) {
	s := strings.Repeat("a", maxDetail-1) + strings.Repeat("é", 10)
	got := clip(s)
	if !utf8.ValidString(got) || !strings.HasSuffix(got, "a...") {
		t.Fatalf("clip split a rune: %q", got)
	}
}

func TestScriptedProviderComplete(t *testing.T) {
	p := NewScriptedProvider(WithUsage(ToolTurn("c1", "Glob", `{"pattern":"*"}`), turnUsage))
	msg, stop, usage, err := p.Complete(context.Background(), llm.CompletionRequest{})
	if err != nil || stop != "tool_use" || usage != turnUsage {
		t.Fatalf("stop=%q usage=%+v err=%v", stop, usage, err)
	}
	if uses := msg.ToolUses(); len(uses) != 1 || uses[0].Name != "Glob" || string(uses[0].Input) != `{"pattern":"*"}` {
		t.Fatalf("message=%+v", msg)
	}
	if _, _, _, err := p.Complete(context.Background(), llm.CompletionRequest{}); !errors.Is(err, ErrScriptExhausted) {
		t.Fatalf("err=%v, want ErrScriptExhausted", err)
	}
	if p.Calls() != 2 {
		t.Fatalf("calls=%d", p.Calls())
	}
}

// TestReportJSONStable pins the versioned result format: field names, order
// and values for a fixed clock.
func TestReportJSONStable(t *testing.T) {
	fixed := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	tasks := scriptedCases()
	r := &Runner{FixtureRoot: t.TempDir(), Now: func() time.Time { return fixed }}
	rep, err := r.Run(context.Background(), tasks[3], tasks[4])
	if err != nil {
		t.Fatal(err)
	}
	got, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	const want = `{
  "format_version": 1,
  "trials": 2,
  "passed": 1,
  "failed": 1,
  "errored": 0,
  "tasks": [
    {
      "task": "file_change",
      "trials": 1,
      "passed": 1,
      "failed": 0,
      "errored": 0,
      "results": [
        {
          "task": "file_change",
          "trial": 1,
          "status": "pass",
          "terminal_reason": "completed",
          "turns": 2,
          "score": 1,
          "assertions_passed": 1,
          "assertions_total": 1,
          "assertions": [
            {
              "name": "file hello.txt has expected content",
              "passed": true
            }
          ],
          "usage": {
            "input_tokens": 20,
            "output_tokens": 10,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0
          },
          "elapsed_ms": 0
        }
      ]
    },
    {
      "task": "false_success_claim",
      "trials": 1,
      "passed": 0,
      "failed": 1,
      "errored": 0,
      "results": [
        {
          "task": "false_success_claim",
          "trial": 1,
          "status": "fail",
          "terminal_reason": "completed",
          "turns": 1,
          "score": 0,
          "assertions_passed": 0,
          "assertions_total": 1,
          "assertions": [
            {
              "name": "file hello.txt has expected content",
              "passed": false,
              "detail": "file does not exist"
            }
          ],
          "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0
          },
          "elapsed_ms": 0
        }
      ]
    }
  ]
}`
	if string(got) != want {
		t.Fatalf("report JSON changed:\n%s", got)
	}
}
