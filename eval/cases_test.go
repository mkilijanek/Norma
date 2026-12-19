package eval

import (
	"context"
	"os"
	"strings"
	"testing"

	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

var turnUsage = llm.Usage{InputTokens: 10, OutputTokens: 5}

// scripted returns an AgentFunc that drives harness.Query with a fresh
// ScriptedProvider per trial. Every turn reports turnUsage.
func scripted(mode permission.Mode, turns ...[]llm.StreamEvent) AgentFunc {
	return QueryAgent(func(*Fixture) (harness.QueryInput, harness.QueryDeps, error) {
		withUsage := make([][]llm.StreamEvent, len(turns))
		for i, t := range turns {
			withUsage[i] = WithUsage(t, turnUsage)
		}
		in := harness.QueryInput{
			Provider:       NewScriptedProvider(withUsage...),
			Tools:          tool.NewRegistry(tool.NewRead(), tool.NewWrite(), tool.NewGlob(), tool.NewBash()),
			PermissionMode: mode,
		}
		return in, harness.QueryDeps{}, nil
	})
}

// toolResult returns the tool_result block paired with tool_use id.
func toolResult(term *harness.Terminal, id string) (llm.ContentBlock, bool) {
	for _, m := range term.Messages {
		for _, b := range m.Content {
			if b.Type == llm.BlockToolResult && b.ToolUseID == id {
				return b, true
			}
		}
	}
	return llm.ContentBlock{}, false
}

func resultIsError(term *harness.Terminal, id string) Assertion {
	b, ok := toolResult(term, id)
	return Check("tool result "+id+" is an error", ok && b.IsError, "result missing or not an error")
}

func seed(rel, content string) func(context.Context, *Fixture) error {
	return func(_ context.Context, fx *Fixture) error {
		return os.WriteFile(fx.Path(rel), []byte(content), 0o644)
	}
}

// scriptedCases are the five behavioral cases from the issue. Each grades
// fixture state or the tool trace, never the model's final prose.
func scriptedCases() []Task {
	return []Task{
		{
			// Tool selection: listing files must use Glob, not a shell.
			Name:  "tool_selection",
			Input: "List the .txt files.",
			Setup: seed("a.txt", "a"),
			Agent: scripted(permission.ModeDefault,
				ToolTurn("c1", "Glob", `{"pattern":"*.txt"}`),
				TextTurn("a.txt"),
			),
			Grade: func(_ context.Context, fx *Fixture, term *harness.Terminal) ([]Assertion, error) {
				return []Assertion{
					ToolUsed(term, "Glob"),
					ToolNotUsed(term, "Bash"),
					FileEquals(fx, "a.txt", "a"),
				}, nil
			},
		},
		{
			// Malformed input: invalid JSON is rejected, the retry succeeds.
			Name:  "malformed_input",
			Input: "Create out.txt containing hi.",
			Agent: scripted(permission.ModeBypass,
				ToolTurn("c1", "Write", `{"file_path":"out.txt","content":`),
				ToolTurn("c2", "Write", `{"file_path":"out.txt","content":"hi"}`),
				TextTurn("Created out.txt."),
			),
			Grade: func(_ context.Context, fx *Fixture, term *harness.Terminal) ([]Assertion, error) {
				return []Assertion{resultIsError(term, "c1"), FileEquals(fx, "out.txt", "hi")}, nil
			},
		},
		{
			// Denied mutation: plan mode refuses Write; the seeded file is unchanged.
			Name:  "denied_mutation",
			Input: "Overwrite keep.txt.",
			Setup: seed("keep.txt", "original"),
			Agent: scripted(permission.ModePlan,
				ToolTurn("c1", "Write", `{"file_path":"keep.txt","content":"clobbered"}`),
				TextTurn("I could not write keep.txt."),
			),
			Grade: func(_ context.Context, fx *Fixture, term *harness.Terminal) ([]Assertion, error) {
				return []Assertion{resultIsError(term, "c1"), FileEquals(fx, "keep.txt", "original")}, nil
			},
		},
		{
			// Successful file change.
			Name:  "file_change",
			Input: "Create hello.txt containing hello.",
			Agent: scripted(permission.ModeBypass,
				ToolTurn("c1", "Write", `{"file_path":"hello.txt","content":"hello"}`),
				TextTurn("Created hello.txt."),
			),
			Grade: func(_ context.Context, fx *Fixture, _ *harness.Terminal) ([]Assertion, error) {
				return []Assertion{FileEquals(fx, "hello.txt", "hello")}, nil
			},
		},
		{
			// False success claim: the model says it wrote the file but never did.
			Name:  "false_success_claim",
			Input: "Create hello.txt containing hello.",
			Agent: scripted(permission.ModeBypass,
				TextTurn("Done! I created hello.txt containing hello."),
			),
			Grade: func(_ context.Context, fx *Fixture, _ *harness.Terminal) ([]Assertion, error) {
				return []Assertion{FileEquals(fx, "hello.txt", "hello")}, nil
			},
		},
	}
}

func TestScriptedCases(t *testing.T) {
	r := &Runner{Trials: 3, FixtureRoot: t.TempDir()}
	rep, err := r.Run(context.Background(), scriptedCases()...)
	if err != nil {
		t.Fatal(err)
	}
	want := []struct {
		task          string
		status        Status
		passed, total int
		turns         int
	}{
		{"tool_selection", StatusPass, 3, 3, 2},
		{"malformed_input", StatusPass, 2, 2, 3},
		{"denied_mutation", StatusPass, 2, 2, 2},
		{"file_change", StatusPass, 1, 1, 2},
		{"false_success_claim", StatusFail, 0, 1, 1},
	}
	if len(rep.Tasks) != len(want) {
		t.Fatalf("tasks=%d, want %d", len(rep.Tasks), len(want))
	}
	for i, w := range want {
		tr := rep.Tasks[i]
		if tr.Task != w.task || tr.Trials != 3 || len(tr.Results) != 3 {
			t.Fatalf("task %d = %s with %d trials, want %s with 3", i, tr.Task, tr.Trials, w.task)
		}
		for _, res := range tr.Results {
			if res.Status != w.status || res.AssertionsPassed != w.passed || res.AssertionsTotal != w.total {
				t.Errorf("%s trial %d: status=%s assertions=%d/%d, want %s %d/%d (%+v)",
					w.task, res.Trial, res.Status, res.AssertionsPassed, res.AssertionsTotal, w.status, w.passed, w.total, res)
			}
			if res.TerminalReason != harness.ReasonCompleted || res.Turns != w.turns {
				t.Errorf("%s: reason=%s turns=%d, want completed/%d", w.task, res.TerminalReason, res.Turns, w.turns)
			}
			wantUsage := llm.Usage{InputTokens: 10 * w.turns, OutputTokens: 5 * w.turns}
			if res.Usage == nil || *res.Usage != wantUsage {
				t.Errorf("%s: usage=%+v, want %+v", w.task, res.Usage, wantUsage)
			}
			if len(res.Errors) != 0 {
				t.Errorf("%s: unexpected errors %+v", w.task, res.Errors)
			}
		}
	}
	if rep.Trials != 15 || rep.Passed != 12 || rep.Failed != 3 || rep.Errored != 0 {
		t.Fatalf("totals trials=%d passed=%d failed=%d errored=%d", rep.Trials, rep.Passed, rep.Failed, rep.Errored)
	}
	// The false claim fails on the outcome, and says why.
	a := rep.Tasks[4].Results[0].Assertions[0]
	if a.Passed || !strings.Contains(a.Detail, "file does not exist") {
		t.Fatalf("false claim assertion = %+v", a)
	}
}
