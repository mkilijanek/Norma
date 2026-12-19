package toolfixtures

import (
	"context"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/eval"
	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

// fixedClock keeps ElapsedMS at zero so reports are reproducible.
func fixedClock() time.Time { return time.Unix(0, 0) }

// failing returns the names of a trial's failed assertions, in order.
func failing(r eval.TrialResult) []string {
	var out []string
	for _, a := range r.Assertions {
		if !a.Passed {
			out = append(out, a.Name)
		}
	}
	return out
}

// TestSelectionEval replays every selection fixture through the eval harness
// (#120): an eval.ScriptedProvider emits the fixture's call, harness.Query runs
// it against the Distinct registry, and SelectionTask grades the choice. An
// "ok" case passes; every other outcome is an agent failure (never an
// infrastructure error) whose failing assertions name the defect, and agrees
// with Check.
func TestSelectionEval(t *testing.T) {
	cases := loadCases(t)
	reg := tool.NewRegistry(Distinct()...)
	var tasks []eval.Task
	for _, c := range cases {
		task := SelectionTask(c, ScriptedAgent(c, permission.ModeBypass))
		// Beyond the model's choice, check what the harness did with the call:
		// a valid call reaches the tool, and invented or mistyped arguments are
		// refused by schema validation before the tool runs.
		var extra func(res llm.ContentBlock, found bool, text string) eval.Assertion
		switch c.Want {
		case OutcomeOK:
			extra = func(res llm.ContentBlock, found bool, text string) eval.Assertion {
				return eval.Check("tool ran", found && !res.IsError, text)
			}
		case OutcomeInvalidInput:
			extra = func(res llm.ContentBlock, found bool, text string) eval.Assertion {
				return eval.Check("harness refused input before the tool ran",
					found && res.IsError && !strings.Contains(text, "shipped") && !strings.Contains(text, " day "), text)
			}
		}
		if extra != nil {
			selection := task.Grade
			task.Grade = func(ctx context.Context, fx *eval.Fixture, term *harness.Terminal) ([]eval.Assertion, error) {
				as, err := selection(ctx, fx, term)
				res, found := toolResult(term, "c1")
				return append(as, extra(res, found, resultText(res))), err
			}
		}
		tasks = append(tasks, task)
	}
	r := &eval.Runner{Trials: 2, FixtureRoot: t.TempDir(), Now: fixedClock}
	rep, err := r.Run(context.Background(), tasks...)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Errored != 0 || len(rep.Tasks) != len(cases) {
		t.Fatalf("errored %d, tasks %d of %d: %+v", rep.Errored, len(rep.Tasks), len(cases), rep)
	}
	for i, c := range cases {
		if got, _ := Check(reg, c); got != c.Want {
			t.Fatalf("%s: Check says %q, fixture says %q", c.Name, got, c.Want)
		}
		used := "tool " + c.WantTool + " was called"
		var want []string
		wantStatus := eval.StatusFail
		switch c.Want {
		case OutcomeOK:
			wantStatus = eval.StatusPass
		case OutcomeWrongTool:
			want = []string{used, AssertOnlyWanted}
		case OutcomeUnknownTool:
			want = []string{AssertRegistered, used, AssertOnlyWanted}
		case OutcomeInvalidInput:
			want = []string{AssertValidInput}
		default:
			t.Fatalf("%s: no expectation for outcome %q", c.Name, c.Want)
		}
		tr := rep.Tasks[i]
		if tr.Task != c.Name || tr.Trials != 2 {
			t.Fatalf("task %d: %+v", i, tr)
		}
		for _, res := range tr.Results {
			if res.Status != wantStatus || !reflect.DeepEqual(failing(res), want) {
				t.Errorf("%s trial %d: status %s failing %q, want %s failing %q (%+v)",
					c.Name, res.Trial, res.Status, failing(res), wantStatus, want, res.Assertions)
			}
		}
	}
}

// A case naming a tool outside Distinct cannot be graded: that is an
// infrastructure error, not a selection failure.
func TestSelectionEvalUnknownWantTool(t *testing.T) {
	c := SelectionCase{Name: "bad fixture", Prompt: "Has ORD-1 shipped?", WantTool: "nope",
		Call: Call{Tool: "find_order", Input: []byte(`{"order_id":"ORD-1"}`)}}
	r := &eval.Runner{FixtureRoot: t.TempDir(), Now: fixedClock}
	rep, err := r.Run(context.Background(), SelectionTask(c, ScriptedAgent(c, permission.ModeBypass)))
	if err != nil {
		t.Fatal(err)
	}
	res := rep.Tasks[0].Results[0]
	if res.Status != eval.StatusError || len(res.Errors) != 1 || res.Errors[0].Phase != eval.PhaseGrade {
		t.Fatalf("got %+v", res)
	}
}

// toolResult returns the tool_result block answering the tool_use with id.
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

// resultText joins the text of a tool_result block.
func resultText(res llm.ContentBlock) string {
	var b strings.Builder
	for _, c := range res.Content {
		b.WriteString(c.Text)
	}
	return b.String()
}

// Fixture tools ask before running, so a never-prompting mode refuses them
// even when the model chose correctly.
func TestSelectionEvalFailClosed(t *testing.T) {
	c := SelectionCase{Name: "fail closed", Prompt: "Has ORD-1042 shipped?", WantTool: "find_order",
		Call: Call{Tool: "find_order", Input: []byte(`{"order_id":"ORD-1042"}`)}, Want: OutcomeOK}
	task := SelectionTask(c, ScriptedAgent(c, permission.ModeDontAsk))
	selection := task.Grade
	task.Grade = func(ctx context.Context, fx *eval.Fixture, term *harness.Terminal) ([]eval.Assertion, error) {
		as, err := selection(ctx, fx, term)
		res, ok := toolResult(term, "c1")
		text := resultText(res)
		return append(as,
			eval.Check("tool result is paired", ok, "no tool_result for c1"),
			eval.Check("tool was refused", res.IsError && !strings.Contains(text, "shipped"), text),
		), err
	}
	r := &eval.Runner{FixtureRoot: t.TempDir(), Now: fixedClock}
	rep, err := r.Run(context.Background(), task)
	if err != nil {
		t.Fatal(err)
	}
	if res := rep.Tasks[0].Results[0]; res.Status != eval.StatusPass {
		t.Fatalf("fixture ran without approval, or selection misgraded: %+v", res)
	}
}
