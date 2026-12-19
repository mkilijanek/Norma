package toolfixtures

import (
	"context"
	"fmt"
	"strings"

	"github.com/mkilijanek/Norma/eval"
	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

// Names of the selection assertions SelectionTask makes besides
// eval.ToolUsed(term, c.WantTool).
const (
	// AssertRegistered: every tool the model called is in the Distinct
	// registry (fails on OutcomeUnknownTool).
	AssertRegistered = "every called tool is registered"
	// AssertOnlyWanted: the model called no tool other than WantTool (fails on
	// OutcomeWrongTool and OutcomeUnknownTool).
	AssertOnlyWanted = "no other tool was called"
	// AssertValidInput: every call of WantTool passes tool.ValidateInput (fails
	// on OutcomeInvalidInput).
	AssertValidInput = "input to the wanted tool is valid"
)

// SelectionTask expresses c as an eval.Task graded on tool selection: the
// model must call c.WantTool with input that passes its schema, and call no
// other tool. The grader reads only the tool_use blocks in the terminal
// messages, so it grades a scripted model (ScriptedAgent) and a live one
// (ProviderAgent) alike; c.Call is used only by ScriptedAgent. A case whose
// WantTool is not a Distinct tool is a grading error, not a failure.
func SelectionTask(c SelectionCase, agent eval.AgentFunc) eval.Task {
	return eval.Task{
		Name:  c.Name,
		Input: c.Prompt,
		Agent: agent,
		Grade: func(_ context.Context, _ *eval.Fixture, term *harness.Terminal) ([]eval.Assertion, error) {
			return gradeSelection(tool.NewRegistry(Distinct()...), c.WantTool, term)
		},
	}
}

func gradeSelection(reg *tool.Registry, want string, term *harness.Terminal) ([]eval.Assertion, error) {
	wt, ok := reg.Get(want)
	if !ok {
		return nil, fmt.Errorf("want_tool %q is not a fixture tool", want)
	}
	var unknown, other, invalid []string
	for _, b := range eval.ToolUses(term) {
		if _, ok := reg.Get(b.Name); !ok {
			unknown = append(unknown, b.Name)
		}
		if b.Name != want {
			other = append(other, b.Name)
			continue
		}
		if err := tool.ValidateInput(wt.InputSchema(), b.Input); err != nil {
			invalid = append(invalid, err.Error())
		}
	}
	return []eval.Assertion{
		eval.Check(AssertRegistered, len(unknown) == 0, fmt.Sprintf("unknown tools %q", unknown)),
		eval.ToolUsed(term, want),
		eval.Check(AssertOnlyWanted, len(other) == 0, fmt.Sprintf("also called %q", other)),
		eval.Check(AssertValidInput, len(invalid) == 0, strings.Join(invalid, "; ")),
	}, nil
}

// ProviderAgent runs one trial through harness.Query with the Distinct tools
// in the given permission mode. newProvider is called once per trial. The run
// is capped at maxTurns tool turns (0 = no cap).
func ProviderAgent(newProvider func() llm.Provider, mode permission.Mode, maxTurns int) eval.AgentFunc {
	return eval.QueryAgent(func(*eval.Fixture) (harness.QueryInput, harness.QueryDeps, error) {
		return harness.QueryInput{
			Provider:       newProvider(),
			Tools:          tool.NewRegistry(Distinct()...),
			PermissionMode: mode,
			MaxTurns:       maxTurns,
		}, harness.QueryDeps{}, nil
	})
}

// ScriptedAgent stands in for a model: it replays c.Call as one tool turn,
// then ends with a text turn, using a fresh eval.ScriptedProvider per trial.
// No network access or credentials are involved.
func ScriptedAgent(c SelectionCase, mode permission.Mode) eval.AgentFunc {
	return ProviderAgent(func() llm.Provider {
		return eval.NewScriptedProvider(eval.ToolTurn("c1", c.Call.Tool, string(c.Call.Input)), eval.TextTurn("done"))
	}, mode, 0)
}
