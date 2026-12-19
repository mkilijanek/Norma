package harness

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"sync/atomic"
	"testing"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

// A stream that fails while a tool_use is still streaming its arguments (here
// an oversized SSE frame) must not report or run that half-built call, and the
// partial assistant turn must not be committed to the conversation. A tool call
// that finished streaming before the failure is unaffected by this rule.
func TestStreamErrorDropsPartialToolCall(t *testing.T) {
	var runs atomic.Int32
	probe := tool.Build(tool.Spec{
		Name:   "probe",
		Schema: map[string]any{"type": "object"},
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(context.Context, json.RawMessage, *tool.ToolContext) (tool.Result, error) {
			runs.Add(1)
			return tool.Text("ok"), nil
		},
	})
	streamErr := fmt.Errorf("%w: line exceeds 1 bytes", llm.ErrSSETooLarge)
	callModel := func(context.Context, llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
		return func(yield func(llm.StreamEvent, error) bool) {
			_ = yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "partial"}, nil) &&
				yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: "t1", ToolName: "probe"}, nil) &&
				yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: `{"path":`}, nil) &&
				yield(llm.StreamEvent{}, streamErr)
		}
	}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(probe),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
	}
	var term *Terminal
	for ev, err := range Query(context.Background(), in, QueryDeps{CallModel: callModel}) {
		if err != nil {
			t.Fatalf("event err: %v", err)
		}
		switch ev.Kind {
		case KindToolUse, KindToolResult:
			t.Fatalf("partial tool call surfaced: %s %+v", ev.Kind, ev.ToolUse)
		case KindResult:
			term = ev.Terminal
		}
	}
	if runs.Load() != 0 {
		t.Fatalf("partial tool call ran %d time(s)", runs.Load())
	}
	if term == nil || term.Reason != ReasonModelError || !errors.Is(term.Err, llm.ErrSSETooLarge) {
		t.Fatalf("terminal = %+v, want model_error wrapping ErrSSETooLarge", term)
	}
	for _, m := range term.Messages {
		if m.Role == llm.RoleAssistant {
			t.Fatalf("partial assistant message committed: %+v", m)
		}
	}
}
