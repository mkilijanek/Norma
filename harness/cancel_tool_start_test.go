package harness

import (
	"context"
	"encoding/json"
	"iter"
	"sync/atomic"
	"testing"
	"testing/synctest"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

// A tool_use whose arguments finished streaming after the run's context was
// cancelled must not start: the turn aborts, the call is paired with a
// synthetic interrupted tool_result, and the tool body never runs. The model
// stream here ignores ctx (as a buffered or slow-to-notice provider may), so
// the harness itself has to refuse the dispatch. synctest.Wait lets any tool
// goroutine the harness did spawn finish before the assertion, so the check is
// deterministic rather than racing the scheduler.
func TestCancelledTurnDoesNotStartStreamedTool(t *testing.T) {
	cases := []struct {
		name string
		// events after the cancel; the tool_use block is finalized by the
		// first boundary event or by the end of the stream.
		tail []llm.StreamEvent
	}{
		{"boundary event after cancel", []llm.StreamEvent{
			{Type: llm.SEMessageDelta, StopReason: "tool_use"},
			{Type: llm.SEMessageStop},
		}},
		{"stream ends after cancel", nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				var runs atomic.Int32
				probe := tool.Build(tool.Spec{
					Name:   "probe",
					Schema: map[string]any{"type": "object"},
					Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
						return permission.Allowed()
					},
					Run: func(context.Context, json.RawMessage, *tool.ToolContext) (tool.Result, error) {
						runs.Add(1)
						return tool.Text("ran"), nil
					},
				})
				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				var calls atomic.Int32
				callModel := func(context.Context, llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
					calls.Add(1)
					return func(yield func(llm.StreamEvent, error) bool) {
						if !yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: "t1", ToolName: "probe"}, nil) ||
							!yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: `{}`}, nil) {
							return
						}
						cancel() // the turn is cancelled before the stop event arrives
						for _, ev := range tc.tail {
							if !yield(ev, nil) {
								return
							}
						}
					}
				}
				in := QueryInput{
					Messages:       []llm.Message{llm.UserText("go")},
					Tools:          tool.NewRegistry(probe),
					PermissionMode: permission.ModeBypass,
					WorkingDir:     t.TempDir(),
				}
				var term *Terminal
				var uses, results int
				for ev, err := range Query(ctx, in, QueryDeps{CallModel: callModel}) {
					if err != nil {
						t.Fatalf("event err: %v", err)
					}
					switch ev.Kind {
					case KindToolUse:
						uses++
					case KindToolResult:
						results++
						if !ev.ToolResult.IsError || ev.ToolResult.ToolUseID != "t1" {
							t.Fatalf("tool result = %+v, want synthetic error for t1", ev.ToolResult)
						}
					case KindResult:
						term = ev.Terminal
					}
				}
				synctest.Wait()
				if n := runs.Load(); n != 0 {
					t.Fatalf("tool started after cancellation (%d run(s))", n)
				}
				if calls.Load() != 1 {
					t.Fatalf("model calls = %d, want 1", calls.Load())
				}
				if term == nil || term.Reason != ReasonAbortedTools {
					t.Fatalf("terminal = %+v, want %s", term, ReasonAbortedTools)
				}
				if uses != 1 || uses != results {
					t.Fatalf("tool_use events = %d, tool_result events = %d; every surfaced call needs a result", uses, results)
				}
				// Conversation invariant: every committed tool_use has a paired tool_result.
				pending := map[string]bool{}
				for _, m := range term.Messages {
					for _, b := range m.Content {
						switch b.Type {
						case llm.BlockToolUse:
							pending[b.ID] = true
						case llm.BlockToolResult:
							delete(pending, b.ToolUseID)
						}
					}
				}
				if len(pending) != 0 {
					t.Fatalf("unpaired tool_use in committed messages: %v", pending)
				}
			})
		})
	}
}
