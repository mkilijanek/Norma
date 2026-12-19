package agentcore

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
	"github.com/mkilijanek/Norma/transcript"
)

func asstUses(ids ...string) llm.Message {
	m := llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("working")}}
	for _, id := range ids {
		m.Content = append(m.Content, llm.ContentBlock{Type: llm.BlockToolUse, ID: id, Name: "tool_" + id, Input: json.RawMessage(`{"secret":"arg-` + id + `"}`)})
	}
	return m
}

func results(ids ...string) llm.Message {
	m := llm.Message{Role: llm.RoleUser}
	for _, id := range ids {
		m.Content = append(m.Content, llm.ToolResultText(id, "done "+id, false))
	}
	return m
}

func asstText(s string) llm.Message {
	return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock(s)}}
}

// shape renders a history compactly: one entry per message, listing its blocks
// as text / use:<id> / res:<id> (res?:<id> for a synthetic UNKNOWN result).
func shape(msgs []llm.Message) []string {
	var out []string
	for _, m := range msgs {
		var parts []string
		for _, b := range m.Content {
			switch b.Type {
			case llm.BlockToolUse:
				parts = append(parts, "use:"+b.ID)
			case llm.BlockToolResult:
				if b.IsError && len(b.Content) == 1 && strings.Contains(b.Content[0].Text, "UNKNOWN") {
					parts = append(parts, "res?:"+b.ToolUseID)
				} else {
					parts = append(parts, "res:"+b.ToolUseID)
				}
			case llm.BlockCompactBoundary:
				parts = append(parts, "boundary")
			default:
				parts = append(parts, "text")
			}
		}
		out = append(out, string(m.Role)+"["+strings.Join(parts, ",")+"]")
	}
	return out
}

func TestRepairToolCalls(t *testing.T) {
	cases := []struct {
		name       string
		in         []llm.Message
		want       []string
		unresolved []string
	}{
		{
			name: "complete pairs unchanged (old transcript)",
			in:   []llm.Message{llm.UserText("q"), asstUses("a", "b"), results("a", "b"), asstText("ok")},
			want: []string{"user[text]", "assistant[text,use:a,use:b]", "user[res:a,res:b]", "assistant[text]"},
		},
		{
			name:       "trailing single orphan",
			in:         []llm.Message{llm.UserText("q"), asstUses("a")},
			want:       []string{"user[text]", "assistant[text,use:a]", "user[res?:a]"},
			unresolved: []string{"a"},
		},
		{
			name:       "trailing multi-tool orphans",
			in:         []llm.Message{llm.UserText("q"), asstUses("a", "b", "c")},
			want:       []string{"user[text]", "assistant[text,use:a,use:b,use:c]", "user[res?:a,res?:b,res?:c]"},
			unresolved: []string{"a", "b", "c"},
		},
		{
			name: "multi-tool partial completion merges into result message",
			in: []llm.Message{llm.UserText("q"), asstUses("a", "b", "c"),
				{Role: llm.RoleUser, Content: []llm.ContentBlock{llm.ToolResultText("b", "done b", false), llm.TextBlock("note")}}},
			want:       []string{"user[text]", "assistant[text,use:a,use:b,use:c]", "user[res:b,res?:a,res?:c,text]"},
			unresolved: []string{"a", "c"},
		},
		{
			name:       "interior orphan followed by user text",
			in:         []llm.Message{llm.UserText("q1"), asstUses("a"), llm.UserText("q2"), asstText("a2")},
			want:       []string{"user[text]", "assistant[text,use:a]", "user[res?:a]", "user[text]", "assistant[text]"},
			unresolved: []string{"a"},
		},
		{
			name:       "interior orphan followed by assistant turn",
			in:         []llm.Message{llm.UserText("q1"), asstUses("a"), asstUses("b"), results("b")},
			want:       []string{"user[text]", "assistant[text,use:a]", "user[res?:a]", "assistant[text,use:b]", "user[res:b]"},
			unresolved: []string{"a"},
		},
		{
			name: "orphan before a boundary marker is not merged into it",
			in: []llm.Message{llm.UserText("q1"), asstUses("a"),
				llm.BoundaryMessage(llm.BoundaryMeta{Trigger: "auto"}), llm.UserText("[summary]")},
			want:       []string{"user[text]", "assistant[text,use:a]", "user[res?:a]", "user[boundary]", "user[text]"},
			unresolved: []string{"a"},
		},
		{
			name:       "result only before the use does not count",
			in:         []llm.Message{results("a"), asstUses("a")},
			want:       []string{"user[res:a]", "assistant[text,use:a]", "user[res?:a]"},
			unresolved: []string{"a"},
		},
		{
			name: "re-recorded tail after a boundary keeps its pairs",
			in: []llm.Message{llm.UserText("q"), asstUses("a"), results("a"),
				llm.BoundaryMessage(llm.BoundaryMeta{Trigger: "auto"}), llm.UserText("[summary]"), asstUses("a"), results("a")},
			want: []string{"user[text]", "assistant[text,use:a]", "user[res:a]", "user[boundary]", "user[text]", "assistant[text,use:a]", "user[res:a]"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			before, _ := json.Marshal(tc.in)
			got, unresolved := repairToolCalls(tc.in)
			if s := shape(got); !reflect.DeepEqual(s, tc.want) {
				t.Fatalf("shape = %v\nwant    %v", s, tc.want)
			}
			var ids []string
			for _, u := range unresolved {
				ids = append(ids, u.ID)
				if u.Name != "tool_"+u.ID {
					t.Fatalf("unresolved name = %q for %q", u.Name, u.ID)
				}
			}
			if !reflect.DeepEqual(ids, tc.unresolved) {
				t.Fatalf("unresolved = %v, want %v", ids, tc.unresolved)
			}
			if after, _ := json.Marshal(tc.in); string(after) != string(before) {
				t.Fatal("repairToolCalls mutated its input")
			}
			// Repair is idempotent: a repaired history has nothing left to fix.
			again, more := repairToolCalls(got)
			if len(more) != 0 || !reflect.DeepEqual(shape(again), shape(got)) {
				t.Fatalf("second repair changed history: %v (unresolved %v)", shape(again), more)
			}
			// Every tool_use is answered and the API view keeps it.
			if api := llm.MessagesForAPI(got); countUses(api) != countUses(llm.MessagesAfterBoundary(got)) {
				t.Fatalf("API view dropped tool calls: %v", shape(api))
			}
		})
	}
}

func countUses(msgs []llm.Message) int {
	n := 0
	for _, m := range msgs {
		n += len(m.ToolUses())
	}
	return n
}

// The synthetic result never echoes the call's arguments and states the
// outcome as unknown rather than success or failure.
func TestUnknownOutcomeTextHasNoArguments(t *testing.T) {
	got, _ := repairToolCalls([]llm.Message{llm.UserText("q"), asstUses("a")})
	res := got[2].Content[0]
	if !res.IsError || res.ToolUseID != "a" {
		t.Fatalf("synthetic result = %+v", res)
	}
	text := res.Content[0].Text
	if !strings.Contains(text, "UNKNOWN") || !strings.Contains(text, "NOT been run again") {
		t.Fatalf("text = %q", text)
	}
	if strings.Contains(text, "arg-a") || strings.Contains(text, "secret") {
		t.Fatalf("synthetic result leaks arguments: %q", text)
	}
}

// captureServer answers every request with a short text reply in the given wire
// format and records each request body.
func captureServer(t *testing.T, format llm.Format) (*httptest.Server, func() []map[string]any) {
	t.Helper()
	var mu sync.Mutex
	var bodies []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		mu.Lock()
		bodies = append(bodies, body)
		mu.Unlock()
		if format == llm.FormatOpenAIResponses {
			w.Write([]byte(
				"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"checked\"}\n\n" +
					"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n"))
			return
		}
		if format == llm.FormatOpenAI {
			w.Write([]byte(sse(
				`data: {"choices":[{"delta":{"content":"checked"},"finish_reason":null}]}`, ``,
				`data: {"choices":[{"delta":{},"finish_reason":"stop"}]}`, ``,
				`data: [DONE]`, ``,
			)))
			return
		}
		w.Write([]byte(sse(
			`data: {"type":"message_start","message":{"usage":{"input_tokens":10,"output_tokens":0}}}`, ``,
			`data: {"type":"content_block_start","index":0,"content_block":{"type":"text"}}`, ``,
			`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"checked"}}`, ``,
			`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}`, ``,
			`data: {"type":"message_stop"}`, ``,
		)))
	}))
	t.Cleanup(srv.Close)
	return srv, func() []map[string]any {
		mu.Lock()
		defer mu.Unlock()
		return append([]map[string]any(nil), bodies...)
	}
}

// countingWrite is a write tool that records how often it runs.
func countingWrite(path string, calls *int32) tool.CoreTool {
	return tool.Build(tool.Spec{
		Name:        "write_file",
		Description: "Writes content to the fixed file.",
		Schema: map[string]any{
			"type":       "object",
			"properties": map[string]any{"content": map[string]any{"type": "string"}},
		},
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(_ context.Context, in json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			atomic.AddInt32(calls, 1)
			var a struct {
				Content string `json:"content"`
			}
			_ = json.Unmarshal(in, &a)
			return tool.Text("wrote"), os.WriteFile(path, []byte(a.Content), 0o600)
		},
	})
}

// writeInterruptedSession records a transcript in which a write_file call ran
// (its side effect is on disk) but the process died before its result was
// persisted. When interior is true the session then continued anyway (as after
// a result record that was lost mid-history), so the orphan is not trailing.
func writeInterruptedSession(t *testing.T, store *transcript.Store, target string, interior bool) string {
	t.Helper()
	sid := transcript.NewSessionID()
	w := store.NewWriter(sid, "")
	w.RecordMessage(llm.UserText("save the report"), llm.Usage{})
	w.RecordMessage(llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{
		llm.TextBlock("Writing it."),
		{Type: llm.BlockToolUse, ID: "w1", Name: "write_file", Input: json.RawMessage(`{"content":"v1"}`)},
	}}, llm.Usage{OutputTokens: 3})
	if err := os.WriteFile(target, []byte("v1"), 0o600); err != nil { // the side effect happened
		t.Fatal(err)
	}
	if interior {
		w.RecordMessage(llm.UserText("are you done?"), llm.Usage{})
		w.RecordMessage(asstText("Let me check."), llm.Usage{})
	}
	if err := w.Err(); err != nil {
		t.Fatalf("write: %v", err)
	}
	return sid
}

func resumeSession(t *testing.T, format llm.Format, url string, store *transcript.Store, sid, target string, calls *int32) *Session {
	t.Helper()
	prov, err := llm.NewProvider(llm.Config{Format: format, BaseURL: url, APIKey: "k", Model: "m"})
	if err != nil {
		t.Fatal(err)
	}
	s := NewSession(Options{
		Provider:       prov,
		SystemPrompt:   []string{"test"},
		Tools:          []tool.CoreTool{countingWrite(target, calls)},
		PermissionMode: permission.ModeBypass,
		Transcript:     store,
	})
	t.Cleanup(func() { s.Close() })
	if err := s.Resume(sid); err != nil {
		t.Fatalf("resume: %v", err)
	}
	return s
}

func wantUnresolvedW1(t *testing.T, s *Session) {
	t.Helper()
	want := []UnresolvedToolCall{{ID: "w1", Name: "write_file"}}
	if got := s.ResumeUnresolvedToolCalls(); !reflect.DeepEqual(got, want) {
		t.Fatalf("ResumeUnresolvedToolCalls = %+v, want %+v", got, want)
	}
}

// countSynthetic counts outcome-UNKNOWN results for id in msgs.
func countSynthetic(msgs []llm.Message, id string) int {
	n := 0
	for _, m := range msgs {
		for _, b := range m.Content {
			if b.Type == llm.BlockToolResult && b.ToolUseID == id {
				n++
			}
		}
	}
	return n
}

// TestResumeInterruptedWriteAnthropic resumes a session whose write ran but
// whose result was never persisted: the call is kept with exactly one
// outcome-UNKNOWN result (neither success nor failure), the tool is not run
// again, the request sent to an Anthropic-format endpoint pairs the call with
// that result in the very next message, and a second Resume derives the same
// history.
func TestResumeInterruptedWriteAnthropic(t *testing.T) {
	for _, interior := range []bool{false, true} {
		name := "trailing"
		if interior {
			name = "interior"
		}
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			target := filepath.Join(dir, "report.txt")
			store := transcript.NewStore(filepath.Join(dir, "transcripts"))
			sid := writeInterruptedSession(t, store, target, interior)
			srv, bodies := captureServer(t, llm.FormatAnthropic)

			var calls int32
			s := resumeSession(t, llm.FormatAnthropic, srv.URL, store, sid, target, &calls)
			wantUnresolvedW1(t, s)
			first := shape(s.Messages())
			if n := countSynthetic(s.Messages(), "w1"); n != 1 {
				t.Fatalf("results for w1 = %d, want exactly 1: %v", n, first)
			}
			if len(bodies()) != 0 || atomic.LoadInt32(&calls) != 0 {
				t.Fatal("Resume called the model or ran a tool")
			}

			drainPrompt(t, s, "continue")
			if atomic.LoadInt32(&calls) != 0 {
				t.Fatalf("write_file ran %d times after resume, want 0", calls)
			}
			if b, _ := os.ReadFile(target); string(b) != "v1" {
				t.Fatalf("target = %q, want untouched v1", b)
			}

			// Wire check: the assistant tool_use is immediately followed by a
			// user message whose first block is the UNKNOWN tool_result.
			reqs := bodies()
			msgs := reqs[len(reqs)-1]["messages"].([]any)
			found := false
			for i, mm := range msgs {
				m := mm.(map[string]any)
				if m["role"] != "assistant" || !strings.Contains(mustJSON(m), `"w1"`) {
					continue
				}
				next := msgs[i+1].(map[string]any)
				blocks := next["content"].([]any)
				first := blocks[0].(map[string]any)
				if next["role"] != "user" || first["type"] != "tool_result" || first["tool_use_id"] != "w1" ||
					first["is_error"] != true || !strings.Contains(mustJSON(first), "UNKNOWN") {
					t.Fatalf("message after tool_use = %s", mustJSON(next))
				}
				found = true
			}
			if !found {
				t.Fatalf("tool_use w1 missing from request: %s", mustJSON(msgs))
			}

			// Repeated resume: the same history (and still one result for w1).
			s2 := resumeSession(t, llm.FormatAnthropic, srv.URL, store, sid, target, &calls)
			wantUnresolvedW1(t, s2)
			if got := shape(s2.Messages()); !reflect.DeepEqual(got, shape(s.Messages())) {
				t.Fatalf("re-resumed history = %v\nwant              %v", got, shape(s.Messages()))
			}
			if n := countSynthetic(s2.Messages(), "w1"); n != 1 {
				t.Fatalf("results for w1 after second resume = %d, want 1", n)
			}
			if atomic.LoadInt32(&calls) != 0 {
				t.Fatal("tool ran during repeated resume")
			}
		})
	}
}

// TestResumeInterruptedWriteOpenAI checks the repaired history is valid on the
// OpenAI wires: the tool call is directly followed by its output for the same
// id carrying the UNKNOWN text (not dropped as a half-pair). Chat Completions
// uses a tool_calls message then a role:tool message; the Responses API uses a
// function_call item then a function_call_output item.
func TestResumeInterruptedWriteOpenAI(t *testing.T) {
	cases := []struct {
		format           llm.Format
		listKey          string
		isCall, isAnswer func(m map[string]any) bool
	}{
		{
			format:  llm.FormatOpenAI,
			listKey: "messages",
			isCall: func(m map[string]any) bool {
				_, ok := m["tool_calls"]
				return ok && strings.Contains(mustJSON(m), `"w1"`)
			},
			isAnswer: func(m map[string]any) bool { return m["role"] == "tool" && m["tool_call_id"] == "w1" },
		},
		{
			format:   llm.FormatOpenAIResponses,
			listKey:  "input",
			isCall:   func(m map[string]any) bool { return m["type"] == "function_call" && m["call_id"] == "w1" },
			isAnswer: func(m map[string]any) bool { return m["type"] == "function_call_output" && m["call_id"] == "w1" },
		},
	}
	for _, tc := range cases {
		t.Run(string(tc.format), func(t *testing.T) {
			dir := t.TempDir()
			target := filepath.Join(dir, "report.txt")
			store := transcript.NewStore(filepath.Join(dir, "transcripts"))
			sid := writeInterruptedSession(t, store, target, true)
			srv, bodies := captureServer(t, tc.format)

			var calls int32
			s := resumeSession(t, tc.format, srv.URL, store, sid, target, &calls)
			wantUnresolvedW1(t, s)
			drainPrompt(t, s, "continue")
			if atomic.LoadInt32(&calls) != 0 {
				t.Fatalf("write_file ran %d times, want 0", calls)
			}

			reqs := bodies()
			if len(reqs) == 0 {
				t.Fatal("no request sent")
			}
			items, _ := reqs[len(reqs)-1][tc.listKey].([]any)
			found := false
			for i, it := range items {
				if !tc.isCall(it.(map[string]any)) {
					continue
				}
				next := items[i+1].(map[string]any)
				if !tc.isAnswer(next) || !strings.Contains(mustJSON(next), "UNKNOWN") {
					t.Fatalf("item after tool call = %s", mustJSON(next))
				}
				found = true
			}
			if !found {
				t.Fatalf("tool call w1 missing from request: %s", mustJSON(reqs[len(reqs)-1]))
			}
		})
	}
}

// A clean transcript reports no unresolved calls, and a later Resume of a
// clean session clears a previous Resume's list.
func TestResumeUnresolvedToolCallsReset(t *testing.T) {
	dir := t.TempDir()
	store := transcript.NewStore(dir)
	orphan := writeInterruptedSession(t, store, filepath.Join(dir, "f"), false)
	clean := transcript.NewSessionID()
	w := store.NewWriter(clean, "")
	w.RecordMessage(llm.UserText("q"), llm.Usage{})
	w.RecordMessage(asstUses("a"), llm.Usage{})
	w.RecordMessage(results("a"), llm.Usage{})
	if err := w.Err(); err != nil {
		t.Fatal(err)
	}

	s := NewSession(Options{Tools: []tool.CoreTool{}, Transcript: store})
	defer s.Close()
	if got := s.ResumeUnresolvedToolCalls(); got != nil {
		t.Fatalf("before Resume = %v, want nil", got)
	}
	if err := s.Resume(orphan); err != nil {
		t.Fatal(err)
	}
	wantUnresolvedW1(t, s)
	if err := s.Resume(clean); err != nil {
		t.Fatal(err)
	}
	if got := s.ResumeUnresolvedToolCalls(); got != nil {
		t.Fatalf("after clean Resume = %v, want nil", got)
	}
	if got := shape(s.Messages()); !reflect.DeepEqual(got, []string{"user[text]", "assistant[text,use:a]", "user[res:a]"}) {
		t.Fatalf("clean history altered: %v", got)
	}
}

func mustJSON(v any) string {
	b, _ := json.Marshal(v)
	return string(b)
}
