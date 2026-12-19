package harness

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

// NCE-001 context-engine baseline (docs/adr/0001-context-engine-contract.md).
//
// TestNCEBaseline drives one fixed, fully scripted session through the harness
// loop and pins, in a golden file:
//
//   - the provider-neutral llm.CompletionRequest of every model call, captured
//     both from the scripted QueryDeps.CallModel path and from each built-in
//     adapter's Stream path (they must be identical: the request the harness
//     builds does not depend on the provider);
//   - the exact HTTP request body bytes each built-in adapter (anthropic,
//     openai, openai-responses) puts on the wire, as length + SHA-256 + body;
//   - the normalized token usage per assistant turn and the terminal total, per
//     adapter (wire usage is scripted in each format's own shape);
//   - the tool_use/tool_result pairing of every request, which is also checked
//     structurally (no orphan on either side).
//
// Later NCE changes (segmentation, capabilities, cache, telemetry) must keep
// this baseline byte-identical while their features are off. Regenerate only
// for a deliberate, reviewed change of the default request shape:
//
//	NORMA_UPDATE_GOLDEN=1 go test ./harness -run TestNCEBaseline

const nceGoldenPath = "testdata/nce_baseline.golden.json"

// nceToolCall is one scripted tool_use in a model turn.
type nceToolCall struct{ ID, Name, Input string }

// nceUsage is the provider-side truth for one turn: total input (including
// cached), the cached-read and cache-write subsets, and output. Each wire
// format renders it in its own shape; formats that cannot express a field
// (OpenAI has no cache-write counter) simply omit it.
type nceUsage struct{ Input, CacheRead, CacheWrite, Output int }

// nceTurn is one scripted model response.
type nceTurn struct {
	Text  string
	Tools []nceToolCall
	Usage nceUsage
}

func (t nceTurn) stop() string {
	if len(t.Tools) > 0 {
		return "tool_use"
	}
	return "end_turn"
}

// nceScript is the fixed session: a text preamble with two parallel read-only
// calls, then a call whose tool reports an error, then a final answer.
var nceScript = []nceTurn{
	{
		Text: "Looking up both keys.",
		Tools: []nceToolCall{
			{ID: "call_a", Name: "Lookup", Input: `{"key":"alpha"}`},
			{ID: "call_b", Name: "Lookup", Input: `{"key":"beta"}`},
		},
		Usage: nceUsage{Input: 1200, CacheRead: 0, CacheWrite: 800, Output: 40},
	},
	{
		Tools: []nceToolCall{{ID: "call_c", Name: "Fail", Input: `{"reason":"boom"}`}},
		Usage: nceUsage{Input: 1350, CacheRead: 800, CacheWrite: 0, Output: 25},
	},
	{
		Text:  "alpha=1, beta=2; Fail errored.",
		Usage: nceUsage{Input: 1420, CacheRead: 800, CacheWrite: 0, Output: 15},
	},
}

// nceTools are deterministic stand-ins: no filesystem, no clock, no process.
func nceTools() *tool.Registry {
	allow := func(context.Context, json.RawMessage, permission.Context) permission.Decision {
		return permission.Decision{Behavior: permission.Allow}
	}
	always := func(json.RawMessage) bool { return true }
	lookup := tool.Build(tool.Spec{
		Name:        "Lookup",
		Description: "Look up a key.",
		Schema: map[string]any{
			"type":       "object",
			"properties": map[string]any{"key": map[string]any{"type": "string"}},
			"required":   []any{"key"},
		},
		ReadOnly:    always,
		Concurrent:  always,
		Permissions: allow,
		Run: func(_ context.Context, in json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			var a struct{ Key string }
			_ = json.Unmarshal(in, &a)
			v := map[string]string{"alpha": "1", "beta": "2"}[a.Key]
			return tool.Result{Content: []llm.ContentBlock{llm.TextBlock(a.Key + "=" + v)}}, nil
		},
	})
	fail := tool.Build(tool.Spec{
		Name:        "Fail",
		Description: "Always fails.",
		Schema: map[string]any{
			"type":       "object",
			"properties": map[string]any{"reason": map[string]any{"type": "string"}},
		},
		Permissions: allow,
		Run: func(_ context.Context, in json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			var a struct{ Reason string }
			_ = json.Unmarshal(in, &a)
			return tool.Result{Content: []llm.ContentBlock{llm.TextBlock("failed: " + a.Reason)}, IsError: true}, nil
		},
	})
	return tool.NewRegistry(lookup, fail)
}

// nceInput is the fixed QueryInput. The history carries a compaction boundary
// whose cut left an orphan tool_result (old_1) after it, so the baseline also
// pins MessagesForAPI's boundary slicing and PairToolBlocks' orphan drop.
func nceInput(t *testing.T, rec Recorder) QueryInput {
	return QueryInput{
		System:           []string{"You are a test agent.", "Static project rules.", "Dynamic: session 42."},
		DynamicBoundary:  2,
		CacheBreakpoints: []int{1},
		SystemReminder:   "<system-reminder>baseline</system-reminder>",
		Messages: []llm.Message{
			llm.UserText("old question"),
			{Role: llm.RoleAssistant, Content: []llm.ContentBlock{{Type: llm.BlockToolUse, ID: "old_1", Name: "Lookup", Input: json.RawMessage(`{"key":"alpha"}`)}}},
			llm.BoundaryMessage(llm.BoundaryMeta{Trigger: "auto", PreTokens: 5000, MessagesSummarized: 2}),
			llm.UserText("[summary] earlier work looked up alpha."),
			{Role: llm.RoleUser, Content: []llm.ContentBlock{llm.ToolResultText("old_1", "alpha=1", false)}},
			llm.UserText("Look up alpha and beta, then try Fail."),
		},
		Tools:          nceTools(),
		MaxTokens:      1024,
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
		Recorder:       rec,
	}
}

// nceRecorder captures the per-assistant-turn usage the harness attributes.
type nceRecorder struct{ usage []llm.Usage }

func (r *nceRecorder) RecordMessage(m llm.Message, u llm.Usage) {
	if m.Role == llm.RoleAssistant {
		r.usage = append(r.usage, u)
	}
}
func (r *nceRecorder) RecordBoundary(llm.BoundaryMeta) {}

// ---- scripted neutral events (the existing scriptedModel pattern) ----

func nceNeutralEvents(tr nceTurn) []llm.StreamEvent {
	u := tr.Usage
	evs := []llm.StreamEvent{{Type: llm.SEMessageStart}}
	if tr.Text != "" {
		evs = append(evs, llm.StreamEvent{Type: llm.SETextDelta, Text: tr.Text})
	}
	for _, c := range tr.Tools {
		evs = append(evs,
			llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: c.ID, ToolName: c.Name},
			llm.StreamEvent{Type: llm.SEToolInputJSON, Text: c.Input})
	}
	return append(evs,
		llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: tr.stop(), Usage: llm.Usage{
			InputTokens: u.Input, OutputTokens: u.Output, CacheReadTokens: u.CacheRead, CacheWriteTokens: u.CacheWrite,
		}},
		llm.StreamEvent{Type: llm.SEMessageStop})
}

// ---- per-format SSE renderings of the same script ----

func nceSSE(frames ...string) string {
	var b strings.Builder
	for _, f := range frames {
		b.WriteString(f)
		b.WriteString("\n\n")
	}
	return b.String()
}

func nceJSON(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	return string(b)
}

func nceAnthropicSSE(tr nceTurn) string {
	u := tr.Usage
	wireUsage := map[string]int{
		"input_tokens":                u.Input - u.CacheRead - u.CacheWrite,
		"cache_read_input_tokens":     u.CacheRead,
		"cache_creation_input_tokens": u.CacheWrite,
	}
	start := map[string]any{"type": "message_start", "message": map[string]any{"usage": map[string]int{
		"input_tokens": wireUsage["input_tokens"], "cache_read_input_tokens": u.CacheRead,
		"cache_creation_input_tokens": u.CacheWrite, "output_tokens": 1,
	}}}
	frames := []string{"event: message_start\ndata: " + nceJSON(start)}
	idx := 0
	if tr.Text != "" {
		frames = append(frames,
			"data: "+nceJSON(map[string]any{"type": "content_block_start", "index": idx, "content_block": map[string]any{"type": "text"}}),
			"data: "+nceJSON(map[string]any{"type": "content_block_delta", "index": idx, "delta": map[string]any{"type": "text_delta", "text": tr.Text}}),
			"data: "+nceJSON(map[string]any{"type": "content_block_stop", "index": idx}))
		idx++
	}
	for _, c := range tr.Tools {
		frames = append(frames,
			"data: "+nceJSON(map[string]any{"type": "content_block_start", "index": idx, "content_block": map[string]any{"type": "tool_use", "id": c.ID, "name": c.Name}}),
			"data: "+nceJSON(map[string]any{"type": "content_block_delta", "index": idx, "delta": map[string]any{"type": "input_json_delta", "partial_json": c.Input}}),
			"data: "+nceJSON(map[string]any{"type": "content_block_stop", "index": idx}))
		idx++
	}
	delta := map[string]int{"output_tokens": u.Output}
	for k, v := range wireUsage { // real Anthropic re-echoes the input side here
		delta[k] = v
	}
	frames = append(frames,
		"data: "+nceJSON(map[string]any{"type": "message_delta", "delta": map[string]any{"stop_reason": tr.stop()}, "usage": delta}),
		"data: "+nceJSON(map[string]any{"type": "message_stop"}))
	return nceSSE(frames...)
}

func nceOpenAISSE(tr nceTurn) string {
	var frames []string
	chunk := func(delta map[string]any, finish any) string {
		return "data: " + nceJSON(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}}})
	}
	if tr.Text != "" {
		frames = append(frames, chunk(map[string]any{"role": "assistant", "content": tr.Text}, nil))
	}
	for i, c := range tr.Tools {
		frames = append(frames, chunk(map[string]any{"tool_calls": []any{map[string]any{
			"index": i, "id": c.ID, "type": "function", "function": map[string]any{"name": c.Name, "arguments": c.Input},
		}}}, nil))
	}
	finish := "stop"
	if len(tr.Tools) > 0 {
		finish = "tool_calls"
	}
	frames = append(frames, chunk(map[string]any{}, finish))
	frames = append(frames, "data: "+nceJSON(map[string]any{"choices": []any{}, "usage": map[string]any{
		"prompt_tokens": tr.Usage.Input, "completion_tokens": tr.Usage.Output,
		"prompt_tokens_details": map[string]int{"cached_tokens": tr.Usage.CacheRead},
	}}))
	frames = append(frames, "data: [DONE]")
	return nceSSE(frames...)
}

func nceResponsesSSE(tr nceTurn) string {
	ev := func(name string, v any) string { return "event: " + name + "\ndata: " + nceJSON(v) }
	var frames []string
	if tr.Text != "" {
		frames = append(frames, ev("response.output_text.delta", map[string]any{"type": "response.output_text.delta", "delta": tr.Text}))
	}
	for _, c := range tr.Tools {
		frames = append(frames,
			ev("response.output_item.added", map[string]any{"type": "response.output_item.added", "item": map[string]any{"type": "function_call", "call_id": c.ID, "name": c.Name}}),
			ev("response.function_call_arguments.delta", map[string]any{"type": "response.function_call_arguments.delta", "delta": c.Input}))
	}
	frames = append(frames, ev("response.completed", map[string]any{"type": "response.completed", "response": map[string]any{
		"status": "completed",
		"usage": map[string]any{
			"input_tokens": tr.Usage.Input, "output_tokens": tr.Usage.Output,
			"input_tokens_details": map[string]int{"cached_tokens": tr.Usage.CacheRead},
		},
	}}))
	return nceSSE(frames...)
}

// ---- capture ----

// nceWireRequest is one captured HTTP request: the exact body is pinned by its
// length and SHA-256; Body is the same bytes, re-indented for review.
type nceWireRequest struct {
	Path   string          `json:"path"`
	Bytes  int             `json:"bytes"`
	SHA256 string          `json:"sha256"`
	Body   json.RawMessage `json:"body"`
}

// ncePair is one tool_use and where its tool_result sits in the request.
type ncePair struct {
	ToolUseID     string `json:"tool_use_id"`
	Name          string `json:"name"`
	UseMessage    int    `json:"use_message"`
	ResultMessage int    `json:"result_message"`
	IsError       bool   `json:"is_error"`
}

type nceTerminal struct {
	Reason TerminalReason `json:"reason"`
	Turns  int            `json:"turns"`
	Text   string         `json:"text"`
	Usage  llm.Usage      `json:"usage"`
}

type nceRun struct {
	Requests  []json.RawMessage `json:"requests"`
	Pairing   [][]ncePair       `json:"pairing"`
	TurnUsage []llm.Usage       `json:"turn_usage"`
	Terminal  nceTerminal       `json:"terminal"`
}

type nceWireRun struct {
	Wire      []nceWireRequest `json:"wire"`
	TurnUsage []llm.Usage      `json:"turn_usage"`
	Terminal  nceTerminal      `json:"terminal"`
}

type nceGolden struct {
	Schema  string                `json:"schema"`
	Neutral nceRun                `json:"neutral"`
	Wire    map[string]nceWireRun `json:"wire"`
}

// ncePairing returns the request's tool pairs and fails on any orphan, a
// result that does not sit in the message right after its use, or a duplicate.
func ncePairing(t *testing.T, label string, msgs []llm.Message) []ncePair {
	t.Helper()
	pairs := []ncePair{}
	for i, m := range msgs {
		for _, u := range m.ToolUses() {
			p := ncePair{ToolUseID: u.ID, Name: u.Name, UseMessage: i, ResultMessage: -1}
			if i+1 < len(msgs) {
				for _, b := range msgs[i+1].Content {
					if b.Type == llm.BlockToolResult && b.ToolUseID == u.ID {
						if p.ResultMessage >= 0 {
							t.Errorf("%s: duplicate tool_result for %s", label, u.ID)
						}
						p.ResultMessage, p.IsError = i+1, b.IsError
					}
				}
			}
			if p.ResultMessage < 0 {
				t.Errorf("%s: tool_use %s in message %d has no tool_result in the next message", label, u.ID, i)
			}
			pairs = append(pairs, p)
		}
	}
	uses := map[string]bool{}
	for _, m := range msgs {
		for _, u := range m.ToolUses() {
			uses[u.ID] = true
		}
	}
	for i, m := range msgs {
		for _, b := range m.Content {
			if b.Type == llm.BlockToolResult && !uses[b.ToolUseID] {
				t.Errorf("%s: orphan tool_result %s in message %d", label, b.ToolUseID, i)
			}
		}
	}
	return pairs
}

func nceDrain(t *testing.T, in QueryInput, deps QueryDeps) nceTerminal {
	t.Helper()
	term := drain(t, in, deps)
	if term.Err != nil {
		t.Fatalf("terminal err: %v", term.Err)
	}
	return nceTerminal{Reason: term.Reason, Turns: term.Turns, Text: term.Text, Usage: term.Usage}
}

// nceCapturingProvider wraps a Provider, recording every neutral request.
type nceCapturingProvider struct {
	llm.Provider
	reqs []llm.CompletionRequest
}

func (p *nceCapturingProvider) Stream(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	p.reqs = append(p.reqs, req)
	return p.Provider.Stream(ctx, req)
}

func nceRunNeutral(t *testing.T) (nceRun, []llm.CompletionRequest) {
	var reqs []llm.CompletionRequest
	call := 0
	model := func(_ context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
		reqs = append(reqs, req)
		evs := nceNeutralEvents(nceScript[call])
		call++
		return func(yield func(llm.StreamEvent, error) bool) {
			for _, ev := range evs {
				if !yield(ev, nil) {
					return
				}
			}
		}
	}
	rec := &nceRecorder{}
	term := nceDrain(t, nceInput(t, rec), QueryDeps{CallModel: model})
	run := nceRun{TurnUsage: rec.usage, Terminal: term}
	for i, r := range reqs {
		b, err := json.Marshal(r)
		if err != nil {
			t.Fatal(err)
		}
		run.Requests = append(run.Requests, b)
		run.Pairing = append(run.Pairing, ncePairing(t, fmt.Sprintf("neutral request %d", i), r.Messages))
	}
	return run, reqs
}

func nceRunWire(t *testing.T, format llm.Format, render func(nceTurn) string, sink ...llm.TelemetrySink) (nceWireRun, []llm.CompletionRequest) {
	var (
		mu    sync.Mutex
		wire  []nceWireRequest
		calls int
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		mu.Lock()
		i := calls
		calls++
		sum := sha256.Sum256(raw)
		wire = append(wire, nceWireRequest{Path: r.URL.Path, Bytes: len(raw), SHA256: hex.EncodeToString(sum[:]), Body: append(json.RawMessage(nil), raw...)})
		mu.Unlock()
		if i >= len(nceScript) {
			http.Error(w, "unscripted call", http.StatusBadRequest)
			return
		}
		w.Header().Set("content-type", "text/event-stream")
		_, _ = io.WriteString(w, render(nceScript[i]))
	}))
	defer srv.Close()
	cfg := llm.Config{Format: format, BaseURL: srv.URL, APIKey: "test-key", Model: "baseline-model", MaxRetries: -1, EmptyResponseRetries: -1}
	if len(sink) > 0 {
		cfg.Telemetry = sink[0] // NCE-005 opt-in (TestNCEBaselineTelemetryOptIn)
	}
	p, err := llm.NewProvider(cfg)
	if err != nil {
		t.Fatal(err)
	}
	cp := &nceCapturingProvider{Provider: p}
	in := nceInput(t, &nceRecorder{})
	rec := in.Recorder.(*nceRecorder)
	in.Provider = cp
	term := nceDrain(t, in, QueryDeps{})
	return nceWireRun{Wire: wire, TurnUsage: rec.usage, Terminal: term}, cp.reqs
}

func TestNCEBaseline(t *testing.T) {
	neutral, neutralReqs := nceRunNeutral(t)
	if len(neutralReqs) != len(nceScript) {
		t.Fatalf("model calls = %d, want %d", len(neutralReqs), len(nceScript))
	}
	if neutral.Terminal.Reason != ReasonCompleted {
		t.Fatalf("terminal = %+v", neutral.Terminal)
	}

	golden := nceGolden{Schema: "norma/nce-baseline/v1", Neutral: neutral, Wire: map[string]nceWireRun{}}
	formats := []struct {
		format llm.Format
		render func(nceTurn) string
	}{
		{llm.FormatAnthropic, nceAnthropicSSE},
		{llm.FormatOpenAI, nceOpenAISSE},
		{llm.FormatOpenAIResponses, nceResponsesSSE},
	}
	for _, f := range formats {
		run, reqs := nceRunWire(t, f.format, f.render)
		// The neutral request the harness builds must not depend on the adapter.
		if len(reqs) != len(neutralReqs) {
			t.Fatalf("%s: model calls = %d, want %d", f.format, len(reqs), len(neutralReqs))
		}
		for i := range reqs {
			got, _ := json.Marshal(reqs[i])
			if !bytes.Equal(got, neutral.Requests[i]) {
				t.Errorf("%s: neutral request %d differs from the scripted path:\n got %s\nwant %s", f.format, i, got, neutral.Requests[i])
			}
		}
		if run.Terminal.Reason != ReasonCompleted || run.Terminal.Text != neutral.Terminal.Text {
			t.Errorf("%s: terminal = %+v", f.format, run.Terminal)
		}
		golden.Wire[string(f.format)] = run
	}

	got, err := json.MarshalIndent(golden, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	got = append(got, '\n')
	if os.Getenv("NORMA_UPDATE_GOLDEN") == "1" {
		if err := os.MkdirAll(filepath.Dir(nceGoldenPath), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(nceGoldenPath, got, 0o644); err != nil {
			t.Fatal(err)
		}
		t.Logf("wrote %s", nceGoldenPath)
		return
	}
	want, err := os.ReadFile(nceGoldenPath)
	if err != nil {
		t.Fatalf("read golden (regenerate with NORMA_UPDATE_GOLDEN=1): %v", err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("NCE baseline drifted from %s.\nA default request/usage/pairing change needs review; regenerate only deliberately with NORMA_UPDATE_GOLDEN=1.\ngot:\n%s", nceGoldenPath, got)
	}
}
