package segment

import (
	"encoding/json"
	"reflect"
	"testing"

	"github.com/mkilijanek/Norma/llm"
)

func toolUse(id, name, input string) llm.ContentBlock {
	return llm.ContentBlock{Type: llm.BlockToolUse, ID: id, Name: name, Input: json.RawMessage(input)}
}

func asst(blocks ...llm.ContentBlock) llm.Message {
	return llm.Message{Role: llm.RoleAssistant, Content: blocks}
}

func results(blocks ...llm.ContentBlock) llm.Message {
	return llm.Message{Role: llm.RoleUser, Content: blocks}
}

func schema(name, desc string) llm.ToolSchema {
	return llm.ToolSchema{Name: name, Description: desc, InputSchema: map[string]any{
		"type":       "object",
		"properties": map[string]any{"key": map[string]any{"type": "string"}},
	}}
}

// baseReq is a request with a reminder, a summary after compaction, a user
// turn and one finished parallel tool exchange.
func baseReq() llm.CompletionRequest {
	return llm.CompletionRequest{
		System:           []string{"identity", "static rules", "dynamic: session 1"},
		DynamicBoundary:  2,
		CacheBreakpoints: []int{1},
		Tools:            []llm.ToolSchema{schema("Lookup", "Look up a key."), schema("Fail", "Always fails.")},
		MaxTokens:        1024,
		Messages: []llm.Message{
			llm.UserText("<system-reminder>r</system-reminder>"),
			llm.UserText("[summary] earlier work"),
			llm.UserText("look up alpha and beta"),
			asst(llm.TextBlock("looking"), toolUse("a", "Lookup", `{"key":"alpha"}`), toolUse("b", "Lookup", `{"key":"beta"}`)),
			results(llm.ToolResultText("a", "1", false), llm.ToolResultText("b", "2", false)),
		},
	}
}

func hints() Options { return Options{Reminder: true, Summary: true} }

func kinds(s Segmentation) []Kind {
	out := make([]Kind, len(s.Segments))
	for i, g := range s.Segments {
		out[i] = g.Kind
	}
	return out
}

func TestSplitLayout(t *testing.T) {
	got := Split(baseReq(), hints())
	want := []Kind{KindHeader, KindTools, KindSystem, KindSystem, KindSystem, KindReminder, KindSummary, KindMessage, KindToolGroup}
	if !reflect.DeepEqual(kinds(got), want) {
		t.Fatalf("kinds = %v, want %v", kinds(got), want)
	}
	sys := got.Segments[2:5]
	for i, r := range [][2]int{{0, 1}, {1, 2}, {2, 3}} {
		if sys[i].Start != r[0] || sys[i].End != r[1] {
			t.Fatalf("system region %d = [%d,%d), want %v", i, sys[i].Start, sys[i].End, r)
		}
	}
	g := got.Segments[8]
	if g.Start != 3 || g.End != 5 || !reflect.DeepEqual(g.ToolUseIDs, []string{"a", "b"}) {
		t.Fatalf("tool group = %+v, want [3,5) closing a,b", g)
	}
	// Deterministic: same request, same digests.
	again := Split(baseReq(), hints())
	if !reflect.DeepEqual(got, again) {
		t.Fatal("Split is not deterministic")
	}
	if d := Diff(got, again); d.Invalidated != 0 || d.Dropped != 0 || d.ReusableMessages != 5 {
		t.Fatalf("identical requests: %+v, want full reuse", d)
	}
}

func TestSplitDoesNotModifyRequest(t *testing.T) {
	req := baseReq()
	before, _ := json.Marshal(req)
	Split(req, hints())
	after, _ := json.Marshal(req)
	if string(before) != string(after) {
		t.Fatal("Split modified its request")
	}
}

// TestDiffInvalidation covers append, edit, compaction and schema change: the
// reusable prefix ends exactly at the first changed segment and every segment
// after it is invalidated, even when its own bytes are unchanged.
func TestDiffInvalidation(t *testing.T) {
	prev := Split(baseReq(), hints())
	cases := []struct {
		name     string
		mutate   func(*llm.CompletionRequest)
		opts     Options
		reusable int // segments
		messages int // reusable request messages
		dropped  int
	}{
		{
			name: "append turn",
			mutate: func(r *llm.CompletionRequest) {
				r.Messages = append(r.Messages,
					asst(toolUse("c", "Fail", `{}`)),
					results(llm.ToolResultText("c", "boom", true)))
			},
			reusable: 9, messages: 5, dropped: 0,
		},
		{
			name: "edit last message",
			mutate: func(r *llm.CompletionRequest) {
				r.Messages[4] = results(llm.ToolResultText("a", "1", false), llm.ToolResultText("b", "CHANGED", false))
			},
			reusable: 8, messages: 3, dropped: 1,
		},
		{
			name:     "edit earlier message invalidates the unchanged suffix",
			mutate:   func(r *llm.CompletionRequest) { r.Messages[2] = llm.UserText("look up gamma") },
			reusable: 7, messages: 2, dropped: 2,
		},
		{
			name:     "reminder changes",
			mutate:   func(r *llm.CompletionRequest) { r.Messages[0] = llm.UserText("<system-reminder>r2</system-reminder>") },
			reusable: 5, messages: 0, dropped: 4,
		},
		{
			name: "compaction replaces history with a new summary",
			mutate: func(r *llm.CompletionRequest) {
				r.Messages = []llm.Message{r.Messages[0], llm.UserText("[summary] alpha=1 beta=2"), llm.UserText("next")}
			},
			reusable: 6, messages: 1, dropped: 3,
		},
		{
			name:     "dynamic system region changes",
			mutate:   func(r *llm.CompletionRequest) { r.System[2] = "dynamic: session 2" },
			reusable: 4, messages: 0, dropped: 5,
		},
		{
			name:     "static system region changes",
			mutate:   func(r *llm.CompletionRequest) { r.System[0] = "identity v2" },
			reusable: 2, messages: 0, dropped: 7,
		},
		{
			name:     "tool schema description changes",
			mutate:   func(r *llm.CompletionRequest) { r.Tools[1] = schema("Fail", "Fails.") },
			reusable: 1, messages: 0, dropped: 8,
		},
		{
			name: "tool schema property changes",
			mutate: func(r *llm.CompletionRequest) {
				r.Tools[0].InputSchema = map[string]any{"type": "object"}
			},
			reusable: 1, messages: 0, dropped: 8,
		},
		{
			name:     "tool added",
			mutate:   func(r *llm.CompletionRequest) { r.Tools = append(r.Tools, schema("Extra", "x")) },
			reusable: 1, messages: 0, dropped: 8,
		},
		{
			name:     "tool order changes",
			mutate:   func(r *llm.CompletionRequest) { r.Tools[0], r.Tools[1] = r.Tools[1], r.Tools[0] },
			reusable: 1, messages: 0, dropped: 8,
		},
		{
			name:     "thinking mode changes",
			mutate:   func(r *llm.CompletionRequest) { r.Thinking = "disabled" },
			reusable: 0, messages: 0, dropped: 9,
		},
		{
			name:     "host identity changes",
			mutate:   func(*llm.CompletionRequest) {},
			opts:     Options{Identity: "other-model", Reminder: true, Summary: true},
			reusable: 0, messages: 0, dropped: 9,
		},
		{
			name:     "max tokens is not part of the prefix",
			mutate:   func(r *llm.CompletionRequest) { r.MaxTokens = 64000 },
			reusable: 9, messages: 5, dropped: 0,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := baseReq()
			tc.mutate(&req)
			opts := tc.opts
			if opts == (Options{}) {
				opts = hints()
			}
			cur := Split(req, opts)
			d := Diff(prev, cur)
			if d.Reusable != tc.reusable || d.ReusableMessages != tc.messages || d.Dropped != tc.dropped {
				t.Fatalf("Diff = %+v, want reusable=%d messages=%d dropped=%d\nprev=%v\ncur=%v",
					d, tc.reusable, tc.messages, tc.dropped, prev.Segments, cur.Segments)
			}
			if d.Reusable+d.Invalidated != len(cur.Segments) {
				t.Fatalf("Reusable+Invalidated = %d, want %d", d.Reusable+d.Invalidated, len(cur.Segments))
			}
			// Suffix invalidation is positional and exact: nothing past the
			// first divergence shares a chained prefix with prev.
			for i := d.Reusable; i < len(cur.Segments) && i < len(prev.Segments); i++ {
				if cur.Segments[i].Prefix == prev.Segments[i].Prefix {
					t.Fatalf("segment %d past the divergence still shares a prefix", i)
				}
			}
		})
	}
}

// A segment whose own bytes are unchanged but which sits after an edit keeps
// its Digest (a hint) and loses its Prefix (reuse).
func TestEqualDigestAfterEditIsNotReuse(t *testing.T) {
	prev := Split(baseReq(), hints())
	req := baseReq()
	req.Messages[2] = llm.UserText("look up gamma")
	cur := Split(req, hints())
	last := len(cur.Segments) - 1
	if cur.Segments[last].Digest != prev.Segments[last].Digest {
		t.Fatal("unchanged tool group should keep its own digest")
	}
	if cur.Segments[last].Prefix == prev.Segments[last].Prefix {
		t.Fatal("unchanged tool group after an edit must not keep its chained prefix")
	}
	if d := Diff(prev, cur); d.Reusable > last {
		t.Fatalf("tool group after an edit was reported reusable: %+v", d)
	}
}

// TestToolGroupsNeverSplit is the #12 pairing regression for segmentation: no
// tool_use and its tool_result land in different segments, for parallel calls,
// results split across messages, and interleaved text.
func TestToolGroupsNeverSplit(t *testing.T) {
	cases := []struct {
		name string
		opts Options
		msgs []llm.Message
		want []Kind
	}{
		{
			name: "summary hint on a tool_use message keeps the group",
			opts: Options{Summary: true},
			msgs: []llm.Message{
				asst(toolUse("a", "T", `{}`)),
				results(llm.ToolResultText("a", "1", false)),
				llm.UserText("next"),
			},
			want: []Kind{KindSummary, KindMessage},
		},
		{
			name: "reminder and summary hints with a tool_use summary",
			opts: Options{Reminder: true, Summary: true},
			msgs: []llm.Message{
				llm.UserText("<system-reminder>"),
				asst(toolUse("a", "T", `{}`), toolUse("b", "T", `{}`)),
				results(llm.ToolResultText("a", "1", false)),
				results(llm.ToolResultText("b", "2", false)),
			},
			want: []Kind{KindReminder, KindSummary},
		},
		{
			name: "zero options give no hints",
			msgs: []llm.Message{
				asst(toolUse("a", "T", `{}`)),
				results(llm.ToolResultText("a", "1", false)),
			},
			want: []Kind{KindToolGroup},
		},
		{
			name: "parallel calls answered in one message",
			msgs: []llm.Message{
				llm.UserText("go"),
				asst(toolUse("a", "T", `{}`), toolUse("b", "T", `{}`)),
				results(llm.ToolResultText("a", "1", false), llm.ToolResultText("b", "2", false)),
				asst(llm.TextBlock("done")),
			},
			want: []Kind{KindMessage, KindToolGroup, KindMessage},
		},
		{
			name: "results split over two messages",
			msgs: []llm.Message{
				asst(toolUse("a", "T", `{}`), toolUse("b", "T", `{}`)),
				results(llm.ToolResultText("a", "1", false)),
				results(llm.ToolResultText("b", "2", true)),
				llm.UserText("next"),
			},
			want: []Kind{KindToolGroup, KindMessage},
		},
		{
			name: "text between call and result stays inside the group",
			msgs: []llm.Message{
				asst(toolUse("a", "T", `{}`)),
				llm.UserText("<task-notification>"),
				results(llm.ToolResultText("a", "1", false)),
			},
			want: []Kind{KindToolGroup},
		},
		{
			name: "consecutive groups",
			msgs: []llm.Message{
				asst(toolUse("a", "T", `{}`)),
				results(llm.ToolResultText("a", "1", false)),
				asst(toolUse("b", "T", `{}`)),
				results(llm.ToolResultText("b", "2", false)),
			},
			want: []Kind{KindToolGroup, KindToolGroup},
		},
		{
			name: "boundary marker ends a broken group",
			msgs: []llm.Message{
				asst(toolUse("a", "T", `{}`)),
				llm.BoundaryMessage(llm.BoundaryMeta{Trigger: "auto"}),
				llm.UserText("[summary]"),
				results(llm.ToolResultText("a", "1", false)),
			},
			want: []Kind{KindToolGroup, KindBoundary, KindMessage, KindMessage},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := Split(llm.CompletionRequest{Messages: tc.msgs}, tc.opts)
			msgSegs := s.Segments[2:] // header, tools; no system
			got := make([]Kind, len(msgSegs))
			for i, g := range msgSegs {
				got[i] = g.Kind
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("kinds = %v, want %v", got, tc.want)
			}
			assertCovers(t, msgSegs, len(tc.msgs))
			if tc.name != "boundary marker ends a broken group" {
				assertPairsInOneSegment(t, msgSegs, tc.msgs)
			}
		})
	}
}

// An orphan dropped by PairToolBlocks (the default request path) leaves no
// dangling group, and the paired request keeps every pair in one segment.
func TestPairedRequestFromBrokenHistory(t *testing.T) {
	history := []llm.Message{
		asst(toolUse("old", "T", `{}`)),
		llm.BoundaryMessage(llm.BoundaryMeta{Trigger: "auto"}),
		results(llm.ToolResultText("old", "orphan", false)),
		llm.UserText("[summary]"),
		asst(toolUse("a", "T", `{}`)),
		results(llm.ToolResultText("a", "1", false)),
	}
	msgs := llm.MessagesForAPI(history)
	s := Split(llm.CompletionRequest{Messages: msgs}, Options{Summary: true})
	segs := s.Segments[2:]
	want := []Kind{KindSummary, KindToolGroup}
	got := []Kind{segs[0].Kind, segs[1].Kind}
	if len(segs) != 2 || !reflect.DeepEqual(got, want) {
		t.Fatalf("segments = %v, want %v", segs, want)
	}
	assertCovers(t, segs, len(msgs))
	assertPairsInOneSegment(t, segs, msgs)
}

func TestSystemRegions(t *testing.T) {
	cases := []struct {
		name string
		req  llm.CompletionRequest
		want [][2]int
	}{
		{"no system", llm.CompletionRequest{}, nil},
		{"no hints is one region", llm.CompletionRequest{System: []string{"a", "b"}}, [][2]int{{0, 2}}},
		{"boundary only", llm.CompletionRequest{System: []string{"a", "b", "c"}, DynamicBoundary: 2}, [][2]int{{0, 2}, {2, 3}}},
		{"out of range hints ignored", llm.CompletionRequest{System: []string{"a"}, DynamicBoundary: 5, CacheBreakpoints: []int{-1, 0, 1}}, [][2]int{{0, 1}}},
		{"duplicate and unsorted", llm.CompletionRequest{System: []string{"a", "b", "c", "d"}, DynamicBoundary: 3, CacheBreakpoints: []int{2, 1, 2}}, [][2]int{{0, 1}, {1, 2}, {2, 3}, {3, 4}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := systemRegions(tc.req); !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("regions = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestSegmenterVersionsAndDiffs(t *testing.T) {
	var seen []Invalidation
	s := &Segmenter{Identity: "m", OnSegment: func(_ Segmentation, inv Invalidation) { seen = append(seen, inv) }}
	req := baseReq()
	first, inv1 := s.Observe(req, true, true)
	if first.Version != 1 || inv1.Reusable != 0 || inv1.Dropped != 0 {
		t.Fatalf("first observe: version=%d inv=%+v", first.Version, inv1)
	}
	req.Messages = append(req.Messages, asst(llm.TextBlock("done")))
	second, inv2 := s.Observe(req, true, true)
	if second.Version != 2 || inv2.Reusable != len(first.Segments) || inv2.Invalidated != 1 {
		t.Fatalf("append observe: version=%d inv=%+v", second.Version, inv2)
	}
	if !reflect.DeepEqual(s.Last(), second) || len(seen) != 2 {
		t.Fatalf("Last/OnSegment not updated: seen=%d", len(seen))
	}
}

func assertCovers(t *testing.T, segs []Segment, n int) {
	t.Helper()
	at := 0
	for _, s := range segs {
		if s.Start != at || s.End <= s.Start {
			t.Fatalf("segments do not tile messages: %v", segs)
		}
		at = s.End
	}
	if at != n {
		t.Fatalf("segments cover %d of %d messages", at, n)
	}
}

func assertPairsInOneSegment(t *testing.T, segs []Segment, msgs []llm.Message) {
	t.Helper()
	segOf := func(i int) int {
		for k, s := range segs {
			if i >= s.Start && i < s.End {
				return k
			}
		}
		return -1
	}
	useSeg := map[string]int{}
	for i, m := range msgs {
		for _, b := range m.Content {
			if b.Type == llm.BlockToolUse {
				useSeg[b.ID] = segOf(i)
			}
		}
	}
	for i, m := range msgs {
		for _, b := range m.Content {
			if b.Type != llm.BlockToolResult {
				continue
			}
			u, ok := useSeg[b.ToolUseID]
			if !ok {
				t.Fatalf("orphan tool_result %q", b.ToolUseID)
			}
			if u != segOf(i) {
				t.Fatalf("tool_use %q in segment %d, its result in segment %d", b.ToolUseID, u, segOf(i))
			}
		}
	}
}
