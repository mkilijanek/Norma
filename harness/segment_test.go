package harness

import (
	"context"
	"encoding/json"
	"iter"
	"reflect"
	"testing"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/segment"
)

// nceScriptedModel replays nceScript through QueryDeps.CallModel, recording
// every request.
func nceScriptedModel(reqs *[]llm.CompletionRequest) func(context.Context, llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	call := 0
	return func(_ context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
		*reqs = append(*reqs, req)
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
}

type observed struct {
	seg segment.Segmentation
	inv segment.Invalidation
}

// TestSegmenterObservesBaselineSession runs the NCE-001 baseline session with
// a Segmenter set: the requests must be byte-identical to the run without it,
// each request must extend the previous one's exact prefix (append-only turns),
// and no tool_use/tool_result pair may straddle a segment (#12).
func TestSegmenterObservesBaselineSession(t *testing.T) {
	var plain []llm.CompletionRequest
	nceDrain(t, nceInput(t, &nceRecorder{}), QueryDeps{CallModel: nceScriptedModel(&plain)})

	var got []observed
	seg := &segment.Segmenter{Identity: "scripted", OnSegment: func(s segment.Segmentation, inv segment.Invalidation) {
		got = append(got, observed{s, inv})
	}}
	in := nceInput(t, &nceRecorder{})
	in.Segmenter = seg
	var reqs []llm.CompletionRequest
	nceDrain(t, in, QueryDeps{CallModel: nceScriptedModel(&reqs)})

	if len(reqs) != len(plain) || len(got) != len(reqs) {
		t.Fatalf("requests: %d with segmenter, %d without, %d observed", len(reqs), len(plain), len(got))
	}
	for i := range reqs {
		a, _ := json.Marshal(plain[i])
		b, _ := json.Marshal(reqs[i])
		if string(a) != string(b) {
			t.Fatalf("request %d changed by the segmenter:\n%s\n%s", i, a, b)
		}
	}

	wantFirst := []segment.Kind{
		segment.KindHeader, segment.KindTools,
		segment.KindSystem, segment.KindSystem, segment.KindSystem,
		segment.KindReminder, segment.KindSummary, segment.KindMessage,
	}
	var first []segment.Kind
	for _, s := range got[0].seg.Segments {
		first = append(first, s.Kind)
	}
	if !reflect.DeepEqual(first, wantFirst) {
		t.Fatalf("request 0 kinds = %v, want %v", first, wantFirst)
	}

	for i, o := range got {
		if o.seg.Version != i+1 {
			t.Fatalf("request %d version = %d", i, o.seg.Version)
		}
		if i == 0 {
			if o.inv.Reusable != 0 {
				t.Fatalf("first request reports reuse: %+v", o.inv)
			}
			continue
		}
		prev := got[i-1].seg
		// Each turn appends exactly one tool group (the previous turn's
		// assistant tool_use message plus its results) to an unchanged prefix.
		if o.inv.Reusable != len(prev.Segments) || o.inv.Dropped != 0 || o.inv.Invalidated != 1 {
			t.Fatalf("request %d: %+v, want append of one segment after %d", i, o.inv, len(prev.Segments))
		}
		last := o.seg.Segments[len(o.seg.Segments)-1]
		if last.Kind != segment.KindToolGroup || o.inv.ReusableMessages != len(reqs[i-1].Messages) {
			t.Fatalf("request %d: appended %v, reusable messages %d", i, last, o.inv.ReusableMessages)
		}
		assertNoPairStraddles(t, o.seg, reqs[i].Messages)
	}
	if !reflect.DeepEqual(seg.Last(), got[len(got)-1].seg) {
		t.Fatal("Segmenter.Last is not the final segmentation")
	}
}

// compactOnce compacts before its second Pre call: the history gets a boundary
// marker and a summary, like the built-in AutoCompact.
type compactOnce struct {
	noopCompactor
	calls int
}

func (c *compactOnce) Pre(_ context.Context, msgs []llm.Message, _ int) []llm.Message {
	c.calls++
	if c.calls != 2 {
		return msgs
	}
	return append(msgs, llm.BoundaryMessage(llm.BoundaryMeta{Trigger: "auto"}), llm.UserText("[summary] alpha=1"))
}

type compactOnceView struct{ compactOnce }

func (c *compactOnceView) View(_ context.Context, msgs []llm.Message) []llm.Message {
	return llm.MessagesForAPI(msgs)
}

// Compaction between two requests: the second request starts its message
// segments with the summary, keeps only the reminder of the old prefix, and
// invalidates everything after it. A ContextView gets no summary hint.
func TestSegmenterCompactionMidSession(t *testing.T) {
	for _, tc := range []struct {
		name     string
		comp     Compactor
		wantKind segment.Kind
	}{
		{"default path", &compactOnce{}, segment.KindSummary},
		{"context view", &compactOnceView{}, segment.KindMessage},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got []observed
			seg := &segment.Segmenter{OnSegment: func(s segment.Segmentation, inv segment.Invalidation) {
				got = append(got, observed{s, inv})
			}}
			m := &scriptedModel{turns: [][]llm.StreamEvent{
				toolTurn("c1", "Lookup", `{"key":"alpha"}`),
				textTurn("done"),
			}}
			in := QueryInput{
				System:         []string{"sys"},
				SystemReminder: "<system-reminder>r</system-reminder>",
				Messages:       []llm.Message{llm.UserText("look up alpha")},
				Tools:          nceTools(),
				PermissionMode: permission.ModeBypass,
				WorkingDir:     t.TempDir(),
				Compactor:      tc.comp,
				Segmenter:      seg,
			}
			drain(t, in, QueryDeps{CallModel: m.call})
			if len(got) != 2 {
				t.Fatalf("observed %d requests, want 2", len(got))
			}
			first, second := got[0].seg, got[1].seg
			// header, tools, system, reminder, ...
			const reminder = 3
			if first.Segments[reminder].Kind != segment.KindReminder || second.Segments[reminder].Kind != segment.KindReminder {
				t.Fatalf("reminder not at %d: %v / %v", reminder, first.Segments, second.Segments)
			}
			if k := second.Segments[reminder+1].Kind; k != tc.wantKind {
				t.Fatalf("first post-compaction segment = %s, want %s (%v)", k, tc.wantKind, second.Segments)
			}
			inv := got[1].inv
			if inv.Reusable != reminder+1 || inv.ReusableMessages != 1 || inv.Dropped != len(first.Segments)-(reminder+1) {
				t.Fatalf("invalidation = %+v, want reuse through the reminder only", inv)
			}
		})
	}
}

// The non-streaming path observes the same request.
func TestSegmenterObservesNonStreaming(t *testing.T) {
	seg := &segment.Segmenter{}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("hi")},
		SystemReminder: "<system-reminder>r</system-reminder>",
		NonStreaming:   true,
		Segmenter:      seg,
	}
	sync := func(context.Context, llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
		return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("ok")}}, "end_turn", llm.Usage{}, nil
	}
	drain(t, in, QueryDeps{CallModelSync: sync})
	last := seg.Last()
	if last.Version != 1 {
		t.Fatalf("version = %d, want 1", last.Version)
	}
	n := len(last.Segments)
	if n < 2 || last.Segments[n-2].Kind != segment.KindReminder || last.Segments[n-1].Kind != segment.KindMessage {
		t.Fatalf("segments = %v, want ... reminder, message", last.Segments)
	}
}

func assertNoPairStraddles(t *testing.T, s segment.Segmentation, msgs []llm.Message) {
	t.Helper()
	segOf := map[int]int{}
	for k, g := range s.Segments {
		if g.Kind == segment.KindHeader || g.Kind == segment.KindTools || g.Kind == segment.KindSystem {
			continue
		}
		for i := g.Start; i < g.End; i++ {
			segOf[i] = k
		}
	}
	use := map[string]int{}
	for i, m := range msgs {
		for _, u := range m.ToolUses() {
			use[u.ID] = segOf[i]
		}
	}
	for i, m := range msgs {
		for _, b := range m.Content {
			if b.Type == llm.BlockToolResult && use[b.ToolUseID] != segOf[i] {
				t.Fatalf("tool %s: use in segment %d, result in segment %d", b.ToolUseID, use[b.ToolUseID], segOf[i])
			}
		}
	}
}
