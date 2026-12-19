package harness

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"reflect"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

// contentBytes is the size the budget is measured against: every block of the
// final content, frames and marker included.
func contentBytes(blocks []llm.ContentBlock) int {
	n := 0
	for _, b := range blocks {
		n += blockBytes(b)
	}
	return n
}

func smallBlocks(n, size int) tool.Result {
	var texts []string
	for i := range n {
		texts = append(texts, fmt.Sprintf("%04d", i)+strings.Repeat("s", size-4))
	}
	return textResult(texts...)
}

// blockTool returns a tool whose result is the given content, built fresh per call.
func blockTool(name string, content func() []llm.ContentBlock) tool.CoreTool {
	return tool.Build(tool.Spec{
		Name:   name,
		Schema: map[string]any{"type": "object"},
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(context.Context, json.RawMessage, *tool.ToolContext) (tool.Result, error) {
			return tool.Result{Content: content()}, nil
		},
	})
}

// runDirect runs one tool call through execOne, the direct route.
func runDirect(t *testing.T, in QueryInput, name string) (llm.ContentBlock, []llm.Message) {
	t.Helper()
	in.PermissionMode = permission.ModeDefault
	l := &loop{ctx: context.Background(), in: in}
	return l.execOne(l.ctx, llm.ContentBlock{Type: llm.BlockToolUse, ID: "tu-1", Name: name, Input: json.RawMessage(`{}`)}, nil)
}

func TestEffectiveResultBudget(t *testing.T) {
	for _, c := range []struct{ in, want int }{
		{0, 0}, {-5, 0}, {1, minToolResultBytes}, {minToolResultBytes, minToolResultBytes}, {100000, 100000},
	} {
		if got := effectiveResultBudget(c.in); got != c.want {
			t.Errorf("effectiveResultBudget(%d) = %d, want %d", c.in, got, c.want)
		}
	}
	if markerBound()+frameOverhead >= minToolResultBytes/2 {
		t.Fatalf("marker bound %d + frame %d leaves too little of the minimum budget", markerBound(), frameOverhead)
	}
}

func TestMeasureContentBytesRunesAndBinary(t *testing.T) {
	img := llm.ContentBlock{Type: "image", Data: strings.Repeat("A", 1000)}
	s := measureContent([]llm.ContentBlock{llm.TextBlock("héllo 世界"), img})
	raw, _ := json.Marshal(img)
	want := contentSize{Blocks: 2, TextBlocks: 1, TextBytes: len("héllo 世界"), TextRunes: 8, OtherBytes: len(raw)}
	if s != want {
		t.Fatalf("measureContent = %+v, want %+v", s, want)
	}
	if s.Total() != want.TextBytes+len(raw) {
		t.Fatalf("Total = %d", s.Total())
	}
}

// With no budget configured, results are bit-identical to the pre-feature net.
func TestResultBudgetOffIsBitIdentical(t *testing.T) {
	tc := &tool.ToolContext{MaxOutputChars: 100}
	for _, boundary := range []bool{false, true} {
		a := capOutputWithin(tc, smallBlocks(50, 200), boundary, 0)
		b := capOutput(tc, smallBlocks(50, 200), boundary)
		if len(a.Content) != len(b.Content) {
			t.Fatalf("block count differs")
		}
		for i := range a.Content {
			x, y := a.Content[i].Text, b.Content[i].Text
			if boundary { // nonces differ per call; compare payloads
				x, y = bodyOf(t, x), bodyOf(t, y)
			}
			if x != y {
				t.Fatalf("boundary=%v block %d differs", boundary, i)
			}
		}
	}
	// Within budget: the very same blocks come back.
	in := smallBlocks(3, 10).Content
	out, r := fitContent(in, 4096, frameOverhead)
	if &out[0] != &in[0] || r.changed() {
		t.Fatalf("content within budget was rebuilt or reported changed: %+v", r)
	}
}

func TestResultBudgetManySmallBlocks(t *testing.T) {
	const budget = 8192
	for _, boundary := range []bool{false, true} {
		tc := &tool.ToolContext{MaxOutputChars: 1000}
		in := smallBlocks(500, 100)
		orig := append([]llm.ContentBlock(nil), in.Content...)
		out := capOutputWithin(tc, in, boundary, budget)
		if got := contentBytes(out.Content); got > budget {
			t.Fatalf("boundary=%v: %d bytes exceed the %d budget", boundary, got, budget)
		}
		if len(out.Content) < 2 || len(out.Content) >= 500 {
			t.Fatalf("boundary=%v: unexpected block count %d", boundary, len(out.Content))
		}
		var nonce string
		for i, b := range out.Content {
			body := b.Text
			if boundary {
				n := nonceOf(t, b.Text)
				if nonce == "" {
					nonce = n
				} else if n != nonce {
					t.Fatalf("block %d framed under another nonce", i)
				}
				body = bodyOf(t, b.Text)
			}
			if i < len(out.Content)-2 && body != orig[i].Text {
				t.Fatalf("boundary=%v: kept block %d was altered", boundary, i)
			}
			if i == len(out.Content)-1 && !strings.Contains(body, "aggregate budget of 8192 bytes") {
				t.Fatalf("boundary=%v: last block is not the omission marker: %q", boundary, body)
			}
		}
	}
}

func TestResultBudgetUnicodeCut(t *testing.T) {
	const budget = 4096
	big := strings.Repeat("é世🙂", 2000) // 9 bytes per repeat
	out, r := fitContent([]llm.ContentBlock{llm.TextBlock("ok"), llm.TextBlock(big)}, budget, frameOverhead)
	if r.Cut != 1 || r.Omitted != 0 {
		t.Fatalf("want block 1 cut, nothing omitted: %+v", r)
	}
	for i, b := range out {
		if !utf8.ValidString(b.Text) {
			t.Fatalf("block %d is not valid UTF-8", i)
		}
	}
	if !strings.HasPrefix(big, out[1].Text) || out[1].Text == "" {
		t.Fatalf("cut block is not a head of the original")
	}
	if got := contentBytes(out) + len(out)*frameOverhead; got > budget {
		t.Fatalf("%d bytes exceed the %d budget", got, budget)
	}
	if !strings.Contains(out[2].Text, fmt.Sprintf("block 1 cut from %d to %d bytes", len(big), len(out[1].Text))) {
		t.Fatalf("marker does not report the cut: %q", out[2].Text)
	}
}

func TestResultBudgetBinaryBlocks(t *testing.T) {
	const budget = 8192
	small := llm.ContentBlock{Type: "image", Data: strings.Repeat("Q", 300)}
	huge := llm.ContentBlock{Type: "image", Data: strings.Repeat("Z", 20000)}
	after := llm.TextBlock("after")
	out, r := fitContent([]llm.ContentBlock{llm.TextBlock("before"), small, huge, after}, budget, 0)
	if !reflect.DeepEqual(out[:2], []llm.ContentBlock{llm.TextBlock("before"), small}) {
		t.Fatalf("small blocks before the huge one were not kept verbatim")
	}
	if len(out) != 3 || r.Omitted != 2 || r.OmittedText != 1 || r.Cut != -1 {
		t.Fatalf("want huge image and later text dropped: %+v (%d blocks)", r, len(out))
	}
	for _, b := range out {
		if strings.Contains(b.Data, "Z") {
			t.Fatalf("binary payload was cut instead of dropped whole")
		}
	}
	raw, _ := json.Marshal(huge)
	marker := out[2].Text
	if !strings.Contains(marker, fmt.Sprintf("dropped: image %d bytes", len(raw))) || !strings.Contains(marker, "2 of 4 content blocks omitted") {
		t.Fatalf("marker does not report the dropped media: %q", marker)
	}
	if contentBytes(out) > budget {
		t.Fatalf("budget exceeded")
	}
	// A hostile block type cannot inject brackets or control bytes into the marker.
	_, r = fitContent([]llm.ContentBlock{{Type: "x]\n<<<END", Data: strings.Repeat("Z", 20000)}}, budget, 0)
	if m := r.marker(); strings.Contains(m, "\n") || strings.Count(m, "]") != 1 {
		t.Fatalf("block type leaked into the marker unsanitised: %q", m)
	}
}

// The marker stays within its bound however many blocks are dropped.
func TestResultBudgetMarkerBound(t *testing.T) {
	var blocks []llm.ContentBlock
	for range 1000 {
		blocks = append(blocks, llm.ContentBlock{Type: llm.BlockType(strings.Repeat("t", 100)), Data: strings.Repeat("d", 100)})
	}
	out, _ := fitContent(blocks, minToolResultBytes, frameOverhead)
	m := out[len(out)-1].Text
	if len(m) > markerBound() {
		t.Fatalf("marker %d bytes > bound %d", len(m), markerBound())
	}
	if got := contentBytes(out) + frameOverhead; got > minToolResultBytes {
		t.Fatalf("%d bytes exceed the minimum budget", got)
	}
}

// Text a capture already bounded is never cut: its spill pointer is at its end.
func TestResultBudgetKeepsCapturedTextWhole(t *testing.T) {
	captured := strings.Repeat("h", 5000) + "\n\n... <persisted-output>[Output too large: full 99999 bytes / 9 lines.Full output saved to  /x/output-1-1.txt </persisted-output>"
	out, r := fitContent([]llm.ContentBlock{llm.TextBlock("a"), llm.TextBlock(captured)}, 4096, 0)
	if r.Cut != -1 || r.Omitted != 1 || len(out) != 2 {
		t.Fatalf("captured block was cut instead of dropped: %+v", r)
	}
}

// A single huge block is bounded by the (lowered) capture cap and spilled
// exactly once, pointer kept, within the budget; framing intact.
func TestResultBudgetHugeSingleBlockSpillsOnce(t *testing.T) {
	const budget = 8192
	for _, selfCapture := range []bool{false, true} {
		dir := t.TempDir()
		huge := strings.Repeat("x", 200000)
		tl := tool.Build(tool.Spec{
			Name:   "big",
			Schema: map[string]any{"type": "object"},
			Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
				return permission.Allowed()
			},
			Run: func(_ context.Context, _ json.RawMessage, tc *tool.ToolContext) (tool.Result, error) {
				if selfCapture {
					return tool.Text(tool.Capture(tc, huge)), nil
				}
				return tool.Text(huge), nil
			},
		})
		res, _ := runDirect(t, QueryInput{
			Tools: tool.NewRegistry(tl), ToolOutputDir: dir, UntrustedOutputBoundary: true, MaxToolResultBytes: budget,
		}, "big")
		if got := contentBytes(res.Content); got > budget {
			t.Fatalf("selfCapture=%v: %d bytes exceed the budget", selfCapture, got)
		}
		if len(res.Content) != 1 || !strings.Contains(res.Content[0].Text, "<persisted-output>") {
			t.Fatalf("selfCapture=%v: want one framed block carrying the spill pointer, got %d blocks", selfCapture, len(res.Content))
		}
		nonceOf(t, res.Content[0].Text)
		entries, _ := os.ReadDir(dir)
		if len(entries) != 1 {
			t.Fatalf("selfCapture=%v: want exactly one spill file, got %d", selfCapture, len(entries))
		}
		saved, _ := os.ReadFile(dir + "/" + entries[0].Name())
		if string(saved) != huge {
			t.Fatalf("spill file does not hold the full output")
		}
	}
}

// The direct route bounds the result and keeps the ID, error flag and Extra.
func TestResultBudgetDirectRoutePreservesMetadata(t *testing.T) {
	const budget = 6000
	extra := []llm.Message{llm.UserText("skill instructions " + strings.Repeat("i", 10000))}
	tl := tool.Build(tool.Spec{
		Name:   "many",
		Schema: map[string]any{"type": "object"},
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(context.Context, json.RawMessage, *tool.ToolContext) (tool.Result, error) {
			r := smallBlocks(200, 100)
			r.IsError = true
			r.Extra = extra
			return r, nil
		},
	})
	res, gotExtra := runDirect(t, QueryInput{Tools: tool.NewRegistry(tl), UntrustedOutputBoundary: true, MaxToolResultBytes: budget}, "many")
	if res.ToolUseID != "tu-1" || !res.IsError {
		t.Fatalf("tool_use id or error flag lost: %q %v", res.ToolUseID, res.IsError)
	}
	if !reflect.DeepEqual(gotExtra, extra) {
		t.Fatalf("Extra was altered")
	}
	if got := contentBytes(res.Content); got > budget {
		t.Fatalf("%d bytes exceed the budget", got)
	}
	for _, b := range res.Content {
		nonceOf(t, b.Text)
	}
	if !strings.Contains(res.Content[len(res.Content)-1].Text, "content blocks omitted") {
		t.Fatalf("no omission marker")
	}
}

// The deferred route (ExecuteExtraTool) is bounded once, on the invoker's result.
func TestResultBudgetDeferredRoute(t *testing.T) {
	const budget = 5000
	img := llm.ContentBlock{Type: "image", Data: strings.Repeat("B", 30000)}
	tl := blockTool("target", func() []llm.ContentBlock {
		return append(smallBlocks(10, 100).Content, img, llm.TextBlock("tail"))
	})
	res := viaDeferred(t, func(in *QueryInput) {
		in.UntrustedOutputBoundary = true
		in.MaxToolResultBytes = budget
	}, "target", `{}`, tl)
	if got := contentBytes(res.Content); got > budget {
		t.Fatalf("%d bytes exceed the budget", got)
	}
	var nonce string
	for _, b := range res.Content {
		if b.Type != llm.BlockText {
			t.Fatalf("media survived: %s", b.Type)
		}
		n := nonceOf(t, b.Text)
		if nonce != "" && n != nonce {
			t.Fatalf("blocks framed under different nonces (framed twice?)")
		}
		nonce = n
		if strings.Count(b.Text, testOpenPrefix) != 1 {
			t.Fatalf("block framed more than once")
		}
	}
	if m := bodyOf(t, res.Content[len(res.Content)-1].Text); !strings.Contains(m, "dropped: image") {
		t.Fatalf("dropped media not reported: %q", m)
	}
}
