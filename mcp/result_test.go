package mcp

import (
	"context"
	"encoding/json"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/tool"
)

func texts(r tool.Result) []string {
	var out []string
	for _, b := range r.Content {
		out = append(out, b.Text)
	}
	return out
}

func decode(t *testing.T, result string, schema map[string]any) tool.Result {
	t.Helper()
	return decodeToolResult(json.RawMessage(result), schema, &tool.ToolContext{})
}

// MCP blocks become one text block, one per line, in order; empty ones vanish.
func TestResultBlocksAreJoinedInOrder(t *testing.T) {
	r := decode(t, `{"content":[{"type":"text","text":"one"},{"type":"text","text":""},{"type":"text","text":"two"},{"type":"text","text":"three"}],"isError":false}`, nil)
	if got := texts(r); len(got) != 1 || got[0] != "one\ntwo\nthree" || r.IsError {
		t.Fatalf("blocks = %q err=%v", got, r.IsError)
	}
	// Only empty blocks, or none: no block at all (an empty text block is rejected by providers).
	for _, in := range []string{`{"content":[{"type":"text","text":""}]}`, `{"content":[]}`, `{}`} {
		if r := decode(t, in, nil); len(r.Content) != 0 {
			t.Errorf("%s: %q", in, texts(r))
		}
	}
	// A very large number of blocks is still one block (no per-block framing cost).
	var many []string
	for i := 0; i < 5000; i++ {
		many = append(many, `{"type":"text","text":"x"}`)
	}
	if r := decode(t, `{"content":[`+strings.Join(many, ",")+`]}`, nil); len(r.Content) != 1 {
		t.Fatalf("%d blocks for 5000 MCP blocks", len(r.Content))
	}
	// isError is preserved with content.
	if r := decode(t, `{"content":[{"type":"text","text":"boom"}],"isError":true}`, nil); !r.IsError || texts(r)[0] != "boom" {
		t.Fatalf("isError lost: %+v", r)
	}
}

// Non-text content is never an empty success: it is named, with sizes, and the
// payload is not inlined.
func TestResultNonTextIsExplicit(t *testing.T) {
	big := strings.Repeat("A", 100000)
	r := decode(t, `{"content":[
	  {"type":"text","text":"before"},
	  {"type":"image","data":"`+big+`","mimeType":"image/png"},
	  {"type":"audio","data":"QUJD","mimeType":"audio/wav"},
	  {"type":"resource_link","uri":"file:///x.txt","name":"x","mimeType":"text/plain","description":"d"},
	  {"type":"resource","resource":{"uri":"file:///a.md","mimeType":"text/markdown","text":"# hi"}},
	  {"type":"resource","resource":{"uri":"file:///b.bin","mimeType":"application/octet-stream","blob":"QUJDRA=="}},
	  {"type":"hologram","x":1},
	  {"text":"no type"},
	  "not an object"
	]}`, nil)
	if len(r.Content) != 1 {
		t.Fatalf("one block expected, got %d", len(r.Content))
	}
	whole := r.Content[0].Text
	if !strings.HasPrefix(whole, "before\n") {
		t.Fatalf("rendering = %q", whole)
	}
	want := []string{
		"[MCP image content not shown: mimeType=image/png, 100000 base64 bytes]",
		"[MCP audio content not shown: mimeType=audio/wav, 4 base64 bytes]",
		"[MCP resource link: uri=file:///x.txt, name=x, mimeType=text/plain, description=d]",
		"[MCP embedded resource: uri=file:///a.md, mimeType=text/markdown]\n# hi",
		"[MCP embedded resource: uri=file:///b.bin, mimeType=application/octet-stream, binary content not shown: 8 base64 bytes]",
		`[MCP content of unsupported type "hologram" not shown`,
		"[MCP content block 7 has no type",
		"[MCP content block 8 is not an object",
	}
	pos := 0
	for i, w := range want {
		at := strings.Index(whole[pos:], w)
		if at < 0 {
			t.Fatalf("marker %d %q missing (or out of order) in %q", i, w, whole[pos:])
		}
		pos += at + len(w)
	}
	if strings.Contains(whole, big[:50]) {
		t.Fatal("a base64 payload was inlined")
	}
	if r.IsError {
		t.Error("explicit markers are not an error")
	}
	// A result with only a non-text block is not empty.
	if r := decode(t, `{"content":[{"type":"image","data":"QQ==","mimeType":"image/png"}]}`, nil); len(r.Content) != 1 || r.Flatten() == "" {
		t.Fatalf("a non-text-only result must not look empty: %+v", r)
	}
}

func TestResultShapeErrors(t *testing.T) {
	for name, tc := range map[string]struct{ in, want string }{
		"not an object":       {`"x"`, "bad MCP response"},
		"content not array":   {`{"content":"text"}`, "content must be an array"},
		"future result type":  {`{"resultType":"input_required","inputRequests":{}}`, `resultType "input_required"`},
		"unknown result type": {`{"resultType":"stream","content":[]}`, `resultType "stream"`},
	} {
		r := decode(t, tc.in, nil)
		if !r.IsError || !strings.Contains(r.Flatten(), tc.want) {
			t.Errorf("%s: %+v", name, r)
		}
	}
	// "complete" and an absent resultType are fine; empty content is legitimate.
	for _, in := range []string{`{"resultType":"complete","content":[]}`, `{"content":[]}`, `{}`} {
		if r := decode(t, in, nil); r.IsError || len(r.Content) != 0 {
			t.Errorf("%s: %+v", in, r)
		}
	}
}

func TestResultStructuredContent(t *testing.T) {
	schema := map[string]any{"type": "object", "required": []any{"n"}, "properties": map[string]any{"n": map[string]any{"type": "integer"}}}
	// Structured only: shown losslessly as one text block.
	r := decode(t, `{"structuredContent":{"n":3,"s":"x"}}`, schema)
	if r.IsError || len(r.Content) != 1 || r.Content[0].Text != `structuredContent: {"n":3,"s":"x"}` {
		t.Fatalf("structured-only: %+v", r)
	}
	// A text block that already carries the same JSON (key order aside) is not duplicated.
	r = decode(t, `{"content":[{"type":"text","text":"{\"s\":\"x\",\"n\":3}"}],"structuredContent":{"n":3,"s":"x"}}`, schema)
	if len(r.Content) != 1 || strings.Contains(r.Flatten(), "structuredContent:") {
		t.Fatalf("duplicate not suppressed: %q", texts(r))
	}
	// Different text: both are kept.
	r = decode(t, `{"content":[{"type":"text","text":"done"}],"structuredContent":{"n":3}}`, schema)
	if got := texts(r); len(got) != 1 || got[0] != "done\nstructuredContent: {\"n\":3}" {
		t.Fatalf("both expected: %q", got)
	}
	// Mismatch against the declared schema is an error naming the reason.
	for name, in := range map[string]string{
		"missing required": `{"structuredContent":{"s":"x"}}`,
		"wrong type":       `{"structuredContent":{"n":"three"}}`,
		"not an object":    `{"structuredContent":[1]}`,
	} {
		if r := decode(t, in, schema); !r.IsError || !strings.Contains(r.Flatten(), "does not match the tool's outputSchema") {
			t.Errorf("%s: %+v", name, r)
		}
	}
	// Without a declared schema nothing is validated; an error result is not validated either.
	if r := decode(t, `{"structuredContent":{"n":"three"}}`, nil); r.IsError {
		t.Errorf("no schema, no validation: %+v", r)
	}
	if r := decode(t, `{"isError":true,"content":[{"type":"text","text":"failed"}],"structuredContent":{"n":"three"}}`, schema); !r.IsError || !strings.Contains(r.Flatten(), "failed") {
		t.Errorf("an error result keeps its text: %+v", r)
	}
	// An external $ref is refused, not treated as permissive; a local one is not external.
	ext := map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"$ref": "https://example.com/s.json"}}}
	if r := decode(t, `{"structuredContent":{"a":1}}`, ext); !r.IsError || !strings.Contains(r.Flatten(), "does not resolve") {
		t.Errorf("external $ref: %+v", r)
	}
	loc := map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"$ref": "#/$defs/x"}}}
	if r := decode(t, `{"structuredContent":{"a":1}}`, loc); r.IsError {
		t.Errorf("local $ref: %+v", r)
	}
	// Validation is bounded.
	big := `{"structuredContent":{"n":1,"pad":"` + strings.Repeat("x", maxStructuredBytes) + `"}}`
	if r := decode(t, big, schema); !r.IsError || !strings.Contains(r.Flatten(), "validation limit") {
		t.Errorf("oversized structuredContent: %.200s", r.Flatten())
	}
}

// Output is bounded like any tool output: past the cap the rendering is saved
// and the result points at the file.
func TestResultOutputIsCaptured(t *testing.T) {
	dir := t.TempDir()
	tc := &tool.ToolContext{OutputDir: dir, MaxOutputChars: 200}
	var blocks []string
	for i := 0; i < 10; i++ {
		blocks = append(blocks, `{"type":"text","text":"`+strings.Repeat("z", 100)+`"}`)
	}
	r := decodeToolResult(json.RawMessage(`{"content":[`+strings.Join(blocks, ",")+`]}`), nil, tc)
	if len(r.Content) != 1 || !strings.Contains(r.Content[0].Text, "<persisted-output>") {
		t.Fatalf("expected one captured block: %q", texts(r))
	}
	if files, _ := os.ReadDir(dir); len(files) != 1 {
		t.Fatalf("spill files: %d", len(files))
	}
	// Under the cap nothing is saved.
	r = decodeToolResult(json.RawMessage(`{"content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}`), nil, tc)
	if len(r.Content) != 1 || r.Content[0].Text != "a\nb" {
		t.Fatalf("under the cap: %q", texts(r))
	}
}

func TestOutboundArguments(t *testing.T) {
	for in, want := range map[string]string{
		``:     `{}`,
		`  `:   `{}`,
		`null`: `{}`,
		`{}`:   `{}`,
		"{\n \"a\": 12345678901234567890,\n \"b\": [1, 2]\n}": `{"a":12345678901234567890,"b":[1,2]}`,
	} {
		got, err := outboundArguments(json.RawMessage(in))
		if err != nil || string(got) != want {
			t.Errorf("%q -> %q, %v; want %q", in, got, err, want)
		}
	}
	for in, why := range map[string]string{
		`{`: "not valid JSON", `{"a":}`: "not valid JSON", `{"a":1} {"b":2}`: "not valid JSON", `{"a":1}x`: "not valid JSON",
		`[1]`: "must be a JSON object, got an array", `"x"`: "got a string", `7`: "got a number", `true`: "got a boolean",
		`{"a":"` + strings.Repeat("x", maxArgumentBytes) + `"}`: "byte limit",
	} {
		got, err := outboundArguments(json.RawMessage(in))
		if err == nil {
			t.Errorf("%.40q was accepted as %.40q", in, got)
		} else if !strings.Contains(err.Error(), why) {
			t.Errorf("%.40q: %v should say %q", in, err, why)
		}
	}
}

// Through a real client: invalid arguments never reach the server, valid ones do,
// and the answer is decoded.
func TestToolCallEndToEnd(t *testing.T) {
	c, p, err := startClient(t, toolsInit, true)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	go func() {
		req := p.read() // tools/list
		p.send(`{"jsonrpc":"2.0","id":` + jsonNum(req["id"]) + `,"result":{"tools":[{"name":"t","inputSchema":{"type":"object","required":["q"],"properties":{"q":{"type":"string"}}},"outputSchema":{"type":"object","required":["n"],"properties":{"n":{"type":"integer"}}}}]}}`)
	}()
	ts, err := c.Tools(ctx)
	if err != nil || len(ts) != 1 {
		t.Fatalf("%v %v", ts, err)
	}
	call := func(in string) tool.Result {
		r, err := ts[0].Call(ctx, json.RawMessage(in), &tool.ToolContext{})
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	// Refused locally: not JSON, not an object, schema mismatch, missing required.
	for _, in := range []string{`{`, `[1]`, `"x"`, `{"q":5}`, `{}`} {
		if r := call(in); !r.IsError || !strings.Contains(r.Flatten(), "invalid arguments") {
			t.Errorf("%s: %+v", in, r)
		}
	}
	// Nothing was written for any of those: the next frame is the valid call.
	type got struct {
		args string
		err  error
	}
	seen := make(chan got, 1)
	go func() {
		req := p.read()
		params, _ := req["params"].(map[string]any)
		b, _ := json.Marshal(params["arguments"])
		seen <- got{string(b), nil}
		p.send(`{"jsonrpc":"2.0","id":` + jsonNum(req["id"]) + `,"result":{"structuredContent":{"n":4}}}`)
	}()
	r := call(`{"q":"hello"}`)
	select {
	case g := <-seen:
		if g.args != `{"q":"hello"}` {
			t.Errorf("the server received %s, expected only the valid call", g.args)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("the valid call never reached the server (an earlier invalid call may have been sent instead)")
	}
	if r.IsError || r.Flatten() != `structuredContent: {"n":4}` {
		t.Errorf("decoded result: %+v", r)
	}
	// A structured result that violates the declared outputSchema fails.
	go func() {
		req := p.read()
		p.send(`{"jsonrpc":"2.0","id":` + jsonNum(req["id"]) + `,"result":{"structuredContent":{"n":"x"}}}`)
	}()
	if r := call(`{"q":"hello"}`); !r.IsError || !strings.Contains(r.Flatten(), "outputSchema") {
		t.Errorf("schema violation: %+v", r)
	}
}
