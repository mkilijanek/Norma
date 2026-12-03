package mcp

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/tool"
)

// maxArgumentBytes bounds what one tools/call sends. A larger argument is
// refused before transmission.
const maxArgumentBytes = 4 << 20

// maxStructuredBytes bounds the structuredContent that is validated against an
// outputSchema; a larger one is reported as not validated rather than walked.
const maxStructuredBytes = 1 << 20

// outboundArguments turns the model's input into the "arguments" of tools/call.
// MCP arguments are a JSON object: invalid JSON, a non-object, or an oversized
// input is refused here, before anything is written to the server. An empty or
// null input means "no arguments". The bytes are passed on unchanged apart from
// compaction, so large integers survive exactly.
func outboundArguments(in json.RawMessage) (json.RawMessage, error) {
	t := bytes.TrimSpace(in)
	if len(t) == 0 || string(t) == "null" {
		return json.RawMessage("{}"), nil
	}
	if len(t) > maxArgumentBytes {
		return nil, fmt.Errorf("arguments are %d bytes, over the %d byte limit", len(t), maxArgumentBytes)
	}
	var v any
	if err := json.Unmarshal(t, &v); err != nil {
		return nil, fmt.Errorf("arguments are not valid JSON: %w", err)
	}
	if _, ok := v.(map[string]any); !ok {
		return nil, fmt.Errorf("arguments must be a JSON object, got %s", jsonKind(v))
	}
	var buf bytes.Buffer
	if err := json.Compact(&buf, t); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func jsonKind(v any) string {
	switch v.(type) {
	case []any:
		return "an array"
	case string:
		return "a string"
	case float64:
		return "a number"
	case bool:
		return "a boolean"
	}
	return "a non-object value"
}

// toolCallResult is the decoded result of tools/call.
type toolCallResult struct {
	ResultType        string          `json:"resultType"`
	Content           json.RawMessage `json:"content"`
	IsError           bool            `json:"isError"`
	StructuredContent json.RawMessage `json:"structuredContent"`
}

// mcpBlock is one entry of a result's content array. Fields of other block types
// are simply absent.
type mcpBlock struct {
	Type        string `json:"type"`
	Text        string `json:"text"`
	Data        string `json:"data"`
	MimeType    string `json:"mimeType"`
	URI         string `json:"uri"`
	Name        string `json:"name"`
	Description string `json:"description"`
	Resource    *struct {
		URI      string  `json:"uri"`
		MimeType string  `json:"mimeType"`
		Text     *string `json:"text"`
		Blob     string  `json:"blob"`
	} `json:"resource"`
}

// decodeToolResult turns a tools/call result into a tool.Result.
//
// The content blocks are rendered in order and joined, one per line, into a single
// text block (see joinedBlock for why). llm has no image or audio block, so those are never inlined:
// they become an explicit marker naming the type, the MIME type and the size.
// Resource links and embedded resources are rendered with their uri; an embedded
// text resource carries its text. A block of an unknown type becomes a marker
// too, never silently nothing.
//
// structuredContent (revisions that define it) is rendered losslessly as one
// text block "structuredContent: <json>" unless a text block already carries the
// same JSON, which servers are asked to provide. When the tool declared an
// outputSchema the value is validated against it (a bounded subset: see
// tool.ValidateInput) and a mismatch is an error result.
//
// A resultType other than "complete" (or absent) is refused: this client does
// not implement intermediate results. isError is preserved. The text is bounded
// like any tool output: past the cap it is saved through tool.Capture.
func decodeToolResult(raw json.RawMessage, outputSchema map[string]any, tc *tool.ToolContext) tool.Result {
	var res toolCallResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return tool.Errorf("Error: bad MCP response: " + err.Error())
	}
	if res.ResultType == "input_required" {
		// A multi-round-trip result: the server wants input this client cannot
		// supply (it advertises no input capability), so the call is not retried.
		return tool.Errorf("Error: the MCP server asked for further input (resultType \"input_required\"), which this client cannot provide")
	}
	if res.ResultType != "" && res.ResultType != "complete" {
		return tool.Errorf(fmt.Sprintf("Error: the MCP server answered with resultType %q, which this client does not support", truncate(res.ResultType, 60)))
	}
	var segments []string
	if len(res.Content) > 0 && string(res.Content) != "null" {
		var blocks []json.RawMessage
		if err := json.Unmarshal(res.Content, &blocks); err != nil {
			return tool.Errorf("Error: bad MCP response: content must be an array")
		}
		for i, b := range blocks {
			segments = append(segments, renderBlock(i, b))
		}
	}
	isErr := res.IsError
	if sc := bytes.TrimSpace(res.StructuredContent); len(sc) > 0 && string(sc) != "null" {
		if outputSchema != nil && !isErr {
			if msg := validateStructured(outputSchema, sc); msg != "" {
				return tool.Errorf("Error: " + msg)
			}
		}
		if !textCarries(segments, sc) {
			var buf bytes.Buffer
			if json.Compact(&buf, sc) != nil {
				buf.Reset()
				buf.Write(sc)
			}
			segments = append(segments, "structuredContent: "+buf.String())
		}
	}
	return tool.Result{Content: joinedBlock(tc, segments), IsError: isErr}
}

// joinedBlock renders the segments as ONE text block, one segment per line group
// (separated by a newline; empty segments are dropped), bounded like any tool
// output. One block, not one per MCP block: the harness frames and caps every text
// block separately (many small blocks would each pay for a frame and overshoot the
// cap), the OpenAI adapter concatenates blocks with no separator, and an empty
// text block is rejected by Anthropic. The boundary between MCP blocks therefore
// survives as a newline, and markers name every non-text block.
func joinedBlock(tc *tool.ToolContext, segments []string) []llm.ContentBlock {
	kept := segments[:0:0]
	for _, s := range segments {
		if s != "" {
			kept = append(kept, s)
		}
	}
	if len(kept) == 0 {
		return nil
	}
	return []llm.ContentBlock{llm.TextBlock(tool.Capture(tc, strings.Join(kept, "\n")))}
}

func renderBlock(i int, raw json.RawMessage) string {
	var b mcpBlock
	if err := json.Unmarshal(raw, &b); err != nil {
		return fmt.Sprintf("[MCP content block %d is not an object (%d bytes); not shown]", i, len(raw))
	}
	switch b.Type {
	case "text":
		return b.Text
	case "image", "audio":
		return fmt.Sprintf("[MCP %s content not shown: mimeType=%s, %d base64 bytes]", b.Type, truncate(b.MimeType, 100), len(b.Data))
	case "resource_link":
		s := "[MCP resource link: uri=" + truncate(b.URI, 500)
		if b.Name != "" {
			s += ", name=" + truncate(b.Name, 200)
		}
		if b.MimeType != "" {
			s += ", mimeType=" + truncate(b.MimeType, 100)
		}
		if b.Description != "" {
			s += ", description=" + truncate(b.Description, 500)
		}
		return s + "]"
	case "resource":
		if b.Resource == nil {
			return "[MCP embedded resource without a resource object; not shown]"
		}
		head := "[MCP embedded resource: uri=" + truncate(b.Resource.URI, 500)
		if b.Resource.MimeType != "" {
			head += ", mimeType=" + truncate(b.Resource.MimeType, 100)
		}
		if b.Resource.Text != nil {
			return head + "]\n" + *b.Resource.Text
		}
		return fmt.Sprintf("%s, binary content not shown: %d base64 bytes]", head, len(b.Resource.Blob))
	case "":
		return fmt.Sprintf("[MCP content block %d has no type (%d bytes); not shown]", i, len(raw))
	}
	return fmt.Sprintf("[MCP content of unsupported type %q not shown (%d bytes)]", truncate(b.Type, 60), len(raw))
}

// textCarries reports whether a text segment already is the structured value.
func textCarries(segments []string, structured json.RawMessage) bool {
	var want any
	if json.Unmarshal(structured, &want) != nil {
		return false
	}
	for _, s := range segments {
		var got any
		if json.Unmarshal([]byte(s), &got) == nil && jsonEqual(got, want) {
			return true
		}
	}
	return false
}

func jsonEqual(a, b any) bool {
	x, err1 := json.Marshal(a)
	y, err2 := json.Marshal(b)
	return err1 == nil && err2 == nil && bytes.Equal(x, y)
}

// validateStructured checks structuredContent against an outputSchema and returns
// the reason it does not conform, or "". Validation is bounded and a subset of
// JSON Schema (type, required, property types, array items); a schema with an
// external $ref is refused rather than treated as permissive.
func validateStructured(schema map[string]any, sc json.RawMessage) string {
	if ref := externalRef(schema, 0); ref != "" {
		return fmt.Sprintf("the tool's outputSchema refers to %q, which this client does not resolve; structured output not accepted", truncate(ref, 100))
	}
	if len(sc) > maxStructuredBytes {
		return fmt.Sprintf("structuredContent is %d bytes, over the %d byte validation limit", len(sc), maxStructuredBytes)
	}
	if err := tool.ValidateInput(schema, sc); err != nil {
		return "structuredContent does not match the tool's outputSchema: " + err.Error()
	}
	return ""
}

// externalRef returns a $ref that is not a same-document reference ("#..."),
// searching the schema to a bounded depth.
func externalRef(v any, depth int) string {
	if depth > 32 {
		return ""
	}
	switch t := v.(type) {
	case map[string]any:
		if r, ok := t["$ref"].(string); ok && !strings.HasPrefix(r, "#") {
			return r
		}
		for _, c := range t {
			if r := externalRef(c, depth+1); r != "" {
				return r
			}
		}
	case []any:
		for _, c := range t {
			if r := externalRef(c, depth+1); r != "" {
				return r
			}
		}
	}
	return ""
}
