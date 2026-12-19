package harness

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

// BatchReadToolsName is the name of the opt-in batch tool built by
// NewBatchReadTools.
const BatchReadToolsName = "BatchReadTools"

// Bounds of a batch. A host may lower them through BatchReadToolsOptions, not
// raise them past the hard limits.
const (
	defaultBatchCalls        = 8
	maxBatchCalls            = 32
	defaultBatchResultBytes  = 16384
	minBatchResultBytes      = 1024
	defaultBatchPreviewBytes = 4096
	maxBatchFields           = 16
	maxBatchFieldBytes       = 128
	maxBatchIDBytes          = 64
	maxBatchNameBytes        = 128
	// batchHeaderReserve is held back from the result budget for the summary
	// object and the JSON punctuation around the entries.
	batchHeaderReserve = 256
	// batchEntryMin is the smallest remaining budget a call still runs with:
	// below it there is no room for the call's own entry, so it and every later
	// call are skipped rather than run with no visible result.
	batchEntryMin = 512
	// batchEntrySlack is held back from a call's output limit for the fields
	// a run adds to its entry (status, projection, notes, missing fields).
	batchEntrySlack = 256
)

// BatchReadToolsOptions configures the batch tool. The zero value calls
// nothing: every call is refused until Tools names the tools a batch may use.
type BatchReadToolsOptions struct {
	// Tools is the allowlist of tool names a batch may call. A call to any other
	// name is refused without running. Every call must also be read-only for its
	// actual input, so a name listed here is necessary, not sufficient. List only
	// tools without side effects: read-only tools that reach the network (for
	// example WebSearch) report read-only and are refused only by leaving them
	// out of this list.
	Tools []string
	// Deferred and Unlock mirror ExecuteExtraTool: a deferred tool (a name in
	// Deferred) may be called only while it is in Unlock. A nil Unlock leaves
	// deferred tools ungated, as for NewExecuteExtraTool.
	Deferred []string
	Unlock   *tool.UnlockSet
	// MaxCalls caps the number of calls in one batch: <= 0 means 8, and values
	// above 32 are lowered to 32. A batch over the cap is refused whole.
	MaxCalls int
	// MaxResultBytes caps the whole batch result in bytes: <= 0 means 16384,
	// values below 1024 are raised to 1024. It is further lowered to the
	// harness's per-result output cap, so the batch result is never truncated
	// afterwards into invalid JSON.
	MaxResultBytes int
	// MaxPreviewBytes caps the output shown for one call: <= 0 means 4096. A
	// call may ask for less with max_bytes.
	MaxPreviewBytes int
}

// batchDispatchKey carries the read-only dispatcher from execOne to the batch
// tool. It is unexported, so no other caller can hand the batch tool a
// dispatcher, and the batch tool fails closed without one.
type batchDispatchKey struct{}

// errBatchRefused marks a call the read-only dispatcher refused before running
// it: a policy denial, a hook block, invalid input, or an input that is not
// read-only.
var errBatchRefused = errors.New("refused")

// batchDispatch runs one batched call. limit is the most output bytes the
// batch will show for it; the call's output is captured to fit it.
type batchDispatch func(ctx context.Context, name string, input json.RawMessage, limit int) (tool.Result, error)

// NewBatchReadTools builds the opt-in batch tool. It is not part of any default
// tool set: a host registers it to enable batching.
//
// One call runs a fixed list of read-only tool calls, in order, and returns one
// JSON result with an entry per call. It is not a script runtime: there are no
// loops, conditions, variables or references between calls, and the list is
// bounded by MaxCalls. Each call goes through the same pipeline as a direct
// call (schema validation, permission decision, pre/post hooks) under the
// target's own name, and is refused unless the target is in Tools, is unlocked
// when deferred, and is read-only for its input both before and after any
// rewrite by approval or a hook. ExecuteExtraTool and the batch tool itself
// cannot be batched. Calls are not retried, and a cancelled context stops the
// batch before the next call.
//
// Each entry keeps the call's index, id, tool, route (direct or deferred),
// status (ok, error, denied, rejected, cancelled, skipped) and how much output
// was shown. Output is projected deterministically: with fields, the call's
// text output is parsed as a JSON object and only those top-level keys are
// kept, in the order asked (missing keys are listed); otherwise, or when the
// output is not a JSON object or the call failed, a head of at most max_bytes
// is shown, cut on a rune boundary. Non-text blocks and extra messages of a
// call are never shown; the entry says what was omitted. Tool output is a
// JSON string value in the entry, so it cannot forge entry fields, and the
// whole result is capped and framed by the harness like any other result.
//
// The batch result is an error only when no call succeeded.
func NewBatchReadTools(opts BatchReadToolsOptions) tool.CoreTool {
	allowed := make(map[string]bool, len(opts.Tools))
	for _, n := range opts.Tools {
		allowed[n] = true
	}
	deferred := make(map[string]bool, len(opts.Deferred))
	for _, n := range opts.Deferred {
		deferred[n] = true
	}
	maxCalls := opts.MaxCalls
	if maxCalls <= 0 {
		maxCalls = defaultBatchCalls
	}
	maxCalls = min(maxCalls, maxBatchCalls)
	budget := opts.MaxResultBytes
	if budget <= 0 {
		budget = defaultBatchResultBytes
	}
	budget = max(budget, minBatchResultBytes)
	preview := opts.MaxPreviewBytes
	if preview <= 0 {
		preview = defaultBatchPreviewBytes
	}
	b := &batchTool{allowed: allowed, deferred: deferred, unlock: opts.Unlock,
		maxCalls: maxCalls, budget: budget, preview: preview}
	return tool.Build(tool.Spec{
		Name: BatchReadToolsName,
		Description: "Run a short fixed list of read-only tool calls in one step and get one JSON result " +
			"with an entry per call. Use it to gather several independent reads at once. At most " +
			strconv.Itoa(maxCalls) + " calls; no loops, conditions or references between calls; " +
			"tools that change anything are refused.",
		Prompt: "Each call names a tool and its params (matching that tool's schema). Optional: id (your label, " +
			"echoed back), fields (top-level keys to keep when the tool returns a JSON object), max_bytes " +
			"(bytes of output to show). Each entry reports status and whether output was cut or omitted. " +
			"Calls run in order and are not retried.",
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"calls": map[string]any{
					"type":        "array",
					"description": "The calls to run, in order (at most " + strconv.Itoa(maxCalls) + ").",
					"items": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"id":        map[string]any{"type": "string", "description": "Optional label for this call (letters, digits, '-', '_', '.', ':'; unique)."},
							"tool_name": map[string]any{"type": "string", "description": "Exact name of a read-only tool."},
							"params":    map[string]any{"type": "object", "description": "Parameters for the tool, matching its schema."},
							"fields":    map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "Top-level JSON keys to keep."},
							"max_bytes": map[string]any{"type": "integer", "description": "Most bytes of output to show for this call."},
						},
						"required": []any{"tool_name"},
					},
				},
			},
			"required": []any{"calls"},
		},
		// Only read-only calls ever run, each authorized as itself; the batch
		// itself changes nothing.
		ReadOnly: func(json.RawMessage) bool { return true },
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: b.run,
	})
}

type batchTool struct {
	allowed  map[string]bool
	deferred map[string]bool
	unlock   *tool.UnlockSet
	maxCalls int
	budget   int
	preview  int
}

type batchCall struct {
	ID       string          `json:"id"`
	ToolName string          `json:"tool_name"`
	Params   json.RawMessage `json:"params"`
	Fields   []string        `json:"fields"`
	MaxBytes int             `json:"max_bytes"`
}

// batchEntry is the per-call record of a batch result. Field order is fixed by
// the struct, so the encoding is deterministic.
type batchEntry struct {
	Index       int      `json:"index"`
	ID          string   `json:"id"`
	Tool        string   `json:"tool"`
	Route       string   `json:"route"`
	Status      string   `json:"status"`
	Projection  string   `json:"projection,omitempty"`
	OutputBytes int      `json:"output_bytes"`
	ShownBytes  int      `json:"shown_bytes"`
	Missing     []string `json:"missing_fields,omitempty"`
	Omitted     []string `json:"omitted,omitempty"`
	Output      string   `json:"output,omitempty"`
}

type batchSummary struct {
	Calls     int `json:"calls"`
	OK        int `json:"ok"`
	Failed    int `json:"failed"`
	Cancelled int `json:"cancelled"`
	Skipped   int `json:"skipped"`
	Bytes     int `json:"budget_bytes"`
}

func (b *batchTool) run(ctx context.Context, in json.RawMessage, tc *tool.ToolContext) (tool.Result, error) {
	dispatch, _ := ctx.Value(batchDispatchKey{}).(batchDispatch)
	if dispatch == nil {
		return tool.Errorf("Error: " + BatchReadToolsName + " has no dispatcher; batched calls run only through the harness, which authorizes them"), nil
	}
	var args struct {
		Calls []batchCall `json:"calls"`
	}
	if err := json.Unmarshal(in, &args); err != nil {
		return tool.Errorf("Error: invalid batch: " + err.Error()), nil
	}
	if err := b.check(args.Calls); err != nil {
		return tool.Errorf("Error: invalid batch, nothing was run: " + err.Error()), nil
	}

	// Every call is guaranteed room for a stub entry (cancelled or skipped),
	// so the result stays within budget however the batch ends.
	stubs := make([]int, len(args.Calls)+1)
	for i := len(args.Calls) - 1; i >= 0; i-- {
		stubs[i] = stubs[i+1] + len(marshalEntry(b.stub(i, args.Calls[i], "cancelled", batchNoteSkipped))) + 1
	}
	budget := min(b.budget, tool.MaxOutput(tc))
	remaining := budget - batchHeaderReserve
	if remaining < batchEntryMin+stubs[1] {
		return tool.Errorf(fmt.Sprintf("Error: invalid batch, nothing was run: the result budget of %d bytes is too small for %d calls", budget, len(args.Calls))), nil
	}
	sum := batchSummary{Calls: len(args.Calls), Bytes: budget}
	entries := make([][]byte, 0, len(args.Calls))
	stopped := "" // set once the batch stops: "cancelled" or "skipped"
	for i, c := range args.Calls {
		avail := remaining - stubs[i+1]
		switch {
		case stopped == "" && ctx.Err() != nil:
			stopped = "cancelled"
		case stopped == "" && avail < batchEntryMin:
			stopped = "skipped"
		}
		var raw []byte
		if stopped != "" {
			note := batchNoteCancelled
			if stopped == "skipped" {
				note = batchNoteSkipped
				sum.Skipped++
			} else {
				sum.Cancelled++
			}
			raw = marshalEntry(b.stub(i, c, stopped, note))
		} else {
			e := b.stub(i, c, "", "")
			e.Omitted = nil
			if reason := b.refuse(c.ToolName); reason != "" {
				e.Status = "rejected"
				e.Omitted = []string{"not run: " + reason}
				sum.Failed++
			} else {
				params := c.Params
				if len(params) == 0 || bytes.Equal(params, []byte("null")) {
					params = json.RawMessage("{}")
				}
				limit := b.preview
				if c.MaxBytes > 0 {
					limit = min(limit, c.MaxBytes)
				}
				// Nor more than the budget leaves for this entry, so the
				// output is bounded by capture (its notice kept) and the
				// batch rarely has to cut or drop it.
				limit = min(limit, max(avail-len(marshalEntry(e))-batchEntrySlack, 1))
				res, err := dispatch(ctx, c.ToolName, params, limit)
				switch {
				case errors.Is(err, errBatchRefused):
					e.Status = "denied"
					sum.Failed++
				case err != nil:
					res = tool.Errorf("Error: " + err.Error())
					e.Status = "error"
					sum.Failed++
				case res.IsError:
					e.Status = "error"
					sum.Failed++
				default:
					e.Status = "ok"
					sum.OK++
				}
				project(&e, res, c)
				if len(e.Output) > limit {
					if tool.IsCaptured(e.Output) {
						// A spill pointer or truncation notice is never cut away.
						e.Output = ""
						e.Omitted = append(e.Omitted, batchNoteCaptured)
					} else {
						e.Output = headBytes(e.Output, limit)
						e.Omitted = append(e.Omitted, cutNote(e))
					}
				}
				e.ShownBytes = len(e.Output)
			}
			if tc != nil && tc.Emit != nil {
				tc.Emit(tool.ProgressInfo{Message: fmt.Sprintf("%s: call %d/%d (%s) %s", BatchReadToolsName, i+1, len(args.Calls), c.ToolName, e.Status)})
			}
			raw = fitEntry(e, avail)
		}
		entries = append(entries, raw)
		remaining -= len(raw) + 1
	}

	head, _ := json.Marshal(sum)
	var out bytes.Buffer
	out.WriteString(`{"summary":`)
	out.Write(head)
	out.WriteString(`,"results":[`)
	for i, raw := range entries {
		if i > 0 {
			out.WriteByte(',')
		}
		out.Write(raw)
	}
	out.WriteString("]}")
	return tool.Result{Content: []llm.ContentBlock{llm.TextBlock(out.String())}, IsError: sum.OK == 0}, nil
}

// check validates a batch before anything runs; a bad batch is refused whole.
func (b *batchTool) check(calls []batchCall) error {
	if len(calls) == 0 {
		return errors.New("calls is empty")
	}
	if len(calls) > b.maxCalls {
		return fmt.Errorf("%d calls, the limit is %d", len(calls), b.maxCalls)
	}
	ids := make(map[string]bool, len(calls))
	for i, c := range calls {
		if !validBatchName(c.ToolName) {
			return fmt.Errorf("calls[%d]: tool_name must be 1-%d letters, digits, '-', '_', '.' or ':'", i, maxBatchNameBytes)
		}
		if len(c.Params) > 0 && !bytes.Equal(c.Params, []byte("null")) && c.Params[0] != '{' {
			return fmt.Errorf("calls[%d]: params must be an object", i)
		}
		id := c.ID
		if id == "" {
			id = "call-" + strconv.Itoa(i)
		}
		if len(id) > maxBatchIDBytes || !validBatchName(id) {
			return fmt.Errorf("calls[%d]: id must be 1-%d letters, digits, '-', '_', '.' or ':'", i, maxBatchIDBytes)
		}
		if ids[id] {
			return fmt.Errorf("calls[%d]: duplicate id %q", i, id)
		}
		ids[id] = true
		if len(c.Fields) > maxBatchFields {
			return fmt.Errorf("calls[%d]: at most %d fields", i, maxBatchFields)
		}
		seen := make(map[string]bool, len(c.Fields))
		for _, f := range c.Fields {
			if f == "" || len(f) > maxBatchFieldBytes {
				return fmt.Errorf("calls[%d]: a field name must be 1-%d bytes", i, maxBatchFieldBytes)
			}
			if seen[f] {
				return fmt.Errorf("calls[%d]: duplicate field %q", i, f)
			}
			seen[f] = true
		}
		if c.MaxBytes < 0 {
			return fmt.Errorf("calls[%d]: max_bytes must not be negative", i)
		}
	}
	return nil
}

// validBatchName reports whether s is a usable tool name or call id: short
// and plain ASCII, so it is echoed in the result without escaping.
func validBatchName(s string) bool {
	if s == "" || len(s) > maxBatchNameBytes {
		return false
	}
	for _, r := range s {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '-', r == '_', r == '.', r == ':':
		default:
			return false
		}
	}
	return true
}

// refuse returns why the batch will not call name at all, or "". The harness
// dispatcher checks the call itself (policy, hooks, read-only input) after this.
func (b *batchTool) refuse(name string) string {
	switch {
	case name == BatchReadToolsName || name == tool.ExecuteExtraToolName:
		return name + " invokes other tools and cannot be batched"
	case !b.allowed[name]:
		return "tool " + name + " is not enabled for batching"
	case b.deferred[name] && b.unlock != nil && !b.unlock.Has(name):
		return "tool " + name + " is not unlocked in this session"
	}
	return ""
}

// project fills e's output from res: the requested fields of a JSON object, or
// the whole text (cut later by fitEntry). What is not shown is listed in
// e.Omitted.
func project(e *batchEntry, res tool.Result, c batchCall) {
	var text bytes.Buffer
	other := 0
	for _, blk := range res.Content {
		if blk.Type == llm.BlockText {
			text.WriteString(blk.Text)
		} else {
			other++
		}
	}
	if other > 0 {
		e.Omitted = append(e.Omitted, fmt.Sprintf("%d non-text block(s)", other))
	}
	if len(res.Extra) > 0 {
		e.Omitted = append(e.Omitted, fmt.Sprintf("%d extra message(s)", len(res.Extra)))
	}
	e.OutputBytes = text.Len()
	e.Output = text.String()
	e.Projection = "preview"
	if len(c.Fields) == 0 {
		return
	}
	if res.IsError {
		e.Omitted = append(e.Omitted, "fields not applied: the call failed")
		return
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(text.Bytes(), &obj); err != nil || obj == nil {
		e.Omitted = append(e.Omitted, "fields not applied: output is not a JSON object")
		return
	}
	var sel bytes.Buffer
	sel.WriteByte('{')
	n := 0
	for _, f := range c.Fields {
		v, ok := obj[f]
		if !ok {
			e.Missing = append(e.Missing, f)
			continue
		}
		if n > 0 {
			sel.WriteByte(',')
		}
		k, _ := json.Marshal(f)
		sel.Write(k)
		sel.WriteByte(':')
		var compact bytes.Buffer
		if json.Compact(&compact, v) == nil {
			sel.Write(compact.Bytes())
		} else {
			sel.Write(v)
		}
		n++
	}
	sel.WriteByte('}')
	if dropped := len(obj) - n; dropped > 0 {
		e.Omitted = append(e.Omitted, fmt.Sprintf("%d other field(s)", dropped))
	}
	e.Projection = "fields"
	e.Output = sel.String()
}

const (
	batchNoteCancelled = "not run: the batch was cancelled"
	batchNoteSkipped   = "not run: the batch result budget is used up"
	batchNoteOverflow  = "entry details omitted: over the batch result budget"
	batchNoteCaptured  = "output omitted: it was already bounded (spill pointer or truncation notice) and does not fit"
)

// stub is the entry of call i before it runs: identity, route and the given
// status and note.
func (b *batchTool) stub(i int, c batchCall, status, note string) batchEntry {
	e := batchEntry{Index: i, ID: c.ID, Tool: c.ToolName, Route: "direct", Status: status}
	if e.ID == "" {
		e.ID = "call-" + strconv.Itoa(i)
	}
	if b.deferred[c.ToolName] {
		e.Route = "deferred"
	}
	if note != "" {
		e.Omitted = []string{note}
	}
	return e
}

func cutNote(e batchEntry) string {
	if e.Projection == "fields" {
		return "output cut; the projected JSON is incomplete"
	}
	return "output cut"
}

// fitEntry encodes e within limit bytes: the output keeps a rune-aligned head
// as long as fits. If even the entry without output does not fit, its details
// (missing fields, notes) are replaced by one fixed note, leaving an entry no
// larger than a stub, for which the caller reserved room.
func fitEntry(e batchEntry, limit int) []byte {
	raw := marshalEntry(e)
	if len(raw) <= limit {
		return raw
	}
	full := e.Output
	if full != "" && tool.IsCaptured(full) {
		e.Output, e.ShownBytes = "", 0
		e.Omitted = append(e.Omitted, batchNoteCaptured)
		if raw = marshalEntry(e); len(raw) <= limit {
			return raw
		}
	} else if full != "" {
		cut := len(e.Omitted) > 0 && (e.Omitted[len(e.Omitted)-1] == cutNote(e))
		if !cut {
			e.Omitted = append(e.Omitted, cutNote(e))
		}
		// Escaping makes the encoded size grow faster than the text; shrink by
		// the overshoot until the entry fits. Each pass removes at least one
		// byte and the loop is bounded, so the result is deterministic.
		n := len(full)
		for range 16 {
			n -= max(len(raw)-limit, 1)
			e.Output = headBytes(full, n)
			e.ShownBytes = len(e.Output)
			raw = marshalEntry(e)
			if len(raw) <= limit || n <= 0 {
				break
			}
		}
		if len(raw) <= limit {
			return raw
		}
		e.Output, e.ShownBytes = "", 0
		raw = marshalEntry(e)
		if len(raw) <= limit {
			return raw
		}
	}
	e.Missing = nil
	e.Omitted = []string{batchNoteOverflow}
	return marshalEntry(e)
}

func marshalEntry(e batchEntry) []byte {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(e)
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n"))
}

// readOnlyDispatcher returns the dispatcher the batch tool runs its calls
// through. It is dispatcher with two more refusals: an invoker (the batch tool
// or ExecuteExtraTool) is never run, and the target must be read-only for its
// input both before the permission pipeline (so a mutating call is refused
// without prompting) and after it (so a rewrite by approval or a hook cannot
// turn the call into a mutating one). A refusal is returned with
// errBatchRefused and runs nothing.
func (l *loop) readOnlyDispatcher(toolUseID string, emitProgress func(tool.ProgressInfo)) batchDispatch {
	return func(ctx context.Context, name string, in json.RawMessage, limit int) (tool.Result, error) {
		if name == BatchReadToolsName || name == tool.ExecuteExtraToolName {
			return tool.Errorf("Error: " + name + " cannot be batched"), errBatchRefused
		}
		if t, ok := l.in.Tools.Get(name); ok && !t.IsReadOnly(in) {
			return tool.Errorf("Error: " + name + " is not read-only for this input and cannot be batched"), errBatchRefused
		}
		t, input, errText := l.prepare(name, in)
		if errText != "" {
			return tool.Errorf(errText), errBatchRefused
		}
		if !t.IsReadOnly(input) {
			return tool.Errorf("Error: the rewritten input of " + name + " is not read-only and cannot be batched"), errBatchRefused
		}
		// The call's output is capped to what the batch will show, less room
		// for a capture notice, so an oversized output is spilled (or
		// truncated) by capture with its pointer intact rather than cut by
		// the batch. A limit too small to hold a notice keeps the usual cap:
		// plain output is then cut by the batch, and captured output, which
		// is never cut, is omitted whole.
		tc := l.toolContext(toolUseID, emitProgress)
		if c := limit - tool.CaptureNoticeBound(l.in.ToolOutputDir); c > 0 {
			tc.MaxOutputChars = min(tool.MaxOutput(tc), c)
		}
		res, err := t.Call(ctx, input, tc)
		if err != nil {
			res = tool.Errorf("Error: " + err.Error())
		}
		for i, b := range res.Content {
			if b.Type == llm.BlockText {
				res.Content[i].Text = tool.CaptureOnce(tc, b.Text)
			}
		}
		if l.in.Hooks != nil {
			raw, _ := json.Marshal(res.Flatten())
			l.in.Hooks.PostToolUse(l.ctx, name, input, raw, res.IsError)
		}
		return res, nil
	}
}
