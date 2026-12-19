package harness

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

// rawInputTool is the optional opt-out from schema validation. Discovered by
// assertion rather than declared on tool.CoreTool, so hosts implementing that
// interface are unaffected.
type rawInputTool interface{ AcceptsRawInput() bool }

func acceptsRawInput(t tool.CoreTool) bool {
	r, ok := t.(rawInputTool)
	return ok && r.AcceptsRawInput()
}

// execOne resolves, permission-checks, and runs a single tool call, returning a
// tool_result block and any extra messages the tool injects after its result
// (Result.Extra — e.g. the Skill tool's instructions message). It never panics;
// failures become error results. It is safe to call from the streaming
// executor's goroutines (read-only access to loop config; permission/hook
// callbacks are the host's responsibility to make safe).
func (l *loop) execOne(toolCtx context.Context, use llm.ContentBlock, emitProgress func(tool.ProgressInfo)) (llm.ContentBlock, []llm.Message) {
	t, input, errText := l.prepare(use.Name, use.Input)
	if errText != "" {
		return llm.ToolResultText(use.ID, errText, true), nil
	}

	tc := l.toolContext(use.ID, emitProgress)
	if use.Name == tool.ExecuteExtraToolName {
		// The deferred-tool invoker does not run its target itself: it hands the
		// call back here, so the target is authorized, hooked and called under its
		// own name by the same pipeline as a direct call.
		tc.Dispatch = l.dispatcher(use.ID, emitProgress)
	}
	if use.Name == BatchReadToolsName {
		// The batch tool gets only the read-only dispatcher, and only through
		// an unexported context key: every batched call is authorized and
		// hooked as itself, and nothing else can supply a looser dispatcher.
		toolCtx = context.WithValue(toolCtx, batchDispatchKey{}, l.readOnlyDispatcher(use.ID, emitProgress))
	}
	// toolCtx is the per-turn snapshot taken by the executor: it carries the run's
	// MaxDuration deadline, so a tool that overruns the wall-clock budget is interrupted
	// here (the turn loop then enters wrap-up). During the wrap-up phase the next turn's
	// executor snapshots the live parent ctx, so settlement tools run freely.
	res, err := t.Call(toolCtx, input, tc)
	if err != nil {
		res = tool.Errorf("Error: " + err.Error())
	}
	// Global output cap at the single post-tool choke point: EVERY tool —
	// built-in, MCP, custom, host — is bounded here regardless of whether it
	// remembered to Capture itself, so no tool can overflow the context window
	// (the failure mode that motivated this net). CaptureOnce is idempotent:
	// output a tool already spilled/truncated carries a marker and is left
	// untouched, so this never double-truncates or double-spills.
	// With MaxToolResultBytes set, the whole result (every content block, the
	// omission marker and the frames included) is then held to that budget.
	res = capOutputWithin(tc, res, l.in.UntrustedOutputBoundary, effectiveResultBudget(l.in.MaxToolResultBytes))

	if l.in.Hooks != nil {
		raw, _ := json.Marshal(res.Flatten())
		l.in.Hooks.PostToolUse(l.ctx, use.Name, input, raw, res.IsError)
	}

	content := res.Content
	if len(content) == 0 {
		content = []llm.ContentBlock{llm.TextBlock("(no output)")}
	}
	return llm.ContentBlock{Type: llm.BlockToolResult, ToolUseID: use.ID, Content: content, IsError: res.IsError}, res.Extra
}

// toolContext builds the per-call ToolContext.
func (l *loop) toolContext(toolUseID string, emitProgress func(tool.ProgressInfo)) *tool.ToolContext {
	tc := &tool.ToolContext{
		WorkingDir:     l.in.WorkingDir,
		AgentID:        l.in.AgentID,
		ToolUseID:      toolUseID,
		Emit:           emitProgress,
		OutputDir:      l.in.ToolOutputDir,
		MaxOutputChars: l.in.MaxToolOutputChars,
		Tasks:          l.in.Tasks,
		Exec:           l.in.Exec,

		RequireResources: l.in.RequireResources,
		Env:              l.in.BashEnv,
	}
	// Framing adds bytes after the cap; hold them back from the head budget
	// (tools that Capture themselves see the same reduced cap).
	if l.in.UntrustedOutputBoundary {
		tc.MaxOutputChars = boundaryCap(tool.MaxOutput(tc), boundaryReserve(l.in.ToolOutputDir))
	}
	// Under an aggregate budget one block alone must fit it after capture, so a
	// single huge block is spilled or truncated by the capture (pointer kept), not
	// dropped by the aggregate pass.
	if budget := effectiveResultBudget(l.in.MaxToolResultBytes); budget > 0 {
		tc.MaxOutputChars = min(tool.MaxOutput(tc), resultBudgetCap(budget, l.in.UntrustedOutputBoundary, l.in.ToolOutputDir))
	}
	return tc
}

// prepare resolves a call to its tool and decides, before anything runs, whether
// it may: schema validation, the permission pipeline, then the pre-tool hook.
// It is the one gate for direct calls and for calls dispatched by the deferred
// invoker, so both are judged by the target's own name, schema, permission
// checks and hooks. On refusal it returns the text for the error result.
//
// When approval or a hook rewrote the input, the final bytes are validated
// again and run through the permission pipeline again: a rewrite must not buy
// what the original call could not have. The second pass never prompts; an
// interactive approval already given covers the rewritten call, and a rewrite
// that now needs one is denied.
func (l *loop) prepare(name string, original json.RawMessage) (tool.CoreTool, json.RawMessage, string) {
	t, ok := l.in.Tools.Get(name)
	if !ok {
		return nil, nil, fmt.Sprintf("Error: unknown tool %q", name)
	}
	input := original

	// A selected execution backend is never silently replaced by the host: tools
	// that still read, write or search the host are refused, in every mode.
	if l.in.Exec != nil && tool.HostBoundUnder(l.in.Exec, name) {
		return nil, nil, "Error: " + tool.BackendRefusal(name)
	}

	// Schema validation (FR-04.5).
	//
	// A tool may opt out by reporting AcceptsRawInput: it parses its own
	// arguments and would rather repair a malformed call than have it rejected
	// here, where the only possible answer is a generic error. The schema is
	// still advertised to the model either way — see tool.Spec.RawInput.
	raw := acceptsRawInput(t)
	if !raw {
		if err := tool.ValidateInput(t.InputSchema(), input); err != nil {
			return nil, nil, "Error: invalid tool input: " + err.Error()
		}
	}

	mode := l.in.PermissionMode
	if l.in.PermissionModeFunc != nil {
		mode = l.in.PermissionModeFunc()
	}
	pc := permission.Context{
		Mode:           mode,
		WorkingDir:     l.in.WorkingDir,
		Allowed:        l.in.Allowed,
		Disallowed:     l.in.Disallowed,
		ConfineReads:   l.in.ConfineReads,
		ProtectedPaths: l.in.ProtectedPaths,
		// With a backend file system the path checks resolve there, not on the host.
		Paths: tool.PathResolverFor(l.ctx, l.in.Exec),
	}
	evaluate := func(in json.RawMessage, ask permission.CanUseTool) permission.Decision {
		return permission.Evaluate(l.ctx, permission.Request{
			ToolName:     name,
			Input:        in,
			IsReadOnly:   t.IsReadOnly(in),
			ToolDecision: t.CheckPermissions(l.ctx, in, pc),
			Ctx:          pc,
			Ask:          ask,
		})
	}
	approved := false
	ask := l.in.CanUseTool
	if ask != nil {
		inner := ask
		ask = func(ctx context.Context, n string, in json.RawMessage, c permission.Context) permission.Decision {
			d := inner(ctx, n, in, c)
			if d.Behavior == permission.Allow {
				approved = true
			}
			return d
		}
	}
	dec := evaluate(input, ask)
	if dec.Behavior != permission.Allow {
		return nil, nil, "Tool call was not permitted: " + denyMessage(dec)
	}
	if len(dec.UpdatedInput) > 0 {
		input = dec.UpdatedInput
	}

	// Pre-tool hook.
	if l.in.Hooks != nil {
		if block, msg, updated := l.in.Hooks.PreToolUse(l.ctx, name, input); block {
			return nil, nil, "Blocked by hook: " + msg
		} else if len(updated) > 0 {
			input = updated
		}
	}

	if !bytes.Equal(input, original) {
		if !raw {
			if err := tool.ValidateInput(t.InputSchema(), input); err != nil {
				return nil, nil, "Error: invalid tool input after rewrite: " + err.Error()
			}
		}
		again := func(context.Context, string, json.RawMessage, permission.Context) permission.Decision {
			if approved {
				return permission.Allowed()
			}
			return permission.Denied("the rewritten input needs an approval the original call did not")
		}
		if d := evaluate(input, again); d.Behavior != permission.Allow {
			return nil, nil, "Tool call was not permitted: " + denyMessage(d)
		}
	}
	return t, input, ""
}

func denyMessage(d permission.Decision) string {
	if d.Message == "" {
		return "denied"
	}
	return d.Message
}

// dispatcher returns the callback the deferred-tool invoker uses to run its
// target. It applies prepare to the target under the target's own name, runs it,
// fires the target's post-tool hook, and returns the raw result: capping and
// untrusted framing happen once, on the invoker's result, in execOne.
func (l *loop) dispatcher(toolUseID string, emitProgress func(tool.ProgressInfo)) func(context.Context, string, json.RawMessage) (tool.Result, error) {
	return func(ctx context.Context, name string, in json.RawMessage) (tool.Result, error) {
		if name == tool.ExecuteExtraToolName {
			return tool.Errorf("Error: " + tool.ExecuteExtraToolName + " cannot invoke itself"), nil
		}
		if name == BatchReadToolsName {
			return tool.Errorf("Error: " + BatchReadToolsName + " cannot be invoked through " + tool.ExecuteExtraToolName), nil
		}
		t, input, errText := l.prepare(name, in)
		if errText != "" {
			return tool.Errorf(errText), nil
		}
		res, err := t.Call(ctx, input, l.toolContext(toolUseID, emitProgress))
		if err != nil {
			res = tool.Errorf("Error: " + err.Error())
		}
		if l.in.Hooks != nil {
			raw, _ := json.Marshal(res.Flatten())
			l.in.Hooks.PostToolUse(l.ctx, name, input, raw, res.IsError)
		}
		return res, nil
	}
}

// capOutput runs every text block of a tool result through the idempotent
// output cap (tool.CaptureOnce). Non-text blocks pass through untouched. It is
// the one place that guarantees no tool's output — however constructed — can
// blow past the context budget. When boundary is set, each text block is then
// framed as untrusted data (see wrapUntrusted) under one fresh nonce per call.
func capOutput(tc *tool.ToolContext, res tool.Result, boundary bool) tool.Result {
	return capOutputWithin(tc, res, boundary, 0)
}

// capOutputWithin is capOutput with an aggregate budget (0 = none): after the
// per-block cap and before framing, the content is fitted to budget bytes in
// total (see fitContent), the frames each text block will get included. Only
// Content is bounded: the ID, IsError and Extra are left as they are, and
// nothing is written to disk (capture already did any spilling).
func capOutputWithin(tc *tool.ToolContext, res tool.Result, boundary bool, budget int) tool.Result {
	for i, b := range res.Content {
		if b.Type == llm.BlockText {
			res.Content[i].Text = tool.CaptureOnce(tc, b.Text)
		}
	}
	if budget > 0 {
		overhead := 0
		if boundary {
			overhead = frameOverhead
		}
		res.Content, _ = fitContent(res.Content, budget, overhead)
	}
	if !boundary {
		return res
	}
	nonce, err := newBoundaryNonce()
	if err != nil {
		return tool.Errorf("Error: cannot frame tool output as untrusted: " + err.Error())
	}
	for i, b := range res.Content {
		if b.Type == llm.BlockText {
			res.Content[i].Text = wrapUntrusted(nonce, b.Text)
		}
	}
	return res
}
