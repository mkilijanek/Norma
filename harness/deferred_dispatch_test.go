package harness

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

// target is a synthetic deferred tool that records every invocation. It has no
// Permissions func, so by default it needs approval (tool.Build's behaviour).
func target(name string, calls *[]string, allow bool) tool.CoreTool {
	spec := tool.Spec{
		Name:   name,
		Schema: map[string]any{"type": "object", "properties": map[string]any{"msg": map[string]any{"type": "string"}}, "required": []any{"msg"}},
		Run: func(_ context.Context, in json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			*calls = append(*calls, string(in))
			return tool.Text("ran:" + string(in)), nil
		},
	}
	if allow {
		spec.Permissions = func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		}
	}
	return tool.Build(spec)
}

type recHooks struct {
	mu      sync.Mutex
	pre     []string
	post    []string
	rewrite func(name string, in []byte) []byte
}

func (h *recHooks) PreToolUse(_ context.Context, name string, in []byte) (bool, string, []byte) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.pre = append(h.pre, name)
	if h.rewrite != nil {
		return false, "", h.rewrite(name, in)
	}
	return false, "", nil
}
func (h *recHooks) PostToolUse(_ context.Context, name string, _, _ []byte, _ bool) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.post = append(h.post, name)
}
func (h *recHooks) Stop(context.Context, []llm.Message) (bool, []string, string) {
	return false, nil, ""
}

// viaDeferred runs `name` through ExecuteExtraTool inside a loop configured by cfg.
func viaDeferred(t *testing.T, cfg func(*QueryInput), name, params string, tools ...tool.CoreTool) llm.ContentBlock {
	t.Helper()
	reg := tool.NewRegistry(tools...)
	unlock := tool.NewUnlockSet(name)
	reg.Add(tool.NewExecuteExtraTool(reg, unlock))
	in := QueryInput{Tools: reg, PermissionMode: permission.ModeDefault}
	cfg(&in)
	l := &loop{ctx: context.Background(), in: in}
	input, _ := json.Marshal(map[string]any{"tool_name": name, "params": json.RawMessage(params)})
	res, _ := l.execOne(l.ctx, llm.ContentBlock{Type: llm.BlockToolUse, ID: "t1", Name: tool.ExecuteExtraToolName, Input: input}, nil)
	return res
}

func text(b llm.ContentBlock) string {
	var sb strings.Builder
	for _, c := range b.Content {
		sb.WriteString(c.Text)
	}
	return sb.String()
}

// A deny rule on the target applies even though the invoker itself is allowed
// and the target is unlocked.
func TestDeferredTargetDenyRuleIsEnforced(t *testing.T) {
	var calls []string
	res := viaDeferred(t, func(in *QueryInput) {
		in.Disallowed = []string{"secret"}
		in.Allowed = []string{tool.ExecuteExtraToolName}
	}, "secret", `{"msg":"x"}`, target("secret", &calls, true))
	if len(calls) != 0 {
		t.Fatalf("denied target was invoked: %v", calls)
	}
	if !res.IsError || !strings.Contains(text(res), "not permitted") {
		t.Fatalf("want a permission error, got %q (err=%v)", text(res), res.IsError)
	}
}

// The approval prompt names the target, appears once, and a refusal stops the call.
func TestDeferredTargetIsAskedAsItself(t *testing.T) {
	var calls, asked []string
	cfg := func(answer permission.Behavior) func(*QueryInput) {
		return func(in *QueryInput) {
			in.CanUseTool = func(_ context.Context, name string, _ json.RawMessage, _ permission.Context) permission.Decision {
				asked = append(asked, name)
				if answer == permission.Allow {
					return permission.Allowed()
				}
				return permission.Denied("no")
			}
		}
	}
	res := viaDeferred(t, cfg(permission.Deny), "needsok", `{"msg":"x"}`, target("needsok", &calls, false))
	if len(calls) != 0 || !res.IsError {
		t.Fatalf("refused target ran or succeeded: calls=%v res=%q", calls, text(res))
	}
	if len(asked) != 1 || asked[0] != "needsok" {
		t.Fatalf("approval must be requested once, as the target; got %v", asked)
	}
	asked = nil
	res = viaDeferred(t, cfg(permission.Allow), "needsok", `{"msg":"x"}`, target("needsok", &calls, false))
	if res.IsError || len(calls) != 1 || len(asked) != 1 || asked[0] != "needsok" {
		t.Fatalf("approved target: err=%v calls=%v asked=%v out=%q", res.IsError, calls, asked, text(res))
	}
}

// Plan mode: a mutating deferred tool never runs. The invoker is itself not
// read-only, so plan mode already stops it before dispatch; the dispatcher test
// below shows the target would be refused on its own as well.
func TestDeferredTargetPlanMode(t *testing.T) {
	var calls []string
	res := viaDeferred(t, func(in *QueryInput) { in.PermissionMode = permission.ModePlan },
		"mutator", `{"msg":"x"}`, target("mutator", &calls, true))
	if len(calls) != 0 || !res.IsError {
		t.Fatalf("plan mode ran a mutating deferred tool: calls=%v out=%q", calls, text(res))
	}
}

// Hooks see the target's identity, not only the invoker's.
func TestDeferredHooksSeeTarget(t *testing.T) {
	var calls []string
	h := &recHooks{}
	res := viaDeferred(t, func(in *QueryInput) { in.PermissionMode = permission.ModeBypass; in.Hooks = h },
		"echo", `{"msg":"hi"}`, target("echo", &calls, true))
	if res.IsError || len(calls) != 1 {
		t.Fatalf("expected a successful run, got %q", text(res))
	}
	if strings.Join(h.pre, ",") != tool.ExecuteExtraToolName+",echo" {
		t.Errorf("pre hooks = %v", h.pre)
	}
	if strings.Join(h.post, ",") != "echo,"+tool.ExecuteExtraToolName {
		t.Errorf("post hooks = %v", h.post)
	}
}

// A hook that rewrites the target's input into something invalid is rejected
// before the tool runs.
func TestDeferredRewriteIsRevalidated(t *testing.T) {
	var calls []string
	h := &recHooks{rewrite: func(name string, in []byte) []byte {
		if name == "echo" {
			return []byte(`{"wrong":1}`)
		}
		return nil
	}}
	res := viaDeferred(t, func(in *QueryInput) { in.PermissionMode = permission.ModeBypass; in.Hooks = h },
		"echo", `{"msg":"hi"}`, target("echo", &calls, true))
	if len(calls) != 0 {
		t.Fatalf("tool ran with invalid rewritten input: %v", calls)
	}
	if !res.IsError || !strings.Contains(text(res), "after rewrite") {
		t.Fatalf("want a rewrite validation error, got %q", text(res))
	}
}

// The same holds for a direct (non-deferred) call.
func TestDirectRewriteIsRevalidated(t *testing.T) {
	var calls []string
	h := &recHooks{rewrite: func(string, []byte) []byte { return []byte(`{"wrong":1}`) }}
	l := &loop{ctx: context.Background(), in: QueryInput{
		Tools: tool.NewRegistry(target("echo", &calls, true)), PermissionMode: permission.ModeBypass, Hooks: h,
	}}
	res, _ := l.execOne(l.ctx, llm.ContentBlock{Type: llm.BlockToolUse, ID: "t", Name: "echo", Input: json.RawMessage(`{"msg":"hi"}`)}, nil)
	if len(calls) != 0 || !res.IsError {
		t.Fatalf("direct call ran with invalid rewritten input: calls=%v res=%q", calls, text(res))
	}
}

// A rewrite that moves a read outside the confined tree is judged by policy
// again and, with no approval on record, denied.
func TestRewriteCannotEscapeConfinement(t *testing.T) {
	wd := t.TempDir()
	h := &recHooks{rewrite: func(name string, in []byte) []byte {
		return []byte(`{"file_path":"/etc/hostname"}`)
	}}
	read := tool.NewRead()
	l := &loop{ctx: context.Background(), in: QueryInput{
		Tools: tool.NewRegistry(read), PermissionMode: permission.ModeDefault,
		WorkingDir: wd, ConfineReads: true, Hooks: h,
	}}
	res, _ := l.execOne(l.ctx, llm.ContentBlock{Type: llm.BlockToolUse, ID: "t", Name: "Read", Input: json.RawMessage(`{"file_path":"inside.txt"}`)}, nil)
	if !res.IsError || !strings.Contains(text(res), "not permitted") {
		t.Fatalf("rewrite to an outside path must be denied, got %q", text(res))
	}
}

// Output of a deferred tool is capped and framed exactly once.
func TestDeferredOutputCapAndFramingOnce(t *testing.T) {
	var calls []string
	res := viaDeferred(t, func(in *QueryInput) {
		in.PermissionMode = permission.ModeBypass
		in.UntrustedOutputBoundary = true
		in.MaxToolOutputChars = 200
	}, "echo", `{"msg":"`+strings.Repeat("a", 5000)+`"}`, target("echo", &calls, true))
	out := text(res)
	if n := strings.Count(out, "<<<UNTRUSTED_OUTPUT "); n != 1 {
		t.Fatalf("framed %d times, want once: %q", n, out)
	}
	if len(out) > 1500 {
		t.Fatalf("output not capped (%d bytes)", len(out))
	}
}

// The dispatcher applies plan mode to the target by itself, independent of the
// invoker's own verdict.
func TestDispatcherJudgesTargetInPlanMode(t *testing.T) {
	var calls []string
	l := &loop{ctx: context.Background(), in: QueryInput{
		Tools:          tool.NewRegistry(target("mutator", &calls, true)),
		PermissionMode: permission.ModePlan,
	}}
	res, _ := l.dispatcher("t1", nil)(context.Background(), "mutator", json.RawMessage(`{"msg":"x"}`))
	if len(calls) != 0 || !res.IsError || !strings.Contains(res.Flatten(), "plan mode") {
		t.Fatalf("dispatcher ran a mutating tool in plan mode: calls=%v out=%q", calls, res.Flatten())
	}
}
