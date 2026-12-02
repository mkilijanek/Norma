package subagent

import (
	"context"
	"iter"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

type rejectBackend struct {
	mu   sync.Mutex
	cmds []string
}

func (b *rejectBackend) Start(_ context.Context, s tool.ExecSpec) (tool.ExecProcess, error) {
	b.mu.Lock()
	b.cmds = append(b.cmds, s.Command)
	b.mu.Unlock()
	return nil, context.DeadlineExceeded
}

// scriptedProvider issues one tool call, then answers.
type scriptedProvider struct {
	mu    sync.Mutex
	calls int
	name  string
	input string
}

func (p *scriptedProvider) Stream(_ context.Context, _ llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	p.mu.Lock()
	p.calls++
	first := p.calls == 1
	p.mu.Unlock()
	return func(yield func(llm.StreamEvent, error) bool) {
		if first {
			yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: "c1", ToolName: p.name}, nil)
			yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: p.input}, nil)
			yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "tool_use"}, nil)
			yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
			return
		}
		yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "done"}, nil)
		yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "end_turn"}, nil)
		yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
	}
}

func (p *scriptedProvider) Complete(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	acc := llm.NewAccumulator()
	for ev, err := range p.Stream(ctx, req) {
		if err != nil {
			return llm.Message{}, "", llm.Usage{}, err
		}
		acc.Add(ev)
	}
	return acc.Message(), acc.StopReason, acc.Usage, nil
}

// NORMA-11: a subagent inherits the parent's execution backend; its Bash goes
// to the backend and never runs on the host, even in bypass mode.
func TestSubagentInheritsExecBackend(t *testing.T) {
	dir := t.TempDir()
	sentinel := filepath.Join(dir, "sub-sentinel")
	be := &rejectBackend{}
	run := func(exec tool.ExecBackend) {
		agentTool := NewTool(Config{
			Provider:    &scriptedProvider{name: "Bash", input: `{"command":"touch ` + sentinel + `"}`},
			ParentTools: tool.NewRegistry(tool.NewBash()),
			Exec:        exec,
			Agents:      map[string]Definition{"w": {Prompt: []string{"p"}, PermissionMode: permission.ModeBypass}},
		})
		res, err := agentTool.Call(context.Background(), []byte(`{"agent_type":"w","prompt":"go"}`), &tool.ToolContext{WorkingDir: dir})
		if err != nil || res.IsError {
			t.Fatalf("subagent: %v %q", err, res.Flatten())
		}
	}
	run(be)
	if len(be.cmds) != 1 || !strings.Contains(be.cmds[0], sentinel) {
		t.Fatalf("backend saw %v", be.cmds)
	}
	if _, err := os.Stat(sentinel); err == nil {
		t.Fatal("subagent ran its command on the host")
	}
	// Control: without a backend the same subagent does run locally.
	run(nil)
	if _, err := os.Stat(sentinel); err != nil {
		t.Fatalf("control: expected the local run to create the sentinel: %v", err)
	}
}
