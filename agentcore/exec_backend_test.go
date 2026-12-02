package agentcore

import (
	"context"
	"iter"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

type recBackend struct {
	mu   sync.Mutex
	cmds []string
}

func (b *recBackend) Start(_ context.Context, s tool.ExecSpec) (tool.ExecProcess, error) {
	b.mu.Lock()
	b.cmds = append(b.cmds, s.Command)
	b.mu.Unlock()
	return nil, context.DeadlineExceeded
}

func scripted(turns ...[]llm.StreamEvent) harness.QueryDeps {
	var n int
	return harness.QueryDeps{CallModel: func(context.Context, llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
		evs := turns[n]
		n++
		return func(yield func(llm.StreamEvent, error) bool) {
			for _, e := range evs {
				if !yield(e, nil) {
					return
				}
			}
		}
	}}
}

// A session with an ExecBackend never runs Bash on the host, with or without
// background tasks, and still offers the background tools only when allowed.
func TestSessionExecBackendNeverFallsBackToHost(t *testing.T) {
	for _, bgOff := range []bool{false, true} {
		dir := t.TempDir()
		sentinel := filepath.Join(dir, "sentinel")
		be := &recBackend{}
		sess, err := NewSessionE(Options{
			SystemPrompt:           []string{"go"},
			Tools:                  []tool.CoreTool{tool.NewBash(), tool.NewRead()},
			PermissionMode:         permission.ModeBypass,
			WorkingDir:             dir,
			ExecBackend:            be,
			DisableBackgroundTasks: bgOff,
			Deps: scripted(
				toolTurn("b1", "Bash", `{"command":"touch `+sentinel+`"}`),
				toolTurn("r1", "Read", `{"file_path":"`+filepath.Join(dir, "x")+`"}`),
				textTurn("done"),
			),
		})
		if err != nil {
			t.Fatal(err)
		}
		var results []string
		for ev := range mustEvents(t, sess, "run it") {
			if ev.Kind == harness.KindToolResult {
				results = append(results, ev.ToolResult.Content[0].Text)
			}
		}
		sess.Close()
		if len(be.cmds) != 1 || !strings.Contains(be.cmds[0], sentinel) {
			t.Fatalf("bgOff=%v: backend saw %v", bgOff, be.cmds)
		}
		if _, err := os.Stat(sentinel); err == nil {
			t.Fatalf("bgOff=%v: command ran on the host", bgOff)
		}
		if len(results) != 2 || !strings.Contains(results[1], "not supported by the configured execution backend") {
			t.Fatalf("bgOff=%v: results %q", bgOff, results)
		}
		_, hasMonitor := sess.registry.Get("Monitor")
		if hasMonitor == bgOff {
			t.Errorf("bgOff=%v: Monitor registered=%v", bgOff, hasMonitor)
		}
	}
}
