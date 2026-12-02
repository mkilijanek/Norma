package harness

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

type refuseBackend struct{ starts int }

func (b *refuseBackend) Start(context.Context, tool.ExecSpec) (tool.ExecProcess, error) {
	b.starts++
	return nil, context.Canceled
}

func callTool(t *testing.T, in QueryInput, name, params string) string {
	t.Helper()
	l := &loop{ctx: context.Background(), in: in}
	res, _ := l.execOne(l.ctx, llm.ContentBlock{Type: llm.BlockToolUse, ID: "t1", Name: name, Input: json.RawMessage(params)}, nil)
	return text(res)
}

// Under a backend, host-bound tools are refused in every permission mode, and
// Bash is refused by the backend without running on the host. Without a backend
// the same calls behave as before.
func TestExecBackendRefusesHostBoundTools(t *testing.T) {
	dir := t.TempDir()
	host := filepath.Join(dir, "host.txt")
	os.WriteFile(host, []byte("secret-host-content"), 0o600)
	sentinel := filepath.Join(dir, "sentinel")
	reg := tool.NewRegistry(tool.NewBash(), tool.NewRead(), tool.NewWrite(), tool.NewGrep(), tool.NewGlob(), tool.NewLS())

	for _, mode := range []permission.Mode{permission.ModeDefault, permission.ModeBypass} {
		be := &refuseBackend{}
		in := QueryInput{Tools: reg, WorkingDir: dir, PermissionMode: mode, Exec: be}
		for name, params := range map[string]string{
			"Read":  `{"file_path":"` + host + `"}`,
			"Write": `{"file_path":"` + filepath.Join(dir, "w.txt") + `","content":"x"}`,
			"Grep":  `{"pattern":"secret","path":"` + dir + `"}`,
			"Glob":  `{"pattern":"*","path":"` + dir + `"}`,
			"LS":    `{"path":"` + dir + `"}`,
		} {
			out := callTool(t, in, name, params)
			if !strings.Contains(out, "not supported by the configured execution backend") || strings.Contains(out, "secret-host-content") {
				t.Errorf("%s (mode %v): %q", name, mode, out)
			}
		}
		if _, err := os.Stat(filepath.Join(dir, "w.txt")); err == nil {
			t.Error("Write reached the host")
		}
		out := callTool(t, in, "Bash", `{"command":"touch `+sentinel+`"}`)
		if mode == permission.ModeBypass && !strings.Contains(out, "execution backend") {
			t.Errorf("Bash under bypass: %q", out)
		}
		if _, err := os.Stat(sentinel); err == nil {
			t.Fatal("Bash ran on the host")
		}
		if mode == permission.ModeBypass && be.starts == 0 {
			t.Error("the backend should have been asked to run Bash")
		}
	}

	// No backend: unchanged behaviour.
	in := QueryInput{Tools: reg, WorkingDir: dir, PermissionMode: permission.ModeBypass}
	if out := callTool(t, in, "Read", `{"file_path":"`+host+`"}`); !strings.Contains(out, "secret-host-content") {
		t.Errorf("local Read changed: %q", out)
	}
}

// A deferred (ExecuteExtraTool) call cannot reach a host-bound tool either.
func TestExecBackendRefusesHostBoundViaDeferred(t *testing.T) {
	dir := t.TempDir()
	host := filepath.Join(dir, "h.txt")
	os.WriteFile(host, []byte("secret-host-content"), 0o600)
	out := text(viaDeferred(t, func(in *QueryInput) {
		in.Exec = &refuseBackend{}
		in.PermissionMode = permission.ModeBypass
		in.WorkingDir = dir
	}, "Read", `{"file_path":"`+host+`"}`, tool.NewRead()))
	if strings.Contains(out, "secret-host-content") || !strings.Contains(out, "not supported by the configured execution backend") {
		t.Fatalf("got %q", out)
	}
}
