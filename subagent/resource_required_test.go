package subagent

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

// A subagent inherits required resource enforcement: with the cgroup tier made
// unavailable, its Bash is refused and never runs on the host, while the same
// subagent without the flag runs (control). The nested session has no manager of
// its own, which is the path that used to reach the unguarded fallback.
func TestSubagentInheritsRequiredResources(t *testing.T) {
	t.Setenv("NORMA_TASK_CGROUP", "off")
	dir := t.TempDir()
	sentinel := filepath.Join(dir, "sub-sentinel")
	run := func(require bool) {
		t.Helper()
		agentTool := NewTool(Config{
			Provider:         &scriptedProvider{name: "Bash", input: `{"command":"touch ` + sentinel + `"}`},
			ParentTools:      tool.NewRegistry(tool.NewBash()),
			RequireResources: require,
			Agents:           map[string]Definition{"w": {Prompt: []string{"p"}, PermissionMode: permission.ModeBypass}},
		})
		if _, err := agentTool.Call(context.Background(), []byte(`{"agent_type":"w","prompt":"go"}`), &tool.ToolContext{WorkingDir: dir}); err != nil {
			t.Fatal(err)
		}
	}
	run(true)
	if _, err := os.Stat(sentinel); err == nil {
		t.Fatal("the subagent ran a command under required resource enforcement")
	}
	run(false)
	if _, err := os.Stat(sentinel); err != nil {
		t.Fatalf("control: the best-effort subagent should have run it: %v", err)
	}
}

// The environment switch alone reaches nested sessions: the subagent is not given
// the flag, the process is configured only through NORMA_RESOURCE_ENFORCEMENT, and
// a mistyped value refuses rather than running unguarded.
func TestSubagentRequiredByEnvironmentOnly(t *testing.T) {
	t.Setenv("NORMA_TASK_CGROUP", "off")
	for _, env := range []string{"required", "requird"} {
		t.Run(env, func(t *testing.T) {
			t.Setenv(tool.ResourceEnforcementEnv, env)
			dir := t.TempDir()
			sentinel := filepath.Join(dir, "sub-sentinel")
			agentTool := NewTool(Config{
				Provider:    &scriptedProvider{name: "Bash", input: `{"command":"touch ` + sentinel + `"}`},
				ParentTools: tool.NewRegistry(tool.NewBash()),
				Agents:      map[string]Definition{"w": {Prompt: []string{"p"}, PermissionMode: permission.ModeBypass}},
			})
			if _, err := agentTool.Call(context.Background(), []byte(`{"agent_type":"w","prompt":"go"}`), &tool.ToolContext{WorkingDir: dir}); err != nil {
				t.Fatal(err)
			}
			if _, err := os.Stat(sentinel); err == nil {
				t.Fatal("the subagent ran a command although the environment requires resource enforcement")
			}
		})
	}
}
