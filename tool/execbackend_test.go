//go:build !windows

package tool

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// fakeBackend runs a Go function instead of a process. It records every spec and
// kill, so tests can prove what was (and was not) asked of the backend.
type fakeBackend struct {
	mu     sync.Mutex
	specs  []ExecSpec
	kills  atomic.Int32
	run    func(ctx context.Context, spec ExecSpec) (int, error) // runs inside Wait
	startE error
}

func (b *fakeBackend) Start(ctx context.Context, spec ExecSpec) (ExecProcess, error) {
	b.mu.Lock()
	b.specs = append(b.specs, spec)
	b.mu.Unlock()
	if b.startE != nil {
		return nil, b.startE
	}
	pctx, cancel := context.WithCancel(ctx)
	return &fakeProc{b: b, ctx: pctx, cancel: cancel, spec: spec}, nil
}

func (b *fakeBackend) last() ExecSpec {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.specs[len(b.specs)-1]
}

func (b *fakeBackend) count() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return len(b.specs)
}

type fakeProc struct {
	b      *fakeBackend
	ctx    context.Context
	cancel context.CancelFunc
	spec   ExecSpec
}

func (p *fakeProc) Wait() (int, error) {
	if p.b.run == nil {
		return 0, nil
	}
	return p.b.run(p.ctx, p.spec)
}

func (p *fakeProc) Kill() error {
	p.b.kills.Add(1)
	p.cancel()
	return nil
}

// rejectingBackend refuses everything.
func rejectingBackend() *fakeBackend {
	return &fakeBackend{startE: errors.New("backend says no")}
}

func newBackendManager(t *testing.T, b ExecBackend, fgOnly bool) *Manager {
	t.Helper()
	m, err := NewManagerWithOptions(fmt.Sprintf("be-%d", time.Now().UnixNano()), ManagerOptions{Backend: b, ForegroundOnly: fgOnly})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(m.Cleanup)
	return m
}

func bashIn(cmd string, extra string) []byte {
	return []byte(fmt.Sprintf(`{"command":%q%s}`, cmd, extra))
}

func runBashTool(t *testing.T, tc *ToolContext, cmd, extra string) Result {
	t.Helper()
	r, err := runBash(context.Background(), bashIn(cmd, extra), tc)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func TestBackendForegroundExitCodes(t *testing.T) {
	be := &fakeBackend{run: func(_ context.Context, s ExecSpec) (int, error) {
		fmt.Fprint(s.Output, "out:"+s.Command)
		if strings.Contains(s.Command, "bad") {
			return 3, nil
		}
		return 0, nil
	}}
	m := newBackendManager(t, be, false)
	tc := &ToolContext{WorkingDir: "/work", Tasks: m, Exec: be, Env: []string{"FOO=bar"}}

	r := runBashTool(t, tc, "good", "")
	if r.IsError || !strings.Contains(r.Flatten(), "out:good") {
		t.Fatalf("ok: %q", r.Flatten())
	}
	r = runBashTool(t, tc, "bad", "")
	if !r.IsError || !strings.Contains(r.Flatten(), "[exit code 3]") {
		t.Fatalf("exit: %q", r.Flatten())
	}
	if got := be.last().Dir; got != "/work" {
		t.Errorf("dir %q", got)
	}
}

// Host environment must not reach the backend: only defaults plus host entries.
func TestBackendEnvDoesNotInheritHost(t *testing.T) {
	t.Setenv("NORMA_HOST_SECRET_TEST", "hunter2")
	be := &fakeBackend{}
	m := newBackendManager(t, be, false)
	tc := &ToolContext{WorkingDir: "/w", Tasks: m, Exec: be, Env: []string{"FOO=bar"}}
	runBashTool(t, tc, "true", "")
	env := strings.Join(be.last().Env, "\n")
	if strings.Contains(env, "NORMA_HOST_SECRET_TEST") || strings.Contains(env, "hunter2") {
		t.Fatalf("host env leaked: %s", env)
	}
	if !strings.Contains(env, "FOO=bar") || !strings.Contains(env, "PAGER=") {
		t.Fatalf("expected host entry and defaults: %s", env)
	}
	for _, kv := range be.last().Env {
		if strings.HasPrefix(kv, memTagEnv+"=") {
			t.Error("host memory-guard tag must not be sent")
		}
	}
}

// No host guard, cgroup or process is involved for a backend manager.
func TestBackendManagerHasNoHostMachinery(t *testing.T) {
	m := newBackendManager(t, &fakeBackend{}, false)
	if m.guard != nil || m.cgroups != nil {
		t.Fatal("backend manager must not start host sampling or cgroups")
	}
}

func TestBackendTimeoutCallsKill(t *testing.T) {
	be := &fakeBackend{run: func(ctx context.Context, s ExecSpec) (int, error) {
		fmt.Fprint(s.Output, "started")
		<-ctx.Done()
		return -1, nil
	}}
	m := newBackendManager(t, be, true) // foreground only: never auto-background
	tc := &ToolContext{WorkingDir: "/w", Tasks: m, Exec: be}
	r := runBashTool(t, tc, "hang", `,"timeout_ms":300`)
	if !r.IsError || !strings.Contains(r.Flatten(), "timed out") || !strings.Contains(r.Flatten(), "started") {
		t.Fatalf("timeout: %q", r.Flatten())
	}
	if be.kills.Load() == 0 {
		t.Error("Kill was not called")
	}
}

func TestBackendAutoBackgroundAndNotification(t *testing.T) {
	release := make(chan struct{})
	be := &fakeBackend{run: func(ctx context.Context, s ExecSpec) (int, error) {
		select {
		case <-release:
			fmt.Fprint(s.Output, "late-output")
			return 0, nil
		case <-ctx.Done():
			return -1, nil
		}
	}}
	m := newBackendManager(t, be, false)
	tc := &ToolContext{WorkingDir: "/w", Tasks: m, Exec: be}
	r := runBashTool(t, tc, "slowjob", `,"timeout_ms":200`)
	if r.IsError || !strings.Contains(r.Flatten(), "moved to background") {
		t.Fatalf("auto-background: %q", r.Flatten())
	}
	close(release)
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if n := m.DrainNotifications(); len(n) == 1 && n[0].Status == TaskCompleted {
			out, _ := m.Output(n[0].TaskID, 0)
			if out != "late-output" {
				t.Fatalf("output %q", out)
			}
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatal("no completion notification")
}

func TestBackendExplicitBackgroundAndMonitor(t *testing.T) {
	be := &fakeBackend{run: func(ctx context.Context, s ExecSpec) (int, error) {
		fmt.Fprint(s.Output, "tick")
		<-ctx.Done()
		return -1, nil
	}}
	m := newBackendManager(t, be, false)
	tc := &ToolContext{WorkingDir: "/w", Tasks: m, Exec: be}
	r := runBashTool(t, tc, "bg", `,"run_in_background":true`)
	if r.IsError || !strings.Contains(r.Flatten(), "Running in background as task_") {
		t.Fatalf("bg: %q", r.Flatten())
	}
	mon, _ := runMonitor(context.Background(), []byte(`{"command":"watch-it"}`), tc)
	if mon.IsError || !strings.Contains(mon.Flatten(), "Started monitor") {
		t.Fatalf("monitor: %q", mon.Flatten())
	}
	if be.count() != 2 {
		t.Fatalf("specs: %d", be.count())
	}
	if m.KillAll() != 2 || be.kills.Load() != 2 {
		t.Errorf("KillAll must Kill both through the backend (kills=%d)", be.kills.Load())
	}
}

// A foreground-only manager refuses background and Monitor instead of running them.
func TestBackendForegroundOnlyRefusesBackground(t *testing.T) {
	be := &fakeBackend{}
	m := newBackendManager(t, be, true)
	tc := &ToolContext{WorkingDir: "/w", Tasks: m, Exec: be}
	if r := runBashTool(t, tc, "x", `,"run_in_background":true`); !r.IsError {
		t.Error("explicit background must be refused")
	}
	if r, _ := runMonitor(context.Background(), []byte(`{"command":"x"}`), tc); !r.IsError {
		t.Error("Monitor must be refused")
	}
	if be.count() != 0 {
		t.Errorf("nothing should have started, got %d", be.count())
	}
}

// Spill above the limit holds everything the backend wrote, hash-checked, even
// when the backend writes slowly right up to the end of Wait.
func TestBackendSpillCompleteAndSlowWriter(t *testing.T) {
	var want strings.Builder
	be := &fakeBackend{run: func(_ context.Context, s ExecSpec) (int, error) {
		for i := 0; i < 40; i++ {
			chunk := fmt.Sprintf("chunk-%02d %s\n", i, strings.Repeat("x", 1000))
			want.WriteString(chunk)
			fmt.Fprint(s.Output, chunk)
			time.Sleep(2 * time.Millisecond)
		}
		fmt.Fprint(s.Output, "LAST-LINE\n")
		want.WriteString("LAST-LINE\n")
		return 0, nil
	}}
	m := newBackendManager(t, be, false)
	tc := &ToolContext{WorkingDir: "/w", Tasks: m, Exec: be, OutputDir: t.TempDir()}
	text := runBashTool(t, tc, "big", "").Flatten()
	path, sum := spillOf(t, text)
	data, err := os.ReadFile(path)
	if err != nil || string(data) != want.String() {
		t.Fatalf("spill differs from what the backend wrote (err=%v, %d vs %d bytes)", err, len(data), want.Len())
	}
	h := sha256.Sum256(data)
	if hex.EncodeToString(h[:]) != sum {
		t.Error("sha256 mismatch")
	}
	if !strings.Contains(text, "LAST-LINE") {
		t.Error("tail preview missing the last line")
	}
}

// A backend failure is shown, not collapsed into a quiet exit.
func TestBackendWaitErrorIsSurfaced(t *testing.T) {
	be := &fakeBackend{run: func(_ context.Context, s ExecSpec) (int, error) {
		fmt.Fprint(s.Output, "partial")
		return 0, errors.New("vm went away")
	}}
	m := newBackendManager(t, be, false)
	r := runBashTool(t, &ToolContext{WorkingDir: "/w", Tasks: m, Exec: be}, "x", "")
	text := r.Flatten()
	if !r.IsError || !strings.Contains(text, "execution backend error: vm went away") || !strings.Contains(text, "partial") {
		t.Fatalf("got %q", text)
	}
}

// The rejecting backend proves there is no host fallback, on every Bash path.
func TestRejectingBackendNeverRunsOnHost(t *testing.T) {
	dir := t.TempDir()
	check := func(name string, tc *ToolContext, extra string) {
		t.Helper()
		sentinel := filepath.Join(dir, name)
		r := runBashTool(t, tc, "touch "+sentinel, extra)
		if !r.IsError {
			t.Errorf("%s: expected an error, got %q", name, r.Flatten())
		}
		if _, err := os.Stat(sentinel); err == nil {
			t.Errorf("%s: command ran on the host", name)
		}
	}
	be := rejectingBackend()
	m := newBackendManager(t, be, false)
	check("managed", &ToolContext{WorkingDir: dir, Tasks: m, Exec: be}, "")
	check("managed-bg", &ToolContext{WorkingDir: dir, Tasks: m, Exec: be}, `,"run_in_background":true`)
	check("no-manager", &ToolContext{WorkingDir: dir, Exec: be}, "")
	// A manager that carries no backend must not be trusted when one is selected.
	local, err := NewManager(fmt.Sprintf("be-local-%d", time.Now().UnixNano()))
	if err != nil {
		t.Fatal(err)
	}
	defer local.Cleanup()
	check("local-manager-mismatch", &ToolContext{WorkingDir: dir, Tasks: local, Exec: be}, "")
	t.Setenv("AGENT_CORE_DISABLE_BACKGROUND_TASKS", "1")
	check("bg-disabled", &ToolContext{WorkingDir: dir, Tasks: m, Exec: be}, "")
	check("bg-disabled-no-manager", &ToolContext{WorkingDir: dir, Exec: be}, "")
	if be.count() == 0 {
		t.Error("the backend should have been asked")
	}
	if rm, _ := runMonitor(context.Background(), bashIn("touch "+filepath.Join(dir, "mon"), ""), &ToolContext{WorkingDir: dir, Tasks: local, Exec: be}); !rm.IsError {
		t.Error("Monitor on a backend-less manager must be refused")
	}
	if _, err := os.Stat(filepath.Join(dir, "mon")); err == nil {
		t.Error("Monitor ran on the host")
	}
}

// With no manager on the context (a subagent), a backend still carries Bash.
func TestBackendWithoutManagerUsesBackend(t *testing.T) {
	be := &fakeBackend{run: func(_ context.Context, s ExecSpec) (int, error) {
		fmt.Fprint(s.Output, "via-backend")
		return 0, nil
	}}
	r := runBashTool(t, &ToolContext{WorkingDir: "/w", Exec: be}, "anything", "")
	if r.IsError || !strings.Contains(r.Flatten(), "via-backend") {
		t.Fatalf("got %q", r.Flatten())
	}
	if r := runBashTool(t, &ToolContext{WorkingDir: "/w", Exec: be}, "x", `,"run_in_background":true`); !r.IsError {
		t.Error("background without a manager must be refused")
	}
}

// PTY sessions are refused under a backend, not opened on the host.
func TestBackendRefusesPTY(t *testing.T) {
	dir := t.TempDir()
	sentinel := filepath.Join(dir, "pty")
	be := &fakeBackend{}
	m := newBackendManager(t, be, false)
	for _, tc := range []*ToolContext{
		{WorkingDir: dir, Tasks: m, Exec: be},
		{WorkingDir: dir, Tasks: m}, // a backend manager alone is enough
	} {
		r, _ := NewShellOpen().Call(context.Background(), []byte(fmt.Sprintf(`{"command":%q}`, "touch "+sentinel)), tc)
		if !r.IsError || !strings.Contains(r.Flatten(), "not supported by the configured execution backend") {
			t.Fatalf("PTY: %q", r.Flatten())
		}
	}
	if _, err := os.Stat(sentinel); err == nil {
		t.Error("PTY command ran on the host")
	}
	if be.count() != 0 {
		t.Error("the backend should not have been asked to run a PTY")
	}
}
