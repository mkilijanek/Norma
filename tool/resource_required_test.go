//go:build linux

package tool

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// Where these tests stand: they exercise every refusal stage of required mode.
// The kernel cgroup tier itself is usually unavailable on CI runners, so the
// failure stages are reached with a tier whose directories are ordinary
// directories (the existing fakeTier trick): the group is "created", then the
// kernel refuses to launch into it because it is not a cgroup. Positive
// execution with real kernel enforcement is covered by the existing
// TestCgroupKernel* tests, which skip unless a delegated cgroup is present; this
// file claims nothing about kernel enforcement.

// markerCmd writes a marker file when it actually runs.
func markerCmd(t *testing.T) (cmd, marker string) {
	marker = filepath.Join(t.TempDir(), "ran")
	return "touch " + marker, marker
}

func ran(marker string) bool { _, err := os.Stat(marker); return err == nil }

// requiredManager is a manager in required mode whose tier is tier, without going
// through the host probe (which depends on the machine running the tests).
func requiredManager(t *testing.T, tier *cgroupTier) *Manager {
	t.Helper()
	m, err := NewManagerWithOptions(fmt.Sprintf("req-test-%d", time.Now().UnixNano()), ManagerOptions{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(m.Cleanup)
	m.requireRes = true
	m.cgroups = tier
	return m
}

func TestResourceControlRequiredEnv(t *testing.T) {
	cases := []struct {
		env      string
		explicit bool
		want     bool
		bad      bool
	}{
		{"", false, false, false},
		{"", true, true, false},
		{"best-effort", false, false, false},
		{"best-effort", true, true, false}, // the environment never weakens the host's setting
		{"required", false, true, false},
		{"REQUIRED", false, true, false},
		{"requird", false, false, true}, // a typo is an error, not best-effort
		{"strict", true, false, true},
	}
	for _, c := range cases {
		t.Setenv(ResourceEnforcementEnv, c.env)
		got, err := ResourceControlRequired(c.explicit)
		if (err != nil) != c.bad || (!c.bad && got != c.want) {
			t.Errorf("env=%q explicit=%v: got %v, %v", c.env, c.explicit, got, err)
		}
	}
}

// Stage 1: the tier cannot exist on this host. Required mode refuses to build the
// manager; best-effort mode is untouched and still runs the command (control).
func TestRequiredRefusesWhenCgroupTierUnavailable(t *testing.T) {
	for name, env := range map[string]map[string]string{
		"cgroup tier off": {cgroupEnv: "off"},
		"memory cap off":  {memCapEnv: "off"},
	} {
		t.Run(name, func(t *testing.T) {
			for k, v := range env {
				t.Setenv(k, v)
			}
			cmd, marker := markerCmd(t)

			be, err := NewManagerWithOptions("be-ctl-"+strings.ReplaceAll(name, " ", "-"), ManagerOptions{})
			if err != nil {
				t.Fatal(err)
			}
			defer be.Cleanup()
			tk, err := be.Spawn(SpawnSpec{Command: cmd, WorkingDir: t.TempDir()})
			if err != nil {
				t.Fatalf("best-effort control: %v", err)
			}
			<-tk.done
			if !ran(marker) {
				t.Fatal("control: the best-effort command should run")
			}
			os.Remove(marker)

			_, err = NewManagerWithOptions("req-"+strings.ReplaceAll(name, " ", "-"), ManagerOptions{RequireResourceControl: true})
			if !errors.Is(err, ErrResourceControl) {
				t.Fatalf("required manager: err = %v", err)
			}
			t.Setenv(ResourceEnforcementEnv, "required") // the environment alone is enough
			if _, err := NewManagerWithOptions("req-env", ManagerOptions{}); !errors.Is(err, ErrResourceControl) {
				t.Fatalf("env-required manager: err = %v", err)
			}
		})
	}
}

// Stage 2: the tier exists but a task group cannot be created.
func TestRequiredSetupErrorRefusesWithoutRunning(t *testing.T) {
	tier := &cgroupTier{base: filepath.Join(t.TempDir(), "missing", "cg"), pol: memPolicy{PerTask: 1 << 30, Total: 2 << 30}}
	m := requiredManager(t, tier)
	cmd, marker := markerCmd(t)
	_, err := m.Spawn(SpawnSpec{Command: cmd, WorkingDir: t.TempDir()})
	if !errors.Is(err, ErrResourceControl) || !strings.Contains(err.Error(), "task group setup") {
		t.Fatalf("err = %v", err)
	}
	time.Sleep(100 * time.Millisecond)
	if ran(marker) {
		t.Fatal("the command ran although the task group could not be set up")
	}
	if ents, _ := os.ReadDir(m.dir); len(ents) != 0 {
		t.Errorf("output file left behind: %v", ents)
	}
}

// Stage 3: the group is set up but the kernel refuses the launch into it. Best
// effort retries outside the group (TestSpawnFallsBackWhenKernelRejectsCgroup);
// required mode must not, must discard the group, and must clean up the output.
func TestRequiredLaunchErrorHasNoFallback(t *testing.T) {
	tier, dir := fakeTier(t)
	m := requiredManager(t, tier)
	cmd, marker := markerCmd(t)
	_, err := m.Spawn(SpawnSpec{Command: cmd, WorkingDir: t.TempDir()})
	if !errors.Is(err, ErrResourceControl) || !strings.Contains(err.Error(), "launch into task group") {
		t.Fatalf("err = %v", err)
	}
	time.Sleep(100 * time.Millisecond)
	if ran(marker) {
		t.Fatal("the command ran outside its cgroup after the launch failed")
	}
	// (The group directory itself is not checked: on a real cgroup filesystem
	// discard's rmdir removes it, but this stand-in directory holds the plain files
	// the limits were written to, so rmdir cannot succeed here.)
	_ = dir
	if ents, _ := os.ReadDir(m.dir); len(ents) != 0 {
		t.Errorf("output file left behind: %v", ents)
	}
	// The manager stays usable for the next decision (no wedged state).
	if _, err := m.Spawn(SpawnSpec{Command: cmd, WorkingDir: t.TempDir()}); !errors.Is(err, ErrResourceControl) {
		t.Errorf("second spawn: %v", err)
	}
}

// A manager without any tier never starts a command in required mode.
func TestRequiredNilTierRefuses(t *testing.T) {
	m := requiredManager(t, nil)
	cmd, marker := markerCmd(t)
	if _, err := m.Spawn(SpawnSpec{Command: cmd, WorkingDir: t.TempDir()}); !errors.Is(err, ErrResourceControl) {
		t.Fatalf("err = %v", err)
	}
	time.Sleep(100 * time.Millisecond)
	if ran(marker) {
		t.Fatal("ran without a tier")
	}
}

// Bash never falls back to a best-effort or unguarded path in required mode, for
// a session without a manager (a subagent), with an untrusted best-effort manager
// and with background tasks disabled. Required mode is requested three ways: the
// flag, the environment alone, and (as a refusal) a mistyped environment value.
func TestRequiredBashHasNoFallbackPath(t *testing.T) {
	defer resetRequiredSyncManager()()
	t.Setenv(cgroupEnv, "off") // required mode cannot be satisfied here
	bash := NewBash()
	run := func(tc *ToolContext, command string) Result {
		r, err := bash.Call(context.Background(), []byte(`{"command":`+quote(command)+`}`), tc)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	cmd, marker := markerCmd(t)

	// Control: best-effort runs it.
	if r := run(&ToolContext{WorkingDir: t.TempDir()}, cmd); r.IsError || !ran(marker) {
		t.Fatalf("control: %q ran=%v", r.Flatten(), ran(marker))
	}
	os.Remove(marker)

	be, err := NewManagerWithOptions("be-route", ManagerOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer be.Cleanup()
	cases := []struct {
		name  string
		env   string // NORMA_RESOURCE_ENFORCEMENT
		bgOff bool
		tc    func() *ToolContext
		want  string
	}{
		{"flag, no manager", "", false, func() *ToolContext { return &ToolContext{RequireResources: true} }, ErrResourceControl.Error()},
		{"flag, best-effort manager", "", false, func() *ToolContext { return &ToolContext{RequireResources: true, Tasks: be} }, ErrResourceControl.Error()},
		{"flag, background tasks disabled", "", true, func() *ToolContext { return &ToolContext{RequireResources: true, Tasks: be} }, ErrResourceControl.Error()},
		{"env only, no manager", "required", false, func() *ToolContext { return &ToolContext{} }, ErrResourceControl.Error()},
		{"env only, nil tool context", "required", false, func() *ToolContext { return nil }, ErrResourceControl.Error()},
		{"env only, best-effort manager", "required", false, func() *ToolContext { return &ToolContext{Tasks: be} }, ErrResourceControl.Error()},
		{"env typo", "requird", false, func() *ToolContext { return &ToolContext{} }, ResourceEnforcementEnv},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Setenv(ResourceEnforcementEnv, c.env)
			if c.bgOff {
				t.Setenv("AGENT_CORE_DISABLE_BACKGROUND_TASKS", "1")
			}
			tc := c.tc()
			if tc != nil {
				tc.WorkingDir = t.TempDir()
			}
			r := run(tc, cmd)
			if !r.IsError || !strings.Contains(r.Flatten(), c.want) {
				t.Errorf("%q", r.Flatten())
			}
			time.Sleep(50 * time.Millisecond)
			if ran(marker) {
				t.Fatal("the command ran under required resource enforcement")
			}
		})
	}
	// Background launch is refused too.
	r, _ := bash.Call(context.Background(), []byte(`{"command":`+quote(cmd)+`,"run_in_background":true}`), &ToolContext{WorkingDir: t.TempDir(), RequireResources: true})
	if !r.IsError || ran(marker) {
		t.Errorf("background: %q ran=%v", r.Flatten(), ran(marker))
	}
}

func quote(s string) string { return fmt.Sprintf("%q", s) }

// A required-mode manager is used as given: the session's own manager runs the
// command (here through a fake tier that makes launch fail, which proves the call
// reached that manager's required Spawn rather than a fallback).
func TestRequiredBashUsesSessionManager(t *testing.T) {
	tier, _ := fakeTier(t)
	m := requiredManager(t, tier)
	cmd, marker := markerCmd(t)
	r, err := NewBash().Call(context.Background(), []byte(`{"command":`+quote(cmd)+`}`), &ToolContext{WorkingDir: t.TempDir(), RequireResources: true, Tasks: m})
	if err != nil {
		t.Fatal(err)
	}
	if !r.IsError || !strings.Contains(r.Flatten(), "launch into task group") {
		t.Fatalf("got %q", r.Flatten())
	}
	if ran(marker) {
		t.Fatal("ran outside the cgroup")
	}
}

// Host subprocess tools outside any cgroup are refused.
func TestRequiredRefusesPTYAndMonitor(t *testing.T) {
	be, err := NewManagerWithOptions("be-pty", ManagerOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer be.Cleanup()
	tc := &ToolContext{WorkingDir: t.TempDir(), RequireResources: true, Tasks: be}
	if _, r := sessManager(tc); r == nil || !strings.Contains(r.Flatten(), "required resource enforcement") {
		t.Errorf("PTY via ToolContext: %v", r)
	}
	req := requiredManager(t, nil)
	if _, r := sessManager(&ToolContext{Tasks: req}); r == nil {
		t.Error("PTY via a required manager must be refused")
	}
	if _, err := req.openSession("true", t.TempDir(), nil, 0, 0, "", nil); !errors.Is(err, ErrResourceControl) {
		t.Errorf("openSession: %v", err)
	}
	cmd, marker := markerCmd(t)
	r, _ := NewMonitor().Call(context.Background(), []byte(`{"command":`+quote(cmd)+`,"description":"d"}`), tc)
	if !r.IsError || !strings.Contains(r.Flatten(), ErrResourceControl.Error()) {
		t.Errorf("Monitor: %q", r.Flatten())
	}
	time.Sleep(50 * time.Millisecond)
	if ran(marker) {
		t.Error("Monitor ran on a best-effort manager under required mode")
	}
}

// enforcingBackend declares that it enforces the limit at its own boundary.
type enforcingBackend struct{ *fakeBackend }

func (enforcingBackend) EnforcesMemoryLimit() bool { return true }

// Remote backends: a guest-side sampler never satisfies required mode, a backend
// that declares enforcement receives the limit, and none runs on the host.
func TestRequiredWithBackend(t *testing.T) {
	plain := &fakeBackend{}
	if _, err := NewManagerWithOptions("be-plain", ManagerOptions{Backend: plain, RequireResourceControl: true}); !errors.Is(err, ErrResourceControl) {
		t.Fatalf("a backend that does not declare enforcement was accepted: %v", err)
	}
	// Through the tool: refused, and the backend never sees the command.
	cmd, marker := markerCmd(t)
	r, _ := NewBash().Call(context.Background(), []byte(`{"command":`+quote(cmd)+`}`), &ToolContext{WorkingDir: t.TempDir(), RequireResources: true, Exec: plain})
	if !r.IsError || !strings.Contains(r.Flatten(), ErrResourceControl.Error()) || plain.count() != 0 {
		t.Errorf("plain backend: %q starts=%d", r.Flatten(), plain.count())
	}

	fb := &fakeBackend{run: func(ctx context.Context, spec ExecSpec) (int, error) {
		fmt.Fprint(spec.Output, "from-backend")
		return 0, nil
	}}
	be := enforcingBackend{fb}
	r, _ = NewBash().Call(context.Background(), []byte(`{"command":`+quote(cmd)+`}`), &ToolContext{WorkingDir: t.TempDir(), RequireResources: true, Exec: be})
	if r.IsError || !strings.Contains(r.Flatten(), "from-backend") {
		t.Fatalf("declaring backend: %q", r.Flatten())
	}
	if fb.count() != 1 || fb.last().MemoryLimit == 0 {
		t.Errorf("the backend must receive a memory limit: starts=%d spec=%+v", fb.count(), fb.last())
	}
	if ran(marker) {
		t.Error("ran on the host")
	}
	// Best-effort mode does not pass a limit.
	m, err := NewManagerWithOptions("be-nolimit", ManagerOptions{Backend: fb, ForegroundOnly: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Cleanup()
	tk, err := m.Spawn(SpawnSpec{Command: "x", WorkingDir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	<-tk.done
	if fb.last().MemoryLimit != 0 {
		t.Errorf("best-effort spec carries a limit: %d", fb.last().MemoryLimit)
	}
}

// A zero limit would read as "not required" at the backend, so required mode
// refuses to hand one over.
func TestRequiredWithBackendNeedsALimit(t *testing.T) {
	t.Setenv(memCapEnv, "off")
	be := enforcingBackend{&fakeBackend{}}
	if _, err := NewManagerWithOptions("be-nolim", ManagerOptions{Backend: be, RequireResourceControl: true}); !errors.Is(err, ErrResourceControl) {
		t.Fatalf("err = %v", err)
	}
	cmd, _ := markerCmd(t)
	r, _ := NewBash().Call(context.Background(), []byte(`{"command":`+quote(cmd)+`}`), &ToolContext{WorkingDir: t.TempDir(), RequireResources: true, Exec: be})
	if !r.IsError || be.count() != 0 {
		t.Errorf("%q starts=%d", r.Flatten(), be.count())
	}
}

// The environment switch alone refuses the PTY shell and Monitor on a
// best-effort manager, and so does a mistyped value.
func TestRequiredByEnvironmentRefusesPTYAndMonitor(t *testing.T) {
	be, err := NewManagerWithOptions("be-envpty", ManagerOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer be.Cleanup()
	cmd, marker := markerCmd(t)
	for _, env := range []string{"required", "requird"} {
		t.Run(env, func(t *testing.T) {
			t.Setenv(ResourceEnforcementEnv, env)
			tc := &ToolContext{WorkingDir: t.TempDir(), Tasks: be}
			if _, r := sessManager(tc); r == nil || !strings.Contains(r.Flatten(), "required resource enforcement") {
				t.Errorf("PTY: %v", r)
			}
			r, _ := NewMonitor().Call(context.Background(), []byte(`{"command":`+quote(cmd)+`,"description":"d"}`), tc)
			if !r.IsError {
				t.Errorf("Monitor accepted: %q", r.Flatten())
			}
			time.Sleep(50 * time.Millisecond)
			if ran(marker) {
				t.Error("Monitor ran on a best-effort manager")
			}
		})
	}
}
