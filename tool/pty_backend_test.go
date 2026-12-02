//go:build !windows

package tool

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// fakePTYBackend is an in-memory terminal: it echoes input back as
// "echo:<input>", records everything, and lets a test end the session itself.
type fakePTYBackend struct {
	*fakeBackend
	startErr error
	waitErr  error
	exit     int
	mu       sync.Mutex
	specs    []PTYSpec
	procs    []*fakePTY
}

func (b *fakePTYBackend) StartPTY(ctx context.Context, spec PTYSpec) (PTYProcess, error) {
	b.mu.Lock()
	b.specs = append(b.specs, spec)
	b.mu.Unlock()
	if b.startErr != nil {
		return nil, b.startErr
	}
	pr, pw := io.Pipe()
	p := &fakePTY{b: b, pr: pr, pw: pw, done: make(chan struct{})}
	go pw.Write([]byte("ready> "))
	b.mu.Lock()
	b.procs = append(b.procs, p)
	b.mu.Unlock()
	return p, nil
}

func (b *fakePTYBackend) proc(i int) *fakePTY {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.procs[i]
}

type fakePTY struct {
	b     *fakePTYBackend
	pr    *io.PipeReader
	pw    *io.PipeWriter
	once  sync.Once
	kills atomic.Int32
	done  chan struct{}
	mu    sync.Mutex
	in    []byte
}

func (p *fakePTY) Read(b []byte) (int, error) { return p.pr.Read(b) }
func (p *fakePTY) Write(b []byte) (int, error) {
	p.mu.Lock()
	p.in = append(p.in, b...)
	p.mu.Unlock()
	go p.pw.Write([]byte("echo:" + string(b)))
	return len(b), nil
}
func (p *fakePTY) Wait() (int, error) { <-p.done; return p.b.exit, p.b.waitErr }
func (p *fakePTY) Kill() error {
	p.kills.Add(1)
	p.once.Do(func() { p.pw.Close(); close(p.done) })
	return nil
}
func (p *fakePTY) finish() { p.once.Do(func() { p.pw.Close(); close(p.done) }) } // the program exits by itself
func (p *fakePTY) input() string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return string(p.in)
}

func ptyTC(m *Manager, b ExecBackend) *ToolContext {
	return &ToolContext{WorkingDir: "/work", Tasks: m, Exec: b, Env: []string{"K=V"}}
}

func call(t *testing.T, c CoreTool, tc *ToolContext, in string) (Result, map[string]any) {
	t.Helper()
	r, err := c.Call(context.Background(), json.RawMessage(in), tc)
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	_ = json.Unmarshal([]byte(r.Flatten()), &m)
	return r, m
}

func waitFor(t *testing.T, what string, f func() bool) {
	t.Helper()
	for i := 0; i < 500; i++ {
		if f() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

// A PTY session runs through the backend: open, read, send, exit code, close.
func TestPTYThroughBackend(t *testing.T) {
	be := &fakePTYBackend{fakeBackend: &fakeBackend{}, exit: 7}
	m := newBackendManager(t, be, false)
	tc := ptyTC(m, be)

	r, o := call(t, NewShellOpen(), tc, `{"command":"python3 -q","rows":30,"cols":100}`)
	if r.IsError {
		t.Fatalf("open: %s", r.Flatten())
	}
	sid, _ := o["session_id"].(string)
	be.mu.Lock()
	spec := be.specs[0]
	be.mu.Unlock()
	if spec.Command != "python3 -q" || spec.Dir != "/work" || spec.Rows != 30 || spec.Cols != 100 {
		t.Errorf("spec = %+v", spec)
	}
	if !contains(spec.Env, "K=V") || contains(spec.Env, "HOME="+os.Getenv("HOME")) {
		t.Errorf("env must be the SDK defaults plus the host's entries only: %v", spec.Env)
	}
	if be.count() != 0 {
		t.Error("the plain exec path was used for a PTY")
	}

	call(t, NewShellSend(), tc, fmt.Sprintf(`{"session_id":%q,"text":"1+1","submit":true,"wait":false}`, sid))
	p := be.proc(0)
	waitFor(t, "input", func() bool { return strings.Contains(p.input(), "1+1") })
	waitFor(t, "echo", func() bool {
		// since_cursor 0 reads the whole buffer each time; a plain read advances the
		// session's cursor and could step past output that arrives a moment later.
		_, rd := call(t, NewShellRead(), tc, fmt.Sprintf(`{"session_id":%q,"since_cursor":0}`, sid))
		out, _ := rd["output"].(string)
		return strings.Contains(out, "ready>") && strings.Contains(out, "echo:1+1")
	})

	p.finish() // the program exits
	waitFor(t, "exit", func() bool {
		_, rd := call(t, NewShellRead(), tc, fmt.Sprintf(`{"session_id":%q,"since_cursor":0}`, sid))
		return rd["running"] == false
	})
	_, co := call(t, NewShellClose(), tc, fmt.Sprintf(`{"session_id":%q}`, sid))
	if co["exit_code"] != float64(7) {
		t.Errorf("exit code 7 not reported: %v", co)
	}
}

func contains(l []string, s string) bool {
	for _, x := range l {
		if x == s {
			return true
		}
	}
	return false
}

// Kill is how closing ends a session; closing the manager kills every session.
func TestPTYCloseAndCleanupKill(t *testing.T) {
	be := &fakePTYBackend{fakeBackend: &fakeBackend{}}
	m := newBackendManager(t, be, false)
	tc := ptyTC(m, be)
	_, o := call(t, NewShellOpen(), tc, `{"command":"a"}`)
	call(t, NewShellOpen(), tc, `{"command":"b"}`)
	call(t, NewShellClose(), tc, fmt.Sprintf(`{"session_id":%q}`, o["session_id"]))
	if be.proc(0).kills.Load() < 1 {
		t.Error("shell_close did not kill the backend process")
	}
	m.Cleanup()
	if be.proc(1).kills.Load() < 1 {
		t.Error("Cleanup did not kill the remaining session")
	}
	be.proc(0).Kill() // idempotent
}

// A backend error at Wait is shown, not mapped to a quiet exit.
func TestPTYBackendWaitErrorIsVisible(t *testing.T) {
	be := &fakePTYBackend{fakeBackend: &fakeBackend{}, waitErr: errors.New("vm lost")}
	m := newBackendManager(t, be, false)
	tc := ptyTC(m, be)
	_, o := call(t, NewShellOpen(), tc, `{"command":"x"}`)
	sid := o["session_id"]
	be.proc(0).finish()
	waitFor(t, "backend error", func() bool {
		_, rd := call(t, NewShellRead(), tc, fmt.Sprintf(`{"session_id":%q,"since_cursor":0}`, sid))
		out, _ := rd["output"].(string)
		return strings.Contains(out, "execution backend error: vm lost")
	})
}

// Nothing falls back to a host PTY: a rejecting backend, a backend without PTY
// support, and a manager without the backend all leave no host process.
func TestPTYNeverFallsBackToHost(t *testing.T) {
	sentinel := filepath.Join(t.TempDir(), "host-ran")
	cmd := fmt.Sprintf(`{"command":"touch %s; sleep 1"}`, sentinel)
	wd := t.TempDir() // a real directory, so a host launch would really run the command
	mk := func(m *Manager, b ExecBackend) *ToolContext {
		tc := ptyTC(m, b)
		tc.WorkingDir = wd
		return tc
	}

	rej := &fakePTYBackend{fakeBackend: &fakeBackend{}, startErr: errors.New("backend says no")}
	m := newBackendManager(t, rej, false)
	r, _ := call(t, NewShellOpen(), mk(m, rej), cmd)
	if !r.IsError || !strings.Contains(r.Flatten(), "backend says no") {
		t.Errorf("rejecting: %q", r.Flatten())
	}

	exec := &fakeBackend{} // exec only, no PTYBackend
	m2 := newBackendManager(t, exec, false)
	r, _ = call(t, NewShellOpen(), mk(m2, exec), cmd)
	if !r.IsError || !strings.Contains(r.Flatten(), ErrBackendUnsupported.Error()) {
		t.Errorf("no PTY support: %q", r.Flatten())
	}

	local, err := NewManagerWithOptions("pty-local", ManagerOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer local.Cleanup()
	r, _ = call(t, NewShellOpen(), mk(local, rej), cmd) // backend selected, manager without it
	if !r.IsError {
		t.Errorf("manager without the backend: %q", r.Flatten())
	}
	time.Sleep(1200 * time.Millisecond)
	if _, err := os.Stat(sentinel); err == nil {
		t.Fatal("a command ran on the host")
	}
	// Control: the same command does run locally through the host PTY.
	r, _ = call(t, NewShellOpen(), &ToolContext{WorkingDir: t.TempDir(), Tasks: local}, cmd)
	if r.IsError {
		t.Skipf("host PTY unavailable here: %s", r.Flatten())
	}
	waitFor(t, "local control", func() bool { _, err := os.Stat(sentinel); return err == nil })
}

// Under required resource enforcement a backend PTY needs a manager that checked
// the backend's declaration, and receives the limit.
func TestPTYRequiredWithBackend(t *testing.T) {
	plain := &fakePTYBackend{fakeBackend: &fakeBackend{}}
	if _, err := NewManagerWithOptions("pty-req-plain", ManagerOptions{Backend: plain, RequireResourceControl: true}); !errors.Is(err, ErrResourceControl) {
		t.Fatalf("undeclared backend accepted: %v", err)
	}
	be := struct {
		*fakePTYBackend
		enforcing
	}{&fakePTYBackend{fakeBackend: &fakeBackend{}}, enforcing{}}
	m, err := NewManagerWithOptions("pty-req", ManagerOptions{Backend: be, RequireResourceControl: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Cleanup()
	r, _ := call(t, NewShellOpen(), &ToolContext{WorkingDir: "/w", Tasks: m, Exec: be, RequireResources: true}, `{"command":"x"}`)
	if r.IsError {
		t.Fatalf("required + declaring backend: %s", r.Flatten())
	}
	if be.specs[0].MemoryLimit == 0 {
		t.Error("the PTY must receive the memory limit")
	}
	// A mistyped environment value (set after the manager was built) refuses too.
	t.Setenv(ResourceEnforcementEnv, "requird")
	r, _ = call(t, NewShellOpen(), &ToolContext{WorkingDir: "/w", Tasks: m, Exec: be}, `{"command":"x"}`)
	if !r.IsError {
		t.Errorf("env typo accepted: %q", r.Flatten())
	}
	t.Setenv(ResourceEnforcementEnv, "")
	// A best-effort manager with the same backend is refused under required mode.
	bm := newBackendManager(t, be, false)
	r, _ = call(t, NewShellOpen(), &ToolContext{Tasks: bm, Exec: be, RequireResources: true}, `{"command":"x"}`)
	if !r.IsError || !strings.Contains(r.Flatten(), ErrResourceControl.Error()) {
		t.Errorf("best-effort manager under required: %q", r.Flatten())
	}
}

type enforcing struct{}

func (enforcing) EnforcesMemoryLimit() bool { return true }
