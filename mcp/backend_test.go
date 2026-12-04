//go:build !windows

package mcp

import (
	"context"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/tool"
)

// fakeStdioBackend runs an in-process MCP server (fakeServer) behind pipes. It
// records every spec and kill, so tests can prove what was asked of the backend.
type fakeStdioBackend struct {
	mu       sync.Mutex
	specs    []tool.StdioSpec
	procs    []*fakeStdioProc
	startErr error
	gate     chan struct{} // when set, StartStdio blocks until it is closed
	stuck    atomic.Bool   // after a handshake the server stops reading its stdin
	modern   bool          // serve the 2026-07-28 profile instead of the legacy one
	dual     bool          // answer both eras
	seen     []string      // methods the server received, in order (guarded by mu)
	killErr  error         // Kill returns this (after doing its work unless wedged)
	wedged   bool          // Kill does not end the program: Wait never returns
	waitErr  error         // Wait returns this once the program has ended
}

// Exec-only half of the interface, so it is a valid tool.ExecBackend.
func (b *fakeStdioBackend) Start(context.Context, tool.ExecSpec) (tool.ExecProcess, error) {
	return nil, errors.New("exec not used")
}

func (b *fakeStdioBackend) StartStdio(_ context.Context, spec tool.StdioSpec) (tool.StdioProcess, error) {
	b.mu.Lock()
	b.specs = append(b.specs, spec)
	gate := b.gate
	b.mu.Unlock()
	if gate != nil {
		<-gate
	}
	if b.startErr != nil {
		return nil, b.startErr
	}
	cr, sw := io.Pipe() // server -> client
	sr, cw := io.Pipe() // client -> server
	p := &fakeStdioProc{stdin: cw, stdout: cr, srvIn: sr, srvOut: sw, done: make(chan struct{}), killErr: b.killErr, wedged: b.wedged, waitErr: b.waitErr}
	go func() {
		if b.dual {
			fakeDualServer(&gatedReader{r: sr, b: b, stop: p.done}, sw, func(m string) {
				b.mu.Lock()
				b.seen = append(b.seen, m)
				b.mu.Unlock()
			})
		} else if b.modern {
			fakeModernServer(&gatedReader{r: sr, b: b, stop: p.done}, sw)
		} else {
			fakeServer(&gatedReader{r: sr, b: b, stop: p.done}, sw)
		}
		sw.Close()
	}()
	b.mu.Lock()
	b.procs = append(b.procs, p)
	b.mu.Unlock()
	return p, nil
}

func (b *fakeStdioBackend) started() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return len(b.specs)
}

func (b *fakeStdioBackend) proc(i int) *fakeStdioProc {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.procs[i]
}

// gatedReader stops consuming input once the backend is "stuck" (a server that
// has stopped reading its stdin): the client's write then blocks until the process
// is killed.
type gatedReader struct {
	r    io.Reader
	b    *fakeStdioBackend
	stop <-chan struct{}
}

func (g *gatedReader) Read(p []byte) (int, error) {
	for g.b.stuck.Load() {
		select {
		case <-g.stop:
			return 0, io.ErrClosedPipe
		case <-time.After(5 * time.Millisecond):
		}
	}
	return g.r.Read(p)
}

type fakeStdioProc struct {
	stdin  *io.PipeWriter
	stdout *io.PipeReader
	srvIn  *io.PipeReader
	srvOut *io.PipeWriter
	kills  atomic.Int32
	once   sync.Once
	done   chan struct{}

	killErr error
	wedged  bool
	waitErr error
}

func (p *fakeStdioProc) Stdin() io.WriteCloser { return p.stdin }
func (p *fakeStdioProc) Stdout() io.Reader     { return p.stdout }
func (p *fakeStdioProc) Wait() (int, error)    { <-p.done; return 0, p.waitErr }
func (p *fakeStdioProc) Kill() error {
	p.kills.Add(1)
	if p.wedged {
		return p.killErr
	}
	p.once.Do(func() {
		p.srvIn.CloseWithError(io.ErrClosedPipe)
		p.srvOut.Close()
		p.stdin.CloseWithError(io.ErrClosedPipe)
		close(p.done)
	})
	return p.killErr
}

// enforcingStdio declares enforcement of the memory limit.
type enforcingStdio struct{ *fakeStdioBackend }

func (enforcingStdio) EnforcesMemoryLimit() bool { return true }

func shortGrace(t *testing.T) {
	oldG, oldR := stdioGrace, stdioReap
	stdioGrace, stdioReap = 100*time.Millisecond, time.Second
	t.Cleanup(func() { stdioGrace, stdioReap = oldG, oldR })
}

// The server runs through the backend: handshake, tools, a call, and Close ends
// in Kill. Env is the explicit entries only, and a name that could redirect code
// loading is refused before the backend sees anything.
func TestStdioThroughBackend(t *testing.T) {
	shortGrace(t)
	t.Setenv("MCP_HOST_SECRET", "host-only")
	be := &fakeStdioBackend{}
	ctx := context.Background()
	c, err := NewStdioClientWith(ctx, StdioOptions{Backend: be}, "srv", "mcp-server", map[string]string{"TOKEN": "t0k"}, "--stdio", "-v")
	if err != nil {
		t.Fatal(err)
	}
	tools, err := c.Tools(ctx)
	if err != nil || len(tools) != 1 || tools[0].Name() != "mcp__srv__echo" {
		t.Fatalf("tools: %v %v", tools, err)
	}
	res, err := tools[0].Call(ctx, []byte(`{}`), nil)
	if err != nil || !strings.Contains(res.Flatten(), "echoed!") {
		t.Fatalf("call: %q %v", res.Flatten(), err)
	}
	be.mu.Lock()
	spec := be.specs[0]
	be.mu.Unlock()
	if spec.Command != "mcp-server" || strings.Join(spec.Args, " ") != "--stdio -v" {
		t.Errorf("spec = %+v", spec)
	}
	joined := strings.Join(spec.Env, "\n")
	if !strings.Contains(joined, "TOKEN=t0k") || strings.Contains(joined, "MCP_HOST_SECRET") || strings.Contains(joined, "HOME=") {
		t.Errorf("env must be the SDK defaults plus the explicit entries only: %v", spec.Env)
	}
	if spec.MemoryLimit != 0 {
		t.Error("best-effort mode passes no limit")
	}
	var wg sync.WaitGroup
	for i := 0; i < 3; i++ { // idempotent and concurrency-safe
		wg.Add(1)
		go func() { defer wg.Done(); c.Close() }()
	}
	wg.Wait()
	if be.proc(0).kills.Load() < 1 {
		t.Error("Close did not Kill the backend process")
	}
	if _, err := NewStdioClientWith(ctx, StdioOptions{Backend: be}, "srv", "x", map[string]string{"PATH": "/evil"}); err == nil || be.started() != 1 {
		t.Errorf("a code-redirecting variable must be refused before the backend starts anything: %v (starts=%d)", err, be.started())
	}
}

// Nothing falls back to a host process: a rejecting backend and a backend
// without StdioBackend both fail and the command is never run locally.
func TestStdioNeverFallsBackToHost(t *testing.T) {
	sentinel := filepath.Join(t.TempDir(), "host-ran")
	args := []string{"-c", "touch " + sentinel}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	rej := &fakeStdioBackend{startErr: errors.New("backend says no")}
	if _, err := NewStdioClientWith(ctx, StdioOptions{Backend: rej}, "srv", "sh", nil, args...); err == nil || !strings.Contains(err.Error(), "backend says no") {
		t.Fatalf("rejecting backend: %v", err)
	}
	var execOnly tool.ExecBackend = execOnlyBackend{}
	_, err := NewStdioClientWith(ctx, StdioOptions{Backend: execOnly}, "srv", "sh", nil, args...)
	if !errors.Is(err, tool.ErrBackendUnsupported) {
		t.Fatalf("exec-only backend: %v", err)
	}
	time.Sleep(300 * time.Millisecond)
	if _, err := os.Stat(sentinel); err == nil {
		t.Fatal("the server was started on the host")
	}
	// Control: the same command does start locally without a backend.
	if _, err := exec.LookPath("sh"); err != nil {
		t.Skip("no sh")
	}
	NewStdioClientWith(ctx, StdioOptions{}, "srv", "sh", nil, args...)
	waitFor(t, "local control", func() bool { _, err := os.Stat(sentinel); return err == nil })
}

type execOnlyBackend struct{}

func (execOnlyBackend) Start(context.Context, tool.ExecSpec) (tool.ExecProcess, error) {
	return nil, errors.New("unused")
}

// The context bounds the start and the handshake; whatever a slow backend returns
// late is killed, and a failed handshake kills the process.
func TestStdioStartAndHandshakeAreBounded(t *testing.T) {
	shortGrace(t)
	be := &fakeStdioBackend{gate: make(chan struct{})}
	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()
	start := time.Now()
	if _, err := NewStdioClientWith(ctx, StdioOptions{Backend: be}, "srv", "x", nil); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v", err)
	}
	if time.Since(start) > 2*time.Second {
		t.Error("a hanging backend start blocked the caller")
	}
	close(be.gate) // the backend finally returns a process: it must be killed
	waitFor(t, "late process killed", func() bool {
		be.mu.Lock()
		defer be.mu.Unlock()
		return len(be.procs) == 1 && be.procs[0].kills.Load() >= 1
	})

	// A server that never answers the handshake: the call fails and the process is killed.
	be2 := &fakeStdioBackend{}
	be2.stuck.Store(true)
	ctx2, cancel2 := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel2()
	if _, err := NewStdioClientWith(ctx2, StdioOptions{Backend: be2}, "srv", "x", nil); err == nil {
		t.Fatal("handshake succeeded against a stuck server")
	}
	waitFor(t, "stuck server killed", func() bool { return be2.proc(0).kills.Load() >= 1 })
}

// A server that stops reading its input must not block the caller: the cancelled
// write aborts the connection and Kill unblocks it.
func TestStdioBlockedWriteKillsBackendProcess(t *testing.T) {
	shortGrace(t)
	be := &fakeStdioBackend{}
	ctx := context.Background()
	c, err := NewStdioClientWith(ctx, StdioOptions{Backend: be}, "srv", "x", nil)
	if err != nil {
		t.Fatal(err)
	}
	tools, err := c.Tools(ctx)
	if err != nil {
		t.Fatal(err)
	}
	be.stuck.Store(true)
	// The server may already be blocked inside a read and take one more request;
	// after that it consumes nothing, so a following write blocks.
	pre, preCancel := context.WithTimeout(ctx, 200*time.Millisecond)
	_, _ = tools[0].Call(pre, []byte(`{}`), nil)
	preCancel()
	cctx, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
	defer cancel()
	type outcome struct {
		isErr bool
		err   error
	}
	done := make(chan outcome, 1)
	go func() {
		r, err := tools[0].Call(cctx, []byte(`{}`), nil)
		done <- outcome{r.IsError, err}
	}()
	select {
	case o := <-done:
		if o.err == nil && !o.isErr {
			t.Fatal("call succeeded against a stuck server")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the caller blocked on a server that stopped reading")
	}
	waitFor(t, "process killed", func() bool { return be.proc(0).kills.Load() >= 1 })
	c.Close()
}

// Required resource enforcement: a local server is refused, a backend must
// declare enforcement and gets a limit, and none of it starts a host process.
func TestStdioRequiredResourceControl(t *testing.T) {
	shortGrace(t)
	sentinel := filepath.Join(t.TempDir(), "host-ran")
	ctx := context.Background()
	opts := StdioOptions{RequireResourceControl: true}
	if _, err := NewStdioClientWith(ctx, opts, "srv", "sh", nil, "-c", "touch "+sentinel); !errors.Is(err, tool.ErrResourceControl) {
		t.Fatalf("local server under required mode: %v", err)
	}
	time.Sleep(200 * time.Millisecond)
	if _, err := os.Stat(sentinel); err == nil {
		t.Fatal("a local server was started under required resource enforcement")
	}
	// The environment alone is enough, and a typo refuses.
	t.Setenv(tool.ResourceEnforcementEnv, "required")
	if _, err := NewStdioClientWith(ctx, StdioOptions{}, "srv", "sh", nil, "-c", "touch "+sentinel); !errors.Is(err, tool.ErrResourceControl) {
		t.Fatalf("env required: %v", err)
	}
	t.Setenv(tool.ResourceEnforcementEnv, "requird")
	if _, err := NewStdioClientWith(ctx, StdioOptions{}, "srv", "sh", nil, "-c", "touch "+sentinel); err == nil {
		t.Fatal("a mistyped value must refuse")
	}
	t.Setenv(tool.ResourceEnforcementEnv, "")

	plain := &fakeStdioBackend{}
	if _, err := NewStdioClientWith(ctx, StdioOptions{Backend: plain, RequireResourceControl: true}, "srv", "x", nil); !errors.Is(err, tool.ErrResourceControl) || plain.started() != 0 {
		t.Fatalf("a backend that does not declare enforcement: %v (starts=%d)", err, plain.started())
	}
	be := enforcingStdio{&fakeStdioBackend{}}
	c, err := NewStdioClientWith(ctx, StdioOptions{Backend: be, RequireResourceControl: true}, "srv", "x", nil)
	if err != nil {
		t.Fatalf("declaring backend: %v", err)
	}
	defer c.Close()
	be.mu.Lock()
	limit := be.specs[0].MemoryLimit
	be.mu.Unlock()
	if limit == 0 {
		t.Error("the backend must receive a memory limit")
	}
}

func (b *fakeStdioBackend) methods() []string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return append([]string(nil), b.seen...)
}

// What Close reports for a backend-started server: nil only when the backend
// confirmed the end of the program.
func TestRemoteCloseReportsUnconfirmedCleanup(t *testing.T) {
	shortGrace(t)
	killBoom := errors.New("daemon unreachable")
	waitBoom := errors.New("lost the container")
	for _, tc := range []struct {
		name    string
		be      *fakeStdioBackend
		wantErr bool
		contain []string
		absent  []string
	}{
		{name: "clean termination", be: &fakeStdioBackend{}},
		{name: "wait error after a successful kill is not a failure", be: &fakeStdioBackend{waitErr: waitBoom}},
		{name: "kill failure", be: &fakeStdioBackend{killErr: killBoom}, wantErr: true, contain: []string{"daemon unreachable", "kill failed"}},
		{name: "kill failure with a wait error reports both", be: &fakeStdioBackend{killErr: killBoom, waitErr: waitBoom}, wantErr: true, contain: []string{"daemon unreachable", "lost the container"}},
		{name: "unconfirmed termination", be: &fakeStdioBackend{wedged: true}, wantErr: true, contain: []string{"did not report the end", "1s"}, absent: []string{"kill failed"}},
		{name: "kill failure and unconfirmed", be: &fakeStdioBackend{wedged: true, killErr: killBoom}, wantErr: true, contain: []string{"daemon unreachable", "did not report the end"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, err := NewStdioClientWith(context.Background(), StdioOptions{Backend: tc.be}, "srv", "x", nil)
			if err != nil {
				t.Fatal(err)
			}
			// Concurrent and repeated closes all see the same result, and the work is done once.
			const n = 6
			errs := make([]error, n)
			var wg sync.WaitGroup
			start := time.Now()
			for i := 0; i < n; i++ {
				wg.Add(1)
				go func() { defer wg.Done(); errs[i] = c.Close() }()
			}
			wg.Wait()
			if d := time.Since(start); d > 3*time.Second {
				t.Errorf("Close took %v: it must stay bounded by grace+reap", d)
			}
			for i, e := range errs {
				if (e != nil) != tc.wantErr || (e != nil && e.Error() != errs[0].Error()) {
					t.Fatalf("close %d = %v, close 0 = %v, want error=%v", i, e, errs[0], tc.wantErr)
				}
			}
			if again := c.Close(); (again == nil) != (errs[0] == nil) {
				t.Errorf("a later Close = %v, first = %v", again, errs[0])
			}
			if tc.wantErr {
				if !errors.Is(errs[0], ErrCleanupUnconfirmed) {
					t.Errorf("the error must wrap ErrCleanupUnconfirmed: %v", errs[0])
				}
				for _, s := range tc.contain {
					if !strings.Contains(errs[0].Error(), s) {
						t.Errorf("%q missing from %v", s, errs[0])
					}
				}
				for _, s := range tc.absent {
					if strings.Contains(errs[0].Error(), s) {
						t.Errorf("%q must not appear in %v", s, errs[0])
					}
				}
			}
			if k := tc.be.proc(0).kills.Load(); k != 1 {
				t.Errorf("Kill called %d times, want once", k)
			}
		})
	}
}

// A wait error that arrives only because the program was killed must not be
// confused with a failed cleanup, and a server that exits on its own after stdin
// closes is a clean result too.
func TestRemoteCloseAlreadyStopped(t *testing.T) {
	shortGrace(t)
	be := &fakeStdioBackend{}
	c, err := NewStdioClientWith(context.Background(), StdioOptions{Backend: be}, "srv", "x", nil)
	if err != nil {
		t.Fatal(err)
	}
	be.proc(0).Kill() // the program is gone before Close
	if err := c.Close(); err != nil {
		t.Fatalf("an already stopped server is a clean close: %v", err)
	}
}

// A failed handshake leaves the caller without a Client to Close, so the cleanup
// result must come back in the error.
func TestFailedHandshakeReportsUnconfirmedCleanup(t *testing.T) {
	shortGrace(t)
	// A legacy server cannot answer server/discover: the modern handshake fails.
	for name, tc := range map[string]struct {
		be      *fakeStdioBackend
		wantErr bool
	}{
		"confirmed":   {&fakeStdioBackend{}, false},
		"unconfirmed": {&fakeStdioBackend{wedged: true}, true},
	} {
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		_, err := NewStdioClientWith(ctx, StdioOptions{Era: EraModern, Backend: tc.be}, "srv", "x", nil)
		cancel()
		if err == nil {
			t.Fatalf("%s: the modern handshake against a legacy server must fail", name)
		}
		if got := errors.Is(err, ErrCleanupUnconfirmed); got != tc.wantErr {
			t.Errorf("%s: ErrCleanupUnconfirmed = %v, want %v (%v)", name, got, tc.wantErr, err)
		}
		if tc.wantErr && !strings.Contains(err.Error(), "-32601") && !strings.Contains(err.Error(), "method not found") {
			t.Errorf("%s: the handshake failure must stay in the error: %v", name, err)
		}
	}
}
