package mcp

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// scriptedTransport is a fake server side: it records frames the client writes
// and lets the test feed responses, block writes, or end the stream.
type scriptedTransport struct {
	rr     *io.PipeReader // server -> client
	rw     *io.PipeWriter
	blockW chan struct{} // while non-nil, client writes block until closed
	mu     sync.Mutex
	frames []map[string]any
	aborts atomic.Int32
}

func newScripted() *scriptedTransport {
	rr, rw := io.Pipe()
	return &scriptedTransport{rr: rr, rw: rw}
}

// Write implements the client's writer.
func (s *scriptedTransport) Write(p []byte) (int, error) {
	s.mu.Lock()
	b := s.blockW
	s.mu.Unlock()
	if b != nil {
		<-b
	}
	var m map[string]any
	if json.Unmarshal(p, &m) == nil {
		s.mu.Lock()
		s.frames = append(s.frames, m)
		s.mu.Unlock()
	}
	return len(p), nil
}

// Close is the transport abort: it unblocks stuck writes and ends the stream.
func (s *scriptedTransport) Close() error {
	s.aborts.Add(1)
	s.mu.Lock()
	if s.blockW != nil {
		select {
		case <-s.blockW:
		default:
			close(s.blockW)
		}
	}
	s.mu.Unlock()
	s.rw.Close()
	return nil
}

func (s *scriptedTransport) respond(id int, result string) {
	io.WriteString(s.rw, `{"jsonrpc":"2.0","id":`+strconv.Itoa(id)+`,"result":`+result+"}\n")
}

func (s *scriptedTransport) block() {
	s.mu.Lock()
	s.blockW = make(chan struct{})
	s.mu.Unlock()
}

func (s *scriptedTransport) unblock() {
	s.mu.Lock()
	b := s.blockW
	s.blockW = nil
	s.mu.Unlock()
	if b != nil {
		select {
		case <-b:
		default:
			close(b)
		}
	}
}

func (s *scriptedTransport) sent() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.frames)
}

func pendingLen(c *conn) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.pending)
}

// newBareConn builds a conn without the handshake.
func newBareConn(s *scriptedTransport) *conn {
	return newConn(s.rr, s, func() { s.Close() })
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	for d := time.Now().Add(5 * time.Second); time.Now().Before(d); time.Sleep(5 * time.Millisecond) {
		if cond() {
			return
		}
	}
	t.Fatalf("timed out waiting for %s", what)
}

// Every terminal outcome leaves no pending entry behind.
func TestPendingRemovedOnEveryOutcome(t *testing.T) {
	// response
	s := newScripted()
	c := newBareConn(s)
	go func() {
		waitFor(t, "frame", func() bool { return s.sent() == 1 })
		s.respond(1, `{"ok":true}`)
	}()
	if _, err := c.call(context.Background(), "m", nil); err != nil {
		t.Fatal(err)
	}
	if n := pendingLen(c); n != 0 {
		t.Errorf("after response: %d pending", n)
	}
	// rpc error response
	go func() {
		waitFor(t, "frame", func() bool { return s.sent() == 2 })
		io.WriteString(s.rw, `{"jsonrpc":"2.0","id":2,"error":{"code":-1,"message":"no"}}`+"\n")
	}()
	if _, err := c.call(context.Background(), "m", nil); err == nil {
		t.Fatal("expected rpc error")
	}
	if n := pendingLen(c); n != 0 {
		t.Errorf("after rpc error: %d pending", n)
	}
	// context cancellation (server never answers)
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if _, err := c.call(ctx, "m", nil); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v", err)
	}
	if n := pendingLen(c); n != 0 {
		t.Errorf("after timeout: %d pending", n)
	}
	// connection closed while waiting
	errc := make(chan error, 1)
	go func() { _, err := c.call(context.Background(), "m", nil); errc <- err }()
	waitFor(t, "pending call", func() bool { return pendingLen(c) == 1 })
	s.rw.Close()
	if err := <-errc; !errors.Is(err, errClosed) {
		t.Errorf("close err = %v", err)
	}
	if n := pendingLen(c); n != 0 {
		t.Errorf("after close: %d pending", n)
	}
	// and a write failure
	s2 := newScripted()
	c2 := newConn(s2.rr, failingWriter{}, nil)
	if _, err := c2.call(context.Background(), "m", nil); err == nil {
		t.Fatal("expected write error")
	}
	if n := pendingLen(c2); n != 0 {
		t.Errorf("after write error: %d pending", n)
	}
	if _, err := c2.call(context.Background(), "m", nil); !errors.Is(err, errClosed) {
		t.Errorf("a failed connection must fail fast, got %v", err)
	}
}

type failingWriter struct{}

func (failingWriter) Write([]byte) (int, error) { return 0, errors.New("broken pipe") }

// A blocked write must not stop responses to earlier calls from being delivered
// (the old code held the state mutex across the write and deadlocked the reader).
func TestBlockedWriteDoesNotStallResponses(t *testing.T) {
	s := newScripted()
	c := newBareConn(s)
	first := make(chan error, 1)
	go func() { _, err := c.call(context.Background(), "first", nil); first <- err }()
	waitFor(t, "first frame", func() bool { return s.sent() == 1 })

	s.block()
	ctx, cancel := context.WithCancel(context.Background())
	second := make(chan error, 1)
	go func() { _, err := c.call(ctx, "second", nil); second <- err }()
	waitFor(t, "second pending", func() bool { return pendingLen(c) == 2 })

	s.respond(1, `{}`) // must be delivered while the second write is stuck
	select {
	case err := <-first:
		if err != nil {
			t.Fatalf("first: %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("response to the first call was not delivered while a write was blocked")
	}
	cancel()
	if err := <-second; !errors.Is(err, context.Canceled) {
		t.Fatalf("second: %v", err)
	}
}

// A cancelled call whose write is stuck returns promptly, fails the connection,
// aborts the transport, and later calls fail fast.
func TestBlockedWriteCancelledAbortsTransport(t *testing.T) {
	s := newScripted()
	s.block()
	c := newBareConn(s)
	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()
	start := time.Now()
	_, err := c.call(ctx, "m", nil)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v", err)
	}
	if time.Since(start) > 3*time.Second {
		t.Fatal("cancellation was not prompt")
	}
	if s.aborts.Load() == 0 {
		t.Error("transport was not aborted after an interrupted write")
	}
	if n := pendingLen(c); n != 0 {
		t.Errorf("%d pending", n)
	}
	if _, err := c.call(context.Background(), "m", nil); !errors.Is(err, errClosed) {
		t.Errorf("later call: %v", err)
	}
}

// A write that never completes is bounded by writeTimeout even with no deadline.
func TestWriteTimeout(t *testing.T) {
	old := writeTimeout
	writeTimeout = 150 * time.Millisecond
	defer func() { writeTimeout = old }()
	s := newScripted()
	s.block()
	c := newBareConn(s)
	start := time.Now()
	_, err := c.call(context.Background(), "m", nil)
	if err == nil || !strings.Contains(err.Error(), "write timed out") {
		t.Fatalf("err = %v", err)
	}
	if time.Since(start) > 3*time.Second {
		t.Fatal("write timeout not enforced")
	}
	if s.aborts.Load() == 0 {
		t.Error("transport not aborted")
	}
}

// Giving up while queued behind another write sends nothing and keeps the
// connection usable.
func TestCancelWhileQueuedKeepsConnection(t *testing.T) {
	s := newScripted()
	c := newBareConn(s)
	s.block()
	blocked := make(chan error, 1)
	go func() { _, err := c.call(context.Background(), "holder", nil); blocked <- err }()
	waitFor(t, "holder pending", func() bool { return pendingLen(c) == 1 })
	time.Sleep(50 * time.Millisecond) // the holder owns the write semaphore

	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	if _, err := c.call(ctx, "queued", nil); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("queued: %v", err)
	}
	select {
	case <-c.closeCh:
		t.Fatal("a cancelled queued call must not fail the connection")
	default:
	}
	s.unblock() // the holder's write completes; answer it
	waitFor(t, "holder frame", func() bool { return s.sent() >= 1 })
	s.respond(1, `{}`)
	if err := <-blocked; err != nil {
		t.Fatalf("holder: %v", err)
	}
	// Still usable.
	go func() { waitFor(t, "frame 2", func() bool { return s.sent() >= 2 }); s.respond(3, `{}`) }()
	if _, err := c.call(context.Background(), "again", nil); err != nil {
		t.Fatalf("connection should still work: %v", err)
	}
	for _, f := range s.frames {
		if f["method"] == "queued" {
			t.Error("the cancelled call's frame was written")
		}
	}
}

// Close races with in-flight calls and with itself: nothing hangs or panics, the
// transport is closed exactly once.
func TestConcurrentCloseAndCalls(t *testing.T) {
	s := newScripted()
	var closes atomic.Int32
	cl := &countCloser{n: &closes, inner: s}
	c, err := newClientWithConnNoHandshake(s, cl)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		wg.Add(2)
		go func() {
			defer wg.Done()
			c.conn.call(context.Background(), "m", nil)
		}()
		go func() {
			defer wg.Done()
			c.Close()
		}()
	}
	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("deadlock between Close and calls")
	}
	if closes.Load() != 1 {
		t.Errorf("transport closed %d times, want 1", closes.Load())
	}
	if n := pendingLen(c.conn); n != 0 {
		t.Errorf("%d pending", n)
	}
	if err := c.Close(); err != nil {
		t.Errorf("extra Close: %v", err)
	}
}

type countCloser struct {
	n     *atomic.Int32
	inner io.Closer
}

func (c *countCloser) Close() error { c.n.Add(1); return c.inner.Close() }

func newClientWithConnNoHandshake(s *scriptedTransport, closer io.Closer) (*Client, error) {
	return &Client{server: "t", conn: newConn(s.rr, s, func() { closer.Close() }), closer: closer}, nil
}

// An oversized frame (reader error) fails the connection with that cause.
func TestReadErrorFailsPending(t *testing.T) {
	r, w := io.Pipe()
	c := newConn(r, io.Discard, nil)
	errc := make(chan error, 1)
	go func() { _, err := c.call(context.Background(), "m", nil); errc <- err }()
	waitFor(t, "pending", func() bool { return pendingLen(c) == 1 })
	go func() { w.Write([]byte(strings.Repeat("x", 9*1024*1024) + "\n")) }()
	err := <-errc
	if !errors.Is(err, errClosed) || !strings.Contains(err.Error(), "too long") {
		t.Fatalf("err = %v", err)
	}
}

// --- real subprocesses ---

func alive(pid int) bool { return processAlive(pid) }

func waitDead(t *testing.T, pid int, d time.Duration) bool {
	t.Helper()
	for end := time.Now().Add(d); time.Now().Before(end); time.Sleep(20 * time.Millisecond) {
		if !alive(pid) {
			return true
		}
	}
	return !alive(pid)
}

func readPID(t *testing.T, path string) int {
	t.Helper()
	for end := time.Now().Add(5 * time.Second); time.Now().Before(end); time.Sleep(20 * time.Millisecond) {
		if b, err := os.ReadFile(path); err == nil {
			if n, err := strconv.Atoi(strings.TrimSpace(string(b))); err == nil {
				return n
			}
		}
	}
	t.Fatalf("no pid in %s", path)
	return 0
}

// A server that starts a background child: Close must not leave the child, in
// both the cooperative case (exits when stdin closes) and the stubborn one
// (ignores stdin and must be killed).
func TestStdioCloseKillsDescendants(t *testing.T) {
	if os.PathSeparator == '\\' {
		t.Skip("process groups are Unix-only")
	}
	for _, mode := range []string{"cooperative", "stubborn"} {
		t.Run(mode, func(t *testing.T) {
			dir := t.TempDir()
			pidFile := filepath.Join(dir, "child.pid")
			tail := `exec /bin/cat >/dev/null`
			if mode == "stubborn" {
				tail = `trap '' HUP PIPE; while :; do /bin/sleep 1; done`
			}
			script := `read l
echo '{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05","capabilities":{}}}'
read l
/bin/sleep 300 &
echo $! > ` + pidFile + `
` + tail
			old1, old2 := stdioGrace, stdioReap
			stdioGrace, stdioReap = 400*time.Millisecond, 5*time.Second
			defer func() { stdioGrace, stdioReap = old1, old2 }()

			c, err := NewStdioClient(context.Background(), "d", "/bin/sh", nil, "-c", script)
			if err != nil {
				t.Fatal(err)
			}
			child := readPID(t, pidFile)
			if !alive(child) {
				t.Fatal("the descendant should be running before Close")
			}
			start := time.Now()
			c.Close()
			if time.Since(start) > 10*time.Second {
				t.Fatalf("Close took %s", time.Since(start))
			}
			if !waitDead(t, child, 3*time.Second) {
				syscallKill(child)
				t.Fatalf("%s: descendant %d survived Close", mode, child)
			}
			if sc := c.closer.(*stdioCloser); sc.cmd.ProcessState == nil {
				t.Error("server was not reaped")
			}
		})
	}
}

// A server that stops reading stdin: a call whose write blocks returns on its
// context, the server and its descendants are killed.
func TestStdioStuckServerIsKilledOnBlockedWrite(t *testing.T) {
	dir := t.TempDir()
	pidFile := filepath.Join(dir, "child.pid")
	// Answers the handshake, starts a child, then never reads stdin again.
	script := `read l
echo '{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05","capabilities":{}}}'
read l
/bin/sleep 300 &
echo $! > ` + pidFile + `
exec /bin/sleep 300`
	c, err := NewStdioClient(context.Background(), "s", "/bin/sh", nil, "-c", script)
	if err != nil {
		t.Fatal(err)
	}
	child := readPID(t, pidFile)
	big := json.RawMessage(`"` + strings.Repeat("a", 1<<20) + `"`) // far beyond the pipe buffer
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()
	start := time.Now()
	_, err = c.conn.call(ctx, "tools/call", map[string]any{"arguments": big})
	if err == nil {
		t.Fatal("expected an error")
	}
	if time.Since(start) > 5*time.Second {
		t.Fatalf("blocked write held the caller for %s", time.Since(start))
	}
	if !waitDead(t, child, 5*time.Second) {
		syscallKill(child)
		t.Fatal("descendant survived the abort")
	}
	c.Close()
}

var _ = bufio.NewReader
