package mcp

import (
	"context"
	"io"
	"os/exec"
	"sync"
	"time"

	"github.com/mkilijanek/Norma/internal/envscrub"
)

// Shutdown timing for a stdio server: after its stdin is closed it gets
// stdioGrace to exit on its own; then its whole process group is killed and the
// process is reaped within stdioReap. Variables so tests can shorten them.
var (
	stdioGrace = 1500 * time.Millisecond
	stdioReap  = 5 * time.Second
)

// stdioCloser shuts down a spawned MCP server process, its pipes and the
// processes it started.
//
// Ownership: the closer owns the child, its stdin and its process group. The
// group is always killed, also after a clean exit, so a server that left
// background children does not leak them. A descendant that deliberately left the
// group (setsid) is not reached; that needs a container or cgroup, which a
// backend provides.
type stdioCloser struct {
	cmd   *exec.Cmd
	stdin io.Closer

	once sync.Once
	done chan struct{} // closed when cmd.Wait has returned
}

// Close is idempotent and safe for concurrent use; later calls wait for the first.
func (s *stdioCloser) Close() error {
	s.once.Do(func() {
		if s.stdin != nil {
			s.stdin.Close()
		}
		if s.cmd == nil || s.cmd.Process == nil {
			return
		}
		pid := s.cmd.Process.Pid
		select {
		case <-s.done:
		case <-time.After(stdioGrace):
		}
		killTree(pid) // the group, whether or not the server exited
		select {
		case <-s.done:
		case <-time.After(stdioReap):
		}
	})
	return nil
}

// NewStdioClient spawns an MCP server as a subprocess, performs the handshake,
// and returns a connected Client (FR-10.1). Call Close to terminate it: stdin is
// closed, the server gets a short grace period, then its process group is killed.
//
// env holds extra environment variables (e.g. API tokens an MCP server needs)
// applied on top of the parent process environment; pass nil for none. Names
// that can redirect code loading (PATH, LD_*, NODE_OPTIONS, ...) are refused
// unless listed in NORMA_MCP_ENV_ALLOW.
//
// ctx bounds the handshake only; the server outlives it until Close. A write to
// a server that stops reading its input is bounded and, when it cannot proceed,
// ends the connection and kills the server rather than blocking the caller.
func NewStdioClient(ctx context.Context, server, command string, env map[string]string, args ...string) (*Client, error) {
	if err := validateEnv(server, env); err != nil {
		return nil, err
	}
	cmd := exec.Command(command, args...)
	if len(env) > 0 || envscrub.Enabled() {
		cmd.Env = envscrub.Environ()
		for k, v := range env {
			cmd.Env = append(cmd.Env, k+"="+v)
		}
	}
	setProcessGroup(cmd)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	closer := &stdioCloser{cmd: cmd, stdin: stdin, done: make(chan struct{})}
	go func() { _ = cmd.Wait(); close(closer.done) }()
	c := &Client{
		server: server,
		// abort unblocks a stuck write: close stdin and kill the group, without
		// waiting (it runs on a failing caller's path).
		conn:   newConn(stdout, stdin, func() { _ = stdin.Close(); killTree(cmd.Process.Pid) }),
		closer: closer,
	}
	if err := c.initialize(ctx); err != nil {
		c.Close()
		return nil, err
	}
	return c, nil
}

// newClientWithConn builds a Client over an arbitrary transport (used by tests).
// A non-nil closer is also the transport's abort function.
func newClientWithConn(ctx context.Context, server string, r io.Reader, w io.Writer, closer io.Closer) (*Client, error) {
	var abort func()
	if closer != nil {
		abort = func() { _ = closer.Close() }
	}
	c := &Client{server: server, conn: newConn(r, w, abort), closer: closer}
	if err := c.initialize(ctx); err != nil {
		c.Close()
		return nil, err
	}
	return c, nil
}
