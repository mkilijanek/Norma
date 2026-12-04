package mcp

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"sort"
	"sync"
	"time"

	"github.com/mkilijanek/Norma/internal/envscrub"
	"github.com/mkilijanek/Norma/tool"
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

// StdioOptions selects where an MCP stdio server runs and under which resource
// policy. The zero value is a local process with best-effort behaviour, exactly
// what NewStdioClient does.
type StdioOptions struct {
	// Backend, when set, starts the server through it instead of on the host. It is
	// a selection: a backend that does not implement tool.StdioBackend, or that
	// fails, is an error, and the server is never started locally. Pass the same
	// backend the session uses (agentcore.Options.ExecBackend).
	Backend tool.ExecBackend
	// RequireResourceControl makes resource enforcement mandatory (also
	// NORMA_RESOURCE_ENFORCEMENT=required). A local MCP server runs outside any
	// cgroup, so it is refused; a backend must implement tool.ResourceEnforcer and
	// report true, and receives the limit in StdioSpec.MemoryLimit.
	RequireResourceControl bool
	// Era selects the protocol era: EraLegacy (the default, the initialize
	// handshake), EraModern (2026-07-28, no fallback) or EraAuto (probe with
	// server/discover, fall back to initialize). Both launch paths use it.
	Era string
}

// NewStdioClientWith is NewStdioClient with a choice of where the server runs.
//
// With a backend, ctx bounds the handshake and the start itself; the server
// outlives it until Close. A failed handshake, a failed or stuck write, and Close
// all end in the backend's Kill, which owns the whole process tree (see
// tool.StdioProcess). When the handshake fails, the error also carries an
// unconfirmed cleanup (errors.Is(err, ErrCleanupUnconfirmed)), since the caller has
// no Client to Close. A start abandoned because ctx ended is killed in the
// background and cannot report anything.
func NewStdioClientWith(ctx context.Context, opts StdioOptions, server, command string, env map[string]string, args ...string) (*Client, error) {
	if err := validateEnv(server, env); err != nil {
		return nil, err
	}
	switch opts.Era {
	case "", EraLegacy, EraModern, EraAuto:
	default: // refused before anything is started
		return nil, fmt.Errorf("mcp server %q: unknown protocol era %q (want %q, %q or %q)", server, opts.Era, EraLegacy, EraModern, EraAuto)
	}
	required, err := tool.ResourceControlRequired(opts.RequireResourceControl)
	if err != nil {
		return nil, err
	}
	if opts.Backend == nil {
		if required {
			return nil, fmt.Errorf("mcp server %q: %w: a local MCP stdio server runs outside any cgroup; start it through an execution backend that enforces limits", server, tool.ErrResourceControl)
		}
		return startLocalStdio(ctx, opts.Era, server, command, env, args...)
	}
	sb, ok := opts.Backend.(tool.StdioBackend)
	if !ok {
		return nil, fmt.Errorf("mcp server %q: stdio servers are %w: the backend does not implement StdioBackend", server, tool.ErrBackendUnsupported)
	}
	var limit uint64
	if required {
		if limit, err = tool.RequireBackendResources(opts.Backend); err != nil {
			return nil, fmt.Errorf("mcp server %q: %w", server, err)
		}
	}
	names := make([]string, 0, len(env))
	for k := range env {
		names = append(names, k)
	}
	sort.Strings(names)
	var kv []string
	for _, k := range names {
		kv = append(kv, k+"="+env[k])
	}
	spec := tool.StdioSpec{Command: command, Args: append([]string(nil), args...), Env: tool.BackendEnv(kv), MemoryLimit: limit}

	// The start is bounded by ctx: a backend that hangs in StartStdio is
	// abandoned, and whatever it eventually returns is killed.
	type started struct {
		p   tool.StdioProcess
		err error
	}
	ch := make(chan started, 1)
	go func() {
		p, err := sb.StartStdio(context.WithoutCancel(ctx), spec)
		if err == nil && p == nil {
			err = errors.New("backend returned no process")
		}
		ch <- started{p, err}
	}()
	var proc tool.StdioProcess
	select {
	case s := <-ch:
		if s.err != nil {
			return nil, fmt.Errorf("mcp server %q: execution backend: %w", server, s.err)
		}
		proc = s.p
	case <-ctx.Done():
		go func() {
			if s := <-ch; s.err == nil {
				_ = s.p.Kill()
				_, _ = s.p.Wait() // every started process is waited for
			}
		}()
		return nil, ctx.Err()
	}
	closer := newRemoteCloser(proc)
	c := &Client{
		server: server,
		conn:   newConn(proc.Stdout(), proc.Stdin(), func() { _ = proc.Stdin().Close(); _ = proc.Kill() }),
		closer: closer,
	}
	if err := c.handshake(ctx, opts.Era); err != nil {
		// The caller has no Client to Close, so an unconfirmed cleanup is reported here.
		if cerr := c.Close(); cerr != nil {
			err = errors.Join(err, cerr)
		}
		return nil, err
	}
	return c, nil
}

// ErrCleanupUnconfirmed is wrapped by the error Client.Close returns for a
// backend-started server whose termination could not be confirmed: the backend's
// Kill failed, or Wait had not returned within the reap deadline. The process (or
// its container) may still be running; the launcher has to verify and remove it
// independently.
var ErrCleanupUnconfirmed = errors.New("mcp: backend cleanup not confirmed")

// remoteCloser shuts down a server started through a backend: close stdin, allow
// stdioGrace to exit, Kill the tree, and wait up to stdioReap for Wait. Its result
// says whether the backend confirmed the end of the program:
//   - Kill is idempotent by contract, so an error from it is a failed cleanup and is
//     reported, whether or not the server had already exited;
//   - Wait not returning within stdioReap after Kill is "unconfirmed";
//   - an error returned by Wait is not a failure by itself (a program that was
//     killed commonly makes Wait report that); it is only attached to the report
//     when Kill also failed;
//   - the error from closing stdin is ignored: the server having closed its end
//     first is the normal case.
//
// The total time is bounded by stdioGrace+stdioReap. That Close returns nil means
// the backend said the program is gone, not that a container was removed: the
// launcher verifies that itself.
type remoteCloser struct {
	proc tool.StdioProcess
	once sync.Once
	done chan struct{} // closed when Wait has returned
	werr error         // Wait's error; valid once done is closed
	err  error         // the result of Close, set inside once
}

func newRemoteCloser(p tool.StdioProcess) *remoteCloser {
	r := &remoteCloser{proc: p, done: make(chan struct{})}
	go func() { _, r.werr = p.Wait(); close(r.done) }()
	return r
}

// Close is idempotent and safe for concurrent use; every call returns the result
// of the first cleanup, after it has finished.
func (r *remoteCloser) Close() error {
	r.once.Do(func() {
		_ = r.proc.Stdin().Close()
		select {
		case <-r.done:
		case <-time.After(stdioGrace):
		}
		killErr := r.proc.Kill() // also after a clean exit, so background children do not leak
		exited := false
		select {
		case <-r.done:
			exited = true
		case <-time.After(stdioReap):
		}
		var errs []error
		if killErr != nil {
			errs = append(errs, fmt.Errorf("kill failed: %w", killErr))
			if exited && r.werr != nil {
				errs = append(errs, fmt.Errorf("wait: %w", r.werr))
			}
		}
		if !exited {
			errs = append(errs, fmt.Errorf("the backend did not report the end of the program within %s of Kill", stdioReap))
		}
		if len(errs) > 0 {
			r.err = fmt.Errorf("%w: %w", ErrCleanupUnconfirmed, errors.Join(errs...))
		}
	})
	return r.err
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
	return NewStdioClientWith(ctx, StdioOptions{}, server, command, env, args...)
}

func startLocalStdio(ctx context.Context, era, server, command string, env map[string]string, args ...string) (*Client, error) {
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
	if err := c.handshake(ctx, era); err != nil {
		c.Close()
		return nil, err
	}
	return c, nil
}

// newClientWithConn builds a legacy-era Client over an arbitrary transport (used
// by tests). A non-nil closer is also the transport's abort function.
func newClientWithConn(ctx context.Context, server string, r io.Reader, w io.Writer, closer io.Closer) (*Client, error) {
	return newClientWithEra(ctx, EraLegacy, server, r, w, closer)
}

func newClientWithEra(ctx context.Context, era, server string, r io.Reader, w io.Writer, closer io.Closer) (*Client, error) {
	var abort func()
	if closer != nil {
		abort = func() { _ = closer.Close() }
	}
	c := &Client{server: server, conn: newConn(r, w, abort), closer: closer}
	if err := c.handshake(ctx, era); err != nil {
		c.Close()
		return nil, err
	}
	return c, nil
}
