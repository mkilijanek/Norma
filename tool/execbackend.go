package tool

import (
	"context"
	"errors"
	"fmt"
	"io"
)

// ExecBackend runs commands somewhere other than the host process tree (a VM, a
// container, a remote worker). A nil backend means local execution, exactly as
// before. A non-nil backend is a selection: when it fails, the failure is
// reported and the command is never retried on the host.
//
// This SDK makes no isolation or performance claim about any backend; those
// belong to whoever implements one and tests it.
type ExecBackend interface {
	// Start launches spec. ctx is the session's lifetime, not the tool call's:
	// cancelling a tool call does not cancel ctx; the SDK calls Kill instead.
	Start(ctx context.Context, spec ExecSpec) (ExecProcess, error)
}

// ExecSpec describes one command.
type ExecSpec struct {
	// Command is a shell command line, as given to Bash.
	Command string
	// Dir is the working directory as the tool sees it; the backend maps it.
	Dir string
	// Env holds KEY=VALUE entries. It is NOT merged with the host environment: it
	// is the SDK's non-interactive defaults plus the entries the host passed
	// (ToolContext.Env), and nothing else, so host secrets are not forwarded.
	Env []string
	// Output receives the command's stdout and stderr, interleaved. The SDK owns
	// it (it is the task's output file) and closes it after Wait returns.
	Output io.Writer
	// MemoryLimit is the per-command memory limit in bytes when the session
	// requires resource enforcement (zero otherwise). A backend that implements
	// ResourceEnforcer must enforce it on the command and its descendants at its
	// own boundary. The value is derived from the host's memory budget and the
	// NORMA_TASK_MEM_CAP setting; a backend may apply a stricter one of its own.
	MemoryLimit uint64
}

// ExecProcess is a running command.
//
// Ownership and cancellation:
//   - Wait blocks until the command has exited AND every byte of its output has
//     been written to ExecSpec.Output; the backend writes nothing after Wait
//     returns. The SDK reads the output file right after Wait (the spilled copy
//     is made from it), so an asynchronous copy would truncate results.
//   - Kill terminates the command and everything it started. It is idempotent,
//     safe to call concurrently with Wait, and is how timeouts, TaskStop,
//     session Close and the output-size limit end a command.
//   - Wait returns the exit code, or an error when the backend itself failed
//     (not when the command exited non-zero). Such an error is shown to the
//     model as "[execution backend error: ...]", never mapped to a quiet exit.
type ExecProcess interface {
	Wait() (exitCode int, err error)
	Kill() error
}

// PTYBackend is the optional capability of an ExecBackend to run interactive
// programs on a pseudo-terminal. A backend that does not implement it is refused
// for the interactive shell tools (shell_open and friends): a PTY is never opened
// on the host instead.
type PTYBackend interface {
	StartPTY(ctx context.Context, spec PTYSpec) (PTYProcess, error)
}

// PTYSpec describes one interactive command. Command, Dir and Env mean what they
// do in ExecSpec (Env is the SDK's non-interactive defaults plus ToolContext.Env,
// never the host environment); MemoryLimit is set under required resource
// enforcement (see ExecSpec.MemoryLimit).
type PTYSpec struct {
	Command     string
	Dir         string
	Env         []string
	Rows, Cols  int
	MemoryLimit uint64
}

// PTYProcess is a running interactive command.
//
// Ownership and cancellation:
//   - Read returns the terminal output (stdout and stderr merged, as a PTY does).
//     It returns an error (io.EOF is fine) once the command has exited and all of
//     its output has been delivered, and it must return promptly after Kill; the
//     SDK reads until it fails and only then calls Wait.
//   - Write sends terminal input and may block only as long as the terminal does.
//   - Wait returns the exit code once Read has failed. An error means the backend
//     itself failed; it is appended to the session's output as
//     "[execution backend error: ...]" and never mapped to a quiet exit.
//   - Kill terminates the command and everything it started. It is idempotent and
//     safe to call concurrently with Read, Write and Wait; closing the session,
//     the manager and the end of the session context all end up in Kill.
type PTYProcess interface {
	io.ReadWriter
	Wait() (exitCode int, err error)
	Kill() error
}

// ErrBackendUnsupported is wrapped by errors reporting that a tool cannot run
// under the configured execution backend yet.
var ErrBackendUnsupported = errors.New("not supported by the configured execution backend")

// backendRefusal is the message for a tool that would otherwise act on the host.
func backendRefusal(what string) string {
	return fmt.Sprintf("%s is %v: it would run on or read from the host, and a selected backend is never silently replaced by local execution", what, ErrBackendUnsupported)
}

// hostBoundTools run on the host (filesystem, host ripgrep). They are refused when
// a backend is selected, unless the backend provides the capability that routes
// them (see HostBoundUnder and FSBackend).
var hostBoundTools = map[string]bool{
	"Read": true, "Write": true, "Edit": true, "MultiEdit": true, "NotebookEdit": true,
	"LS": true, "Glob": true, "Grep": true,
}

// HostBound reports whether the named built-in tool still acts on the host and
// must therefore be refused under an ExecBackend.
func HostBound(name string) bool { return hostBoundTools[name] }

// BackendRefusal is the error text for a refused host-bound tool.
func BackendRefusal(name string) string { return backendRefusal("tool " + name) }

// backendEnv is the environment sent to a backend: the non-interactive defaults
// plus the host's explicit entries, with no host environment inherited.
func backendEnv(extra []string) []string {
	extraKeys := make(map[string]bool, len(extra))
	for _, kv := range extra {
		if k := envKey(kv); k != "" {
			extraKeys[k] = true
		}
	}
	out := make([]string, 0, len(nonInteractiveEnv)+len(extra))
	for _, kv := range nonInteractiveEnv {
		if k := envKey(kv); k != "" && extraKeys[k] {
			continue
		}
		out = append(out, kv)
	}
	return append(out, extra...)
}
