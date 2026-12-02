package tool

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/mkilijanek/Norma/permission"
)

// catastrophicBash matches a small set of irreversibly destructive commands
// that are hard-denied regardless of mode (NFR-10). This is a safety floor, not
// a full sandbox — hosts should still gate Bash via CanUseTool.
var catastrophicBash = []*regexp.Regexp{
	regexp.MustCompile(`\brm\s+(-[a-zA-Z]*\s+)*-[a-zA-Z]*[rf][a-zA-Z]*\s+(-[a-zA-Z]+\s+)*/(\s|$)`), // rm -rf /
	regexp.MustCompile(`:\s*\(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;`),                               // fork bomb
	regexp.MustCompile(`\bmkfs\.\w+\s+/dev/`),                                                      // format a device
	regexp.MustCompile(`\bdd\b[^\n]*\bof=/dev/(sd|nvme|hd)`),                                       // overwrite a disk
}

// disallowedAutoBackground lists commands that must never be silently moved to
// the background on timeout.
var backendSeq atomic.Int64

var disallowedAutoBackground = []string{"sleep"}

// NewBash builds the Bash tool: run a shell command with a timeout, optionally in
// the background.
func NewBash() CoreTool {
	props := map[string]any{
		"command":    map[string]any{"type": "string", "description": "The shell command to execute."},
		"timeout_ms": map[string]any{"type": "integer", "description": "Timeout in ms (default 120000, max 600000)."},
	}
	desc := "Executes a shell command in the working directory and returns combined stdout and stderr. Use for running tests, builds, package managers, and git. Prefer the dedicated file tools for file work."
	prompt := "The command runs through the shell, so you are not limited to one command: chain steps with && or ;, use pipes, and pass multi-line scripts or heredocs. For anything beyond a simple one-liner — loops, parsing, string/JSON handling, HTTP logic, computation — prefer writing a short script (Python, Node, shell, etc.) and executing it (e.g. via a heredoc or by writing a file then running it) rather than forcing everything into a single command. A timeout (default 120s, max 600s) applies. Avoid commands needing interactive input."
	if !BackgroundTasksDisabled() {
		props["run_in_background"] = map[string]any{
			"type":        "boolean",
			"description": "Run in the background and return immediately; read its output later with TaskOutput or Read, and you are notified when it completes. A foreground command that exceeds its timeout is also moved to the background automatically.",
		}
		desc += " Set run_in_background to return immediately and read the output later."
	}
	return Build(Spec{
		Name:        "Bash",
		Description: desc,
		Prompt:      prompt,
		Schema: map[string]any{
			"type":       "object",
			"properties": props,
			"required":   []any{"command"},
		},
		Permissions: bashPermissions,
		Run:         runBash,
	})
}

func bashPermissions(_ context.Context, input json.RawMessage, _ permission.Context) permission.Decision {
	var in struct {
		Command string `json:"command"`
	}
	_ = json.Unmarshal(input, &in)
	for _, re := range catastrophicBash {
		if re.MatchString(in.Command) {
			return permission.Denied("denied: command appears irreversibly destructive and is blocked by the safety floor")
		}
	}
	return permission.AskUser("run shell command: " + in.Command)
}

func runBash(ctx context.Context, input json.RawMessage, tc *ToolContext) (Result, error) {
	var in struct {
		Command         string `json:"command"`
		TimeoutMS       int    `json:"timeout_ms"`
		RunInBackground bool   `json:"run_in_background"`
	}
	if err := json.Unmarshal(input, &in); err != nil {
		return Result{}, err
	}
	if strings.TrimSpace(in.Command) == "" {
		return Errorf("Error: command is required"), nil
	}
	timeout := 120 * time.Second
	if in.TimeoutMS > 0 {
		timeout = time.Duration(in.TimeoutMS) * time.Millisecond
		if timeout > 600*time.Second {
			timeout = 600 * time.Second
		}
	}

	// Required resource enforcement is checked first: no path below it may run the
	// command without the mandatory controls.
	req, rerr := requiredFor(tc)
	if rerr != nil {
		return Errorf("Error: command not run: " + rerr.Error()), nil
	}
	if req {
		return runBashRequired(ctx, tc, in.Command, timeout, in.RunInBackground)
	}
	// A selected backend is never bypassed: Bash goes through a manager that
	// carries it, never the host-side sync or unguarded paths below.
	if tc != nil && tc.Exec != nil {
		return runBashBackend(ctx, tc, in.Command, timeout, in.RunInBackground)
	}
	// Background-capable path: requires a task manager on the context.
	if tc != nil && tc.Tasks != nil && !BackgroundTasksDisabled() {
		return runBashManaged(ctx, tc, in.Command, timeout, in.RunInBackground)
	}
	// Fallback: synchronous execution (unchanged legacy behavior).
	return runBashSync(ctx, tc, in.Command, timeout)
}

// runBashRequired runs Bash when resource enforcement is mandatory. The session's
// manager is used only if it requires enforcement itself (and carries the backend
// iff one is selected); anything else, including no manager at all, gets a
// required-mode manager. There is no unguarded or best-effort fallback: when no
// such manager can be built the command is refused.
func runBashRequired(ctx context.Context, tc *ToolContext, command string, timeout time.Duration, explicitBG bool) (Result, error) {
	if tc == nil {
		tc = &ToolContext{}
	}
	if tc.Tasks != nil && tc.Tasks.requireRes && (tc.Tasks.backend != nil) == (tc.Exec != nil) {
		return runBashManaged(ctx, tc, command, timeout, explicitBG)
	}
	if explicitBG {
		return Errorf("Error: background execution is not available to this agent under required resource enforcement"), nil
	}
	mgr, err := requiredSyncManager(tc.Exec)
	if err != nil {
		return Errorf("Error: command not run: " + err.Error()), nil
	}
	if tc.Exec != nil {
		defer mgr.Cleanup() // per-call manager; the local one is process-wide
	}
	c := *tc
	c.Tasks = mgr
	c.RequireResources = true
	return runBashManaged(ctx, &c, command, timeout, false)
}

// runBashManaged runs the command through the task manager, supporting explicit
// background launch and timeout auto-backgrounding.
// runBashBackend runs Bash under tc.Exec. The session's manager is used when it
// carries that backend; otherwise (a subagent, or a manager built without one) a
// short-lived foreground-only manager does, so nothing can reach the host.
func runBashBackend(ctx context.Context, tc *ToolContext, command string, timeout time.Duration, explicitBG bool) (Result, error) {
	if tc.Tasks != nil && tc.Tasks.backend != nil {
		return runBashManaged(ctx, tc, command, timeout, explicitBG)
	}
	if explicitBG {
		return Errorf("Error: background execution is not available to this agent under the configured execution backend"), nil
	}
	mgr, err := NewManagerWithOptions(fmt.Sprintf("exec-%d-%d", os.Getpid(), backendSeq.Add(1)), ManagerOptions{Backend: tc.Exec, ForegroundOnly: true})
	if err != nil {
		return Errorf("Error: execution backend unavailable: " + err.Error()), nil
	}
	defer mgr.Cleanup()
	c := *tc
	c.Tasks = mgr
	return runBashManaged(ctx, &c, command, timeout, false)
}

func runBashManaged(ctx context.Context, tc *ToolContext, command string, timeout time.Duration, explicitBG bool) (Result, error) {
	fgOnly := tc.Tasks.fgOnly || ((tc.Tasks.backend != nil || tc.Tasks.requireRes) && BackgroundTasksDisabled())
	if explicitBG && fgOnly {
		return Errorf("Error: background execution is disabled for this session"), nil
	}
	spec := SpawnSpec{Command: command, Kind: KindBash, WorkingDir: tc.WorkingDir, Description: short(command), Env: tc.Env}

	if explicitBG {
		t, err := tc.Tasks.Spawn(spec)
		if err != nil {
			return Errorf("Error: failed to start background command: " + err.Error()), nil
		}
		tc.Tasks.Background(t.ID)
		return Text(fmt.Sprintf(
			"Running in background as %s. Output file: %s\nUse TaskOutput{task_id:%q}%s to read its output; you are notified when it completes.",
			t.ID, t.OutputPath, t.ID, readHint(tc))), nil
	}

	t, finished, _, err := tc.Tasks.RunForeground(ctx, spec, timeout)
	if err != nil {
		if t != nil {
			tc.Tasks.Forget(t.ID)
		}
		return Errorf("Error: " + err.Error()), nil
	}
	if finished {
		info, _ := tc.Tasks.Get(t.ID)
		output := captureTaskOutput(tc.Tasks, tc, t.ID)
		tc.Tasks.Forget(t.ID)
		return foregroundResult(output, info)
	}

	// Timed out while still running.
	if !fgOnly && autoBackgroundAllowed(command) {
		tc.Tasks.Background(t.ID)
		return Text(fmt.Sprintf(
			"Command still running after %s; moved to background as %s. Output file: %s\nUse TaskOutput{task_id:%q} to read its output; you are notified when it completes.",
			timeout, t.ID, t.OutputPath, t.ID)), nil
	}
	// Stop the writer before reading the file, so the capture is final.
	tc.Tasks.Kill(t.ID)
	<-t.done
	out := captureTaskOutput(tc.Tasks, tc, t.ID)
	tc.Tasks.Forget(t.ID)
	return Errorf(out + fmt.Sprintf("\n\n[command timed out after %s]", timeout)), nil
}

// readHint is " or Read" when the Read tool sees the host's files (the task
// output file lives on the host), and empty under a backend file system.
func readHint(tc *ToolContext) string {
	if tc != nil && tc.Exec != nil {
		return ""
	}
	return " or Read"
}

// foregroundResult builds the result of a finished foreground command from its
// captured text and final task state.
func foregroundResult(output string, info TaskInfo) (Result, error) {
	if info.KillReason != "" {
		return Errorf(fmt.Sprintf("%s\n\n[%s]", output, info.KillReason)), nil
	}
	if info.Status == TaskFailed {
		if strings.TrimSpace(output) == "" {
			output = "(no output)"
		}
		return Errorf(fmt.Sprintf("%s\n\n[exit code %d]", output, info.ExitCode)), nil
	}
	if strings.TrimSpace(output) == "" {
		output = "(command produced no output)"
	}
	return Text(output), nil
}

// syncManager is the process-wide task manager behind the synchronous Bash path.
// It exists so that path gets the same memory guard (sampler + cgroup tier) as
// background tasks. It returns nil when no usable manager exists; callers then
// run unguarded, as they always did.
//
// Only a successfully created manager is kept, so a failed first attempt is
// retried on the next call. Its directory is verified (and recreated, with the
// ownership and symlink checks of construction) before every use; a directory
// that was replaced by something unsafe makes this call fall back unguarded
// rather than reuse the manager.
var (
	syncMu     sync.Mutex
	syncShared *Manager
)

func syncManager() *Manager {
	syncMu.Lock()
	defer syncMu.Unlock()
	if syncShared != nil {
		if err := syncShared.ensureDir(); err != nil {
			return nil
		}
		return syncShared
	}
	m, err := NewManager(fmt.Sprintf("sync-%d", os.Getpid()))
	if err != nil {
		return nil
	}
	syncShared = m
	return m
}

// runBashSync runs the command to completion, blocking. It is used when no task
// manager is on the context (or background execution is disabled). The command
// still runs under the memory guard; on timeout it is killed, never backgrounded.
func runBashSync(ctx context.Context, tc *ToolContext, command string, timeout time.Duration) (Result, error) {
	m := syncManager()
	if m == nil || (m.guard == nil && m.cgroups == nil) {
		return runBashUnguarded(ctx, tc, command, timeout)
	}
	spec := SpawnSpec{Command: command, Kind: KindBash, Description: short(command)}
	if tc != nil {
		spec.WorkingDir, spec.Env = tc.WorkingDir, tc.Env
	}
	t, finished, _, err := m.RunForeground(ctx, spec, timeout)
	if t != nil {
		defer m.Forget(t.ID)
	}
	if err != nil {
		if t == nil { // could not start
			return Errorf(fmt.Sprintf("failed to run: %v", err)), nil
		}
		return Errorf("Error: " + err.Error()), nil
	}
	if !finished {
		m.Kill(t.ID)
		<-t.done
		out := captureTaskOutput(m, tc, t.ID)
		return Errorf(out + fmt.Sprintf("\n\n[command timed out after %s]", timeout)), nil
	}
	info, _ := m.Get(t.ID)
	return foregroundResult(captureTaskOutput(m, tc, t.ID), info)
}

// runBashUnguarded is the original blocking implementation, kept for hosts where
// no guarded manager can be created.
func runBashUnguarded(ctx context.Context, tc *ToolContext, command string, timeout time.Duration) (Result, error) {
	cctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	shell, flags := shellCmd()
	cmd := exec.CommandContext(cctx, shell, append(flags, command)...)
	if tc != nil {
		cmd.Dir = tc.WorkingDir
		cmd.Env = withEnv(tc.Env)
	} else {
		cmd.Env = withEnv(nil)
	}
	var buf bytes.Buffer
	cmd.Stdout = &buf
	cmd.Stderr = &buf
	err := cmd.Run()

	out := Capture(tc, buf.String())
	if cctx.Err() == context.DeadlineExceeded {
		return Errorf(out + fmt.Sprintf("\n\n[command timed out after %s]", timeout)), nil
	}
	if err != nil {
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			if out == "" {
				out = "(no output)"
			}
			return Errorf(fmt.Sprintf("%s\n\n[exit code %d]", out, ee.ExitCode())), nil
		}
		return Errorf(fmt.Sprintf("%s\n\n[failed to run: %v]", out, err)), nil
	}
	if strings.TrimSpace(out) == "" {
		out = "(command produced no output)"
	}
	return Text(out), nil
}

// autoBackgroundAllowed reports whether a timed-out command may be moved to the
// background instead of being killed.
func autoBackgroundAllowed(command string) bool {
	fields := strings.Fields(command)
	if len(fields) == 0 {
		return false
	}
	base := fields[0]
	if i := strings.LastIndexAny(base, "/\\"); i >= 0 {
		base = base[i+1:]
	}
	for _, d := range disallowedAutoBackground {
		if base == d {
			return false
		}
	}
	return true
}
