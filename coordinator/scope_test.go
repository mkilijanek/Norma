package coordinator

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/subagent"
	"github.com/mkilijanek/Norma/tool"
)

// scopeProvider calls enter with the task text at the start of every worker's
// first model call, then behaves by the task: "fail ..." is a provider error,
// "block ..." waits for its context, "bash ..." runs bashInput through Bash
// once and then answers, anything else echoes the task. Safe for concurrent
// workers: it keeps no per-call state.
type scopeProvider struct {
	enter     func(task string)
	bashInput string
}

func (p *scopeProvider) Stream(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	task := req.Messages[0].Text()
	first := len(req.Messages) == 1
	return func(yield func(llm.StreamEvent, error) bool) {
		if first && p.enter != nil {
			p.enter(task)
		}
		var evs []llm.StreamEvent
		switch {
		case strings.HasPrefix(task, "fail"):
			yield(llm.StreamEvent{}, errors.New("provider down"))
			return
		case strings.HasPrefix(task, "block"):
			<-ctx.Done()
			yield(llm.StreamEvent{}, ctx.Err())
			return
		case strings.HasPrefix(task, "bash") && first:
			evs = []llm.StreamEvent{
				{Type: llm.SEToolUseStart, ToolID: "c1", ToolName: "Bash"},
				{Type: llm.SEToolInputJSON, Text: p.bashInput},
				{Type: llm.SEMessageDelta, StopReason: "tool_use"},
			}
		default:
			evs = []llm.StreamEvent{
				{Type: llm.SETextDelta, Text: "did: " + task},
				{Type: llm.SEMessageDelta, StopReason: "end_turn"},
			}
		}
		for _, ev := range append(evs, llm.StreamEvent{Type: llm.SEMessageStop}) {
			if !yield(ev, nil) {
				return
			}
		}
	}
}

func (p *scopeProvider) Complete(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	return accumulateStream(ctx, p, req)
}

// barrier makes n workers wait for each other; it fails the test if they do
// not all arrive within the deadline, which means they were not concurrent.
type barrier struct {
	t       *testing.T
	n       int32
	arrived atomic.Int32
	all     chan struct{}
	once    sync.Once
}

func newBarrier(t *testing.T, n int) *barrier {
	return &barrier{t: t, n: int32(n), all: make(chan struct{})}
}

func (b *barrier) enter(string) {
	if b.arrived.Add(1) == b.n {
		b.once.Do(func() { close(b.all) })
	}
	select {
	case <-b.all:
	case <-time.After(5 * time.Second):
		b.t.Errorf("only %d of %d workers ran concurrently", b.arrived.Load(), b.n)
	}
}

// overlapMeter records the most workers inside a scope at the same time.
type overlapMeter struct {
	mu        sync.Mutex
	in, max   map[string]int
	keyOfTask func(string) string
}

func newOverlapMeter(keyOfTask func(string) string) *overlapMeter {
	return &overlapMeter{in: map[string]int{}, max: map[string]int{}, keyOfTask: keyOfTask}
}

func (m *overlapMeter) enter(task string) {
	k := m.keyOfTask(task)
	m.mu.Lock()
	m.in[k]++
	if m.in[k] > m.max[k] {
		m.max[k] = m.in[k]
	}
	m.mu.Unlock()
	time.Sleep(20 * time.Millisecond) // widen the window an overlap would show in
	m.mu.Lock()
	m.in[k]--
	m.mu.Unlock()
}

func scopedConfig(t *testing.T, p llm.Provider, resolve ScopeResolver) *Config {
	t.Helper()
	return &Config{
		Provider:       p,
		WorkerTools:    tool.NewRegistry(tool.NewBash()),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
		MaxTurns:       3,
		MaxParallel:    8,
		ResolveScope:   resolve,
		StrictScopes:   true,
	}
}

func fixedScope(s Scope) ScopeResolver {
	return func(context.Context, int, string) (Scope, error) { return s, nil }
}

func TestScopedReadOnlyTasksRunConcurrently(t *testing.T) {
	b := newBarrier(t, 3)
	c := scopedConfig(t, &scopeProvider{enter: b.enter}, fixedScope(Scope{Access: AccessReadOnly}))
	for i, r := range c.RunParallel(context.Background(), []string{"a", "b", "c"}) {
		if r.Err != nil || !r.Outcome.Completed() {
			t.Fatalf("task %d: err=%v status=%s", i, r.Err, r.Outcome.Status)
		}
	}
}

func TestScopedDisjointIsolatedMutatorsRunConcurrently(t *testing.T) {
	b := newBarrier(t, 3)
	dirs := []string{t.TempDir(), t.TempDir(), t.TempDir()}
	c := scopedConfig(t, &scopeProvider{enter: b.enter}, func(_ context.Context, i int, _ string) (Scope, error) {
		return Scope{WorkingDir: dirs[i], Access: AccessExclusive, IsolationKey: fmt.Sprintf("checkout-%d", i)}, nil
	})
	for i, r := range c.RunParallel(context.Background(), []string{"a", "b", "c"}) {
		if r.Err != nil || !r.Outcome.Completed() {
			t.Fatalf("task %d: err=%v status=%s", i, r.Err, r.Outcome.Status)
		}
	}
}

// Conflicting mutators never overlap: exclusive tasks in one scope run one at
// a time, and never alongside a reader of that scope, whatever their dirs.
func TestScopedSharedMutatorsAreSerialized(t *testing.T) {
	cases := []struct {
		name   string
		strict bool
		access []Access
	}{
		{"exclusive", true, []Access{AccessExclusive, AccessExclusive, AccessExclusive, AccessExclusive}},
		{"exclusive with readers", true, []Access{AccessReadOnly, AccessExclusive, AccessReadOnly, AccessExclusive, AccessReadOnly}},
		{"unknown is exclusive when not strict", false, []Access{AccessUnknown, AccessUnknown, AccessUnknown}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			tasks := make([]string, len(tc.access))
			for i := range tasks {
				tasks[i] = fmt.Sprintf("t%d", i)
			}
			var mu sync.Mutex
			in := map[Access]int{}
			maxWriters, mixed := 0, false
			enter := func(task string) {
				var i int
				fmt.Sscanf(task, "t%d", &i)
				a := tc.access[i]
				if a == AccessUnknown {
					a = AccessExclusive
				}
				mu.Lock()
				in[a]++
				if in[AccessExclusive] > maxWriters {
					maxWriters = in[AccessExclusive]
				}
				if in[AccessExclusive] > 0 && in[AccessReadOnly] > 0 {
					mixed = true
				}
				mu.Unlock()
				time.Sleep(20 * time.Millisecond)
				mu.Lock()
				in[a]--
				mu.Unlock()
			}
			dirs := make([]string, len(tasks))
			for i := range dirs {
				dirs[i] = t.TempDir() // different dirs, no isolation claim: still one scope
			}
			c := scopedConfig(t, &scopeProvider{enter: enter}, func(_ context.Context, i int, _ string) (Scope, error) {
				return Scope{WorkingDir: dirs[i], Access: tc.access[i]}, nil
			})
			c.StrictScopes = tc.strict
			for i, r := range c.RunParallel(context.Background(), tasks) {
				if r.Err != nil {
					t.Fatalf("task %d: %v", i, r.Err)
				}
			}
			if maxWriters != 1 || mixed {
				t.Fatalf("mutators overlapped: max concurrent writers=%d, writer with reader=%v", maxWriters, mixed)
			}
		})
	}
}

func TestScopedSameIsolationKeyIsSerialized(t *testing.T) {
	m := newOverlapMeter(func(task string) string { return task[:1] })
	keys := map[string]string{"a1": "A", "a2": "A", "a3": "A", "b1": "B", "b2": "B"}
	dirs := map[string]string{"A": t.TempDir(), "B": t.TempDir()}
	c := scopedConfig(t, &scopeProvider{enter: m.enter}, func(_ context.Context, _ int, task string) (Scope, error) {
		return Scope{WorkingDir: dirs[keys[task]], Access: AccessExclusive, IsolationKey: keys[task]}, nil
	})
	for i, r := range c.RunParallel(context.Background(), []string{"a1", "b1", "a2", "b2", "a3"}) {
		if r.Err != nil {
			t.Fatalf("task %d: %v", i, r.Err)
		}
	}
	if m.max["a"] != 1 || m.max["b"] != 1 {
		t.Fatalf("same-key mutators overlapped: %v", m.max)
	}
}

func TestStrictScopesRejectUnclassifiedTasks(t *testing.T) {
	var released, outcomes atomic.Int32
	var ran sync.Map
	p := &scopeProvider{enter: func(task string) { ran.Store(task, true) }}
	c := scopedConfig(t, p, func(_ context.Context, i int, task string) (Scope, error) {
		s := Scope{Access: AccessReadOnly, Release: func() { released.Add(1) }}
		switch task {
		case "unclassified":
			s.Access = AccessUnknown
		case "invalid":
			s.Access = Access(42)
		case "empty claim":
			s.Access, s.IsolationKey = AccessExclusive, "mine" // nothing of its own behind the claim
		case "unresolvable":
			return Scope{}, errors.New("no checkout available")
		}
		return s, nil
	})
	c.OnOutcome = func(subagent.Outcome) { outcomes.Add(1) }
	tasks := []string{"ok", "unclassified", "invalid", "empty claim", "unresolvable"}
	res := c.RunParallel(context.Background(), tasks)
	if res[0].Err != nil || !res[0].Outcome.Completed() {
		t.Fatalf("classified task: err=%v status=%s", res[0].Err, res[0].Outcome.Status)
	}
	for _, r := range res[1:] {
		if !errors.Is(r.Err, ErrScopeRejected) || r.Outcome.Status != subagent.StatusFailed || r.Outcome.ID == "" {
			t.Fatalf("%s: err=%v outcome=%+v", r.Task, r.Err, r.Outcome)
		}
		if _, ok := ran.Load(r.Task); ok {
			t.Fatalf("%s: rejected task ran", r.Task)
		}
	}
	if got := released.Load(); got != 4 {
		t.Fatalf("Release called %d times, want 4 (every resolved scope)", got)
	}
	if got := outcomes.Load(); got != 5 {
		t.Fatalf("OnOutcome called %d times, want 5", got)
	}

	// Strict mode with no resolver: no task is classified, none runs.
	c.ResolveScope = nil
	for _, r := range c.RunParallel(context.Background(), []string{"x", "y"}) {
		if !errors.Is(r.Err, ErrScopeRejected) {
			t.Fatalf("%s: err=%v, want ErrScopeRejected", r.Task, r.Err)
		}
	}
	if _, ok := ran.Load("x"); ok {
		t.Fatal("unclassified task ran under strict scopes")
	}
}

// A failed worker frees its admission (after its scope's Release) so the next
// task in the same scope runs.
func TestScopedFailureFreesAdmission(t *testing.T) {
	var mu sync.Mutex
	var log []string
	p := &scopeProvider{enter: func(task string) {
		mu.Lock()
		log = append(log, "run "+task)
		mu.Unlock()
	}}
	repo := t.TempDir()
	c := scopedConfig(t, p, func(_ context.Context, _ int, task string) (Scope, error) {
		return Scope{WorkingDir: repo, Access: AccessExclusive, IsolationKey: "repo", Release: func() {
			mu.Lock()
			log = append(log, "release "+task)
			mu.Unlock()
		}}, nil
	})
	c.MaxParallel = 1
	res := c.RunParallel(context.Background(), []string{"fail 1", "fail 2", "ok"})
	if res[0].Err == nil || res[1].Err == nil || res[2].Err != nil {
		t.Fatalf("errs: %v / %v / %v", res[0].Err, res[1].Err, res[2].Err)
	}
	if len(log) != 6 {
		t.Fatalf("log=%q", log)
	}
	for i := 0; i < len(log); i += 2 {
		run, rel := strings.TrimPrefix(log[i], "run "), strings.TrimPrefix(log[i+1], "release ")
		if !strings.HasPrefix(log[i], "run ") || run != rel {
			t.Fatalf("a task was admitted before the previous scope was released: %q", log)
		}
	}
}

// Canceling the context ends a running worker and a task still waiting for
// its scope; the waiter is reported skipped without running, and both scopes
// are released.
func TestScopedCancelWhileWaiting(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	started := make(chan struct{})
	var ran sync.Map
	var released atomic.Int32
	p := &scopeProvider{enter: func(task string) {
		ran.Store(task, true)
		if strings.HasPrefix(task, "block") {
			close(started)
		}
	}}
	c := scopedConfig(t, p, func(_ context.Context, i int, task string) (Scope, error) {
		if task == "waiter" {
			<-started // resolve the waiter only once the blocker holds the scope
		}
		return Scope{Access: AccessExclusive, Release: func() { released.Add(1) }}, nil
	})
	go func() {
		<-started
		time.Sleep(20 * time.Millisecond)
		cancel()
	}()
	done := make(chan []Result)
	go func() { done <- c.RunParallel(ctx, []string{"block", "waiter"}) }()
	var res []Result
	select {
	case res = <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("RunParallel did not return after cancellation")
	}
	want := []subagent.Status{subagent.StatusCanceled, subagent.StatusSkipped}
	for i, r := range res {
		if r.Outcome.Status != want[i] || !errors.Is(r.Err, context.Canceled) {
			t.Fatalf("%s: status=%s err=%v, want %s", r.Task, r.Outcome.Status, r.Err, want[i])
		}
	}
	if _, ok := ran.Load("waiter"); ok {
		t.Fatal("waiter ran after cancellation")
	}
	if released.Load() != 2 {
		t.Fatalf("released %d scopes, want 2", released.Load())
	}
}

// fakeBackend records the commands it is given and fails every one.
type fakeBackend struct {
	mu   sync.Mutex
	dirs []string
	cmds []string
}

func (b *fakeBackend) Start(_ context.Context, s tool.ExecSpec) (tool.ExecProcess, error) {
	b.mu.Lock()
	b.cmds = append(b.cmds, s.Command)
	b.dirs = append(b.dirs, s.Dir)
	b.mu.Unlock()
	return nil, errors.New("backend unavailable")
}

// A scope's backend and dir reach the worker, a failing selected backend is
// never replaced by the host, and the coordinator's deny rules stay binding.
func TestScopedBackendAndDenyRules(t *testing.T) {
	hostDir := t.TempDir()
	sentinel := filepath.Join(hostDir, "sentinel")
	scopeDir := t.TempDir()
	p := &scopeProvider{bashInput: `{"command":"touch ` + sentinel + `"}`}

	run := func(disallowed []string) *fakeBackend {
		be := &fakeBackend{}
		c := scopedConfig(t, p, fixedScope(Scope{WorkingDir: scopeDir, Exec: be, Access: AccessExclusive, IsolationKey: "vm"}))
		c.Disallowed = disallowed
		r := c.RunParallel(context.Background(), []string{"bash"})[0]
		if r.Err != nil {
			t.Fatalf("worker: %v", r.Err)
		}
		return be
	}
	be := run(nil)
	if len(be.cmds) != 1 || !strings.Contains(be.cmds[0], sentinel) || be.dirs[0] != scopeDir {
		t.Fatalf("backend saw cmds=%q dirs=%q", be.cmds, be.dirs)
	}
	if _, err := os.Stat(sentinel); err == nil {
		t.Fatal("command ran on the host after the selected backend failed")
	}
	if be := run([]string{"Bash"}); len(be.cmds) != 0 {
		t.Fatalf("deny rule bypassed in a scoped worker: backend saw %q", be.cmds)
	}

	// A scope with its own dir but no backend inherits the coordinator's
	// backend; it never drops to local execution.
	parent := &fakeBackend{}
	c := scopedConfig(t, p, fixedScope(Scope{WorkingDir: scopeDir, Access: AccessExclusive, IsolationKey: "dir"}))
	c.Exec = parent
	if r := c.RunParallel(context.Background(), []string{"bash"})[0]; r.Err != nil {
		t.Fatalf("worker: %v", r.Err)
	}
	if len(parent.cmds) != 1 || parent.dirs[0] != scopeDir {
		t.Fatalf("inherited backend saw cmds=%q dirs=%q", parent.cmds, parent.dirs)
	}
	if _, err := os.Stat(sentinel); err == nil {
		t.Fatal("scope without its own backend ran on the host")
	}
}

func TestScopedProtectedPaths(t *testing.T) {
	c := &Config{WorkingDir: "/repo", ProtectedPaths: []string{".claude", "/etc/hooks"}}
	got := c.scopedProtectedPaths("/scratch/w1")
	want := []string{".claude", "/etc/hooks", filepath.Join("/repo", ".claude")}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("got %q, want %q", got, want)
	}
	if got := c.scopedProtectedPaths("/repo/"); len(got) != 2 {
		t.Fatalf("same dir: got %q", got)
	}
}
