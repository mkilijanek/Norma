package harness

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
	"sync/atomic"
	"testing"

	"github.com/mkilijanek/Norma/internal/fakeckpt"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/segment"
	"github.com/mkilijanek/Norma/tool"
)

// ckptCounts counts tool executions and permission checks.
type ckptCounts struct {
	runs, perms atomic.Int64
}

// countingTools wraps the baseline tools so every Run and every permission
// check is counted.
func countingTools(c *ckptCounts) *tool.Registry {
	base := nceTools()
	var out []tool.CoreTool
	for _, name := range []string{"Lookup", "Fail"} {
		inner, _ := base.Get(name)
		out = append(out, tool.Build(tool.Spec{
			Name:        inner.Name(),
			Description: inner.Description(),
			Schema:      inner.InputSchema(),
			ReadOnly:    inner.IsReadOnly,
			Concurrent:  inner.IsConcurrencySafe,
			Permissions: func(ctx context.Context, in json.RawMessage, pc permission.Context) permission.Decision {
				c.perms.Add(1)
				return inner.CheckPermissions(ctx, in, pc)
			},
			Run: func(ctx context.Context, in json.RawMessage, tc *tool.ToolContext) (tool.Result, error) {
				c.runs.Add(1)
				return inner.Call(ctx, in, tc)
			},
		}))
	}
	return tool.NewRegistry(out...)
}

// plainScripted is a provider with no optional interface (unsupported).
type plainScripted struct{ b *fakeckpt.Backend }

func (p plainScripted) Stream(ctx context.Context, r llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	return p.b.Stream(ctx, r)
}
func (p plainScripted) Complete(ctx context.Context, r llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	return p.b.Complete(ctx, r)
}

func nceScriptFn(n int, _ llm.CompletionRequest) []llm.StreamEvent {
	return nceNeutralEvents(nceScript[n])
}

type ckptRun struct {
	reqs     []string
	counts   *ckptCounts
	events   []segment.CheckpointEvent
	calls    []fakeckpt.Call
	live     int
	closeErr error
}

// runCheckpointed runs the baseline session on the default model path
// (QueryInput.Provider, no CallModel override) with the given provider and
// driver, then closes the driver.
func runCheckpointed(t *testing.T, p llm.Provider, b *fakeckpt.Backend, ck *segment.Checkpoints, nonStreaming bool) ckptRun {
	t.Helper()
	run := ckptRun{counts: &ckptCounts{}}
	if ck != nil {
		prev := ck.OnEvent
		ck.OnEvent = func(e segment.CheckpointEvent) {
			run.events = append(run.events, e)
			if prev != nil {
				prev(e)
			}
		}
	}
	in := nceInput(t, &nceRecorder{})
	in.Tools = countingTools(run.counts)
	in.PermissionMode = permission.ModeAuto
	in.Provider = p
	in.Checkpoints = ck
	in.NonStreaming = nonStreaming
	term := nceDrain(t, in, QueryDeps{})
	if term.Turns != len(nceScript) || term.Text != nceScript[2].Text {
		t.Fatalf("terminal %+v", term)
	}
	run.closeErr = ck.Close()
	run.calls = b.Calls()
	for _, c := range run.calls {
		j, _ := json.Marshal(c.Request)
		run.reqs = append(run.reqs, string(j))
	}
	run.live = b.Live()
	return run
}

func eventOps(evs []segment.CheckpointEvent) (ops []string) {
	for _, e := range evs {
		s := string(e.Op)
		if e.Err != nil {
			s += "!"
		}
		ops = append(ops, s)
	}
	return ops
}

// TestCheckpointsFallbackKeepsRequestsAndTools runs the NCE-001 baseline
// session through the checkpoint driver under every outcome: the requests the
// provider receives are byte-identical to the run without checkpoints, every
// tool runs (and is permission-checked) exactly as often as without them, and
// no checkpoint is left live once the driver is closed.
func TestCheckpointsFallbackKeepsRequestsAndTools(t *testing.T) {
	for _, nonStreaming := range []bool{false, true} {
		offB := fakeckpt.New(nceScriptFn)
		off := runCheckpointed(t, offB, offB, nil, nonStreaming)
		if len(off.reqs) != 3 || off.counts.runs.Load() != 3 || off.counts.perms.Load() == 0 {
			t.Fatalf("baseline: %d requests, %d runs, %d permission checks", len(off.reqs), off.counts.runs.Load(), off.counts.perms.Load())
		}
		for _, c := range off.calls {
			if c.HadCheckpoint {
				t.Fatal("checkpoint attached with the feature off")
			}
		}

		cases := []struct {
			name    string
			setup   func(b *fakeckpt.Backend) llm.Provider
			reused  []int // per call, messages the backend reused
			wantOps []string
			evict   bool // the backend evicts each checkpoint right after creating it
		}{
			{
				name:    "supported",
				setup:   func(b *fakeckpt.Backend) llm.Provider { return b },
				reused:  []int{0, 3, 5},
				wantOps: []string{"create", "restore", "create", "release", "restore", "create", "release", "release"},
			},
			{
				name:    "unsupported",
				setup:   func(b *fakeckpt.Backend) llm.Provider { return plainScripted{b} },
				reused:  []int{0, 0, 0},
				wantOps: []string{"create!", "create!", "create!"},
			},
			{
				name: "create fails",
				setup: func(b *fakeckpt.Backend) llm.Provider {
					b.Fail(fakeckpt.OpCreate, errors.New("backend out of memory"))
					return b
				},
				reused:  []int{0, 0, 0},
				wantOps: []string{"create!", "create!", "create!"},
			},
			{
				name: "restore fails",
				setup: func(b *fakeckpt.Backend) llm.Provider {
					b.Fail(fakeckpt.OpRestore, errors.New("restore io error"))
					return b
				},
				reused:  []int{0, 0, 0},
				wantOps: []string{"create", "restore!", "release", "create", "restore!", "release", "create", "release"},
			},
			{
				name:    "stale after eviction",
				setup:   func(b *fakeckpt.Backend) llm.Provider { return b },
				evict:   true,
				reused:  []int{0, 0, 0},
				wantOps: []string{"create", "restore!", "release!", "create", "restore!", "release!", "create", "release!"},
			},
			{
				name: "release fails",
				setup: func(b *fakeckpt.Backend) llm.Provider {
					b.Fail(fakeckpt.OpRelease, errors.New("release failed"))
					return b
				},
				reused:  []int{0, 3, 5},
				wantOps: []string{"create", "restore", "create", "release!", "restore", "create", "release!", "release!"},
			},
		}
		for _, tc := range cases {
			b := fakeckpt.New(nceScriptFn)
			p := tc.setup(b)
			ck := segment.NewCheckpoints(p)
			if tc.evict {
				ck.OnEvent = func(e segment.CheckpointEvent) {
					if e.Op == segment.CheckpointCreate && e.Err == nil {
						b.Evict()
					}
				}
			}
			got := runCheckpointed(t, p, b, ck, nonStreaming)
			label := tc.name
			if nonStreaming {
				label += "/non-streaming"
			}
			if len(got.reqs) != len(off.reqs) {
				t.Fatalf("%s: %d requests, want %d", label, len(got.reqs), len(off.reqs))
			}
			for i := range got.reqs {
				if got.reqs[i] != off.reqs[i] {
					t.Fatalf("%s: request %d differs from the run without checkpoints", label, i)
				}
				if got.calls[i].Reused != tc.reused[i] {
					t.Fatalf("%s: call %d reused %d messages, want %d", label, i, got.calls[i].Reused, tc.reused[i])
				}
			}
			if r, p := got.counts.runs.Load(), got.counts.perms.Load(); r != off.counts.runs.Load() || p != off.counts.perms.Load() {
				t.Fatalf("%s: %d tool runs / %d permission checks, want %d / %d", label, r, p, off.counts.runs.Load(), off.counts.perms.Load())
			}
			if ops := eventOps(got.events); !equalStrings(ops, tc.wantOps) {
				t.Fatalf("%s: lifecycle %v, want %v", label, ops, tc.wantOps)
			}
			if tc.name == "release fails" {
				if got.closeErr == nil {
					t.Fatalf("%s: Close hid the release failure", label)
				}
			} else if got.live != 0 || got.closeErr != nil {
				t.Fatalf("%s: %d checkpoints left live, close err %v", label, got.live, got.closeErr)
			}
		}
	}
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// TestCheckpointsModelSwapIsStale changes the served identity between turns:
// the held checkpoint must not be restored under the new identity.
func TestCheckpointsModelSwapIsStale(t *testing.T) {
	b := fakeckpt.New(nceScriptFn)
	swapped := fakeckpt.Identity
	swapped.Revision = "r2"
	ck := segment.NewCheckpoints(b)
	ck.OnEvent = func(e segment.CheckpointEvent) {
		if e.Op == segment.CheckpointCreate && e.Err == nil {
			b.SetIdentity(swapped) // the model changes after every checkpoint
			swapped.Revision += "+"
		}
	}
	got := runCheckpointed(t, b, b, ck, false)
	if got.closeErr != nil {
		t.Fatal(got.closeErr)
	}
	for i, c := range got.calls {
		if c.HadCheckpoint || c.Reused != 0 {
			t.Fatalf("call %d used a checkpoint across a model swap: %+v", i, c)
		}
	}
	if got.counts.runs.Load() != 3 || got.live != 0 {
		t.Fatalf("runs %d live %d", got.counts.runs.Load(), got.live)
	}
	var stale bool
	for _, e := range got.events {
		stale = stale || (e.Op == segment.CheckpointRestore && errors.Is(e.Err, llm.ErrCheckpointStale))
	}
	if !stale {
		t.Fatalf("no stale restore reported: %v", eventOps(got.events))
	}
}

// TestCheckpointsCancelledRestore cancels the turn while the backend is
// restoring: the restore is not retried, the call goes out without a
// checkpoint, no tool of the unfinished turn runs, and the handle is still
// released.
func TestCheckpointsCancelledRestore(t *testing.T) {
	b := fakeckpt.New(nceScriptFn)
	ck := segment.NewCheckpoints(b)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	b.Block(fakeckpt.OpRestore, true) // every restore waits for ctx
	b.Blocked = make(chan fakeckpt.Op, 1)
	go func() {
		<-b.Blocked
		cancel()
	}()
	counts := &ckptCounts{}
	in := nceInput(t, &nceRecorder{})
	in.Tools = countingTools(counts)
	in.Provider = b
	in.Checkpoints = ck
	term := drainWithCtx(t, ctx, in, QueryDeps{})
	if term.Err == nil && term.Reason == "completed" {
		t.Fatalf("cancelled run completed: %+v", term)
	}
	if err := ck.Close(); err != nil {
		t.Fatal(err)
	}
	if b.Live() != 0 {
		t.Fatalf("%d checkpoints live after cancel", b.Live())
	}
	if b.Count(fakeckpt.OpRestore) != 1 {
		t.Fatalf("restore called %d times, want 1 (never retried)", b.Count(fakeckpt.OpRestore))
	}
	// One call per turn: the first turn, then the cancelled turn's call made
	// once, in full, without a checkpoint. Nothing is retried.
	if n := len(b.Calls()); n != 2 {
		t.Fatalf("%d model calls, want 2", n)
	}
	for i, c := range b.Calls() {
		if c.HadCheckpoint {
			t.Fatalf("call %d carried a checkpoint whose restore was cancelled", i)
		}
	}
	// Only the first turn's two Lookups ran; nothing was re-executed.
	if r := counts.runs.Load(); r != 2 {
		t.Fatalf("%d tool runs, want 2", r)
	}
}
