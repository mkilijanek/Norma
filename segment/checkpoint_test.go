package segment

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"testing"

	"github.com/mkilijanek/Norma/internal/fakeckpt"
	"github.com/mkilijanek/Norma/llm"
)

func noEvents(int, llm.CompletionRequest) []llm.StreamEvent { return nil }

// ckReq builds a request: a question, then one tool group per id.
func ckReq(ids ...string) llm.CompletionRequest {
	msgs := []llm.Message{llm.UserText("q")}
	for _, id := range ids {
		msgs = append(msgs,
			llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{{Type: llm.BlockToolUse, ID: id, Name: "T", Input: json.RawMessage(`{}`)}}},
			llm.Message{Role: llm.RoleUser, Content: []llm.ContentBlock{llm.ToolResultText(id, "ok", false)}})
	}
	return llm.CompletionRequest{System: []string{"s"}, Tools: []llm.ToolSchema{{Name: "T"}}, Messages: msgs}
}

func restored(ctx context.Context) bool {
	_, ok := llm.CheckpointFromContext(ctx)
	return ok
}

func TestCheckpointsLifecycle(t *testing.T) {
	b := fakeckpt.New(noEvents)
	c := NewCheckpoints(b)
	ctx := context.Background()

	r0 := ckReq("a")
	s0 := Split(r0, Options{})
	if restored(c.Prepare(ctx, s0)) {
		t.Fatal("restored with nothing held")
	}
	c.Commit(ctx, r0, s0)
	h, ok := c.Held()
	if !ok || h.Messages != len(r0.Messages) || h.Prefix != s0.Segments[len(s0.Segments)-1].Prefix || h.Identity != fakeckpt.Identity {
		t.Fatalf("held %+v %v", h, ok)
	}
	// Committing the same prefix again keeps the handle (no churn).
	c.Commit(ctx, r0, s0)
	if b.Count(fakeckpt.OpCreate) != 1 {
		t.Fatalf("creates = %d", b.Count(fakeckpt.OpCreate))
	}

	r1 := ckReq("a", "b") // extends r0
	s1 := Split(r1, Options{})
	got := c.Prepare(ctx, s1)
	if cp, ok := llm.CheckpointFromContext(got); !ok || cp != h {
		t.Fatalf("not restored: %+v %v", cp, ok)
	}
	c.Commit(ctx, r1, s1)
	if b.Live() != 1 {
		t.Fatalf("live = %d, want 1 (previous released)", b.Live())
	}
	if err := c.Close(); err != nil || b.Live() != 0 {
		t.Fatalf("close: %v, live %d", err, b.Live())
	}
	if err := c.Close(); err != nil {
		t.Fatal(err)
	}
	c.Commit(ctx, r1, s1) // after Close: no-op
	if b.Live() != 0 || restored(c.Prepare(ctx, s1)) {
		t.Fatal("closed driver still checkpoints")
	}
}

// TestCheckpointsFallbacks covers every way a held checkpoint becomes unusable
// before a restore: each must drop and release it and leave the call without
// a checkpoint.
func TestCheckpointsFallbacks(t *testing.T) {
	r0 := ckReq("a")
	other := ckReq("x", "b")            // diverges inside the covered prefix
	edited := ckReq("a", "b")           // extends r0 ...
	edited.System = []string{"changed"} // ... but under another system prompt
	// partial holds a parallel call with one result so far; split is the same
	// history with the second result in its own message. The checkpoint of
	// partial ends inside split's tool group, so it is never a cut point.
	parallel := llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{
		{Type: llm.BlockToolUse, ID: "p", Name: "T", Input: json.RawMessage(`{}`)},
		{Type: llm.BlockToolUse, ID: "q", Name: "T", Input: json.RawMessage(`{}`)}}}
	partial := llm.CompletionRequest{System: r0.System, Tools: r0.Tools, Messages: []llm.Message{
		llm.UserText("q"), parallel, {Role: llm.RoleUser, Content: []llm.ContentBlock{llm.ToolResultText("p", "ok", false)}}}}
	split := partial
	split.Messages = append(append([]llm.Message(nil), partial.Messages...),
		llm.Message{Role: llm.RoleUser, Content: []llm.ContentBlock{llm.ToolResultText("q", "ok", false)}})
	for _, tc := range []struct {
		name    string
		first   *llm.CompletionRequest
		mutate  func(b *fakeckpt.Backend)
		next    llm.CompletionRequest
		wantErr error
	}{
		{"prefix diverged", nil, nil, other, llm.ErrCheckpointStale},
		{"system changed", nil, nil, edited, llm.ErrCheckpointStale},
		{"cut inside tool group", &partial, nil, split, llm.ErrCheckpointStale},
		{"identity changed", nil, func(b *fakeckpt.Backend) {
			id := fakeckpt.Identity
			id.Template = "other"
			b.SetIdentity(id)
		}, ckReq("a", "b"), llm.ErrCheckpointStale},
		{"identity unknown", nil, func(b *fakeckpt.Backend) { b.SetIdentity(llm.ModelIdentity{Model: "m"}) }, ckReq("a", "b"), llm.ErrCheckpointStale},
		{"evicted", nil, func(b *fakeckpt.Backend) { b.Evict() }, ckReq("a", "b"), llm.ErrCheckpointStale},
		{"restore failed", nil, func(b *fakeckpt.Backend) { b.Fail(fakeckpt.OpRestore, errBoom) }, ckReq("a", "b"), errBoom},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := fakeckpt.New(noEvents)
			c := NewCheckpoints(b)
			var evs []CheckpointEvent
			c.OnEvent = func(e CheckpointEvent) { evs = append(evs, e) }
			first := r0
			if tc.first != nil {
				first = *tc.first
			}
			c.Commit(context.Background(), first, Split(first, Options{}))
			if _, ok := c.Held(); !ok {
				t.Fatal("no checkpoint created")
			}
			if tc.mutate != nil {
				tc.mutate(b)
			}
			if restored(c.Prepare(context.Background(), Split(tc.next, Options{}))) {
				t.Fatal("unusable checkpoint was attached")
			}
			if _, ok := c.Held(); ok || b.Live() != 0 {
				t.Fatalf("checkpoint kept: live %d", b.Live())
			}
			var restoreErr error
			for _, e := range evs {
				if e.Op == CheckpointRestore {
					restoreErr = e.Err
				}
			}
			if !errors.Is(restoreErr, tc.wantErr) {
				t.Fatalf("restore event err = %v, want %v", restoreErr, tc.wantErr)
			}
		})
	}
}

var errBoom = errors.New("boom")

func TestCheckpointsUnsupportedAndUnknownIdentity(t *testing.T) {
	r := ckReq("a")
	s := Split(r, Options{})

	// A provider without Checkpointer: every Commit reports unsupported.
	var nilDriver *Checkpoints
	if restored(nilDriver.Prepare(context.Background(), s)) || nilDriver.Close() != nil {
		t.Fatal("nil driver must be inert")
	}
	nilDriver.Commit(context.Background(), r, s)

	var evs []CheckpointEvent
	plain := NewCheckpoints(plainProvider{})
	plain.OnEvent = func(e CheckpointEvent) { evs = append(evs, e) }
	plain.Commit(context.Background(), r, s)
	if restored(plain.Prepare(context.Background(), s)) || len(evs) != 1 || !errors.Is(evs[0].Err, llm.ErrCheckpointUnsupported) {
		t.Fatalf("unsupported: %+v", evs)
	}
	if _, err := plain.Fork(context.Background()); !errors.Is(err, llm.ErrCheckpointUnsupported) {
		t.Fatalf("fork: %v", err)
	}

	// An incomplete identity is never guessed: no checkpoint is created.
	b := fakeckpt.New(noEvents)
	b.SetIdentity(llm.ModelIdentity{Adapter: "fake", Model: "m"})
	c := NewCheckpoints(b)
	c.Commit(context.Background(), r, s)
	if _, ok := c.Held(); ok || b.Count(fakeckpt.OpCreate) != 0 {
		t.Fatal("checkpoint created under an unknown identity")
	}
}

type plainProvider struct{ llm.Provider }

func TestCheckpointsCreateFailureKeepsPrevious(t *testing.T) {
	b := fakeckpt.New(noEvents)
	c := NewCheckpoints(b)
	r0, r1 := ckReq("a"), ckReq("a", "b")
	c.Commit(context.Background(), r0, Split(r0, Options{}))
	h, _ := c.Held()
	b.Fail(fakeckpt.OpCreate, errBoom)
	c.Commit(context.Background(), r1, Split(r1, Options{}))
	if got, ok := c.Held(); !ok || got != h || b.Live() != 1 {
		t.Fatalf("previous checkpoint lost after a failed create: %+v", got)
	}
	// The kept checkpoint still serves the longer request.
	if !restored(c.Prepare(context.Background(), Split(r1, Options{}))) {
		t.Fatal("kept checkpoint not restored")
	}
}

// mislabelling returns a handle for a different prefix than requested.
type mislabelling struct{ *fakeckpt.Backend }

func (m mislabelling) CreateCheckpoint(ctx context.Context, r llm.CheckpointRequest) (llm.Checkpoint, error) {
	cp, err := m.Backend.CreateCheckpoint(ctx, r)
	cp.Prefix = "wrong"
	return cp, err
}

func TestCheckpointsRejectsMislabelledHandle(t *testing.T) {
	b := fakeckpt.New(noEvents)
	c := NewCheckpoints(mislabelling{b})
	r := ckReq("a")
	c.Commit(context.Background(), r, Split(r, Options{}))
	if _, ok := c.Held(); ok || b.Live() != 0 {
		t.Fatalf("mislabelled handle kept, live %d", b.Live())
	}
}

func TestCheckpointsCancelled(t *testing.T) {
	b := fakeckpt.New(noEvents)
	c := NewCheckpoints(b)
	r0, r1 := ckReq("a"), ckReq("a", "b")
	c.Commit(context.Background(), r0, Split(r0, Options{}))

	ctx, cancel := context.WithCancel(context.Background())
	b.Block(fakeckpt.OpRestore, true)
	b.Blocked = make(chan fakeckpt.Op, 1)
	go func() { <-b.Blocked; cancel() }()
	if restored(c.Prepare(ctx, Split(r1, Options{}))) {
		t.Fatal("cancelled restore attached a checkpoint")
	}
	// Released despite the cancelled context.
	if _, ok := c.Held(); ok || b.Live() != 0 {
		t.Fatalf("live %d after cancelled restore", b.Live())
	}
	// A create under a cancelled context fails and holds nothing.
	c.Commit(ctx, r1, Split(r1, Options{}))
	if _, ok := c.Held(); ok || b.Live() != 0 {
		t.Fatal("create succeeded under a cancelled context")
	}
}

func TestCheckpointsFork(t *testing.T) {
	b := fakeckpt.New(noEvents)
	c := NewCheckpoints(b)
	if _, err := c.Fork(context.Background()); !errors.Is(err, llm.ErrCheckpointStale) {
		t.Fatalf("fork with nothing held: %v", err)
	}
	r0 := ckReq("a")
	c.Commit(context.Background(), r0, Split(r0, Options{}))
	f, err := c.Fork(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	h, _ := c.Held()
	fh, ok := f.Held()
	if !ok || fh.ID == h.ID || fh.Prefix != h.Prefix || b.Live() != 2 {
		t.Fatalf("fork %+v of %+v, live %d", fh, h, b.Live())
	}
	// The branches diverge independently.
	ra, rb := ckReq("a", "b"), ckReq("a", "c")
	if !restored(c.Prepare(context.Background(), Split(ra, Options{}))) || !restored(f.Prepare(context.Background(), Split(rb, Options{}))) {
		t.Fatal("branch did not restore the shared prefix")
	}
	c.Commit(context.Background(), ra, Split(ra, Options{}))
	f.Commit(context.Background(), rb, Split(rb, Options{}))
	if err := c.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	if b.Live() != 0 {
		t.Fatalf("live %d after closing both branches", b.Live())
	}

	b.Fail(fakeckpt.OpFork, errBoom)
	c2 := NewCheckpoints(b)
	c2.Commit(context.Background(), r0, Split(r0, Options{}))
	if _, err := c2.Fork(context.Background()); !errors.Is(err, errBoom) {
		t.Fatalf("failed fork: %v", err)
	}
	_ = c2.Close()
	if b.Live() != 0 {
		t.Fatalf("live %d", b.Live())
	}
}

// TestCheckpointsConcurrent drives many sessions on one shared backend, and
// one driver from many goroutines, under -race: handles never leak across
// drivers and nothing stays live after Close.
func TestCheckpointsConcurrent(t *testing.T) {
	b := fakeckpt.New(noEvents)
	shared := NewCheckpoints(b)
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			own := NewCheckpoints(b)
			ids := []string{fmt.Sprintf("g%d", g)}
			for i := range 20 {
				ids = append(ids, fmt.Sprintf("g%d-%d", g, i))
				r := ckReq(ids...)
				s := Split(r, Options{})
				for _, c := range []*Checkpoints{own, shared} {
					ctx := c.Prepare(context.Background(), s)
					if cp, ok := llm.CheckpointFromContext(ctx); ok && cp.Messages > len(r.Messages) {
						t.Errorf("restored a checkpoint longer than the request")
					}
					c.Commit(context.Background(), r, s)
				}
				if i%7 == 0 {
					if f, err := own.Fork(context.Background()); err == nil {
						_ = f.Close()
					}
				}
			}
			if err := own.Close(); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if err := shared.Close(); err != nil {
		t.Fatal(err)
	}
	if b.Live() != 0 {
		t.Fatalf("%d checkpoints leaked", b.Live())
	}
}
