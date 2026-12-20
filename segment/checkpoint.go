package segment

import (
	"context"
	"errors"
	"fmt"
	"sync"

	"github.com/mkilijanek/Norma/llm"
)

// CheckpointOp names one lifecycle step reported by Checkpoints.OnEvent.
type CheckpointOp string

const (
	CheckpointCreate  CheckpointOp = "create"
	CheckpointRestore CheckpointOp = "restore"
	CheckpointFork    CheckpointOp = "fork"
	CheckpointRelease CheckpointOp = "release"
)

// CheckpointEvent reports the outcome of one checkpoint lifecycle step. Err is
// nil on success; otherwise the caller already fell back to the full request.
// It carries the handle only (ID, identity, prefix key, message count), never
// request content.
type CheckpointEvent struct {
	Op         CheckpointOp
	Checkpoint llm.Checkpoint
	Err        error
}

// Checkpoints drives the llm.Checkpointer lifecycle for one session
// (NCE-003): after each successful model response it asks the backend to
// checkpoint the request it just served, and before the next request it
// restores that checkpoint when the new request extends the exact same
// prefix, attaching it to the call's context with llm.WithCheckpoint.
//
// It is opt-in (harness.QueryInput.Checkpoints) and never changes a request:
// with or without it the provider receives byte-identical, complete requests.
// It holds at most one checkpoint, always cut at a segment end (so never
// inside a tool group). Every unsupported, stale, cancelled or failed step
// drops the handle and lets the request go out in full exactly once; nothing
// is retried and no tool is re-executed. Permission decisions, hook outcomes
// and tool results are never cached here.
//
// Checkpoints is safe for concurrent use. Hold one per session and Close it
// when the session ends; it never shares handles with another instance.
//
// A driver obtained from Cache.Session keeps several checkpoints in that
// bounded Cache instead of one: Prepare restores the longest cached exact
// prefix of the request, and Commit adds the request just served to the cache
// within its budget, keeping older prefixes for reuse until they are evicted.
type Checkpoints struct {
	// OnEvent, when non-nil, receives every lifecycle outcome. It is called
	// with the internal lock held and must not call back into Checkpoints.
	OnEvent func(CheckpointEvent)

	p  llm.Provider
	cp llm.Checkpointer // nil when p does not implement it

	mu     sync.Mutex
	held   *llm.Checkpoint
	closed bool

	// Cache-backed drivers (Cache.Session, NCE-004) keep their handles in
	// cache instead of held; cur is the entry this session currently holds.
	cache   *Cache
	session string
	cur     *cacheEntry
	commits int // Commit calls on this cache-backed session (CacheOptions.TailEvery)
}

// NewCheckpoints returns a session-scoped driver for p. When p does not
// implement llm.Checkpointer every step reports ErrCheckpointUnsupported and
// requests go out exactly as without it.
func NewCheckpoints(p llm.Provider) *Checkpoints {
	c, _ := llm.CheckpointerOf(p)
	return &Checkpoints{p: p, cp: c}
}

func (c *Checkpoints) event(op CheckpointOp, cp llm.Checkpoint, err error) {
	if c.OnEvent != nil {
		c.OnEvent(CheckpointEvent{Op: op, Checkpoint: cp, Err: err})
	}
}

// drop releases the held handle (best effort, not cancelled by the turn's
// context so a cancelled turn does not leak it) and forgets it. c.mu held.
func (c *Checkpoints) drop(ctx context.Context) {
	if c.held == nil {
		return
	}
	h := *c.held
	c.held = nil
	c.event(CheckpointRelease, h, c.cp.ReleaseCheckpoint(context.WithoutCancel(ctx), h))
}

// cutAt returns the Prefix of the segment of seg that ends exactly at
// messages (the last non-message segment for 0), or "".
func cutAt(seg Segmentation, messages int) string {
	key := ""
	for _, s := range seg.Segments {
		end := 0
		if isMessageKind(s.Kind) {
			end = s.End
		}
		if end == messages {
			key = s.Prefix
		} else if end > messages {
			break
		}
	}
	return key
}

// Prepare is called with the segmentation of the request about to be sent.
// When the held checkpoint covers an exact prefix of it under the provider's
// current identity and the backend restores it, Prepare returns ctx carrying
// the checkpoint; otherwise it drops the checkpoint and returns ctx unchanged,
// so the request is processed in full.
func (c *Checkpoints) Prepare(ctx context.Context, seg Segmentation) context.Context {
	if c == nil {
		return ctx
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cache != nil && !c.closed {
		return c.prepareCached(ctx, seg)
	}
	if c.held == nil || c.closed || c.cp == nil {
		return ctx
	}
	h := *c.held
	err := h.ValidFor(llm.IdentityOf(c.p), cutAt(seg, h.Messages))
	if err == nil {
		err = c.cp.RestoreCheckpoint(ctx, h)
	}
	c.event(CheckpointRestore, h, err)
	if err != nil {
		c.drop(ctx)
		return ctx
	}
	return llm.WithCheckpoint(ctx, h)
}

// Commit is called after a model response to req completed successfully. It
// checkpoints the whole request (cut at its last segment) and, on success,
// releases the previously held checkpoint. On failure the previous checkpoint
// is kept and the session continues without a new one.
func (c *Checkpoints) Commit(ctx context.Context, req llm.CompletionRequest, seg Segmentation) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return
	}
	if c.cache != nil {
		c.commitCached(ctx, req, seg)
		return
	}
	if c.cp == nil {
		c.event(CheckpointCreate, llm.Checkpoint{}, llm.ErrCheckpointUnsupported)
		return
	}
	if len(seg.Segments) == 0 {
		return
	}
	last := seg.Segments[len(seg.Segments)-1]
	n := 0
	if isMessageKind(last.Kind) {
		n = last.End
	}
	if c.held != nil && c.held.Prefix == last.Prefix && c.held.Messages == n {
		return // this exact prefix is already held
	}
	if id := llm.IdentityOf(c.p); !id.Complete() {
		c.event(CheckpointCreate, llm.Checkpoint{}, fmt.Errorf("%w: model identity unknown", llm.ErrCheckpointUnsupported))
		return
	}
	cp, err := c.cp.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req, Messages: n, Prefix: last.Prefix})
	if err == nil && (cp.ID == "" || cp.Prefix != last.Prefix || cp.Messages != n) {
		// A handle that does not describe what was asked for is unusable.
		c.event(CheckpointRelease, cp, c.cp.ReleaseCheckpoint(context.WithoutCancel(ctx), cp))
		err = errors.New("segment: backend returned a checkpoint for a different prefix")
	}
	c.event(CheckpointCreate, cp, err)
	if err != nil {
		return
	}
	c.drop(ctx)
	c.held = &cp
}

// Held returns the checkpoint currently held, if any.
func (c *Checkpoints) Held() (llm.Checkpoint, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cache != nil {
		c.cache.mu.Lock()
		defer c.cache.mu.Unlock()
		if c.cur == nil || c.cur.dead {
			return llm.Checkpoint{}, false
		}
		return c.cur.cp, true
	}
	if c.held == nil {
		return llm.Checkpoint{}, false
	}
	return *c.held, true
}

// Fork returns a new, independent driver for the same provider that starts
// from a fork of the held checkpoint (for a branch such as a sub-agent). It
// returns an error wrapping ErrCheckpointUnsupported or ErrCheckpointStale
// when there is nothing to fork or the backend refuses; the caller then simply
// starts the branch without a checkpoint.
//
// For a driver from Cache.Session (NCE-004) Fork makes no backend call: the
// branch is a new session of the same Cache (same tenant, task and policy)
// that shares the held entry by reference count, so it is released only when
// both sides have let go of it. It fails only when the driver or the cache is
// closed. Close the branch when it ends.
func (c *Checkpoints) Fork(ctx context.Context) (*Checkpoints, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cp == nil {
		return nil, llm.ErrCheckpointUnsupported
	}
	if c.cache != nil {
		return c.forkCached()
	}
	if c.held == nil || c.closed {
		return nil, fmt.Errorf("%w: no checkpoint held", llm.ErrCheckpointStale)
	}
	h := *c.held
	f, err := c.cp.ForkCheckpoint(ctx, h)
	c.event(CheckpointFork, f, err)
	if err != nil {
		return nil, err
	}
	out := NewCheckpoints(c.p)
	out.OnEvent = c.OnEvent
	out.held = &f
	return out, nil
}

// Close releases the held checkpoint and stops further checkpointing. A
// handle the backend no longer knows (ErrCheckpointStale) counts as released;
// any other release error is returned. It is safe to call more than once;
// later calls return nil.
func (c *Checkpoints) Close() error {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil
	}
	c.closed = true
	if c.cache != nil {
		return c.closeCached()
	}
	if c.held == nil {
		return nil
	}
	h := *c.held
	c.held = nil
	err := c.cp.ReleaseCheckpoint(context.Background(), h)
	c.event(CheckpointRelease, h, err)
	if errors.Is(err, llm.ErrCheckpointStale) {
		return nil // already gone (evicted or invalidated): nothing left to free
	}
	return err
}
