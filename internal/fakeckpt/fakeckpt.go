// Package fakeckpt is an in-memory, fault-injecting checkpoint backend for
// tests of the NCE-003 provider capability and checkpoint lifecycle
// (llm.Checkpointer). It is not a model: it replays scripted stream events and
// records every call.
package fakeckpt

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"sync"

	"github.com/mkilijanek/Norma/llm"
)

// Op names one checkpoint operation, for fault injection and counters.
type Op string

const (
	OpCreate  Op = "create"
	OpRestore Op = "restore"
	OpFork    Op = "fork"
	OpRelease Op = "release"
)

// Call records one Stream or Complete call.
type Call struct {
	Request llm.CompletionRequest
	// Checkpoint is the handle carried by ctx (llm.WithCheckpoint), if any.
	Checkpoint    llm.Checkpoint
	HadCheckpoint bool
	// Reused is the number of leading messages the backend proved identical
	// to the checkpoint's covered prefix (0 = full prefill).
	Reused int
	// Matched reports that the carried checkpoint was live and its covered
	// prefix (system, tools and Reused messages) proved identical, including
	// a checkpoint covering no messages.
	Matched bool
}

type state struct {
	identity llm.ModelIdentity
	prefix   string // serialized covered prefix of the request
	messages int
}

// Backend implements llm.Provider, llm.CapabilityReporter,
// llm.IdentityReporter and llm.Checkpointer. All methods are safe for
// concurrent use.
type Backend struct {
	// Script returns the events for the n-th (0-based) model call.
	Script func(n int, req llm.CompletionRequest) []llm.StreamEvent
	// Blocked, when non-nil, receives the op each time a blocked operation
	// (see Block) starts waiting.
	Blocked chan Op

	mu       sync.Mutex
	identity llm.ModelIdentity
	fail     map[Op]error
	block    map[Op]bool
	next     int
	live     map[string]state
	counts   map[Op]int
	calls    []Call
}

// Identity is a complete identity tests can use.
var Identity = llm.ModelIdentity{Adapter: "fake", Model: "fake-model", Revision: "r1", Tokenizer: "fake-tok", Template: "fake-tpl"}

// New returns a backend serving Identity.
func New(script func(int, llm.CompletionRequest) []llm.StreamEvent) *Backend {
	return &Backend{Script: script, identity: Identity, fail: map[Op]error{}, block: map[Op]bool{}, live: map[string]state{}, counts: map[Op]int{}}
}

// SetIdentity changes the identity the backend serves (a model swap).
func (b *Backend) SetIdentity(id llm.ModelIdentity) { b.mu.Lock(); b.identity = id; b.mu.Unlock() }

// Fail makes op return err (nil clears it).
func (b *Backend) Fail(op Op, err error) { b.mu.Lock(); b.fail[op] = err; b.mu.Unlock() }

// Block makes op wait for its ctx to be done and return ctx.Err().
func (b *Backend) Block(op Op, on bool) { b.mu.Lock(); b.block[op] = on; b.mu.Unlock() }

// Evict drops every live checkpoint, as a backend under memory pressure would.
func (b *Backend) Evict() { b.mu.Lock(); clear(b.live); b.mu.Unlock() }

// Live returns the number of unreleased checkpoints.
func (b *Backend) Live() int { b.mu.Lock(); defer b.mu.Unlock(); return len(b.live) }

// Count returns how many times op was called.
func (b *Backend) Count(op Op) int { b.mu.Lock(); defer b.mu.Unlock(); return b.counts[op] }

// Calls returns a copy of the recorded model calls.
func (b *Backend) Calls() []Call {
	b.mu.Lock()
	defer b.mu.Unlock()
	return append([]Call(nil), b.calls...)
}

// Capabilities reports checkpoint support; everything else stays unknown.
func (b *Backend) Capabilities() llm.Capabilities {
	return llm.Capabilities{Checkpoints: llm.CapabilityYes, CheckpointFork: llm.CapabilityYes}
}

// ModelIdentity reports the identity currently served.
func (b *Backend) ModelIdentity() llm.ModelIdentity {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.identity
}

// prefixKey serializes what a checkpoint covers: system, tools and the first
// n messages. The backend proves reuse by comparing these bytes, never by the
// caller's key alone.
func prefixKey(req llm.CompletionRequest, n int) string {
	b, _ := json.Marshal(struct {
		System   []string
		Tools    []llm.ToolSchema
		Messages []llm.Message
	}{req.System, req.Tools, req.Messages[:n]})
	return string(b)
}

// enter counts op and applies the injected fault, if any.
func (b *Backend) enter(ctx context.Context, op Op) error {
	b.mu.Lock()
	b.counts[op]++
	err, blk := b.fail[op], b.block[op]
	b.mu.Unlock()
	if blk {
		if b.Blocked != nil {
			b.Blocked <- op
		}
		<-ctx.Done()
		return ctx.Err()
	}
	if err != nil {
		return err
	}
	return ctx.Err()
}

func (b *Backend) CreateCheckpoint(ctx context.Context, r llm.CheckpointRequest) (llm.Checkpoint, error) {
	if err := b.enter(ctx, OpCreate); err != nil {
		return llm.Checkpoint{}, err
	}
	if r.Messages < 0 || r.Messages > len(r.Request.Messages) {
		return llm.Checkpoint{}, fmt.Errorf("fakeckpt: messages %d out of range", r.Messages)
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if !b.identity.Complete() {
		return llm.Checkpoint{}, fmt.Errorf("%w: identity unknown", llm.ErrCheckpointUnsupported)
	}
	b.next++
	id := fmt.Sprintf("ck-%d", b.next)
	b.live[id] = state{identity: b.identity, prefix: prefixKey(r.Request, r.Messages), messages: r.Messages}
	return llm.Checkpoint{ID: id, Identity: b.identity, Prefix: r.Prefix, Messages: r.Messages}, nil
}

// check validates cp against the live table and current identity. b.mu held.
func (b *Backend) check(cp llm.Checkpoint) (state, error) {
	st, ok := b.live[cp.ID]
	if !ok {
		return state{}, fmt.Errorf("%w: unknown handle %q", llm.ErrCheckpointStale, cp.ID)
	}
	if st.identity != b.identity || cp.Identity != b.identity {
		return state{}, fmt.Errorf("%w: model identity changed", llm.ErrCheckpointStale)
	}
	return st, nil
}

func (b *Backend) RestoreCheckpoint(ctx context.Context, cp llm.Checkpoint) error {
	if err := b.enter(ctx, OpRestore); err != nil {
		return err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	_, err := b.check(cp)
	return err
}

func (b *Backend) ForkCheckpoint(ctx context.Context, cp llm.Checkpoint) (llm.Checkpoint, error) {
	if err := b.enter(ctx, OpFork); err != nil {
		return llm.Checkpoint{}, err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	st, err := b.check(cp)
	if err != nil {
		return llm.Checkpoint{}, err
	}
	b.next++
	id := fmt.Sprintf("ck-%d", b.next)
	b.live[id] = st
	cp.ID = id
	return cp, nil
}

func (b *Backend) ReleaseCheckpoint(ctx context.Context, cp llm.Checkpoint) error {
	if err := b.enter(ctx, OpRelease); err != nil {
		return err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if _, ok := b.live[cp.ID]; !ok {
		return fmt.Errorf("%w: unknown handle %q", llm.ErrCheckpointStale, cp.ID)
	}
	delete(b.live, cp.ID)
	return nil
}

// record logs a model call and works out how much of it a carried checkpoint
// covers. A checkpoint that is gone, foreign or does not match yields a full
// prefill, never an error: the request is always complete.
func (b *Backend) record(ctx context.Context, req llm.CompletionRequest) int {
	b.mu.Lock()
	defer b.mu.Unlock()
	c := Call{Request: req}
	c.Checkpoint, c.HadCheckpoint = llm.CheckpointFromContext(ctx)
	if c.HadCheckpoint {
		if st, err := b.check(c.Checkpoint); err == nil && st.messages <= len(req.Messages) && st.prefix == prefixKey(req, st.messages) {
			c.Reused, c.Matched = st.messages, true
		}
	}
	b.calls = append(b.calls, c)
	return len(b.calls) - 1
}

// Stream replays Script for this call. Like a real provider, a call whose
// ctx is already done is recorded but fails with ctx.Err() instead of
// streaming (otherwise a cancelled turn's scripted tool calls could race the
// harness's cancellation check).
func (b *Backend) Stream(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	n := b.record(ctx, req)
	evs := b.Script(n, req)
	return func(yield func(llm.StreamEvent, error) bool) {
		if err := ctx.Err(); err != nil {
			yield(llm.StreamEvent{}, err)
			return
		}
		for _, ev := range evs {
			if !yield(ev, nil) {
				return
			}
		}
	}
}

// Complete assembles Script's events into one message (ctx.Err() when ctx
// is already done, as for Stream).
func (b *Backend) Complete(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	n := b.record(ctx, req)
	if err := ctx.Err(); err != nil {
		return llm.Message{}, "", llm.Usage{}, err
	}
	acc := llm.NewAccumulator()
	stop := ""
	for _, ev := range b.Script(n, req) {
		acc.Add(ev)
		if ev.StopReason != "" {
			stop = ev.StopReason
		}
	}
	return acc.Message(), stop, acc.Usage, nil
}
