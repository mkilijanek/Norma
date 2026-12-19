package llm

import (
	"context"
	"errors"
	"fmt"
)

// Checkpoint lifecycle (NCE-003, docs/adr/0001-context-engine-contract.md
// section 2).
//
// A backend that can save the state it built while reading a prompt prefix
// (for example a KV cache) implements Checkpointer next to Provider. The
// lifecycle is create, restore, fork and release, and nothing else:
//
//   - The transcript stays authoritative. A request sent with a checkpoint is
//     still the complete request; the checkpoint only lets the backend skip
//     work for a prefix it can prove identical. Losing a checkpoint costs
//     latency, never correctness.
//   - The handle is opaque and owned by the backend that issued it. It is
//     valid only for that backend, under the identical complete ModelIdentity
//     and the identical prefix key it was created for.
//   - Every failure (unsupported, stale, cancelled, failed) falls back to
//     sending the full request. A checkpoint never replays model output and
//     never re-executes a tool, and it holds no permission decision, hook
//     outcome or tool result beyond what the request itself carries.

// ErrCheckpointUnsupported reports that the provider does not implement the
// requested checkpoint operation (or checkpoints at all for this instance).
var ErrCheckpointUnsupported = errors.New("llm: checkpoint operation not supported")

// ErrCheckpointStale reports that a checkpoint can no longer be used: it was
// released or evicted, it belongs to another backend, or its identity or
// prefix no longer matches.
var ErrCheckpointStale = errors.New("llm: checkpoint is stale")

// Checkpoint is an opaque handle to backend state covering a request prefix.
// Callers store and pass it back; only the issuing backend interprets ID.
type Checkpoint struct {
	// ID is the backend-assigned opaque identifier. Empty is never valid.
	ID string
	// Identity is the backend's complete identity when the checkpoint was
	// created. The checkpoint is invalid under any other identity.
	Identity ModelIdentity
	// Prefix is the caller's exact-prefix key for the covered part of the
	// request (for example segment.Segment.Prefix). It is compared for
	// equality only; a semantic anchor is never a valid key.
	Prefix string
	// Messages is the number of leading CompletionRequest.Messages covered;
	// System and Tools are always covered entirely.
	Messages int
}

// ValidFor returns nil when cp can serve a request under identity id whose
// exact-prefix key at cp's cut is prefix, and an error wrapping
// ErrCheckpointStale otherwise. An incomplete identity never validates.
func (cp Checkpoint) ValidFor(id ModelIdentity, prefix string) error {
	switch {
	case cp.ID == "":
		return fmt.Errorf("%w: empty handle", ErrCheckpointStale)
	case !id.Complete() || !cp.Identity.Complete():
		return fmt.Errorf("%w: model identity unknown", ErrCheckpointStale)
	case cp.Identity != id:
		return fmt.Errorf("%w: model identity changed", ErrCheckpointStale)
	case prefix == "" || cp.Prefix != prefix:
		return fmt.Errorf("%w: prefix changed", ErrCheckpointStale)
	}
	return nil
}

// CheckpointRequest asks a backend to capture the state for a request prefix.
type CheckpointRequest struct {
	// Request is the complete request whose prefix is captured.
	Request CompletionRequest
	// Messages is the number of leading Request.Messages to cover
	// (0..len(Request.Messages)). It must not end inside a tool group.
	Messages int
	// Prefix is the caller's exact-prefix key for that covered part; the
	// backend stores it in the returned Checkpoint unchanged.
	Prefix string
}

// Checkpointer is an optional interface a Provider may implement. Discover it
// with CheckpointerOf. All methods must be safe for concurrent use, must
// honour ctx cancellation, and must return an error wrapping
// ErrCheckpointUnsupported or ErrCheckpointStale where those apply.
type Checkpointer interface {
	// CreateCheckpoint captures the backend state for the covered prefix of
	// r.Request and returns a new handle owned by the caller until released.
	CreateCheckpoint(ctx context.Context, r CheckpointRequest) (Checkpoint, error)
	// RestoreCheckpoint verifies that cp is live and valid for the backend's
	// current identity and makes its state available to the next Stream or
	// Complete call whose ctx carries cp (see WithCheckpoint). It does not
	// change any shared "current" state, so concurrent sessions on one
	// provider cannot observe each other's restores.
	RestoreCheckpoint(ctx context.Context, cp Checkpoint) error
	// ForkCheckpoint returns a new, independently releasable handle to the
	// same state (copy-on-write where the backend supports it).
	ForkCheckpoint(ctx context.Context, cp Checkpoint) (Checkpoint, error)
	// ReleaseCheckpoint frees cp. Releasing an unknown or already released
	// handle returns an error wrapping ErrCheckpointStale and has no effect.
	ReleaseCheckpoint(ctx context.Context, cp Checkpoint) error
}

// CheckpointerOf returns p's Checkpointer, if it implements one.
func CheckpointerOf(p Provider) (Checkpointer, bool) {
	c, ok := p.(Checkpointer)
	return c, ok
}

type checkpointCtxKey struct{}

// WithCheckpoint returns a context that carries cp to the provider's Stream or
// Complete call. The request passed with it must still be complete: a backend
// may skip work only for the prefix that cp provably covers (same identity,
// same prefix) and must otherwise process the whole request, never fail
// because of cp.
func WithCheckpoint(ctx context.Context, cp Checkpoint) context.Context {
	return context.WithValue(ctx, checkpointCtxKey{}, cp)
}

// CheckpointFromContext returns the checkpoint attached by WithCheckpoint.
func CheckpointFromContext(ctx context.Context) (Checkpoint, bool) {
	cp, ok := ctx.Value(checkpointCtxKey{}).(Checkpoint)
	return cp, ok
}
