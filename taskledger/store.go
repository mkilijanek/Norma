package taskledger

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sync"
)

// Store is a ledger kept in one file whose path the host chooses. Nothing in a
// ledger (task IDs, descriptions, evidence) is ever used as a path.
//
// Each update rereads the file, checks the revision the caller computed it
// from, and replaces the file atomically (temporary file in the same
// directory, fsync, rename, directory fsync), so a crash or a failed write
// leaves the previous ledger intact and a reader never sees a partial one. A
// ".taskledger-*.tmp" file left by a crash is ignored and safe to delete.
//
// Updates through any Store for the same path are serialized within the
// process. Processes are not locked against each other: the revision check
// narrows, but does not close, the window in which two processes could both
// write.
type Store struct {
	path string
}

// NewStore returns a Store for the ledger file at path. The file and its
// parent directory are created by the first update; until then Load returns
// an empty ledger.
func NewStore(path string) *Store { return &Store{path: path} }

// Path returns the ledger file path.
func (s *Store) Path() string { return s.path }

// pathLocks serializes updates of one ledger file within this process, keyed
// by the cleaned absolute path.
var pathLocks sync.Map // string -> *sync.Mutex

func (s *Store) lock() func() {
	key := filepath.Clean(s.path)
	if abs, err := filepath.Abs(s.path); err == nil {
		key = abs
	}
	v, _ := pathLocks.LoadOrStore(key, new(sync.Mutex))
	mu := v.(*sync.Mutex)
	mu.Lock()
	return mu.Unlock
}

// Load reads the ledger. A missing file is an empty ledger at revision 0. A
// truncated, malformed or oversized file, or one breaking the package's
// invariants, fails with ErrCorrupt; a file of another format version fails
// with ErrUnsupportedVersion. Load never repairs or rewrites the file.
func (s *Store) Load() (Snapshot, error) {
	if s.path == "" {
		return Snapshot{}, fmt.Errorf("%w: empty ledger path", ErrInvalid)
	}
	f, err := os.Open(s.path)
	if errors.Is(err, fs.ErrNotExist) {
		return Snapshot{Version: Version, Tasks: []Task{}}, nil
	}
	if err != nil {
		return Snapshot{}, err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, MaxFileBytes+1))
	if err != nil {
		return Snapshot{}, err
	}
	if len(data) > MaxFileBytes {
		return Snapshot{}, fmt.Errorf("%w: file is larger than %d bytes", ErrCorrupt, MaxFileBytes)
	}
	return decode(data)
}

// Add appends tasks with the given definitions, in pending state, to the
// ledger at revision rev (0 for a ledger that does not exist yet) and returns
// the new ledger. A task ID already in the ledger, or repeated in defs, fails
// with ErrDuplicateID.
func (s *Store) Add(rev uint64, defs ...Definition) (Snapshot, error) {
	return s.mutate(rev, func(l *Snapshot) error {
		if len(defs) == 0 {
			return fmt.Errorf("%w: no tasks to add", ErrInvalid)
		}
		if len(l.Tasks)+len(defs) > MaxTasks {
			return fmt.Errorf("%w: more than %d tasks", ErrLimit, MaxTasks)
		}
		for _, d := range defs {
			if err := checkDefinition(d); err != nil {
				return err
			}
			if l.index(d.ID) >= 0 {
				return fmt.Errorf("%w: %q", ErrDuplicateID, d.ID)
			}
			l.Tasks = append(l.Tasks, Task{ID: d.ID, Description: d.Description, State: StatePending})
		}
		return nil
	})
}

// Update sets the state of task id in the ledger at revision rev and appends
// evidence references to it (keeping the newest MaxEvidence), and returns the
// new ledger. An empty state keeps the current one; an empty state with no
// evidence fails with ErrInvalid. StateVerified fails with
// ErrVerifierRequired; use Verify. Setting another state on a verified task
// reopens it.
func (s *Store) Update(rev uint64, id string, state State, evidence ...string) (Snapshot, error) {
	if state == StateVerified {
		return Snapshot{}, ErrVerifierRequired
	}
	if state == "" && len(evidence) == 0 {
		return Snapshot{}, fmt.Errorf("%w: nothing to update", ErrInvalid)
	}
	if state != "" && !state.valid() {
		return Snapshot{}, fmt.Errorf("%w: state %q", ErrInvalid, state)
	}
	if err := checkEvidence(evidence); err != nil {
		return Snapshot{}, err
	}
	return s.mutate(rev, func(l *Snapshot) error {
		i := l.index(id)
		if i < 0 {
			return fmt.Errorf("%w: %q", ErrUnknownTask, id)
		}
		t := &l.Tasks[i]
		if state != "" {
			t.State = state
		}
		return appendEvidence(t, evidence)
	})
}

// Verifier is the host's check of a task. It returns the evidence references
// that support marking the task verified (at least one), or an error when the
// task does not pass. It must decide from state the host can observe (tests,
// files, external systems), never from the model's claims. It receives a copy
// of the task.
type Verifier func(ctx context.Context, t Task) (evidence []string, err error)

// Verify runs verify on task id of the ledger at revision rev and, if it
// passes, marks the task verified with the returned evidence (at most
// MaxEvidence references; older evidence is dropped to make room) and returns
// the new ledger. It is the only way to mark a task verified.
//
// The verifier runs without holding the ledger's lock; its result is written
// only if the ledger is still at revision rev, otherwise Verify fails with
// ErrStaleRevision and the result is discarded. When the verifier fails,
// returns no evidence or invalid evidence, Verify returns an error wrapping
// ErrVerificationFailed (and the verifier's error) and leaves the ledger
// unchanged. A cancelled ctx returns ctx.Err() and changes nothing. A task
// already verified fails with ErrInvalid.
func (s *Store) Verify(ctx context.Context, rev uint64, id string, verify Verifier) (Snapshot, error) {
	if verify == nil {
		return Snapshot{}, fmt.Errorf("%w: nil verifier", ErrInvalid)
	}
	if err := ctx.Err(); err != nil {
		return Snapshot{}, err
	}
	cur, err := s.Load()
	if err != nil {
		return Snapshot{}, err
	}
	if cur.Revision != rev {
		return Snapshot{}, staleErr(rev, cur.Revision)
	}
	t, ok := cur.Task(id)
	if !ok {
		return Snapshot{}, fmt.Errorf("%w: %q", ErrUnknownTask, id)
	}
	if t.State == StateVerified {
		return Snapshot{}, fmt.Errorf("%w: task %q is already verified", ErrInvalid, id)
	}
	evidence, verr := verify(ctx, t)
	if err := ctx.Err(); err != nil {
		return Snapshot{}, err
	}
	if verr != nil {
		return Snapshot{}, fmt.Errorf("%w: task %q: %w", ErrVerificationFailed, id, verr)
	}
	if len(evidence) == 0 {
		return Snapshot{}, fmt.Errorf("%w: task %q: verifier returned no evidence", ErrVerificationFailed, id)
	}
	if err := checkEvidence(evidence); err != nil {
		return Snapshot{}, fmt.Errorf("%w: task %q: %w", ErrVerificationFailed, id, err)
	}
	return s.mutate(rev, func(l *Snapshot) error {
		i := l.index(id)
		if i < 0 || l.Tasks[i].State == StateVerified {
			return fmt.Errorf("%w: task %q changed during verification", ErrStaleRevision, id)
		}
		t := &l.Tasks[i]
		if err := appendEvidence(t, evidence); err != nil {
			return err
		}
		t.State = StateVerified
		return nil
	})
}

// appendEvidence appends refs to the task's evidence, dropping the oldest
// references beyond MaxEvidence so a long run can always record (and verify)
// new evidence. More than MaxEvidence references in one call fail with
// ErrLimit.
func appendEvidence(t *Task, refs []string) error {
	if len(refs) > MaxEvidence {
		return fmt.Errorf("%w: %d evidence references in one update, more than %d", ErrLimit, len(refs), MaxEvidence)
	}
	ev := append(t.Evidence, refs...)
	if n := len(ev) - MaxEvidence; n > 0 {
		ev = append([]string(nil), ev[n:]...)
	}
	t.Evidence = ev
	return nil
}

func staleErr(want, have uint64) error {
	return fmt.Errorf("%w: update is for revision %d, ledger is at %d", ErrStaleRevision, want, have)
}

// mutate applies fn to a copy of the ledger at revision rev and writes the
// result as revision rev+1. Task definitions already in the ledger are checked
// to be unchanged, so no update can rewrite one.
func (s *Store) mutate(rev uint64, fn func(*Snapshot) error) (Snapshot, error) {
	unlock := s.lock()
	defer unlock()
	cur, err := s.Load()
	if err != nil {
		return Snapshot{}, err
	}
	if cur.Revision != rev {
		return Snapshot{}, staleErr(rev, cur.Revision)
	}
	next := cur.clone()
	if err := fn(&next); err != nil {
		return Snapshot{}, err
	}
	if len(next.Tasks) < len(cur.Tasks) {
		return Snapshot{}, fmt.Errorf("%w: tasks cannot be removed", ErrInvalid)
	}
	for i, t := range cur.Tasks {
		if next.Tasks[i].ID != t.ID || next.Tasks[i].Description != t.Description {
			return Snapshot{}, fmt.Errorf("%w: definition of task %q is immutable", ErrInvalid, t.ID)
		}
	}
	next.Version = Version
	next.Revision = cur.Revision + 1
	if err := next.validate(); err != nil {
		return Snapshot{}, err
	}
	data, err := next.encode()
	if err != nil {
		return Snapshot{}, err
	}
	if err := os.MkdirAll(filepath.Dir(s.path), 0o700); err != nil {
		return Snapshot{}, err
	}
	if err := writeAtomic(s.path, data); err != nil {
		return Snapshot{}, err
	}
	return next.clone(), nil
}

// tempPattern names in-flight writes; Load never reads them.
const tempPattern = ".taskledger-*.tmp"

// writeTempHook, when set by a test, replaces the write of data to the
// temporary file, so tests can simulate a failed or interrupted write.
var writeTempHook func(f *os.File, data []byte) error

// writeAtomic replaces path with data using the same convention as
// memory/persist.go: the bytes go to a 0600 temporary file in the same
// directory, which is synced and renamed over path; the directory is then
// synced (best effort). Any error before the rename leaves path as it was and
// removes the temporary file.
func writeAtomic(path string, data []byte) (err error) {
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, tempPattern)
	if err != nil {
		return err
	}
	name := tmp.Name()
	defer func() {
		if err != nil {
			_ = tmp.Close()
			_ = os.Remove(name)
		}
	}()
	if writeTempHook != nil {
		err = writeTempHook(tmp, data)
	} else {
		_, err = tmp.Write(data)
	}
	if err != nil {
		return err
	}
	if err = tmp.Chmod(0o600); err != nil && !errors.Is(err, errors.ErrUnsupported) {
		return err
	}
	if err = tmp.Sync(); err != nil {
		return err
	}
	if err = tmp.Close(); err != nil {
		return err
	}
	if err = os.Rename(name, path); err != nil {
		return err
	}
	if d, derr := os.Open(dir); derr == nil {
		_ = d.Sync()
		_ = d.Close()
	}
	return nil
}
