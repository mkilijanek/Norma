// Package taskledger is a durable, host-controlled task ledger for long-running
// runs.
//
// A ledger is a small versioned JSON file listing tasks. Each task has an
// immutable definition (ID and description), a state (pending, running,
// blocked or verified) and a bounded list of evidence references. Every
// change increments the ledger's revision, and every update names the
// revision it was computed from, so a stale writer is refused instead of
// overwriting newer state.
//
// The ledger is separate from the conversation. It does not replace the
// transcript (package transcript) or any inference checkpoint, and it is never
// derived from model output: a fresh or resumed session reconstructs task
// state by loading the ledger file, not from a summary. The package exposes no
// model-facing tool. The host decides the file path, and only the host's
// Verifier, run through Store.Verify, can mark a task verified; Update refuses
// StateVerified. Nothing here commits, deploys or replays tools.
//
// Using a ledger is opt-in: sessions that do not use one are unaffected.
package taskledger

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"unicode"
	"unicode/utf8"
)

// Version is the ledger file format version this package reads and writes.
const Version = 1

// Limits on a ledger. Loading a file that exceeds them fails with ErrCorrupt;
// an update that would exceed them fails with ErrLimit.
const (
	MaxTasks            = 1000     // tasks in one ledger
	MaxIDBytes          = 128      // bytes of a task ID
	MaxDescriptionBytes = 16 << 10 // bytes of a task description
	MaxEvidence         = 32       // evidence references kept per task (oldest dropped)
	MaxEvidenceBytes    = 1024     // bytes of one evidence reference
	MaxFileBytes        = 8 << 20  // bytes of the encoded ledger file
)

// State is the state of a task.
type State string

// Task states. Only Store.Verify sets StateVerified.
const (
	StatePending  State = "pending"
	StateRunning  State = "running"
	StateBlocked  State = "blocked"
	StateVerified State = "verified"
)

func (s State) valid() bool {
	switch s {
	case StatePending, StateRunning, StateBlocked, StateVerified:
		return true
	}
	return false
}

// Errors returned by the package. Use errors.Is to test for them.
var (
	// ErrCorrupt is returned when the ledger file is truncated, malformed or
	// violates the package's limits or invariants.
	ErrCorrupt = errors.New("taskledger: corrupt ledger")
	// ErrUnsupportedVersion is returned for a ledger file whose version is not
	// Version.
	ErrUnsupportedVersion = errors.New("taskledger: unsupported ledger version")
	// ErrStaleRevision is returned when an update names a revision other than
	// the ledger's current one; nothing is written.
	ErrStaleRevision = errors.New("taskledger: stale revision")
	// ErrDuplicateID is returned when a task ID is already in the ledger or
	// appears twice in one call.
	ErrDuplicateID = errors.New("taskledger: duplicate task ID")
	// ErrUnknownTask is returned for a task ID that is not in the ledger.
	ErrUnknownTask = errors.New("taskledger: unknown task")
	// ErrInvalid is returned for an invalid task ID, description, state or
	// evidence reference.
	ErrInvalid = errors.New("taskledger: invalid input")
	// ErrLimit is returned when an update would exceed a limit.
	ErrLimit = errors.New("taskledger: limit exceeded")
	// ErrVerifierRequired is returned by Update for StateVerified: only
	// Store.Verify can mark a task verified.
	ErrVerifierRequired = errors.New("taskledger: only the host verifier can mark a task verified")
	// ErrVerificationFailed is returned by Store.Verify when the verifier
	// rejects the task or returns no evidence; the ledger is unchanged.
	ErrVerificationFailed = errors.New("taskledger: verification failed")
)

// Definition is the immutable part of a task: once added, its ID and
// description never change.
type Definition struct {
	ID          string `json:"id"`
	Description string `json:"description"`
}

// Task is one task in a ledger.
type Task struct {
	ID          string `json:"id"`
	Description string `json:"description"`
	State       State  `json:"state"`
	// Evidence holds references (test names, artifact names, commit IDs, ...)
	// recorded by the host, oldest first; only the newest MaxEvidence are
	// kept. They are opaque strings, never opened as paths by this package.
	Evidence []string `json:"evidence,omitempty"`
}

// Snapshot is the content of a ledger at one revision. A Store returns copies:
// changing a Snapshot does not change the ledger.
type Snapshot struct {
	Version  int    `json:"version"`
	Revision uint64 `json:"revision"`
	Tasks    []Task `json:"tasks"`
}

// Task returns the task with the given ID.
func (s Snapshot) Task(id string) (Task, bool) {
	for _, t := range s.Tasks {
		if t.ID == id {
			return cloneTask(t), true
		}
	}
	return Task{}, false
}

// Next selects one unverified task to work on: the first running task (work
// interrupted by a crash or a context reset), otherwise the first pending
// task, in ledger order. Blocked and verified tasks are skipped. It reports
// false when no task is running or pending.
func (s Snapshot) Next() (Task, bool) {
	for _, want := range []State{StateRunning, StatePending} {
		for _, t := range s.Tasks {
			if t.State == want {
				return cloneTask(t), true
			}
		}
	}
	return Task{}, false
}

// Done reports whether the ledger has at least one task and every task is
// verified.
func (s Snapshot) Done() bool {
	if len(s.Tasks) == 0 {
		return false
	}
	for _, t := range s.Tasks {
		if t.State != StateVerified {
			return false
		}
	}
	return true
}

func cloneTask(t Task) Task {
	t.Evidence = append([]string(nil), t.Evidence...)
	return t
}

func (s Snapshot) clone() Snapshot {
	c := s
	c.Tasks = make([]Task, len(s.Tasks))
	for i, t := range s.Tasks {
		c.Tasks[i] = cloneTask(t)
	}
	return c
}

func (s Snapshot) index(id string) int {
	for i, t := range s.Tasks {
		if t.ID == id {
			return i
		}
	}
	return -1
}

// validID reports whether id is 1..MaxIDBytes of ASCII letters, digits, '.',
// '_' or '-'.
func validID(id string) bool {
	if id == "" || len(id) > MaxIDBytes {
		return false
	}
	for i := 0; i < len(id); i++ {
		c := id[i]
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '.' || c == '_' || c == '-') {
			return false
		}
	}
	return true
}

// validText reports whether s is non-empty valid UTF-8 of at most max bytes
// without control characters (newlines and tabs allowed when multiline).
func validText(s string, max int, multiline bool) bool {
	if s == "" || len(s) > max || !utf8.ValidString(s) {
		return false
	}
	for _, r := range s {
		if multiline && (r == '\n' || r == '\t') {
			continue
		}
		if unicode.IsControl(r) {
			return false
		}
	}
	return true
}

func checkDefinition(d Definition) error {
	if !validID(d.ID) {
		return fmt.Errorf("%w: task ID %q must be 1-%d ASCII letters, digits, '.', '_' or '-'", ErrInvalid, d.ID, MaxIDBytes)
	}
	if !validText(d.Description, MaxDescriptionBytes, true) {
		return fmt.Errorf("%w: description of task %q must be non-empty UTF-8 text of at most %d bytes", ErrInvalid, d.ID, MaxDescriptionBytes)
	}
	return nil
}

func checkEvidence(refs []string) error {
	for _, r := range refs {
		if !validText(r, MaxEvidenceBytes, false) {
			return fmt.Errorf("%w: evidence reference must be non-empty single-line UTF-8 of at most %d bytes", ErrInvalid, MaxEvidenceBytes)
		}
	}
	return nil
}

// validate checks the invariants of a decoded or about-to-be-written ledger.
func (s Snapshot) validate() error {
	if s.Version != Version {
		return fmt.Errorf("%w: %d", ErrUnsupportedVersion, s.Version)
	}
	if len(s.Tasks) > MaxTasks {
		return fmt.Errorf("%d tasks, more than %d", len(s.Tasks), MaxTasks)
	}
	seen := make(map[string]bool, len(s.Tasks))
	for _, t := range s.Tasks {
		if err := checkDefinition(Definition{ID: t.ID, Description: t.Description}); err != nil {
			return err
		}
		if seen[t.ID] {
			return fmt.Errorf("%w: %q", ErrDuplicateID, t.ID)
		}
		seen[t.ID] = true
		if !t.State.valid() {
			return fmt.Errorf("%w: task %q has state %q", ErrInvalid, t.ID, t.State)
		}
		if len(t.Evidence) > MaxEvidence {
			return fmt.Errorf("task %q has %d evidence references, more than %d", t.ID, len(t.Evidence), MaxEvidence)
		}
		if err := checkEvidence(t.Evidence); err != nil {
			return err
		}
		if t.State == StateVerified && len(t.Evidence) == 0 {
			return fmt.Errorf("verified task %q has no evidence", t.ID)
		}
	}
	return nil
}

// encode returns the file bytes of s.
func (s Snapshot) encode() ([]byte, error) {
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return nil, err
	}
	data = append(data, '\n')
	if len(data) > MaxFileBytes {
		return nil, fmt.Errorf("%w: encoded ledger is %d bytes, more than %d", ErrLimit, len(data), MaxFileBytes)
	}
	return data, nil
}

// decode parses ledger file bytes. The version is checked before the rest of
// the content, so a file from a newer format fails with ErrUnsupportedVersion
// rather than a field error. Anything else that does not parse strictly, or
// breaks an invariant, fails with ErrCorrupt.
func decode(data []byte) (Snapshot, error) {
	var head struct {
		Version *int `json:"version"`
	}
	if err := json.Unmarshal(data, &head); err != nil {
		return Snapshot{}, fmt.Errorf("%w: %v", ErrCorrupt, err)
	}
	if head.Version == nil {
		return Snapshot{}, fmt.Errorf("%w: no version", ErrCorrupt)
	}
	if *head.Version != Version {
		return Snapshot{}, fmt.Errorf("%w: %d (this package reads %d)", ErrUnsupportedVersion, *head.Version, Version)
	}
	var s Snapshot
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&s); err != nil {
		return Snapshot{}, fmt.Errorf("%w: %v", ErrCorrupt, err)
	}
	if _, err := dec.Token(); err != io.EOF {
		return Snapshot{}, fmt.Errorf("%w: data after the ledger object", ErrCorrupt)
	}
	if s.Tasks == nil {
		return Snapshot{}, fmt.Errorf("%w: no tasks list", ErrCorrupt)
	}
	if err := s.validate(); err != nil {
		return Snapshot{}, fmt.Errorf("%w: %w", ErrCorrupt, err)
	}
	return s, nil
}
