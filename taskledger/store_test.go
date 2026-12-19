package taskledger

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func newTestStore(t *testing.T) *Store {
	t.Helper()
	return NewStore(filepath.Join(t.TempDir(), "run", "ledger.json"))
}

// seed creates a ledger with tasks a, b and c and returns it.
func seed(t *testing.T, s *Store) Snapshot {
	t.Helper()
	l, err := s.Add(0,
		Definition{ID: "a", Description: "first task"},
		Definition{ID: "b", Description: "second task"},
		Definition{ID: "c", Description: "third task\nwith detail"},
	)
	if err != nil {
		t.Fatalf("add: %v", err)
	}
	return l
}

func readFile(t *testing.T, path string) []byte {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func assertNoTempFiles(t *testing.T, dir string) {
	t.Helper()
	left, err := filepath.Glob(filepath.Join(dir, tempPattern))
	if err != nil {
		t.Fatal(err)
	}
	if len(left) != 0 {
		t.Fatalf("temporary files left behind: %v", left)
	}
}

func setWriteHook(t *testing.T, h func(f *os.File, data []byte) error) {
	t.Helper()
	writeTempHook = h
	t.Cleanup(func() { writeTempHook = nil })
}

func pass(evidence ...string) Verifier {
	return func(context.Context, Task) ([]string, error) { return evidence, nil }
}

func TestLoadMissingIsEmpty(t *testing.T) {
	s := newTestStore(t)
	l, err := s.Load()
	if err != nil {
		t.Fatal(err)
	}
	if l.Version != Version || l.Revision != 0 || len(l.Tasks) != 0 {
		t.Fatalf("empty ledger = %+v", l)
	}
	if _, ok := l.Next(); ok || l.Done() {
		t.Fatal("empty ledger has work or is done")
	}
	if _, err := os.Stat(filepath.Dir(s.Path())); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("Load created the directory")
	}
}

// TestReloadReconstructsState checks that a fresh Store on the same path (a new
// process or session) sees exactly the state written, independently of any
// conversation.
func TestReloadReconstructsState(t *testing.T) {
	s := newTestStore(t)
	l := seed(t, s)
	l, err := s.Update(l.Revision, "a", StateRunning, "log:attempt-1")
	if err != nil {
		t.Fatal(err)
	}
	l, err = s.Verify(context.Background(), l.Revision, "a", pass("test:TestA"))
	if err != nil {
		t.Fatal(err)
	}
	l, err = s.Update(l.Revision, "b", StateBlocked, "needs credentials")
	if err != nil {
		t.Fatal(err)
	}

	got, err := NewStore(s.Path()).Load()
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprintf("%+v", got) != fmt.Sprintf("%+v", l) {
		t.Fatalf("reloaded\n%+v\nwant\n%+v", got, l)
	}
	if got.Revision != 4 {
		t.Fatalf("revision = %d, want 4", got.Revision)
	}
	a, _ := got.Task("a")
	if a.State != StateVerified || strings.Join(a.Evidence, ",") != "log:attempt-1,test:TestA" {
		t.Fatalf("task a = %+v", a)
	}
	next, ok := got.Next()
	if !ok || next.ID != "c" {
		t.Fatalf("next = %+v %v, want c (b is blocked)", next, ok)
	}
	if fi, err := os.Stat(s.Path()); err != nil || fi.Mode().Perm() != 0o600 {
		t.Fatalf("ledger file mode: %v %v", fi, err)
	}
	assertNoTempFiles(t, filepath.Dir(s.Path()))
}

func TestNextPrefersRunning(t *testing.T) {
	l := Snapshot{Version: Version, Tasks: []Task{
		{ID: "v", State: StateVerified},
		{ID: "p", State: StatePending},
		{ID: "r", State: StateRunning},
	}}
	if n, ok := l.Next(); !ok || n.ID != "r" {
		t.Fatalf("next = %+v, want the running task", n)
	}
	l.Tasks[2].State = StateBlocked
	if n, ok := l.Next(); !ok || n.ID != "p" {
		t.Fatalf("next = %+v, want the pending task", n)
	}
	l.Tasks[1].State = StateVerified
	l.Tasks[2].State = StateVerified
	if _, ok := l.Next(); ok || !l.Done() {
		t.Fatal("all verified: want no next task and Done")
	}
}

func TestAddValidation(t *testing.T) {
	cases := []struct {
		name string
		defs []Definition
		want error
	}{
		{"none", nil, ErrInvalid},
		{"duplicate in call", []Definition{{"x", "d"}, {"x", "d2"}}, ErrDuplicateID},
		{"duplicate in ledger", []Definition{{"a", "again"}}, ErrDuplicateID},
		{"empty id", []Definition{{"", "d"}}, ErrInvalid},
		{"path id", []Definition{{"../etc/passwd", "d"}}, ErrInvalid},
		{"space id", []Definition{{"a b", "d"}}, ErrInvalid},
		{"long id", []Definition{{strings.Repeat("x", MaxIDBytes+1), "d"}}, ErrInvalid},
		{"empty description", []Definition{{"x", ""}}, ErrInvalid},
		{"control in description", []Definition{{"x", "d\x1b[2J"}}, ErrInvalid},
		{"invalid utf8", []Definition{{"x", "\xff"}}, ErrInvalid},
		{"long description", []Definition{{"x", strings.Repeat("d", MaxDescriptionBytes+1)}}, ErrInvalid},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := newTestStore(t)
			l := seed(t, s)
			before := readFile(t, s.Path())
			if _, err := s.Add(l.Revision, tc.defs...); !errors.Is(err, tc.want) {
				t.Fatalf("err = %v, want %v", err, tc.want)
			}
			if !bytes.Equal(before, readFile(t, s.Path())) {
				t.Fatal("rejected add changed the file")
			}
		})
	}
}

func TestAddLimit(t *testing.T) {
	s := newTestStore(t)
	defs := make([]Definition, MaxTasks+1)
	for i := range defs {
		defs[i] = Definition{ID: fmt.Sprintf("t%d", i), Description: "d"}
	}
	if _, err := s.Add(0, defs...); !errors.Is(err, ErrLimit) {
		t.Fatalf("err = %v, want ErrLimit", err)
	}
	if _, err := os.Stat(s.Path()); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("rejected add wrote a file")
	}
}

func TestStaleRevision(t *testing.T) {
	s := newTestStore(t)
	l := seed(t, s)
	if _, err := s.Update(l.Revision, "a", StateRunning); err != nil {
		t.Fatal(err)
	}
	before := readFile(t, s.Path())
	stale := []func() error{
		func() error { _, err := s.Add(0, Definition{ID: "z", Description: "d"}); return err },
		func() error { _, err := s.Add(l.Revision, Definition{ID: "z", Description: "d"}); return err },
		func() error { _, err := s.Update(l.Revision, "a", StatePending); return err },
		func() error { _, err := s.Update(l.Revision+5, "a", StatePending); return err },
		func() error { _, err := s.Verify(context.Background(), l.Revision, "a", pass("e")); return err },
	}
	for i, f := range stale {
		if err := f(); !errors.Is(err, ErrStaleRevision) {
			t.Fatalf("%d: err = %v, want ErrStaleRevision", i, err)
		}
	}
	if !bytes.Equal(before, readFile(t, s.Path())) {
		t.Fatal("stale write changed the file")
	}
}

func TestUpdate(t *testing.T) {
	s := newTestStore(t)
	l := seed(t, s)
	if _, err := s.Update(l.Revision, "a", StateVerified, "model says done"); !errors.Is(err, ErrVerifierRequired) {
		t.Fatalf("verified via Update: err = %v", err)
	}
	if _, err := s.Update(l.Revision, "a", "finished"); !errors.Is(err, ErrInvalid) {
		t.Fatalf("unknown state: err = %v", err)
	}
	if _, err := s.Update(l.Revision, "nope", StateRunning); !errors.Is(err, ErrUnknownTask) {
		t.Fatalf("unknown task: err = %v", err)
	}
	if _, err := s.Update(l.Revision, "a", "", "two\nlines"); !errors.Is(err, ErrInvalid) {
		t.Fatalf("multi-line evidence: err = %v", err)
	}
	// Empty state keeps the state and only records evidence.
	l, err := s.Update(l.Revision, "a", "", "note")
	if err != nil {
		t.Fatal(err)
	}
	if a, _ := l.Task("a"); a.State != StatePending || len(a.Evidence) != 1 {
		t.Fatalf("a = %+v", a)
	}
	if _, err := s.Update(l.Revision, "a", ""); !errors.Is(err, ErrInvalid) {
		t.Fatalf("empty update: err = %v", err)
	}
	many := make([]string, MaxEvidence+1)
	for i := range many {
		many[i] = fmt.Sprintf("e%d", i)
	}
	if _, err := s.Update(l.Revision, "a", "", many...); !errors.Is(err, ErrLimit) {
		t.Fatalf("too much evidence in one call: err = %v", err)
	}
}

// TestEvidenceBounded checks that evidence is capped by dropping the oldest
// references, so a task full of evidence can still be updated and verified.
func TestEvidenceBounded(t *testing.T) {
	s := newTestStore(t)
	l := seed(t, s)
	var err error
	for i := 0; i < MaxEvidence+5; i++ {
		if l, err = s.Update(l.Revision, "a", StateRunning, fmt.Sprintf("attempt-%d", i)); err != nil {
			t.Fatal(err)
		}
	}
	a, _ := l.Task("a")
	if len(a.Evidence) != MaxEvidence || a.Evidence[0] != "attempt-5" {
		t.Fatalf("evidence = %d refs starting %q, want %d starting attempt-5", len(a.Evidence), a.Evidence[0], MaxEvidence)
	}
	l, err = s.Verify(context.Background(), l.Revision, "a", pass("test:TestA"))
	if err != nil {
		t.Fatal(err)
	}
	a, _ = l.Task("a")
	if a.State != StateVerified || len(a.Evidence) != MaxEvidence || a.Evidence[MaxEvidence-1] != "test:TestA" {
		t.Fatalf("a = %v with %d refs, last %q", a.State, len(a.Evidence), a.Evidence[len(a.Evidence)-1])
	}
}

func TestVerify(t *testing.T) {
	ctx := context.Background()
	boom := errors.New("go test failed: TestA")
	cases := []struct {
		name   string
		verify Verifier
		want   error
	}{
		{"failure", func(context.Context, Task) ([]string, error) { return []string{"x"}, boom }, boom},
		{"failure sentinel", func(context.Context, Task) ([]string, error) { return nil, boom }, ErrVerificationFailed},
		{"no evidence", pass(), ErrVerificationFailed},
		{"invalid evidence", pass("bad\x00ref"), ErrVerificationFailed},
		{"too much evidence", pass(make([]string, MaxEvidence+1)...), ErrVerificationFailed},
		{"nil verifier", nil, ErrInvalid},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := newTestStore(t)
			l := seed(t, s)
			before := readFile(t, s.Path())
			if _, err := s.Verify(ctx, l.Revision, "a", tc.verify); !errors.Is(err, tc.want) {
				t.Fatalf("err = %v, want %v", err, tc.want)
			}
			if !bytes.Equal(before, readFile(t, s.Path())) {
				t.Fatal("failed verification changed the file")
			}
		})
	}

	t.Run("pass", func(t *testing.T) {
		s := newTestStore(t)
		l := seed(t, s)
		var seen Task
		l, err := s.Verify(ctx, l.Revision, "b", func(_ context.Context, task Task) ([]string, error) {
			seen = task
			task.Description = "rewritten by verifier" // a copy: no effect
			return []string{"test:TestB"}, nil
		})
		if err != nil {
			t.Fatal(err)
		}
		b, _ := l.Task("b")
		if seen.ID != "b" || b.State != StateVerified || b.Description != "second task" || b.Evidence[0] != "test:TestB" {
			t.Fatalf("seen=%+v b=%+v", seen, b)
		}
		if _, err := s.Verify(ctx, l.Revision, "b", pass("again")); !errors.Is(err, ErrInvalid) {
			t.Fatalf("re-verify: err = %v", err)
		}
		if _, err := s.Verify(ctx, l.Revision, "zz", pass("e")); !errors.Is(err, ErrUnknownTask) {
			t.Fatalf("unknown task: err = %v", err)
		}
		// A verified task can be reopened by the host.
		l, err = s.Update(l.Revision, "b", StatePending, "regression found")
		if err != nil {
			t.Fatal(err)
		}
		if b, _ := l.Task("b"); b.State != StatePending {
			t.Fatalf("reopened b = %+v", b)
		}
	})

	t.Run("cancelled", func(t *testing.T) {
		s := newTestStore(t)
		l := seed(t, s)
		cctx, cancel := context.WithCancel(ctx)
		_, err := s.Verify(cctx, l.Revision, "a", func(context.Context, Task) ([]string, error) {
			cancel()
			return []string{"e"}, nil
		})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		if got, _ := s.Load(); got.Revision != l.Revision {
			t.Fatal("cancelled verification changed the ledger")
		}
	})

	t.Run("ledger changed during verification", func(t *testing.T) {
		s := newTestStore(t)
		l := seed(t, s)
		_, err := s.Verify(ctx, l.Revision, "a", func(context.Context, Task) ([]string, error) {
			if _, err := s.Update(l.Revision, "a", StateBlocked); err != nil {
				t.Error(err)
			}
			return []string{"e"}, nil
		})
		if !errors.Is(err, ErrStaleRevision) {
			t.Fatalf("err = %v, want ErrStaleRevision", err)
		}
		got, _ := s.Load()
		if a, _ := got.Task("a"); a.State != StateBlocked {
			t.Fatalf("a = %+v, want the concurrent update kept", a)
		}
	})
}

func TestDefinitionImmutable(t *testing.T) {
	s := newTestStore(t)
	l := seed(t, s)
	// Snapshots are copies.
	l.Tasks[0].Description = "changed"
	l.Tasks[0].State = StateVerified
	if got, _ := s.Load(); got.Tasks[0].Description != "first task" || got.Tasks[0].State != StatePending {
		t.Fatal("changing a snapshot changed the ledger")
	}
	before := readFile(t, s.Path())
	for name, fn := range map[string]func(*Snapshot){
		"description": func(l *Snapshot) { l.Tasks[1].Description = "other" },
		"id":          func(l *Snapshot) { l.Tasks[1].ID = "bb" },
		"remove":      func(l *Snapshot) { l.Tasks = l.Tasks[:1] },
		"reorder":     func(l *Snapshot) { l.Tasks[0], l.Tasks[1] = l.Tasks[1], l.Tasks[0] },
		"verified":    func(l *Snapshot) { l.Tasks[1].State = StateVerified },
	} {
		_, err := s.mutate(l.Revision, func(l *Snapshot) error { fn(l); return nil })
		if err == nil {
			t.Fatalf("%s: mutation accepted", name)
		}
	}
	if !bytes.Equal(before, readFile(t, s.Path())) {
		t.Fatal("rejected mutation changed the file")
	}
}

// TestPowerLoss simulates failures and crashes during a write: the previous
// ledger must survive intact and leftovers must not be read.
func TestPowerLoss(t *testing.T) {
	t.Run("write fails part-way", func(t *testing.T) {
		s := newTestStore(t)
		l := seed(t, s)
		before := readFile(t, s.Path())
		setWriteHook(t, func(f *os.File, data []byte) error {
			_, _ = f.Write(data[:len(data)/2])
			return errors.New("no space left on device")
		})
		if _, err := s.Update(l.Revision, "a", StateRunning); err == nil {
			t.Fatal("failed write reported success")
		}
		writeTempHook = nil
		if !bytes.Equal(before, readFile(t, s.Path())) {
			t.Fatal("failed write changed the ledger")
		}
		assertNoTempFiles(t, filepath.Dir(s.Path()))
		if _, err := s.Update(l.Revision, "a", StateRunning); err != nil {
			t.Fatalf("update after failed write: %v", err)
		}
	})

	t.Run("crash leaves a temporary file", func(t *testing.T) {
		s := newTestStore(t)
		l := seed(t, s)
		// A crash before the rename leaves a partial temporary file.
		tmp, err := os.CreateTemp(filepath.Dir(s.Path()), tempPattern)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = tmp.WriteString(`{"version":1,"revision":99,"tasks":[{"id":"a","descr`)
		_ = tmp.Close()
		got, err := s.Load()
		if err != nil || got.Revision != l.Revision {
			t.Fatalf("load = rev %d, %v; want rev %d", got.Revision, err, l.Revision)
		}
		if _, err := s.Update(l.Revision, "a", StateRunning); err != nil {
			t.Fatal(err)
		}
	})
}

func TestCorruptLedger(t *testing.T) {
	s := newTestStore(t)
	seed(t, s)
	good := readFile(t, s.Path())
	cases := []struct {
		name string
		data string
		want error
	}{
		{"empty", "", ErrCorrupt},
		{"truncated", string(good[:len(good)/2]), ErrCorrupt},
		{"garbage", "\x00\x00\x00\x00", ErrCorrupt},
		{"not an object", `[1,2]`, ErrCorrupt},
		{"no version", `{"revision":1,"tasks":[]}`, ErrCorrupt},
		{"future version", `{"version":2,"revision":1,"tasks":[],"owner":"x"}`, ErrUnsupportedVersion},
		{"version zero", `{"version":0,"revision":1,"tasks":[]}`, ErrUnsupportedVersion},
		{"unknown field", `{"version":1,"revision":1,"tasks":[],"extra":1}`, ErrCorrupt},
		{"trailing data", string(good) + `{}`, ErrCorrupt},
		{"no tasks", `{"version":1,"revision":1}`, ErrCorrupt},
		{"duplicate ids", `{"version":1,"revision":1,"tasks":[{"id":"a","description":"d","state":"pending"},{"id":"a","description":"e","state":"pending"}]}`, ErrDuplicateID},
		{"bad state", `{"version":1,"revision":1,"tasks":[{"id":"a","description":"d","state":"done"}]}`, ErrCorrupt},
		{"bad id", `{"version":1,"revision":1,"tasks":[{"id":"../a","description":"d","state":"pending"}]}`, ErrCorrupt},
		{"verified without evidence", `{"version":1,"revision":1,"tasks":[{"id":"a","description":"d","state":"verified"}]}`, ErrCorrupt},
		{"oversized", `{"version":1,"revision":1,"tasks":[]}` + strings.Repeat(" ", MaxFileBytes), ErrCorrupt},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := os.WriteFile(s.Path(), []byte(tc.data), 0o600); err != nil {
				t.Fatal(err)
			}
			if _, err := s.Load(); !errors.Is(err, tc.want) {
				t.Fatalf("load: err = %v, want %v", err, tc.want)
			}
			// Updates refuse to build on a corrupt ledger and leave it as is.
			if _, err := s.Update(1, "a", StateRunning); !errors.Is(err, tc.want) {
				t.Fatalf("update: err = %v, want %v", err, tc.want)
			}
			if got := readFile(t, s.Path()); string(got) != tc.data {
				t.Fatal("corrupt ledger was rewritten")
			}
		})
	}
}

func TestLoadNotARegularFile(t *testing.T) {
	dir := t.TempDir()
	if _, err := NewStore(dir).Load(); err == nil {
		t.Fatal("loading a directory succeeded")
	}
	if _, err := NewStore("").Load(); !errors.Is(err, ErrInvalid) {
		t.Fatalf("empty path: err = %v", err)
	}
}

// TestConcurrentUpdates runs read-modify-write loops from several goroutines
// and two Store values on one path; every update must land exactly once.
func TestConcurrentUpdates(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ledger.json")
	stores := []*Store{NewStore(path), NewStore(path)}
	l := seed(t, stores[0])
	const workers, perWorker = 8, 10
	var wg sync.WaitGroup
	errs := make(chan error, workers)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			s := stores[w%2]
			for i := 0; i < perWorker; {
				cur, err := s.Load()
				if err != nil {
					errs <- err
					return
				}
				_, err = s.Update(cur.Revision, "c", "", fmt.Sprintf("w%d-%d", w, i))
				if errors.Is(err, ErrStaleRevision) {
					continue
				}
				if err != nil {
					errs <- err
					return
				}
				i++
			}
		}(w)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	got, err := stores[1].Load()
	if err != nil {
		t.Fatal(err)
	}
	if want := l.Revision + workers*perWorker; got.Revision != want {
		t.Fatalf("revision = %d, want %d (lost or duplicated update)", got.Revision, want)
	}
	assertNoTempFiles(t, filepath.Dir(path))
}
