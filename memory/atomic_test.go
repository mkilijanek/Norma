package memory

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

// setWriteHook installs writeTempHook for one test. Tests using it must not run
// in parallel.
func setWriteHook(t *testing.T, h func(target string, f *os.File, data []byte) error) {
	t.Helper()
	writeTempHook = h
	t.Cleanup(func() { writeTempHook = nil })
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

func TestConcurrentSavesAndReads(t *testing.T) {
	dir := t.TempDir()
	// Two Store values on one directory share the write lock.
	stores := []*Store{NewStore(dir), {Dir: dir}}
	const n = 40
	var wg sync.WaitGroup
	errs := make(chan error, 4*n)
	for i := 0; i < n; i++ {
		wg.Add(2)
		go func(i int) {
			defer wg.Done()
			s := stores[i%2]
			name := fmt.Sprintf("Note %02d", i)
			if err := s.Save(Memory{Name: name, Description: "d" + name, Content: strings.Repeat(name+" ", 200)}); err != nil {
				errs <- fmt.Errorf("save %s: %w", name, err)
			}
		}(i)
		go func(i int) {
			defer wg.Done()
			s := stores[(i+1)%2]
			mems, err := s.Scan()
			if err != nil {
				errs <- err
				return
			}
			for _, m := range mems {
				if !strings.HasPrefix(m.Name, "Note ") || !strings.HasPrefix(m.Content, m.Name+" ") {
					errs <- fmt.Errorf("torn or foreign record %q: %.40q", m.Name, m.Content)
				}
			}
			if idx := s.Index(); !strings.HasPrefix(idx, "# Memory\n") {
				errs <- fmt.Errorf("torn index: %.40q", idx)
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}

	s := stores[0]
	mems, err := s.Scan()
	if err != nil || len(mems) != n {
		t.Fatalf("scan=%d err=%v, want %d", len(mems), err, n)
	}
	idx := s.Index()
	for i := 0; i < n; i++ {
		name := fmt.Sprintf("Note %02d", i)
		m, err := s.Read(name)
		if err != nil || m.Name != name || !strings.HasPrefix(m.Content, name+" ") {
			t.Fatalf("read %s: %+v err=%v", name, m, err)
		}
		if !strings.Contains(idx, "["+name+"]") {
			t.Fatalf("index misses %s:\n%s", name, idx)
		}
	}
	assertNoTempFiles(t, dir)
}

func TestConcurrentCollidingSaves(t *testing.T) {
	for round := 0; round < 25; round++ {
		dir := t.TempDir()
		names := []string{"C++", "C#"}
		results := make([]error, len(names))
		var wg sync.WaitGroup
		for i, name := range names {
			wg.Add(1)
			go func(i int, name string) {
				defer wg.Done()
				results[i] = NewStore(dir).Save(Memory{Name: name, Content: "about " + name})
			}(i, name)
		}
		wg.Wait()

		winner := -1
		for i, err := range results {
			switch {
			case err == nil:
				if winner >= 0 {
					t.Fatalf("round %d: both %q and %q saved", round, names[winner], names[i])
				}
				winner = i
			case !errors.Is(err, ErrNameCollision):
				t.Fatalf("round %d: save %q: %v", round, names[i], err)
			}
		}
		if winner < 0 {
			t.Fatalf("round %d: neither save succeeded: %v", round, results)
		}
		s := NewStore(dir)
		m, err := s.Read(names[winner])
		if err != nil || m.Content != "about "+names[winner]+"\n" {
			t.Fatalf("round %d: winner %q: %+v err=%v", round, names[winner], m, err)
		}
		if idx := s.Index(); !strings.Contains(idx, "["+names[winner]+"](c.md)") || strings.Contains(idx, "["+names[1-winner]+"]") {
			t.Fatalf("round %d: index:\n%s", round, idx)
		}
	}
}

func TestSaveWriteFailurePreservesPrevious(t *testing.T) {
	s := NewStore(t.TempDir())
	if err := s.Save(Memory{Name: "Deploy", Description: "v1", Content: "first version"}); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(s.Dir, "deploy.md")
	before, _ := os.ReadFile(path)
	indexBefore := s.Index()

	boom := errors.New("disk full")
	setWriteHook(t, func(target string, f *os.File, data []byte) error {
		if target == path {
			_, _ = f.Write(data[:len(data)/2]) // a partial write, then the failure
			return boom
		}
		_, err := f.Write(data)
		return err
	})
	if err := s.Save(Memory{Name: "Deploy", Description: "v2", Content: "second version, much longer than the first"}); !errors.Is(err, boom) {
		t.Fatalf("save err=%v, want %v", err, boom)
	}
	if after, _ := os.ReadFile(path); string(after) != string(before) {
		t.Fatalf("record changed by a failed save:\n%s", after)
	}
	if idx := s.Index(); idx != indexBefore {
		t.Fatalf("index changed by a failed save:\n%s", idx)
	}
	if err := s.Save(Memory{Name: "Other", Content: "x"}); err != nil {
		t.Fatalf("hook only fails deploy.md, got %v", err)
	}
	writeTempHook = nil
	assertNoTempFiles(t, s.Dir)
	if m, err := s.Read("Deploy"); err != nil || m.Description != "v1" {
		t.Fatalf("read after failure: %+v err=%v", m, err)
	}
}

func TestSaveNewRecordWriteFailureLeavesNoFile(t *testing.T) {
	s := NewStore(t.TempDir())
	boom := errors.New("io error")
	setWriteHook(t, func(string, *os.File, []byte) error { return boom })
	if err := s.Save(Memory{Name: "Fresh", Content: "x"}); !errors.Is(err, boom) {
		t.Fatalf("save err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(s.Dir, "fresh.md")); !os.IsNotExist(err) {
		t.Fatalf("record exists after failed save: %v", err)
	}
	assertNoTempFiles(t, s.Dir)
}

func TestIndexFailureThenRebuild(t *testing.T) {
	s := NewStore(t.TempDir())
	if err := s.Save(Memory{Name: "Alpha", Description: "a", Content: "a"}); err != nil {
		t.Fatal(err)
	}
	indexPath := filepath.Join(s.Dir, indexFile)
	boom := errors.New("index write failed")
	setWriteHook(t, func(target string, f *os.File, data []byte) error {
		if target == indexPath {
			return boom
		}
		_, err := f.Write(data)
		return err
	})
	if err := s.Save(Memory{Name: "Beta", Description: "b", Content: "b"}); !errors.Is(err, boom) {
		t.Fatalf("save err=%v, want %v", err, boom)
	}
	// The record is saved; the index is the previous, intact one.
	if m, err := s.Read("Beta"); err != nil || m.Content != "b\n" {
		t.Fatalf("record after index failure: %+v err=%v", m, err)
	}
	idx := s.Index()
	if !strings.Contains(idx, "[Alpha]") || strings.Contains(idx, "[Beta]") {
		t.Fatalf("index after failed rebuild:\n%s", idx)
	}
	if err := s.RebuildIndex(); !errors.Is(err, boom) {
		t.Fatalf("rebuild with failing hook err=%v", err)
	}
	assertNoTempFiles(t, s.Dir)

	writeTempHook = nil
	if err := s.RebuildIndex(); err != nil {
		t.Fatalf("rebuild: %v", err)
	}
	idx = s.Index()
	if !strings.Contains(idx, "[Alpha](alpha.md)") || !strings.Contains(idx, "[Beta](beta.md)") {
		t.Fatalf("index after rebuild:\n%s", idx)
	}

	// The next successful Save repairs it too.
	setWriteHook(t, func(target string, f *os.File, data []byte) error {
		if target == indexPath {
			return boom
		}
		_, err := f.Write(data)
		return err
	})
	if err := s.Save(Memory{Name: "Gamma", Content: "g"}); !errors.Is(err, boom) {
		t.Fatalf("save err=%v", err)
	}
	writeTempHook = nil
	if err := s.Save(Memory{Name: "Delta", Content: "d"}); err != nil {
		t.Fatal(err)
	}
	idx = s.Index()
	for _, name := range []string{"Alpha", "Beta", "Gamma", "Delta"} {
		if !strings.Contains(idx, "["+name+"]") {
			t.Fatalf("index misses %s after a successful save:\n%s", name, idx)
		}
	}
	if data, err := os.ReadFile(indexPath); err != nil || !strings.Contains(string(data), "[Gamma]") {
		t.Fatalf("MEMORY.md on disk: %q err=%v", data, err)
	}
}

// TestSaveRechecksFileCreatedByAnotherWriter simulates another process
// creating the record's file between Save's collision check and its write:
// Save must not overwrite it.
func TestSaveRechecksFileCreatedByAnotherWriter(t *testing.T) {
	s := NewStore(t.TempDir())
	path := filepath.Join(s.Dir, "c.md")
	other := renderFrontmatter(Memory{Name: "C++", Content: "written by another process"})
	setWriteHook(t, func(target string, f *os.File, data []byte) error {
		if target == path {
			if _, err := os.Stat(path); os.IsNotExist(err) {
				if err := os.WriteFile(path, []byte(other), 0o600); err != nil {
					return err
				}
			}
		}
		_, err := f.Write(data)
		return err
	})
	if err := s.Save(Memory{Name: "C#", Content: "mine"}); !errors.Is(err, ErrNameCollision) {
		t.Fatalf("save err=%v, want ErrNameCollision", err)
	}
	if data, _ := os.ReadFile(path); string(data) != other {
		t.Fatalf("other writer's record overwritten:\n%s", data)
	}
	assertNoTempFiles(t, s.Dir)

	// The stored name itself is an update of that record.
	if err := s.Save(Memory{Name: "C++", Content: "mine"}); err != nil {
		t.Fatalf("update: %v", err)
	}
	if m, _ := s.Read("C++"); m.Content != "mine\n" {
		t.Fatalf("content=%q", m.Content)
	}
}

func TestScanIgnoresLeftoverTempFiles(t *testing.T) {
	s := NewStore(t.TempDir())
	if err := s.Save(Memory{Name: "Kept", Content: "k"}); err != nil {
		t.Fatal(err)
	}
	// A crash mid-write leaves a temporary file; it is never read as a memory.
	if err := os.WriteFile(filepath.Join(s.Dir, ".memory-123.tmp"), []byte("---\nname: Torn\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	mems, err := s.Scan()
	if err != nil || len(mems) != 1 || mems[0].Name != "Kept" {
		t.Fatalf("scan=%+v err=%v", mems, err)
	}
	if err := s.RebuildIndex(); err != nil || strings.Contains(s.Index(), "Torn") {
		t.Fatalf("rebuild err=%v index:\n%s", err, s.Index())
	}
}

func TestSavedFilesArePrivate(t *testing.T) {
	s := NewStore(t.TempDir())
	if err := s.Save(Memory{Name: "Secret", Content: "x"}); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"secret.md", indexFile} {
		info, err := os.Stat(filepath.Join(s.Dir, f))
		if err != nil {
			t.Fatal(err)
		}
		if perm := info.Mode().Perm(); perm&0o077 != 0 && os.PathSeparator == '/' {
			t.Fatalf("%s mode %v, want 0600", f, perm)
		}
	}
}
