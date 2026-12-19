package memory

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"sync"
)

// dirLocks serializes the writers of one memory directory within this
// process. It is keyed by the cleaned absolute directory, so two Store values
// for the same directory share a lock. It is not a lock between processes.
var dirLocks sync.Map // string -> *sync.Mutex

// lock takes the in-process write lock of the store's directory and returns
// its unlock function.
func (s *Store) lock() func() {
	key := filepath.Clean(s.Dir)
	if abs, err := filepath.Abs(s.Dir); err == nil {
		key = abs
	}
	v, _ := dirLocks.LoadOrStore(key, new(sync.Mutex))
	mu := v.(*sync.Mutex)
	mu.Lock()
	return mu.Unlock
}

// tempPattern names in-flight writes. It must not end in ".md", so Scan never
// reads a half-written file as a memory; one left behind by a crash is ignored.
const tempPattern = ".memory-*.tmp"

// writeTempHook, when set by a test, replaces the write of data to the
// temporary file that will become target, so tests can inject a failed write.
var writeTempHook func(target string, f *os.File, data []byte) error

// writeAtomic replaces path with data: the bytes go to a temporary file in the
// same directory, which gets mode 0600, is synced and then published over
// path; the directory is then synced (best effort) so the publication survives
// a crash. Any error before publication leaves path as it was and removes the
// temporary file, so a reader sees either the old or the new content, never a
// truncated file.
//
// With noClobber the file is published with a hard link, which fails with an
// error wrapping fs.ErrExist if path exists by then (another process created
// it after the caller checked). Where hard links are unsupported it falls back
// to rename.
func writeAtomic(path string, data []byte, noClobber bool) (err error) {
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
		err = writeTempHook(path, tmp, data)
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
	linked := false
	if noClobber {
		switch lerr := os.Link(name, path); {
		case lerr == nil:
			linked = true
			_ = os.Remove(name)
		case errors.Is(lerr, fs.ErrExist):
			err = lerr
			return err
		}
		// Hard links unsupported here: fall through to rename.
	}
	if !linked {
		if err = os.Rename(name, path); err != nil {
			return err
		}
	}
	if d, derr := os.Open(dir); derr == nil {
		_ = d.Sync()
		_ = d.Close()
	}
	return nil
}
