package tool

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
)

// This file is path-policy-free file mutation: it makes one write atomic and
// bounded. WHICH paths may be written is decided elsewhere (permission/editpath.go
// and the host's CanUseTool); nothing here is a sandbox, and in local mode a
// path is still resolved by the host OS. A secure profile needs the filesystem
// operations scoped by the execution backend (descriptor-relative or remote),
// not a stricter local resolver; see the README.

// errFileChanged is returned when the file was modified between the read and the
// replacement: the edit was computed from content that no longer exists.
var errFileChanged = errors.New("file changed while it was being edited; read it again")

// writeTempHook lets tests make the write of the temporary file fail part-way.
var writeTempHook func(w io.Writer, data []byte) (int, error)

// writeLimit bounds the size of a file Write/Edit/MultiEdit may produce. It is
// the same limit that bounds what they may read (ToolContext.MaxReadFileBytes).
func (tc *ToolContext) writeLimit() int64 { return tc.readFileLimit() }

// readForEdit reads a regular file of at most max bytes for modification and
// returns the FileInfo of the descriptor it read, so the later replacement can
// tell whether the file changed in between.
func readForEdit(ctx context.Context, fsys FS, path string, max int64) ([]byte, os.FileInfo, error) {
	return readRegularFileFS(ctx, fsys, path, max)
}

// atomicReplace writes data to path so that a reader sees either the old file
// or the new one, never a mix, and a failure leaves the original untouched.
//
//   - A symlink is followed: the file it points at is replaced and the link is
//     kept. A dangling symlink is refused.
//   - The data goes to a temporary file in the same directory (created 0600
//     O_EXCL), is given perm, synced, and renamed over the target. On any error
//     the temporary file is removed.
//   - expect, when non-nil, is the FileInfo seen when the content was read; if
//     the target no longer matches (different file, size or mtime) the write is
//     refused with errFileChanged. When nil the target must not exist: a file
//     created concurrently is not overwritten. This narrows, and does not close,
//     the window between the check and the rename; it is not a lock.
//   - ctx is checked before the replacement, so a cancelled call changes nothing.
//   - Ownership, hard links and extended attributes of an existing file are not
//     preserved (the target becomes a new inode); its permission bits are.
//   - Replacement needs write permission on the directory. If a temporary file
//     cannot be created there because of permissions, the file is written in
//     place instead (the previous behaviour), which is not atomic.
func atomicReplace(ctx context.Context, path string, data []byte, perm os.FileMode, expect os.FileInfo) error {
	target := path
	if li, err := os.Lstat(path); err == nil && li.Mode()&os.ModeSymlink != 0 {
		resolved, err := filepath.EvalSymlinks(path)
		if err != nil {
			return fmt.Errorf("symbolic link %s does not resolve to an existing file", path)
		}
		target = resolved
	}
	dir := filepath.Dir(target)
	tmp, err := os.CreateTemp(dir, ".norma-edit-*")
	if err != nil {
		if errors.Is(err, fs.ErrPermission) && expect != nil {
			return writeInPlace(ctx, target, data, expect)
		}
		return err
	}
	tmpName := tmp.Name()
	ok := false
	defer func() {
		if !ok {
			_ = tmp.Close()
			_ = os.Remove(tmpName)
		}
	}()
	var w io.Writer = tmp
	if writeTempHook != nil {
		if _, err := writeTempHook(tmp, data); err != nil {
			return err
		}
	} else if _, err := w.Write(data); err != nil {
		return err
	}
	if err := tmp.Chmod(perm); err != nil && !errors.Is(err, errors.ErrUnsupported) {
		return err
	}
	if err := tmp.Sync(); err != nil {
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := checkUnchanged(target, expect); err != nil {
		return err
	}
	if expect == nil {
		// No-clobber publication: Link fails if the name now exists.
		if err := os.Link(tmpName, target); err == nil {
			_ = os.Remove(tmpName)
			ok = true
			return nil
		} else if errors.Is(err, fs.ErrExist) {
			return errFileChanged
		}
		// Hard links unsupported here: fall through to rename.
	}
	if err := os.Rename(tmpName, target); err != nil {
		return err
	}
	ok = true
	if d, err := os.Open(dir); err == nil { // best effort: persist the rename
		_ = d.Sync()
		_ = d.Close()
	}
	return nil
}

// checkUnchanged compares the target with what was read (expect), or checks that
// it does not exist (expect nil).
func checkUnchanged(target string, expect os.FileInfo) error {
	cur, err := os.Stat(target)
	if expect == nil {
		if err == nil {
			return errFileChanged
		}
		if !errors.Is(err, fs.ErrNotExist) {
			return err
		}
		return nil
	}
	if err != nil {
		return errFileChanged
	}
	if !os.SameFile(cur, expect) || cur.Size() != expect.Size() || !cur.ModTime().Equal(expect.ModTime()) {
		return errFileChanged
	}
	return nil
}

// writeInPlace is the fallback for a directory we cannot create files in. The
// target must still be the regular file that was read.
func writeInPlace(ctx context.Context, target string, data []byte, expect os.FileInfo) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := checkUnchanged(target, expect); err != nil {
		return err
	}
	f, err := os.OpenFile(target, os.O_WRONLY|os.O_TRUNC, 0)
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

// editPerm is the permission bits a replaced file keeps, or 0644 for a new one.
func editPerm(fi os.FileInfo) os.FileMode {
	if fi == nil {
		return 0o644
	}
	return fi.Mode().Perm()
}
