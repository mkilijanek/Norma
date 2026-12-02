package tool

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"syscall"

	"github.com/mkilijanek/Norma/permission"
)

// FS is the file system the built-in file tools (Read, Write, Edit, MultiEdit,
// LS, Glob, Grep) and the permission path checks act on. The zero configuration
// is the local file system, exactly as before. An ExecBackend can provide its
// own by implementing FSBackend; the tools then never touch the host's files.
//
// The interface is deliberately coarse (the SDK's tool semantics, not a mirror of
// package os) so that a remote implementation maps onto a handful of calls. Every
// method takes the call's context, because remote calls can hang. Paths are
// paths on that file system: WorkingDir, ProtectedPaths and permission checks are
// interpreted there too. Implementations must be safe for concurrent use.
type FS interface {
	// Stat follows symlinks; Lstat does not. A missing file must satisfy
	// errors.Is(err, fs.ErrNotExist).
	Stat(ctx context.Context, name string) (fs.FileInfo, error)
	Lstat(ctx context.Context, name string) (fs.FileInfo, error)
	// EvalSymlinks resolves every symlink in name (like filepath.EvalSymlinks). It
	// fails for a missing path, a dangling link or a loop.
	EvalSymlinks(ctx context.Context, name string) (string, error)
	// ReadDir lists a directory (entries need not be sorted; the SDK sorts).
	ReadDir(ctx context.Context, name string) ([]fs.DirEntry, error)
	// ReadFile opens name for reading, following symlinks, and returns the opened
	// file's info (the same file the reader reads, not a second lookup). It must
	// not block on a FIFO or device and must not follow a path swapped after the
	// info was taken. The SDK applies the size bound and the regular-file check
	// itself, whatever the implementation reports; the reader is closed by the SDK.
	ReadFile(ctx context.Context, name string) (io.ReadCloser, fs.FileInfo, error)
	// WriteFile replaces name with data so that a reader sees the old or the new
	// file, never a mix; a failure leaves the original untouched. perm is the mode
	// of the result. expect is a FileInfo this FS returned earlier (from ReadFile
	// or Stat): when non-nil, the write is refused with an error satisfying
	// errors.Is(err, ErrFileChanged) if the file no longer matches it; when nil the
	// file must not exist (a file created concurrently is not overwritten). A
	// symlink is followed (the target is replaced and the link kept) and a dangling
	// link is refused. This narrows, and does not close, the window between the
	// check and the replacement; it is not a lock.
	WriteFile(ctx context.Context, name string, data []byte, perm fs.FileMode, expect fs.FileInfo) error
	// MkdirAll creates a directory and its parents.
	MkdirAll(ctx context.Context, name string, perm fs.FileMode) error
}

// FSBackend is the optional capability of an ExecBackend to provide the file
// system the file tools act on. A backend without it is refused for the file
// tools: they never fall back to the host's files.
//
// FS must be cheap and return the same file system on every call: the permission
// checks and the tool that acts afterwards each ask for it, and must see one
// file system.
type FSBackend interface {
	FS() FS
}

// ErrFileChanged is returned (wrapped) by FS.WriteFile when the file was modified
// between the read and the replacement.
var ErrFileChanged = errFileChanged

// fsFor returns the file system for this call: the host's when no backend is
// selected, the backend's when it provides one, and an error otherwise.
func fsFor(tc *ToolContext) (FS, error) {
	if tc == nil || tc.Exec == nil {
		return localFS{}, nil
	}
	fb, ok := tc.Exec.(FSBackend)
	if !ok {
		return nil, fmt.Errorf("%s", backendRefusal("a file tool"))
	}
	f := fb.FS()
	if f == nil {
		return nil, errors.New("execution backend: no file system")
	}
	return f, nil
}

// HostBoundUnder reports whether the named built-in tool would act on the host
// (and must be refused) given the selected backend: file tools are routed through
// a backend that implements FSBackend, so only the others stay refused.
func HostBoundUnder(b ExecBackend, name string) bool {
	if !HostBound(name) {
		return false
	}
	if _, ok := b.(FSBackend); ok && fsTools[name] {
		return false
	}
	return true
}

// fsTools are the built-in tools routed through FS.
var fsTools = map[string]bool{"Read": true, "Write": true, "Edit": true, "MultiEdit": true, "LS": true, "Glob": true, "Grep": true}

// PathResolverFor adapts the file system of the selected backend to the
// permission package's resolver, bound to ctx. nil for local execution (the
// permission checks then resolve through the host OS) and for a backend without
// FSBackend (its file tools are refused anyway).
func PathResolverFor(ctx context.Context, b ExecBackend) permission.PathResolver {
	fb, ok := b.(FSBackend)
	if !ok || fb.FS() == nil {
		return nil
	}
	return pathResolver{ctx: ctx, fs: fb.FS()}
}

type pathResolver struct {
	ctx context.Context
	fs  FS
}

func (p pathResolver) EvalSymlinks(name string) (string, error) {
	return p.fs.EvalSymlinks(p.ctx, name)
}
func (p pathResolver) Lstat(name string) (fs.FileInfo, error) { return p.fs.Lstat(p.ctx, name) }

// localFS is the host's file system: the behaviour the tools always had.
type localFS struct{}

func (localFS) Stat(_ context.Context, n string) (fs.FileInfo, error)  { return os.Stat(n) }
func (localFS) Lstat(_ context.Context, n string) (fs.FileInfo, error) { return os.Lstat(n) }
func (localFS) EvalSymlinks(_ context.Context, n string) (string, error) {
	return filepath.EvalSymlinks(n)
}
func (localFS) ReadDir(_ context.Context, n string) ([]fs.DirEntry, error) { return os.ReadDir(n) }
func (localFS) MkdirAll(_ context.Context, n string, perm fs.FileMode) error {
	return os.MkdirAll(n, perm)
}

// ReadFile opens O_NONBLOCK (a FIFO with no writer returns at once) and O_NOCTTY (a
// terminal cannot become the controlling terminal); the info is the descriptor's.
func (localFS) ReadFile(_ context.Context, n string) (io.ReadCloser, fs.FileInfo, error) {
	f, err := os.OpenFile(n, os.O_RDONLY|syscall.O_NONBLOCK|syscall.O_NOCTTY, 0)
	if err != nil {
		return nil, nil, err
	}
	fi, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, nil, err
	}
	return f, fi, nil
}

func (localFS) WriteFile(ctx context.Context, n string, data []byte, perm fs.FileMode, expect fs.FileInfo) error {
	return atomicReplace(ctx, n, data, perm, expect)
}

// walkFS is filepath.WalkDir over an FS: lexical order, symlinks are reported and
// not followed, fs.SkipDir / filepath.SkipAll work as there, and a cancelled
// context stops the walk with its error.
func walkFS(ctx context.Context, fsys FS, root string, fn fs.WalkDirFunc) error {
	info, err := fsys.Lstat(ctx, root)
	if err != nil {
		err = fn(root, nil, err)
	} else {
		err = walkDirFS(ctx, fsys, root, fs.FileInfoToDirEntry(info), fn)
	}
	if err == filepath.SkipDir || err == filepath.SkipAll {
		return nil
	}
	return err
}

func walkDirFS(ctx context.Context, fsys FS, p string, d fs.DirEntry, fn fs.WalkDirFunc) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := fn(p, d, nil); err != nil || !d.IsDir() {
		if err == filepath.SkipDir && d.IsDir() {
			err = nil
		}
		return err
	}
	ents, err := fsys.ReadDir(ctx, p)
	if err != nil {
		if err = fn(p, d, err); err != nil {
			if err == filepath.SkipDir && d.IsDir() {
				err = nil
			}
			return err
		}
	}
	sort.Slice(ents, func(i, j int) bool { return ents[i].Name() < ents[j].Name() })
	for _, e := range ents {
		if err := walkDirFS(ctx, fsys, filepath.Join(p, e.Name()), e, fn); err != nil {
			if err == filepath.SkipDir {
				break
			}
			return err
		}
	}
	return nil
}
