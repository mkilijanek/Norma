package harness

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

// hFS is a tiny guest file system: files, and symlinks that resolve elsewhere.
type hFS struct {
	mu    sync.Mutex
	files map[string]string
	links map[string]string
	dirs  map[string]bool
}

type hInfo struct {
	name string
	size int
	dir  bool
	id   int
}

func (i hInfo) Name() string { return path.Base(i.name) }
func (i hInfo) Size() int64  { return int64(i.size) }
func (i hInfo) Mode() fs.FileMode {
	if i.dir {
		return fs.ModeDir | 0o755
	}
	return 0o644
}
func (i hInfo) ModTime() time.Time { return time.Unix(1, 0) }
func (i hInfo) IsDir() bool        { return i.dir }
func (i hInfo) Sys() any           { return i.id }

func (f *hFS) real(p string) string {
	p = path.Clean(p)
	if t, ok := f.links[p]; ok {
		return t
	}
	return p
}

func (f *hFS) Stat(_ context.Context, n string) (fs.FileInfo, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	r := f.real(n)
	if f.dirs[r] {
		return hInfo{name: r, dir: true}, nil
	}
	if c, ok := f.files[r]; ok {
		return hInfo{name: r, size: len(c), id: len(c)}, nil
	}
	return nil, &fs.PathError{Op: "stat", Path: n, Err: fs.ErrNotExist}
}
func (f *hFS) Lstat(ctx context.Context, n string) (fs.FileInfo, error) {
	f.mu.Lock()
	_, isLink := f.links[path.Clean(n)]
	f.mu.Unlock()
	if isLink {
		return hInfo{name: n}, nil // the link itself, whatever it points at
	}
	return f.Stat(ctx, n)
}
func (f *hFS) EvalSymlinks(_ context.Context, n string) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	r := f.real(n)
	if f.dirs[r] || f.files[r] != "" {
		return r, nil
	}
	return "", fs.ErrNotExist
}
func (f *hFS) ReadDir(context.Context, string) ([]fs.DirEntry, error) { return nil, errors.New("no") }
func (f *hFS) ReadFile(ctx context.Context, n string) (io.ReadCloser, fs.FileInfo, error) {
	info, err := f.Stat(ctx, n)
	if err != nil {
		return nil, nil, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	return io.NopCloser(bytes.NewReader([]byte(f.files[f.real(n)]))), info, nil
}
func (f *hFS) WriteFile(_ context.Context, n string, data []byte, _ fs.FileMode, _ fs.FileInfo) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.files[f.real(n)] = string(data)
	return nil
}
func (f *hFS) MkdirAll(_ context.Context, n string, _ fs.FileMode) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.dirs[path.Clean(n)] = true
	return nil
}

type fsBackend struct {
	refuseBackend
	fsys tool.FS
}

func (b *fsBackend) FS() tool.FS { return b.fsys }

// With a backend that provides a file system the file tools are not refused by the
// gate: they act on the guest, never on the host file at the same path. The path
// checks resolve on the guest too: an in-tree write is auto-allowed under
// acceptEdits although the guest's working directory does not exist on the host,
// and a write through a guest symlink out of the tree is put to the approval
// callback.
func TestBackendFSRoutingAndPermissionResolver(t *testing.T) {
	host := t.TempDir()
	hostFile := filepath.Join(host, "a.txt")
	os.WriteFile(hostFile, []byte("HOST-CONTENT"), 0o600)

	gfs := &hFS{
		files: map[string]string{"/guest/w/a.txt": "guest-content", "/outside/existing.txt": "outside"},
		links: map[string]string{"/guest/w/escape.txt": "/outside/existing.txt"},
		dirs:  map[string]bool{"/guest/w": true, "/outside": true},
	}
	be := &fsBackend{fsys: gfs}
	reg := tool.NewRegistry(tool.NewRead(), tool.NewWrite())

	var asked []string
	in := QueryInput{
		Tools: reg, WorkingDir: "/guest/w", PermissionMode: permission.ModeAcceptEdits, Exec: be,
		CanUseTool: func(_ context.Context, name string, input json.RawMessage, _ permission.Context) permission.Decision {
			asked = append(asked, name+" "+string(input))
			return permission.Denied("not in this test")
		},
	}

	if out := callTool(t, in, "Read", `{"file_path":"a.txt"}`); !strings.Contains(out, "guest-content") || strings.Contains(out, "HOST") {
		t.Fatalf("Read: %q", out)
	}
	if out := callTool(t, in, "Write", `{"file_path":"new.txt","content":"written"}`); strings.Contains(out, "Error") {
		t.Fatalf("in-tree Write: %q", out)
	}
	if len(asked) != 0 {
		t.Fatalf("an in-tree guest write was not auto-allowed (resolver not used?): %v", asked)
	}
	if gfs.files["/guest/w/new.txt"] != "written" {
		t.Errorf("guest file = %q", gfs.files["/guest/w/new.txt"])
	}
	out := callTool(t, in, "Write", `{"file_path":"escape.txt","content":"x"}`)
	if len(asked) != 1 || !strings.Contains(asked[0], "escape.txt") {
		t.Fatalf("the symlink escape was not put to the approval callback: %v (%q)", asked, out)
	}
	if gfs.files["/outside/existing.txt"] != "outside" {
		t.Error("the escaping write happened without approval")
	}
	if got, _ := os.ReadFile(hostFile); string(got) != "HOST-CONTENT" {
		t.Error("the host file was touched")
	}
	if _, err := os.Stat(filepath.Join(host, "new.txt")); err == nil {
		t.Error("a file was created on the host")
	}

	// Without the capability the gate still refuses (and the deferred path too).
	plain := QueryInput{Tools: reg, WorkingDir: host, PermissionMode: permission.ModeBypass, Exec: &refuseBackend{}}
	if out := callTool(t, plain, "Read", `{"file_path":"`+hostFile+`"}`); !strings.Contains(out, "not supported by the configured execution backend") {
		t.Errorf("no FSBackend: %q", out)
	}
}
