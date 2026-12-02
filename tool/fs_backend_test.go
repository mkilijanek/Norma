//go:build !windows

package tool

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// memFS is an in-memory FS. Its paths are used verbatim, so a test can put a file
// at the same path as a different file on the host: any access that leaks to the
// host then shows up as the wrong content.
type memFS struct {
	mu    sync.Mutex
	nodes map[string]*memNode
	seq   int
	calls []string // "Op name", in order

	onRead    func(name string) // runs after ReadFile took its info
	onReadDir func(name string)
	failAll   error // rejecting file system
}

type memNode struct {
	id    int
	dir   bool
	link  string // symlink target
	data  []byte
	mode  fs.FileMode
	mtime time.Time
}

func newMemFS() *memFS {
	m := &memFS{nodes: map[string]*memNode{}}
	m.nodes["/"] = &memNode{id: 0, dir: true, mode: 0o755, mtime: time.Now()}
	return m
}

type memInfo struct {
	name string
	n    memNode
}

func (i memInfo) Name() string { return path.Base(i.name) }
func (i memInfo) Size() int64  { return int64(len(i.n.data)) }
func (i memInfo) Mode() fs.FileMode {
	switch {
	case i.n.dir:
		return fs.ModeDir | i.n.mode
	case i.n.link != "":
		return fs.ModeSymlink | 0o777
	}
	return i.n.mode
}
func (i memInfo) ModTime() time.Time { return i.n.mtime }
func (i memInfo) IsDir() bool        { return i.n.dir }
func (i memInfo) Sys() any           { return i.n.id } // the backend's own identity

func (m *memFS) rec(op, name string) {
	m.mu.Lock()
	m.calls = append(m.calls, op+" "+name)
	m.mu.Unlock()
}

// put creates a file (and its directories).
func (m *memFS) put(name string, content string, mode fs.FileMode) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.mkdirs(path.Dir(name))
	m.seq++
	m.nodes[name] = &memNode{id: m.seq, data: []byte(content), mode: mode, mtime: time.Now()}
}

func (m *memFS) symlink(name, target string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.mkdirs(path.Dir(name))
	m.seq++
	m.nodes[name] = &memNode{id: m.seq, link: target, mtime: time.Now()}
}

func (m *memFS) mkdirs(dir string) {
	for d := dir; d != "/" && d != "."; d = path.Dir(d) {
		if _, ok := m.nodes[d]; !ok {
			m.seq++
			m.nodes[d] = &memNode{id: m.seq, dir: true, mode: 0o755, mtime: time.Now()}
		}
	}
}

func (m *memFS) content(name string) (string, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, ok := m.nodes[name]
	if !ok {
		return "", false
	}
	return string(n.data), true
}

// resolve follows symlinks in every component. Caller holds mu.
func (m *memFS) resolve(name string, followLast bool) (string, *memNode, error) {
	name = path.Clean(name)
	for hops := 0; hops < 20; hops++ {
		parts := strings.Split(strings.TrimPrefix(name, "/"), "/")
		cur := ""
		changed := false
		for i, p := range parts {
			if p == "" {
				continue
			}
			cur = cur + "/" + p
			n, ok := m.nodes[cur]
			if !ok {
				return cur, nil, fs.ErrNotExist
			}
			if n.link != "" && (i < len(parts)-1 || followLast) {
				t := n.link
				if !path.IsAbs(t) {
					t = path.Join(path.Dir(cur), t)
				}
				name = path.Join(append([]string{t}, parts[i+1:]...)...)
				changed = true
				break
			}
		}
		if !changed {
			if cur == "" {
				cur = "/"
			}
			return cur, m.nodes[cur], nil
		}
	}
	return "", nil, errors.New("too many links")
}

func (m *memFS) Stat(_ context.Context, name string) (fs.FileInfo, error) {
	m.rec("Stat", name)
	if m.failAll != nil {
		return nil, m.failAll
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	p, n, err := m.resolve(name, true)
	if err != nil {
		return nil, &fs.PathError{Op: "stat", Path: name, Err: err}
	}
	return memInfo{p, *n}, nil
}

func (m *memFS) Lstat(_ context.Context, name string) (fs.FileInfo, error) {
	m.rec("Lstat", name)
	if m.failAll != nil {
		return nil, m.failAll
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	p, n, err := m.resolve(name, false)
	if err != nil {
		return nil, &fs.PathError{Op: "lstat", Path: name, Err: err}
	}
	return memInfo{p, *n}, nil
}

func (m *memFS) EvalSymlinks(_ context.Context, name string) (string, error) {
	m.rec("EvalSymlinks", name)
	if m.failAll != nil {
		return "", m.failAll
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	p, _, err := m.resolve(name, true)
	if err != nil {
		return "", &fs.PathError{Op: "evalsymlinks", Path: name, Err: err}
	}
	return p, nil
}

func (m *memFS) ReadDir(_ context.Context, name string) ([]fs.DirEntry, error) {
	m.rec("ReadDir", name)
	if m.failAll != nil {
		return nil, m.failAll
	}
	if m.onReadDir != nil {
		m.onReadDir(name)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	p, n, err := m.resolve(name, true)
	if err != nil || !n.dir {
		return nil, &fs.PathError{Op: "readdir", Path: name, Err: fs.ErrNotExist}
	}
	var out []fs.DirEntry
	for k, c := range m.nodes {
		if k != "/" && path.Dir(k) == p {
			out = append(out, fs.FileInfoToDirEntry(memInfo{k, *c}))
		}
	}
	return out, nil
}

func (m *memFS) ReadFile(_ context.Context, name string) (io.ReadCloser, fs.FileInfo, error) {
	m.rec("ReadFile", name)
	if m.failAll != nil {
		return nil, nil, m.failAll
	}
	m.mu.Lock()
	p, n, err := m.resolve(name, true)
	if err != nil {
		m.mu.Unlock()
		return nil, nil, &fs.PathError{Op: "open", Path: name, Err: err}
	}
	info := memInfo{p, *n}
	data := append([]byte(nil), n.data...)
	m.mu.Unlock()
	if m.onRead != nil {
		m.onRead(name)
	}
	return io.NopCloser(bytes.NewReader(data)), info, nil
}

func (m *memFS) WriteFile(ctx context.Context, name string, data []byte, perm fs.FileMode, expect fs.FileInfo) error {
	m.rec("WriteFile", name)
	if m.failAll != nil {
		return m.failAll
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	p, n, err := m.resolve(name, true)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	if lp, ln, lerr := m.resolve(name, false); lerr == nil && ln.link != "" && n == nil {
		return fmt.Errorf("symbolic link %s does not resolve to an existing file", lp)
	}
	if expect == nil {
		if n != nil {
			return ErrFileChanged
		}
	} else if n == nil || expect.Sys() != n.id || expect.Size() != int64(len(n.data)) || !expect.ModTime().Equal(n.mtime) {
		return ErrFileChanged
	}
	if n == nil {
		m.mkdirs(path.Dir(p))
		m.seq++
		n = &memNode{id: m.seq}
		m.nodes[p] = n
	}
	// A replacement is a new inode, as with the local rename.
	m.seq++
	n.id, n.data, n.mode, n.mtime = m.seq, append([]byte(nil), data...), perm, time.Now()
	return nil
}

func (m *memFS) MkdirAll(_ context.Context, name string, _ fs.FileMode) error {
	m.rec("MkdirAll", name)
	if m.failAll != nil {
		return m.failAll
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.mkdirs(path.Clean(name))
	return nil
}

// fsExecBackend is an execution backend that also provides a file system.
type fsExecBackend struct {
	*fakeBackend
	fsys FS
}

func (b *fsExecBackend) FS() FS { return b.fsys }

func fsTC(dir string, fsys FS) (*ToolContext, *fsExecBackend) {
	be := &fsExecBackend{fakeBackend: &fakeBackend{}, fsys: fsys}
	return &ToolContext{WorkingDir: dir, Exec: be}, be
}

func toolJSON(t *testing.T, c CoreTool, tc *ToolContext, in map[string]any) Result {
	t.Helper()
	b, _ := json.Marshal(in)
	r, err := c.Call(context.Background(), b, tc)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func hostFile(t *testing.T, dir, name, content string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func hostContent(t *testing.T, p string) string {
	t.Helper()
	b, err := os.ReadFile(p)
	if err != nil {
		return "<missing>"
	}
	return string(b)
}

// Every file tool acts on the backend's file system. The host has a different
// file at each same path, so any host access would show in the output or in the
// host files.
func TestFileToolsUseBackendFS(t *testing.T) {
	dir := t.TempDir()
	hostA := hostFile(t, dir, "a.txt", "HOST-A needle\n")
	hostFile(t, dir, "sub/b.go", "HOST-B needle\n")
	hostEdit := hostFile(t, dir, "edit.txt", "HOST one two\n")

	// A file that exists only on the host must never appear; one that exists only in
	// the guest must be found by every tool (a host stat or walk would miss it).
	hostFile(t, dir, "host-only.txt", "HOST-ONLY needle\n")
	m := newMemFS()
	m.put(filepath.Join(dir, "guest-only.txt"), "GUEST-ONLY needle\n", 0o644)
	m.put(filepath.Join(dir, "a.txt"), "guest-a\nline two needle\n", 0o640)
	m.put(filepath.Join(dir, "sub/b.go"), "guest-b needle\n", 0o644)
	m.put(filepath.Join(dir, "edit.txt"), "guest one two\n", 0o600)
	tc, be := fsTC(dir, m)

	// Read.
	r := toolJSON(t, NewRead(), tc, map[string]any{"file_path": "a.txt"})
	if r.IsError || !strings.Contains(r.Flatten(), "guest-a") || strings.Contains(r.Flatten(), "HOST") {
		t.Fatalf("Read: %q", r.Flatten())
	}
	r = toolJSON(t, NewRead(), tc, map[string]any{"file_path": "guest-only.txt"})
	if r.IsError || !strings.Contains(r.Flatten(), "GUEST-ONLY") {
		t.Fatalf("Read of a guest-only file: %q", r.Flatten())
	}
	r = toolJSON(t, NewRead(), tc, map[string]any{"file_path": "host-only.txt"})
	if !r.IsError || strings.Contains(r.Flatten(), "HOST-ONLY") {
		t.Fatalf("Read of a host-only file: %q", r.Flatten())
	}
	// LS.
	r = toolJSON(t, NewLS(), tc, map[string]any{})
	if !strings.Contains(r.Flatten(), "a.txt") || !strings.Contains(r.Flatten(), "sub/") || !strings.Contains(r.Flatten(), "guest-only.txt") || strings.Contains(r.Flatten(), "host-only") {
		t.Fatalf("LS: %q", r.Flatten())
	}
	// Glob.
	r = toolJSON(t, NewGlob(), tc, map[string]any{"pattern": "**/*.go"})
	if !strings.Contains(r.Flatten(), "b.go") {
		t.Fatalf("Glob: %q", r.Flatten())
	}
	r = toolJSON(t, NewGlob(), tc, map[string]any{"pattern": "*.txt"})
	if !strings.Contains(r.Flatten(), "guest-only.txt") || strings.Contains(r.Flatten(), "host-only") {
		t.Fatalf("Glob *.txt: %q", r.Flatten())
	}
	// Grep (Go walk over the backend FS; rg never runs, see the dedicated test).
	r = toolJSON(t, NewGrep(), tc, map[string]any{"pattern": "needle", "output_mode": "content"})
	if !strings.Contains(r.Flatten(), "guest-b needle") || !strings.Contains(r.Flatten(), "GUEST-ONLY needle") || strings.Contains(r.Flatten(), "HOST") {
		t.Fatalf("Grep: %q", r.Flatten())
	}
	// A single-file Grep stats the backend's file too.
	r = toolJSON(t, NewGrep(), tc, map[string]any{"pattern": "needle", "path": filepath.Join(dir, "guest-only.txt"), "output_mode": "content"})
	if r.IsError || !strings.Contains(r.Flatten(), "GUEST-ONLY needle") {
		t.Fatalf("Grep single guest-only file: %q", r.Flatten())
	}
	// Edit and MultiEdit change the guest file and keep its mode; the host file is untouched.
	r = toolJSON(t, NewEdit(), tc, map[string]any{"file_path": "edit.txt", "old_string": "one", "new_string": "1"})
	if r.IsError {
		t.Fatalf("Edit: %q", r.Flatten())
	}
	r = toolJSON(t, NewMultiEdit(), tc, map[string]any{"file_path": "edit.txt", "edits": []map[string]any{{"old_string": "two", "new_string": "2"}}})
	if r.IsError {
		t.Fatalf("MultiEdit: %q", r.Flatten())
	}
	if got, _ := m.content(filepath.Join(dir, "edit.txt")); got != "guest 1 2\n" {
		t.Errorf("guest edit.txt = %q", got)
	}
	if n := m.nodes[filepath.Join(dir, "edit.txt")]; n.mode != 0o600 {
		t.Errorf("mode not kept: %o", n.mode)
	}
	if hostContent(t, hostEdit) != "HOST one two\n" {
		t.Error("the host file was modified")
	}
	// Write: overwrite and create (with a new directory) on the guest only.
	r = toolJSON(t, NewWrite(), tc, map[string]any{"file_path": "a.txt", "content": "new\n"})
	if r.IsError || !strings.Contains(r.Flatten(), "Overwrote") {
		t.Fatalf("Write: %q", r.Flatten())
	}
	r = toolJSON(t, NewWrite(), tc, map[string]any{"file_path": "newdir/c.txt", "content": "c\n"})
	if r.IsError || !strings.Contains(r.Flatten(), "Created") {
		t.Fatalf("Write new: %q", r.Flatten())
	}
	if got, _ := m.content(filepath.Join(dir, "newdir/c.txt")); got != "c\n" {
		t.Errorf("guest c.txt = %q", got)
	}
	if hostContent(t, hostA) != "HOST-A needle\n" {
		t.Error("the host a.txt was modified")
	}
	if _, err := os.Stat(filepath.Join(dir, "newdir")); err == nil {
		t.Error("a directory was created on the host")
	}
	if be.count() != 0 {
		t.Error("file tools used the exec path")
	}
}

// A file system that rejects everything leaves the host untouched and returns no
// host content, for every file tool.
func TestRejectingFSTouchesNoHostFile(t *testing.T) {
	dir := t.TempDir()
	hostA := hostFile(t, dir, "a.txt", "HOST-SECRET needle\n")
	m := newMemFS()
	m.failAll = errors.New("fs says no")
	tc, _ := fsTC(dir, m)

	cases := map[string]Result{
		"Read":      toolJSON(t, NewRead(), tc, map[string]any{"file_path": "a.txt"}),
		"Edit":      toolJSON(t, NewEdit(), tc, map[string]any{"file_path": "a.txt", "old_string": "HOST", "new_string": "X"}),
		"MultiEdit": toolJSON(t, NewMultiEdit(), tc, map[string]any{"file_path": "a.txt", "edits": []map[string]any{{"old_string": "HOST", "new_string": "X"}}}),
		"Write":     toolJSON(t, NewWrite(), tc, map[string]any{"file_path": "a.txt", "content": "overwritten"}),
		"WriteNew":  toolJSON(t, NewWrite(), tc, map[string]any{"file_path": "n/new.txt", "content": "x"}),
		"LS":        toolJSON(t, NewLS(), tc, map[string]any{}),
		"Grep":      toolJSON(t, NewGrep(), tc, map[string]any{"pattern": "needle", "output_mode": "content"}),
		"Glob":      toolJSON(t, NewGlob(), tc, map[string]any{"pattern": "*.txt"}),
	}
	for name, r := range cases {
		if strings.Contains(r.Flatten(), "HOST-SECRET") || strings.Contains(r.Flatten(), "a.txt\n") {
			t.Errorf("%s leaked host content: %q", name, r.Flatten())
		}
		if name != "Glob" && name != "Grep" && !r.IsError {
			t.Errorf("%s did not fail: %q", name, r.Flatten())
		}
	}
	if hostContent(t, hostA) != "HOST-SECRET needle\n" {
		t.Error("the host file was modified")
	}
	if _, err := os.Stat(filepath.Join(dir, "n")); err == nil {
		t.Error("a directory was created on the host")
	}
}

// A backend without a file system refuses every file tool (also when the tool is
// called directly, as the deferred-tool invoker does), and nothing reaches the host.
func TestBackendWithoutFSRefusesFileTools(t *testing.T) {
	dir := t.TempDir()
	hostA := hostFile(t, dir, "a.txt", "HOST-SECRET needle\n")
	be := &fakeBackend{}
	tc := &ToolContext{WorkingDir: dir, Exec: be}
	for name, r := range map[string]Result{
		"Read":      toolJSON(t, NewRead(), tc, map[string]any{"file_path": "a.txt"}),
		"Write":     toolJSON(t, NewWrite(), tc, map[string]any{"file_path": "a.txt", "content": "x"}),
		"Edit":      toolJSON(t, NewEdit(), tc, map[string]any{"file_path": "a.txt", "old_string": "HOST", "new_string": "X"}),
		"MultiEdit": toolJSON(t, NewMultiEdit(), tc, map[string]any{"file_path": "a.txt", "edits": []map[string]any{{"old_string": "HOST", "new_string": "X"}}}),
		"LS":        toolJSON(t, NewLS(), tc, map[string]any{}),
		"Glob":      toolJSON(t, NewGlob(), tc, map[string]any{"pattern": "*"}),
		"Grep":      toolJSON(t, NewGrep(), tc, map[string]any{"pattern": "needle"}),
	} {
		if !r.IsError || !strings.Contains(r.Flatten(), ErrBackendUnsupported.Error()) {
			t.Errorf("%s: %q", name, r.Flatten())
		}
	}
	if hostContent(t, hostA) != "HOST-SECRET needle\n" {
		t.Error("the host file was modified")
	}
	// The harness gate follows the capability.
	if !HostBoundUnder(be, "Read") || !HostBoundUnder(be, "NotebookEdit") {
		t.Error("without FSBackend the file tools stay refused")
	}
	fb := &fsExecBackend{fakeBackend: be, fsys: newMemFS()}
	if HostBoundUnder(fb, "Read") || HostBoundUnder(fb, "Grep") {
		t.Error("with FSBackend the file tools are routed")
	}
	if !HostBoundUnder(fb, "NotebookEdit") {
		t.Error("NotebookEdit is not routed and must stay refused")
	}
	// A backend whose FS() returns nil is an error, not a host fallback.
	r := toolJSON(t, NewRead(), &ToolContext{WorkingDir: dir, Exec: &fsExecBackend{fakeBackend: be}}, map[string]any{"file_path": "a.txt"})
	if !r.IsError || strings.Contains(r.Flatten(), "HOST") {
		t.Errorf("nil FS: %q", r.Flatten())
	}
}

// Under a backend file system, Grep never runs the host's ripgrep. A fake rg that
// records its run proves it (and the control proves the fake would have run).
func TestGrepUnderBackendFSNeverRunsRipgrep(t *testing.T) {
	bin := t.TempDir()
	dir := t.TempDir()
	sentinel := filepath.Join(t.TempDir(), "rg-ran")
	touch, err := exec.LookPath("touch") // absolute: ripgrepEnv leaves only bin on PATH
	if err != nil {
		t.Skip("no touch binary")
	}
	fakeBin(t, bin, "rg", touch+" "+sentinel+"\nexit 1")
	ripgrepEnv(t, bin)
	hostFile(t, dir, "a.txt", "needle\n")

	m := newMemFS()
	m.put(filepath.Join(dir, "a.txt"), "guest needle\n", 0o644)
	tc, _ := fsTC(dir, m)
	r := toolJSON(t, NewGrep(), tc, map[string]any{"pattern": "needle", "output_mode": "content"})
	if _, err := os.Stat(sentinel); err == nil {
		t.Fatal("host ripgrep ran under a backend file system")
	}
	if !strings.Contains(r.Flatten(), "guest needle") {
		t.Fatalf("Grep: %q", r.Flatten())
	}
	// Control: without a backend the same fake rg is used.
	toolJSON(t, NewGrep(), &ToolContext{WorkingDir: dir}, map[string]any{"pattern": "needle"})
	if _, err := os.Stat(sentinel); err != nil {
		t.Fatal("control: the fake rg should have run for a local Grep; the test would prove nothing")
	}
}

// The edit is refused when the file changed after it was read, and the write's
// precondition is the info the FS itself produced.
func TestEditRefusedWhenGuestFileChanged(t *testing.T) {
	dir := t.TempDir()
	m := newMemFS()
	p := filepath.Join(dir, "f.txt")
	m.put(p, "one\n", 0o644)
	m.onRead = func(string) { m.put(p, "changed elsewhere\n", 0o644) } // another writer, after our read
	tc, _ := fsTC(dir, m)
	r := toolJSON(t, NewEdit(), tc, map[string]any{"file_path": "f.txt", "old_string": "one", "new_string": "1"})
	if !r.IsError || !strings.Contains(r.Flatten(), "changed") {
		t.Fatalf("Edit: %q", r.Flatten())
	}
	if got, _ := m.content(p); got != "changed elsewhere\n" {
		t.Errorf("the concurrent change was overwritten: %q", got)
	}
	// A plain overwrite of an existing guest file still works.
	m.onRead = nil
	r = toolJSON(t, NewWrite(), tc, map[string]any{"file_path": "f.txt", "content": "x"})
	if r.IsError || !strings.Contains(r.Flatten(), "Overwrote") {
		t.Errorf("Write over existing: %q", r.Flatten())
	}
}

// A cancelled context stops the walk over a backend file system.
func TestGrepStopsWhenContextCancelled(t *testing.T) {
	dir := t.TempDir()
	m := newMemFS()
	for i := 0; i < 5; i++ {
		m.put(filepath.Join(dir, fmt.Sprintf("d%d/f.txt", i)), "needle\n", 0o644)
	}
	ctx, cancel := context.WithCancel(context.Background())
	var reads int
	m.onReadDir = func(string) {
		reads++
		cancel()
	}
	tc, _ := fsTC(dir, m)
	in, _ := json.Marshal(map[string]any{"pattern": "needle"})
	r, err := NewGrep().Call(ctx, in, tc)
	if err != nil {
		t.Fatal(err)
	}
	if !r.IsError {
		t.Errorf("cancelled Grep returned a result: %q", r.Flatten())
	}
	if reads > 2 {
		t.Errorf("the walk continued after cancellation: %d directory reads", reads)
	}
}

// A write through a guest symlink replaces the target and keeps the link; a
// dangling link is refused (the FS contract), also under the Write tool.
func TestWriteThroughGuestSymlink(t *testing.T) {
	dir := t.TempDir()
	m := newMemFS()
	target := filepath.Join(dir, "real.txt")
	link := filepath.Join(dir, "link.txt")
	m.put(target, "old\n", 0o644)
	m.symlink(link, target)
	m.symlink(filepath.Join(dir, "dangling.txt"), filepath.Join(dir, "nowhere.txt"))
	tc, _ := fsTC(dir, m)

	r := toolJSON(t, NewWrite(), tc, map[string]any{"file_path": "link.txt", "content": "new\n"})
	if r.IsError {
		t.Fatalf("Write through a link: %q", r.Flatten())
	}
	if got, _ := m.content(target); got != "new\n" {
		t.Errorf("target = %q", got)
	}
	if n := m.nodes[link]; n == nil || n.link != target {
		t.Error("the link itself was replaced")
	}
	r = toolJSON(t, NewWrite(), tc, map[string]any{"file_path": "dangling.txt", "content": "x"})
	if !r.IsError {
		t.Errorf("a dangling link was written: %q", r.Flatten())
	}
	if _, ok := m.content(filepath.Join(dir, "nowhere.txt")); ok {
		t.Error("the dangling target was created")
	}
}
