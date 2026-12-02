//go:build !windows

package tool

import (
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"
)

func editJSON(path, old, new string, all bool) []byte {
	b := `{"file_path":"` + path + `","old_string":"` + old + `","new_string":"` + new + `"`
	if all {
		b += `,"replace_all":true`
	}
	return []byte(b + "}")
}

func leftovers(t *testing.T, dir string) []string {
	t.Helper()
	var out []string
	ents, _ := os.ReadDir(dir)
	for _, e := range ents {
		if strings.HasPrefix(e.Name(), ".norma-edit-") {
			out = append(out, e.Name())
		}
	}
	return out
}

func TestEditReplacesAtomicallyKeepingMode(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "f.sh")
	os.WriteFile(p, []byte("hello world"), 0o755)
	os.Chmod(p, 0o755) // WriteFile's mode is narrowed by the umask
	r, _ := runEdit(context.Background(), editJSON(p, "world", "there", false), &ToolContext{})
	if r.IsError {
		t.Fatal(r.Flatten())
	}
	got, _ := os.ReadFile(p)
	fi, _ := os.Stat(p)
	if string(got) != "hello there" || fi.Mode().Perm() != 0o755 {
		t.Fatalf("content %q mode %v", got, fi.Mode().Perm())
	}
	if l := leftovers(t, dir); len(l) != 0 {
		t.Errorf("temp files left: %v", l)
	}
}

func TestWriteNewFileModeAndOverwrite(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "sub", "n.txt")
	r, _ := runWrite(context.Background(), []byte(`{"file_path":"`+p+`","content":"one"}`), &ToolContext{})
	if r.IsError || !strings.Contains(r.Flatten(), "Created") {
		t.Fatal(r.Flatten())
	}
	if fi, _ := os.Stat(p); fi.Mode().Perm() != 0o644 {
		t.Errorf("new file mode %v", fi.Mode().Perm())
	}
	os.Chmod(p, 0o600)
	r, _ = runWrite(context.Background(), []byte(`{"file_path":"`+p+`","content":"two"}`), &ToolContext{})
	if r.IsError || !strings.Contains(r.Flatten(), "Overwrote") {
		t.Fatal(r.Flatten())
	}
	if got, _ := os.ReadFile(p); string(got) != "two" {
		t.Error(string(got))
	}
	if fi, _ := os.Stat(p); fi.Mode().Perm() != 0o600 {
		t.Errorf("overwrite must keep mode, got %v", fi.Mode().Perm())
	}
	if l := leftovers(t, filepath.Dir(p)); len(l) != 0 {
		t.Errorf("temp files left: %v", l)
	}
}

// Oversized input is refused by Edit and MultiEdit, and the file is untouched.
func TestEditRefusesOversizedFile(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "big.txt")
	os.WriteFile(p, []byte(strings.Repeat("a", 2000)+"NEEDLE"), 0o644)
	tc := &ToolContext{MaxReadFileBytes: 1000}
	r, _ := runEdit(context.Background(), editJSON(p, "NEEDLE", "x", false), tc)
	if !r.IsError || !strings.Contains(r.Flatten(), "larger than 1000 bytes") {
		t.Fatalf("edit: %q", r.Flatten())
	}
	r, _ = runMultiEdit(context.Background(), []byte(`{"file_path":"`+p+`","edits":[{"old_string":"NEEDLE","new_string":"x"}]}`), tc)
	if !r.IsError || !strings.Contains(r.Flatten(), "larger than") {
		t.Fatalf("multiedit: %q", r.Flatten())
	}
	if got, _ := os.ReadFile(p); !strings.HasSuffix(string(got), "NEEDLE") {
		t.Error("file modified")
	}
}

// A FIFO must not hang any of the three tools.
func TestFileToolsRefuseFIFO(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "pipe")
	if err := syscall.Mkfifo(p, 0o600); err != nil {
		t.Skip(err)
	}
	done := make(chan []Result, 1)
	go func() {
		var rs []Result
		r, _ := runEdit(context.Background(), editJSON(p, "a", "b", false), &ToolContext{})
		rs = append(rs, r)
		r, _ = runMultiEdit(context.Background(), []byte(`{"file_path":"`+p+`","edits":[{"old_string":"a","new_string":"b"}]}`), &ToolContext{})
		rs = append(rs, r)
		r, _ = runWrite(context.Background(), []byte(`{"file_path":"`+p+`","content":"x"}`), &ToolContext{})
		rs = append(rs, r)
		done <- rs
	}()
	select {
	case rs := <-done:
		for i, r := range rs {
			if !r.IsError || !strings.Contains(r.Flatten(), "not a regular file") {
				t.Errorf("tool %d: %q", i, r.Flatten())
			}
		}
	case <-time.After(5 * time.Second):
		t.Fatal("a file tool blocked on a FIFO")
	}
}

// Editing through a symlink replaces the target and keeps the link.
func TestEditThroughSymlinkKeepsLink(t *testing.T) {
	dir := t.TempDir()
	real := filepath.Join(dir, "real.txt")
	link := filepath.Join(dir, "link.txt")
	os.WriteFile(real, []byte("alpha"), 0o644)
	os.Symlink(real, link)
	r, _ := runEdit(context.Background(), editJSON(link, "alpha", "beta", false), &ToolContext{})
	if r.IsError {
		t.Fatal(r.Flatten())
	}
	if li, _ := os.Lstat(link); li.Mode()&os.ModeSymlink == 0 {
		t.Error("the symlink was replaced by a regular file")
	}
	if got, _ := os.ReadFile(real); string(got) != "beta" {
		t.Errorf("target: %q", got)
	}
	// A dangling link is refused, not replaced.
	dang := filepath.Join(dir, "dang")
	os.Symlink(filepath.Join(dir, "nowhere"), dang)
	r, _ = runWrite(context.Background(), []byte(`{"file_path":"`+dang+`","content":"x"}`), &ToolContext{})
	if !r.IsError {
		t.Error("write through a dangling symlink must fail")
	}
	if li, _ := os.Lstat(dang); li.Mode()&os.ModeSymlink == 0 {
		t.Error("dangling link was replaced")
	}
}

// If the file changes between the read and the replacement, nothing is written.
func TestAtomicReplaceDetectsConcurrentChange(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "c.txt")
	os.WriteFile(p, []byte("original"), 0o644)
	_, fi, err := readForEdit(context.Background(), localFS{}, p, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	// Someone else rewrites it (same size, later mtime).
	os.WriteFile(p, []byte("OTHERone"), 0o644)
	future := time.Now().Add(time.Hour)
	os.Chtimes(p, future, future)
	err = atomicReplace(context.Background(), p, []byte("mine"), 0o644, fi)
	if !errors.Is(err, errFileChanged) {
		t.Fatalf("err = %v", err)
	}
	if got, _ := os.ReadFile(p); string(got) != "OTHERone" {
		t.Errorf("the concurrent change was overwritten: %q", got)
	}
	// Replaced by a different inode with identical size and mtime is caught too.
	os.WriteFile(p, []byte("original"), 0o644)
	_, fi, _ = readForEdit(context.Background(), localFS{}, p, 1<<20)
	// Hold the old inode with a hard link so the filesystem cannot hand the same
	// inode number to the replacement (tmpfs and ext4 reuse freed ones at once).
	if err := os.Link(p, p+".keep"); err != nil {
		t.Skip(err)
	}
	os.Remove(p)
	os.WriteFile(p, []byte("swapped!"), 0o644)
	os.Chtimes(p, fi.ModTime(), fi.ModTime())
	if err := atomicReplace(context.Background(), p, []byte("mine"), 0o644, fi); !errors.Is(err, errFileChanged) {
		t.Errorf("inode swap not detected: %v", err)
	}
	if l := leftovers(t, dir); len(l) != 0 {
		t.Errorf("temp files left: %v", l)
	}
}

// A new file created by someone else after our check is not overwritten.
func TestAtomicCreateDoesNotClobber(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "new.txt")
	os.WriteFile(p, []byte("theirs"), 0o644)
	if err := atomicReplace(context.Background(), p, []byte("mine"), 0o644, nil); !errors.Is(err, errFileChanged) {
		t.Fatalf("err = %v", err)
	}
	if got, _ := os.ReadFile(p); string(got) != "theirs" {
		t.Errorf("%q", got)
	}
}

// A write that fails part-way leaves the original intact and no temp file.
func TestPartialWriteLeavesOriginal(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "p.txt")
	os.WriteFile(p, []byte("keep me"), 0o644)
	writeTempHook = func(w io.Writer, data []byte) (int, error) {
		n, _ := w.Write(data[:len(data)/2])
		return n, errors.New("disk full")
	}
	defer func() { writeTempHook = nil }()
	r, _ := runEdit(context.Background(), editJSON(p, "keep", "lose", false), &ToolContext{})
	if !r.IsError || !strings.Contains(r.Flatten(), "disk full") {
		t.Fatalf("got %q", r.Flatten())
	}
	if got, _ := os.ReadFile(p); string(got) != "keep me" {
		t.Errorf("original damaged: %q", got)
	}
	if l := leftovers(t, dir); len(l) != 0 {
		t.Errorf("temp files left: %v", l)
	}
}

// A cancelled call changes nothing.
func TestCancelledEditChangesNothing(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "x.txt")
	os.WriteFile(p, []byte("abc"), 0o644)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	r, _ := runEdit(ctx, editJSON(p, "abc", "xyz", false), &ToolContext{})
	if !r.IsError {
		t.Fatalf("expected an error, got %q", r.Flatten())
	}
	if got, _ := os.ReadFile(p); string(got) != "abc" {
		t.Errorf("%q", got)
	}
	if l := leftovers(t, dir); len(l) != 0 {
		t.Errorf("temp files left: %v", l)
	}
}

// Replacement growth and Write size are capped; nothing is written when refused.
func TestGrowthAndWriteCaps(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "g.txt")
	os.WriteFile(p, []byte(strings.Repeat("a,", 400)), 0o644) // 800 bytes
	tc := &ToolContext{MaxReadFileBytes: 1000}
	r, _ := runEdit(context.Background(), editJSON(p, "a", strings.Repeat("b", 50), true), tc)
	if !r.IsError || !strings.Contains(r.Flatten(), "would grow") {
		t.Fatalf("edit growth: %q", r.Flatten())
	}
	r, _ = runMultiEdit(context.Background(), []byte(`{"file_path":"`+p+`","edits":[{"old_string":",","new_string":"`+strings.Repeat("c", 50)+`","replace_all":true}]}`), tc)
	if !r.IsError || !strings.Contains(r.Flatten(), "nothing was written") {
		t.Fatalf("multiedit growth: %q", r.Flatten())
	}
	if got, _ := os.ReadFile(p); len(got) != 800 {
		t.Errorf("file changed: %d bytes", len(got))
	}
	r, _ = runWrite(context.Background(), []byte(`{"file_path":"`+filepath.Join(dir, "w.txt")+`","content":"`+strings.Repeat("z", 1001)+`"}`), tc)
	if !r.IsError || !strings.Contains(r.Flatten(), "write limit") {
		t.Fatalf("write cap: %q", r.Flatten())
	}
	if _, err := os.Stat(filepath.Join(dir, "w.txt")); err == nil {
		t.Error("an over-limit Write created the file")
	}
	// Empty old_string is refused (it would match everywhere).
	r, _ = runEdit(context.Background(), editJSON(p, "", "x", true), &ToolContext{})
	if !r.IsError || !strings.Contains(r.Flatten(), "must not be empty") {
		t.Errorf("empty old_string: %q", r.Flatten())
	}
}

// Two edits racing on one file: each either wins whole or is refused; the result
// is never a mix, and nothing is left behind.
func TestConcurrentEditsNeverMix(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "r.txt")
	os.WriteFile(p, []byte("AAAA BBBB"), 0o644)
	var wg sync.WaitGroup
	for _, e := range [][2]string{{"AAAA", "1111"}, {"BBBB", "2222"}} {
		wg.Add(1)
		go func(old, new string) {
			defer wg.Done()
			runEdit(context.Background(), editJSON(p, old, new, false), &ToolContext{})
		}(e[0], e[1])
	}
	wg.Wait()
	got, _ := os.ReadFile(p)
	switch string(got) {
	case "1111 BBBB", "AAAA 2222", "1111 2222":
	default:
		t.Errorf("corrupt result %q", got)
	}
	if l := leftovers(t, dir); len(l) != 0 {
		t.Errorf("temp files left: %v", l)
	}
}

// In a directory we cannot create files in, an existing writable file is still
// edited (in place), as before.
func TestEditFallsBackInPlaceInReadOnlyDir(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root ignores directory permissions")
	}
	dir := t.TempDir()
	p := filepath.Join(dir, "ro.txt")
	os.WriteFile(p, []byte("one two"), 0o644)
	os.Chmod(dir, 0o555)
	defer os.Chmod(dir, 0o755)
	r, _ := runEdit(context.Background(), editJSON(p, "two", "2", false), &ToolContext{})
	if r.IsError {
		t.Fatal(r.Flatten())
	}
	if got, _ := os.ReadFile(p); string(got) != "one 2" {
		t.Errorf("%q", got)
	}
}
