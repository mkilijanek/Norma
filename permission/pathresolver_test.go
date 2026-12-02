package permission

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"testing"
)

// fakePaths is a file system of its own: only the listed paths exist, links maps a
// path to what it resolves to, and bad paths fail with an error other than
// "not exist" (an unreadable component).
type fakePaths struct {
	exists map[string]bool
	links  map[string]string
	bad    map[string]bool
	calls  int
}

type fakeInfo struct{ fs.FileInfo }

func (f *fakePaths) EvalSymlinks(p string) (string, error) {
	f.calls++
	p = filepath.Clean(p)
	if f.bad[p] {
		return "", errors.New("unreadable")
	}
	if t, ok := f.links[p]; ok {
		return t, nil
	}
	if f.exists[p] {
		return p, nil
	}
	return "", fs.ErrNotExist
}

func (f *fakePaths) Lstat(p string) (fs.FileInfo, error) {
	f.calls++
	p = filepath.Clean(p)
	if f.bad[p] {
		return nil, errors.New("unreadable")
	}
	if f.exists[p] || f.links[p] != "" {
		return fakeInfo{}, nil
	}
	return nil, fs.ErrNotExist
}

func in(file string) json.RawMessage {
	b, _ := json.Marshal(map[string]string{"file_path": file})
	return b
}

// The checks resolve on the backend's file system, not on the host: a guest
// working directory that does not exist on the host works, a guest symlink out of
// it is caught, and a host symlink the guest does not have is irrelevant.
func TestEditPathUsesResolver(t *testing.T) {
	r := &fakePaths{
		exists: map[string]bool{"/guest/w": true, "/guest/w/ok.txt": true, "/etc": true},
		links:  map[string]string{"/guest/w/escape": "/etc/passwd"},
	}
	if !editPathAllowed(in("ok.txt"), "/guest/w", nil, r) {
		t.Error("an in-tree guest file should be allowed")
	}
	if !editPathAllowed(in("new/file.txt"), "/guest/w", nil, r) {
		t.Error("a file to be created in the guest tree should be allowed")
	}
	if editPathAllowed(in("escape"), "/guest/w", nil, r) {
		t.Error("a guest symlink out of the tree was allowed")
	}
	// Local resolution of the same call fails: /guest/w does not exist on the host.
	if editPathAllowed(in("ok.txt"), "/guest/w", nil, nil) {
		t.Error("control: the host cannot resolve /guest/w")
	}

	// The reverse: a real host directory whose link escapes on the host is judged by
	// the guest's view, which says it stays inside.
	host := t.TempDir()
	hostReal, _ := filepath.EvalSymlinks(host)
	if err := os.Symlink("/etc", filepath.Join(host, "link")); err != nil {
		t.Fatal(err)
	}
	if editPathAllowed(in("link/passwd"), host, nil, nil) {
		t.Fatal("control: the host link escapes")
	}
	g := &fakePaths{exists: map[string]bool{hostReal: true, filepath.Join(hostReal, "link"): true}}
	if !editPathAllowed(in("link/passwd"), host, nil, g) {
		t.Error("the resolver's answer must decide, not the host's symlink")
	}
	if g.calls == 0 {
		t.Error("the resolver was not consulted")
	}
}

func TestEditPathResolverFailsClosed(t *testing.T) {
	r := &fakePaths{exists: map[string]bool{"/guest/w": true}, bad: map[string]bool{"/guest/w/locked": true}}
	if editPathAllowed(in("locked"), "/guest/w", nil, r) {
		t.Error("an unreadable component must not be auto-allowed")
	}
	// The host's cwd means nothing on another file system.
	// A file system that happens to know the host's cwd must still not be asked
	// to judge a relative path against it.
	hostCwd, _ := os.Getwd()
	cwd := &fakePaths{exists: map[string]bool{".": true, "f.txt": true, hostCwd: true, filepath.Join(hostCwd, "f.txt"): true}}
	if editPathAllowed(in("f.txt"), "", nil, cwd) {
		t.Error("an empty working directory must not be auto-allowed with a resolver")
	}
}

func TestProtectedPathsResolveOnTheBackend(t *testing.T) {
	r := &fakePaths{
		exists: map[string]bool{"/guest/w": true, "/guest/w/real-cfg": true},
		links:  map[string]string{"/guest/w/cfg": "/guest/w/real-cfg"},
	}
	if editPathAllowed(in("real-cfg/x.json"), "/guest/w", []string{"cfg"}, r) {
		t.Error("a protected path reached through its target was allowed")
	}
	if !editPathAllowed(in("other/x.json"), "/guest/w", []string{"cfg"}, r) {
		t.Error("an unrelated path should still be allowed")
	}
}

func TestReadConfinementUsesResolver(t *testing.T) {
	r := &fakePaths{
		exists: map[string]bool{"/guest/w": true, "/guest/w/a.txt": true, "/outside": true},
		links:  map[string]string{"/guest/w/out": "/outside"},
	}
	read := func(p string) bool {
		return readNeedsApproval("Read", in(p), "/guest/w", true, r)
	}
	if read("a.txt") {
		t.Error("an in-tree guest read should not need approval")
	}
	if !read("out") {
		t.Error("a guest symlink out of the tree needs approval when confined")
	}
	// A relative path without a working directory cannot be judged on another fs.
	rel := &fakePaths{exists: map[string]bool{".": true, "a.txt": true}} // resolvable, yet relative to an unknown cwd
	if !readNeedsApproval("Read", in("a.txt"), "", false, rel) {
		t.Error("an unjudgeable relative path must not be auto-allowed")
	}
	// Confinement with no working directory cannot be satisfied, even for an
	// absolute path that resolves; a resolver that maps "" or "." to its own root
	// would otherwise make everything look inside it.
	root := &fakePaths{exists: map[string]bool{"/": true, ".": true, "/etc/hosts": true}, links: map[string]string{"": "/", ".": "/"}}
	if !readNeedsApproval("Read", in("/etc/hosts"), "", true, root) {
		t.Error("an absolute read with confinement and no working directory must need approval")
	}
	// Credential names still need approval, wherever the file lives.
	if !readNeedsApproval("Read", in("/guest/home/.ssh/id_rsa"), "/guest/w", false, &fakePaths{exists: map[string]bool{"/guest/home/.ssh/id_rsa": true}}) {
		t.Error("a credential store needs approval")
	}
}
