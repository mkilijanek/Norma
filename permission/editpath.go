package permission

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// editPathAllowed reports whether an edit tool call may be auto-allowed under
// acceptEdits: its target must resolve (symlinks followed) to a path strictly
// inside the working directory (the process cwd when none is set), and must not
// touch a ".git" component, whose hooks and config run code. Anything it cannot
// verify (no path, unresolvable cwd) is not auto-allowed and goes to the normal
// approval flow.
func editPathAllowed(input json.RawMessage, workingDir string, protected []string, paths PathResolver) bool {
	r, local := resolver(paths)
	var in struct {
		FilePath     string `json:"file_path"`
		NotebookPath string `json:"notebook_path"`
	}
	if json.Unmarshal(input, &in) != nil {
		return false
	}
	p := in.FilePath
	if p == "" {
		p = in.NotebookPath
	}
	if p == "" {
		return false
	}
	wd := workingDir
	if wd == "" {
		if !local {
			return false // the host's cwd means nothing on another file system
		}
		var err error
		if wd, err = os.Getwd(); err != nil {
			return false
		}
	}
	wdReal, err := r.EvalSymlinks(wd)
	if err != nil {
		return false
	}
	if !filepath.IsAbs(p) {
		p = filepath.Join(wd, p)
	}
	real, ok := resolveThroughExisting(filepath.Clean(p), r)
	if !ok {
		return false
	}
	rel, err := filepath.Rel(wdReal, real)
	if err != nil || rel == "." || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return false
	}
	for _, part := range strings.Split(rel, string(filepath.Separator)) {
		if strings.EqualFold(part, ".git") {
			return false
		}
	}
	return !underProtected(real, wd, protected, r)
}

// underProtected reports whether the resolved target is one of the host's
// protected paths or lies beneath one. Entries are absolute or relative to the
// working directory and are resolved through symlinks the same way as the
// target, so a link cannot be used to reach a protected location (or hide one).
// An entry that cannot be resolved is treated as protecting nothing it can
// name, so a typo cannot silently widen access beyond the default.
func underProtected(real, wd string, protected []string, r PathResolver) bool {
	for _, entry := range protected {
		if strings.TrimSpace(entry) == "" {
			continue
		}
		if !filepath.IsAbs(entry) {
			entry = filepath.Join(wd, entry)
		}
		resolved, ok := resolveThroughExisting(filepath.Clean(entry), r)
		if !ok {
			continue
		}
		rel, err := filepath.Rel(resolved, real)
		if err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return true
		}
	}
	return false
}

// resolveThroughExisting resolves symlinks in the longest existing prefix of p
// and re-appends the not-yet-existing remainder, so a file about to be created
// under a symlinked directory is judged by where it will really land. ok is
// false when a component exists but cannot be resolved (a dangling symlink, a
// symlink loop, an unreadable directory): the later write could land anywhere,
// so the caller must not treat the path as verified.
func resolveThroughExisting(p string, r PathResolver) (resolved string, ok bool) {
	rest := ""
	for cur := p; ; {
		real, err := r.EvalSymlinks(cur)
		if err == nil {
			return filepath.Join(real, rest), true
		}
		if _, lerr := r.Lstat(cur); lerr == nil || !errors.Is(lerr, fs.ErrNotExist) {
			return "", false
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return "", false
		}
		rest = filepath.Join(filepath.Base(cur), rest)
		cur = parent
	}
}
