package permission

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func editInput(t *testing.T, path string) json.RawMessage {
	t.Helper()
	b, err := json.Marshal(map[string]string{"file_path": path})
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestEditPathAllowedPlainPaths(t *testing.T) {
	wd := t.TempDir()
	if err := os.WriteFile(filepath.Join(wd, "a.txt"), []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{"a.txt", "new.txt", "sub/new.txt"} {
		if !editPathAllowed(editInput(t, p), wd, nil, nil) {
			t.Errorf("%s inside the working directory must be allowed", p)
		}
	}
	for _, p := range []string{"../outside.txt", ".git/config"} {
		if editPathAllowed(editInput(t, p), wd, nil, nil) {
			t.Errorf("%s must not be auto-allowed", p)
		}
	}
}

func TestEditPathDanglingSymlinkNotAutoAllowed(t *testing.T) {
	wd := t.TempDir()
	outside := t.TempDir()
	// The link points outside the working directory at a file that does not exist yet.
	if err := os.Symlink(filepath.Join(outside, "target.txt"), filepath.Join(wd, "link")); err != nil {
		t.Skip("symlinks unavailable:", err)
	}
	if editPathAllowed(editInput(t, "link"), wd, nil, nil) {
		t.Error("a dangling symlink leaving the working directory was auto-allowed")
	}
	// A dangling link that stays inside is still unresolvable, so it goes to approval too.
	if err := os.Symlink(filepath.Join(wd, "later.txt"), filepath.Join(wd, "inlink")); err != nil {
		t.Fatal(err)
	}
	if editPathAllowed(editInput(t, "inlink"), wd, nil, nil) {
		t.Error("a dangling symlink was auto-allowed")
	}
	// The same through a directory component that is a dangling link.
	if err := os.Symlink(filepath.Join(outside, "nodir"), filepath.Join(wd, "dlink")); err != nil {
		t.Fatal(err)
	}
	if editPathAllowed(editInput(t, "dlink/file.txt"), wd, nil, nil) {
		t.Error("a path under a dangling symlink directory was auto-allowed")
	}
}

func TestEditPathSymlinkLoopNotAutoAllowed(t *testing.T) {
	wd := t.TempDir()
	if err := os.Symlink(filepath.Join(wd, "b"), filepath.Join(wd, "a")); err != nil {
		t.Skip("symlinks unavailable:", err)
	}
	if err := os.Symlink(filepath.Join(wd, "a"), filepath.Join(wd, "b")); err != nil {
		t.Fatal(err)
	}
	if editPathAllowed(editInput(t, "a"), wd, nil, nil) {
		t.Error("a symlink loop was auto-allowed")
	}
}

func TestEditPathProtected(t *testing.T) {
	wd := t.TempDir()
	os.MkdirAll(filepath.Join(wd, ".claude", "skills"), 0o755)
	os.MkdirAll(filepath.Join(wd, ".claude-other"), 0o755)
	os.WriteFile(filepath.Join(wd, ".mcp.json"), []byte("{}"), 0o600)
	os.MkdirAll(filepath.Join(wd, "src"), 0o755)
	if err := os.Symlink(filepath.Join(wd, ".claude"), filepath.Join(wd, "src", "alias")); err != nil {
		t.Skip(err)
	}
	protected := []string{".claude", ".mcp.json", filepath.Join(wd, "hooks"), "", "  "}
	cases := []struct {
		path string
		ok   bool
	}{
		{".claude/skills/x/SKILL.md", false}, // under a protected dir, file not yet created
		{".claude/settings.json", false},
		{".claude", false},           // the protected path itself
		{".mcp.json", false},         // protected file
		{"hooks/pre.sh", false},      // absolute entry, directory does not exist yet
		{"src/alias/evil.md", false}, // symlink into a protected dir
		{".claude-other/x", true},    // same prefix, different name
		{"src/main.go", true},
		{"README.md", true},
	}
	for _, c := range cases {
		if got := editPathAllowed(editInput(t, c.path), wd, protected, nil); got != c.ok {
			t.Errorf("%s: got %v want %v", c.path, got, c.ok)
		}
	}
	// Without protection the same protected targets are auto-allowed (opt-in feature).
	if !editPathAllowed(editInput(t, ".claude/settings.json"), wd, nil, nil) {
		t.Error("nil ProtectedPaths must keep the default behaviour")
	}
}

func TestProtectedPathsFallThroughToApproval(t *testing.T) {
	wd := t.TempDir()
	asked := 0
	ask := func(context.Context, string, json.RawMessage, Context) Decision { asked++; return Denied("no") }
	mk := func(path string, protected []string) Decision {
		return Evaluate(context.Background(), Request{
			ToolName: "Write", Input: editInput(t, path),
			Ctx: Context{Mode: ModeAcceptEdits, WorkingDir: wd, ProtectedPaths: protected},
			Ask: ask,
		})
	}
	if d := mk("notes.md", []string{".claude"}); d.Behavior != Allow || asked != 0 {
		t.Fatalf("unprotected edit should auto-allow: %v asked=%d", d.Behavior, asked)
	}
	if d := mk(".claude/skills/a.md", []string{".claude"}); d.Behavior == Allow || asked != 1 {
		t.Fatalf("protected edit must prompt: %v asked=%d", d.Behavior, asked)
	}
}
