//go:build !windows

package tool

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// fakeBin writes an executable shell script named name into dir.
func fakeBin(t *testing.T, dir, name, body string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, name), []byte("#!/bin/sh\n"+body+"\n"), 0o755); err != nil {
		t.Fatal(err)
	}
}

// ripgrepEnv gives the test a PATH containing only dir (plus /bin and /usr/bin
// for the scripts' own tools, with any real rg shadowed by the fake or hidden by
// an empty bin dir), and a fresh resolution.
func ripgrepEnv(t *testing.T, dir string) {
	t.Helper()
	t.Setenv("PATH", dir)
	os.Unsetenv("NORMA_DISABLE_RIPGREP")
	t.Setenv("NORMA_RIPGREP_INSTALL", "")
	t.Setenv("NORMA_RIPGREP_NO_INSTALL", "")
	resetRipgrep()
	t.Cleanup(resetRipgrep)
}

func resetRipgrep() {
	rgOnce = sync.Once{}
	rgResolved = ""
}

func grepCall(t *testing.T, ctx context.Context, dir string, params map[string]any) Result {
	t.Helper()
	in, _ := json.Marshal(params)
	r, err := runGrep(ctx, in, &ToolContext{WorkingDir: dir})
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func writeFixture(t *testing.T) string {
	t.Helper()
	d := t.TempDir()
	os.WriteFile(filepath.Join(d, "a.go"), []byte("package a\nvar Zed = 1\n"), 0o644)
	return d
}

// With no rg on PATH nothing is installed, even though npm is present.
func TestRipgrepMissingNeverInstalls(t *testing.T) {
	bin := t.TempDir()
	marker := filepath.Join(t.TempDir(), "npm-ran")
	fakeBin(t, bin, "npm", `echo "$@" > `+marker)
	ripgrepEnv(t, bin)
	if p := RipgrepPath(); p != "" {
		t.Fatalf("resolved %q", p)
	}
	if _, err := os.Stat(marker); err == nil {
		t.Fatal("npm was run without the opt-in")
	}
	// Search still works through the Go implementation.
	r := grepCall(t, context.Background(), writeFixture(t), map[string]any{"pattern": "Zed"})
	if r.IsError || !strings.Contains(r.Flatten(), "a.go") {
		t.Fatalf("go fallback: %q", r.Flatten())
	}
}

// The opt-in installs exactly the pinned package and uses the binary it finds.
func TestRipgrepInstallIsOptInAndPinned(t *testing.T) {
	bin, root := t.TempDir(), t.TempDir()
	args := filepath.Join(t.TempDir(), "args")
	os.MkdirAll(filepath.Join(root, "@vscode", "ripgrep", "bin"), 0o755)
	fakeBin(t, filepath.Join(root, "@vscode", "ripgrep", "bin"), "rg", `exit 1`)
	fakeBin(t, bin, "npm", `
if [ "$1" = root ]; then echo `+root+`; exit 0; fi
echo "$@" >> `+args)
	ripgrepEnv(t, bin)
	t.Setenv("NORMA_RIPGREP_INSTALL", "1")
	got := RipgrepPath()
	want := filepath.Join(root, "@vscode", "ripgrep", "bin", "rg")
	if got != want {
		t.Fatalf("resolved %q, want %q", got, want)
	}
	rec, _ := os.ReadFile(args)
	if !strings.Contains(string(rec), "install -g") || !strings.Contains(string(rec), ripgrepNPMPackage) {
		t.Fatalf("npm args %q", rec)
	}
	if !strings.Contains(ripgrepNPMPackage, "@1.") {
		t.Errorf("package is not pinned to a version: %s", ripgrepNPMPackage)
	}
}

// NO_INSTALL overrides the opt-in; a failing (offline) install falls back; a hung
// install is cut off by the timeout.
func TestRipgrepInstallOfflineAndTimeout(t *testing.T) {
	bin := t.TempDir()
	marker := filepath.Join(t.TempDir(), "ran")
	fakeBin(t, bin, "npm", `echo x >> `+marker+`; exit 1`)
	ripgrepEnv(t, bin)
	t.Setenv("NORMA_RIPGREP_INSTALL", "1")
	t.Setenv("NORMA_RIPGREP_NO_INSTALL", "1")
	if RipgrepPath() != "" {
		t.Fatal("NO_INSTALL must win")
	}
	if _, err := os.Stat(marker); err == nil {
		t.Fatal("npm ran despite NO_INSTALL")
	}

	t.Setenv("NORMA_RIPGREP_NO_INSTALL", "")
	resetRipgrep()
	if RipgrepPath() != "" {
		t.Fatal("a failed install must fall back to Go")
	}
	r := grepCall(t, context.Background(), writeFixture(t), map[string]any{"pattern": "Zed"})
	if r.IsError || !strings.Contains(r.Flatten(), "a.go") {
		t.Fatalf("search after failed install: %q", r.Flatten())
	}

	fakeBin(t, bin, "npm", `exec /bin/sleep 30`)
	old := ripgrepInstallTimeout
	ripgrepInstallTimeout = 300 * time.Millisecond
	defer func() { ripgrepInstallTimeout = old }()
	resetRipgrep()
	start := time.Now()
	if RipgrepPath() != "" {
		t.Fatal("a hung install must fall back")
	}
	if d := time.Since(start); d > 10*time.Second {
		t.Fatalf("install timeout not enforced (%s)", d)
	}
}

func installFakeRG(t *testing.T, body string) string {
	t.Helper()
	bin := t.TempDir()
	fakeBin(t, bin, "rg", body)
	ripgrepEnv(t, bin)
	if RipgrepPath() == "" {
		t.Fatal("fake rg not resolved")
	}
	return bin
}

func TestRipgrepCancellationKillsSearch(t *testing.T) {
	installFakeRG(t, `exec /bin/sleep 30`)
	ctx, cancel := context.WithCancel(context.Background())
	go func() { time.Sleep(200 * time.Millisecond); cancel() }()
	start := time.Now()
	r := grepCall(t, ctx, writeFixture(t), map[string]any{"pattern": "Zed"})
	if !r.IsError || !strings.Contains(r.Flatten(), "cancelled") {
		t.Fatalf("got %q", r.Flatten())
	}
	if d := time.Since(start); d > 8*time.Second {
		t.Fatalf("cancellation took %s", d)
	}
}

func TestRipgrepTimeout(t *testing.T) {
	installFakeRG(t, `exec /bin/sleep 30`)
	old := ripgrepTimeout
	ripgrepTimeout = 300 * time.Millisecond
	defer func() { ripgrepTimeout = old }()
	start := time.Now()
	r := grepCall(t, context.Background(), writeFixture(t), map[string]any{"pattern": "Zed"})
	if !r.IsError || !strings.Contains(r.Flatten(), "timed out") {
		t.Fatalf("got %q", r.Flatten())
	}
	if d := time.Since(start); d > 8*time.Second {
		t.Fatalf("timeout took %s", d)
	}
}

// An endless producer is stopped once the head limit is reached, and the result
// says more is available.
func TestRipgrepOutputStoppedAtHeadLimit(t *testing.T) {
	installFakeRG(t, `exec /usr/bin/yes "src/file.go:1:needle"`)
	start := time.Now()
	r := grepCall(t, context.Background(), writeFixture(t), map[string]any{"pattern": "needle", "output_mode": "content", "head_limit": 10})
	text := r.Flatten()
	if r.IsError || strings.Count(text, "src/file.go:1:needle") != 10 || !strings.Contains(text, "more result(s) available") {
		t.Fatalf("got %q", text)
	}
	if d := time.Since(start); d > 8*time.Second {
		t.Fatalf("took %s: the producer was not stopped", d)
	}
	// Paging: offset skips results.
	r = grepCall(t, context.Background(), writeFixture(t), map[string]any{"pattern": "needle", "output_mode": "content", "head_limit": 3, "offset": 5})
	if !strings.Contains(r.Flatten(), "offset=8") {
		t.Errorf("paging hint: %q", r.Flatten())
	}
}

// With no head limit the byte cap still bounds memory and ends the search.
func TestRipgrepOutputByteCap(t *testing.T) {
	installFakeRG(t, `exec /usr/bin/yes "src/file.go:1:`+strings.Repeat("x", 200)+`"`)
	start := time.Now()
	r := grepCall(t, context.Background(), writeFixture(t), map[string]any{"pattern": "x", "output_mode": "content", "head_limit": 0})
	if r.IsError || !strings.Contains(r.Flatten(), "output stopped at 8 MiB") {
		t.Fatalf("got %d bytes, tail %q", len(r.Flatten()), r.Flatten()[max(0, len(r.Flatten())-200):])
	}
	if d := time.Since(start); d > 15*time.Second {
		t.Fatalf("took %s", d)
	}
}

// One enormous line is cut instead of held whole.
func TestRipgrepLongLineIsCapped(t *testing.T) {
	installFakeRG(t, `/usr/bin/head -c 300000 /dev/zero | /usr/bin/tr '\0' 'q'; echo`)
	r := grepCall(t, context.Background(), writeFixture(t), map[string]any{"pattern": "q", "output_mode": "content"})
	text := r.Flatten()
	if r.IsError || len(text) > maxRGLineBytes+captureNoticeSlack+maxOut(nil) {
		t.Fatalf("line not capped: %d bytes", len(text))
	}
}

// rg exit 1 is "no matches"; exit 2 falls back to the Go search.
func TestRipgrepExitCodes(t *testing.T) {
	bin := installFakeRG(t, `exit 1`)
	dir := writeFixture(t)
	if r := grepCall(t, context.Background(), dir, map[string]any{"pattern": "Zed"}); r.IsError || !strings.Contains(r.Flatten(), "No matches found") {
		t.Fatalf("exit 1: %q", r.Flatten())
	}
	fakeBin(t, bin, "rg", `echo boom >&2; exit 2`)
	r := grepCall(t, context.Background(), dir, map[string]any{"pattern": "Zed"})
	if r.IsError || !strings.Contains(r.Flatten(), "a.go") {
		t.Fatalf("exit 2 should fall back to the Go search: %q", r.Flatten())
	}
}

// A selected backend: Grep invoked directly never reaches rg or npm.
func TestGrepUnderBackendNeverRunsHostRipgrep(t *testing.T) {
	bin := t.TempDir()
	marker := filepath.Join(t.TempDir(), "ran")
	fakeBin(t, bin, "rg", `echo x >> `+marker)
	fakeBin(t, bin, "npm", `echo x >> `+marker)
	ripgrepEnv(t, bin)
	t.Setenv("NORMA_RIPGREP_INSTALL", "1")
	in, _ := json.Marshal(map[string]any{"pattern": "Zed"})
	r, _ := runGrep(context.Background(), in, &ToolContext{WorkingDir: writeFixture(t), Exec: &fakeBackend{}})
	if !r.IsError || !strings.Contains(r.Flatten(), "not supported by the configured execution backend") {
		t.Fatalf("got %q", r.Flatten())
	}
	if _, err := os.Stat(marker); err == nil {
		t.Fatal("host rg or npm ran under a backend")
	}
}

// The Go search stops when the call is cancelled.
func TestGoGrepHonoursCancellation(t *testing.T) {
	t.Setenv("NORMA_DISABLE_RIPGREP", "1")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	r := grepCall(t, ctx, writeFixture(t), map[string]any{"pattern": "Zed"})
	if !r.IsError || !strings.Contains(r.Flatten(), "cancelled") {
		t.Fatalf("got %q", r.Flatten())
	}
}
