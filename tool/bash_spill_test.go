//go:build !windows

package tool

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"
)

// bigCmd prints a unique first line, n filler bytes in 100-byte lines, and a
// unique last line.
func bigCmd(n int) string {
	return fmt.Sprintf(`echo FIRST-LINE-MARKER; i=0; while [ $i -lt %d ]; do printf '%%099d\n' $i; i=$((i+1)); done; echo LAST-LINE-MARKER`, n/100)
}

var spillPathRe = regexp.MustCompile(`saved to\s+(\S+)\s+sha256 ([0-9a-f]{64})`)

func spillOf(t *testing.T, out string) (path, sum string) {
	t.Helper()
	m := spillPathRe.FindStringSubmatch(out)
	if m == nil {
		t.Fatalf("no spill pointer in %q", out)
	}
	return m[1], m[2]
}

func runSync(t *testing.T, tc *ToolContext, cmd string, timeout time.Duration) Result {
	t.Helper()
	r, err := runBashSync(context.Background(), tc, cmd, timeout)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// The spill file holds every byte the command wrote, with a matching hash, and
// the preview keeps the head.
func TestBashSpillHoldsFullOutput(t *testing.T) {
	out := t.TempDir()
	tc := &ToolContext{WorkingDir: t.TempDir(), OutputDir: out}
	r := runSync(t, tc, bigCmd(40000), time.Minute)
	text := r.Flatten()
	if r.IsError {
		t.Fatalf("unexpected error: %q", text)
	}
	path, sum := spillOf(t, text)
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(string(data), "FIRST-LINE-MARKER\n") || !strings.HasSuffix(string(data), "LAST-LINE-MARKER\n") {
		t.Fatalf("spill lost an end: starts %q ends %q", data[:20], data[len(data)-20:])
	}
	h := sha256.Sum256(data)
	if hex.EncodeToString(h[:]) != sum {
		t.Errorf("sha256 in marker %s does not match file %x", sum, h)
	}
	if !strings.Contains(text, fmt.Sprintf("full %d bytes", len(data))) {
		t.Errorf("marker byte count wrong: %q", text[len(text)-200:])
	}
	if !strings.Contains(text, "LAST-LINE-MARKER") || strings.Contains(text, "FIRST-LINE-MARKER") {
		t.Error("preview is the tail: it must show the last line and not the first")
	}
	if !strings.Contains(text, "bytes of earlier output omitted") {
		t.Error("preview must say earlier output was omitted")
	}
	if fi, _ := os.Stat(path); fi.Mode().Perm() != 0o600 {
		t.Errorf("spill mode %v, want 0600", fi.Mode().Perm())
	}
	// No partial files left behind.
	ents, _ := os.ReadDir(out)
	for _, e := range ents {
		if strings.HasSuffix(e.Name(), ".partial") {
			t.Errorf("leftover %s", e.Name())
		}
	}
}

// Below the limit: no spill; a raised limit keeps more than the old fixed 30000.
func TestBashOutputLimits(t *testing.T) {
	out := t.TempDir()
	tc := &ToolContext{WorkingDir: t.TempDir(), OutputDir: out}
	text := runSync(t, tc, "echo small", time.Minute).Flatten()
	if strings.Contains(text, "persisted-output") || !strings.Contains(text, "small") {
		t.Fatalf("small output: %q", text)
	}
	tc.MaxOutputChars = 100000
	text = runSync(t, tc, bigCmd(40000), time.Minute).Flatten()
	if strings.Contains(text, "persisted-output") || !strings.Contains(text, "FIRST-LINE-MARKER") || !strings.Contains(text, "LAST-LINE-MARKER") {
		t.Fatalf("40 KB under a 100000 limit must come back whole, got %d bytes", len(text))
	}
	if ents, _ := os.ReadDir(out); len(ents) != 0 {
		t.Errorf("nothing should be spilled under the limit, got %d files", len(ents))
	}
}

// Failing, timed-out and killed commands keep the same guarantee.
func TestBashSpillOnFailureAndTimeout(t *testing.T) {
	tc := &ToolContext{WorkingDir: t.TempDir(), OutputDir: t.TempDir()}
	r := runSync(t, tc, bigCmd(40000)+"; exit 3", time.Minute)
	text := r.Flatten()
	if !r.IsError || !strings.Contains(text, "[exit code 3]") {
		t.Fatalf("exit code: %q", text[len(text)-120:])
	}
	path, _ := spillOf(t, text)
	if data, _ := os.ReadFile(path); !strings.HasSuffix(string(data), "LAST-LINE-MARKER\n") {
		t.Error("failed command lost the end of its output")
	}

	r = runSync(t, tc, bigCmd(40000)+"; sleep 30", 3*time.Second)
	text = r.Flatten()
	if !r.IsError || !strings.Contains(text, "timed out") {
		t.Fatalf("timeout: %q", text[len(text)-120:])
	}
	path, _ = spillOf(t, text)
	if data, _ := os.ReadFile(path); !strings.HasSuffix(string(data), "LAST-LINE-MARKER\n") || !strings.HasPrefix(string(data), "FIRST-LINE-MARKER\n") {
		t.Error("timed-out command lost output")
	}
}

// The managed foreground path (task manager on the context) keeps it too, and
// the artifact outlives Forget and Cleanup of the manager.
func TestBashManagedSpillSurvivesCleanup(t *testing.T) {
	m, err := NewManager("spill-" + fmt.Sprint(time.Now().UnixNano()))
	if err != nil {
		t.Fatal(err)
	}
	tc := &ToolContext{WorkingDir: t.TempDir(), OutputDir: t.TempDir(), Tasks: m}
	r, _ := runBashManaged(context.Background(), tc, bigCmd(40000), time.Minute, false)
	text := r.Flatten()
	path, _ := spillOf(t, text)
	m.Cleanup()
	data, err := os.ReadFile(path)
	if err != nil || !strings.HasPrefix(string(data), "FIRST-LINE-MARKER\n") || !strings.HasSuffix(string(data), "LAST-LINE-MARKER\n") {
		t.Fatalf("artifact gone or incomplete after Cleanup: %v", err)
	}
}

// A spill that cannot be written is reported as such, never as saved.
func TestBashSpillFailureIsReported(t *testing.T) {
	blocker := filepath.Join(t.TempDir(), "file")
	os.WriteFile(blocker, []byte("x"), 0o600)
	tc := &ToolContext{WorkingDir: t.TempDir(), OutputDir: filepath.Join(blocker, "sub")} // parent is a file
	text := runSync(t, tc, bigCmd(40000), time.Minute).Flatten()
	if strings.Contains(text, "saved to") || !strings.Contains(text, "saving the full output failed") {
		t.Fatalf("failed spill must not claim success: %q", text[len(text)-250:])
	}
	if !strings.Contains(text, "LAST-LINE-MARKER") {
		t.Error("the tail should still be shown")
	}
}

// An output larger than the spill limit is saved up to the limit and says so.
func TestBashSpillQuota(t *testing.T) {
	old := maxSpillBytes
	maxSpillBytes = 5000
	defer func() { maxSpillBytes = old }()
	tc := &ToolContext{WorkingDir: t.TempDir(), OutputDir: t.TempDir()}
	text := runSync(t, tc, bigCmd(40000), time.Minute).Flatten()
	if strings.Contains(text, "Full output saved") || !strings.Contains(text, "only the first 5000 bytes") {
		t.Fatalf("quota not reported: %q", text[len(text)-250:])
	}
	path, _ := spillOf(t, text)
	if fi, _ := os.Stat(path); fi.Size() != 5000 {
		t.Errorf("spill size %d, want 5000", fi.Size())
	}
}

// With no output directory the loss is stated, not hidden behind a pointer.
func TestBashNoOutputDirSaysSoOnLoss(t *testing.T) {
	text := runSync(t, &ToolContext{WorkingDir: t.TempDir()}, bigCmd(40000), time.Minute).Flatten()
	if !strings.Contains(text, "LAST-LINE-MARKER") || !strings.Contains(text, "was not saved") || strings.Contains(text, "FIRST-LINE-MARKER") {
		t.Fatalf("the tail and an omission note expected: %q", text)
	}
	if strings.Contains(text, "read the output file") {
		t.Error("must not point at a file that is deleted")
	}
}

// An output file that disappears is an error, not "(command produced no output)".
func TestCaptureUnreadableOutputIsExplicit(t *testing.T) {
	m, err := NewManager("lost-" + fmt.Sprint(time.Now().UnixNano()))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Cleanup()
	task, err := m.Spawn(SpawnSpec{Command: "echo hi", Kind: KindBash, WorkingDir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	<-task.done
	os.Remove(task.OutputPath)
	if out := captureTaskOutput(m, &ToolContext{}, task.ID); !strings.Contains(out, "output unavailable") {
		t.Fatalf("got %q", out)
	}
}

// --- manager lifecycle ---

func syncDirOf(t *testing.T) string {
	t.Helper()
	m := syncManager()
	if m == nil {
		t.Fatal("no sync manager")
	}
	return m.dir
}

func TestSyncManagerRecreatesDeletedDirectory(t *testing.T) {
	defer resetSyncManager()()
	dir := syncDirOf(t)
	first := syncManager()
	if err := os.RemoveAll(filepath.Dir(dir)); err != nil {
		t.Fatal(err)
	}
	r := runSync(t, &ToolContext{WorkingDir: t.TempDir()}, "echo after-removal", time.Minute)
	if r.IsError || !strings.Contains(r.Flatten(), "after-removal") {
		t.Fatalf("Bash after the directory was removed: %q", r.Flatten())
	}
	if syncManager() != first {
		t.Error("the live manager must be reused, not replaced")
	}
	if fi, err := os.Stat(dir); err != nil || fi.Mode().Perm() != 0o700 {
		t.Errorf("recreated dir: %v %v", fi, err)
	}
}

func TestSyncManagerRetriesFailedCreation(t *testing.T) {
	defer resetSyncManager()()
	bad := filepath.Join(t.TempDir(), "notadir")
	os.WriteFile(bad, []byte("x"), 0o600)
	t.Setenv("TMPDIR", bad) // NewManager must fail
	if syncManager() != nil {
		t.Fatal("expected no manager while TMPDIR is unusable")
	}
	r := runSync(t, &ToolContext{WorkingDir: t.TempDir()}, "echo still-works", time.Minute)
	if r.IsError || !strings.Contains(r.Flatten(), "still-works") {
		t.Fatalf("unguarded fallback failed: %q", r.Flatten())
	}
	t.Setenv("TMPDIR", t.TempDir())
	if syncManager() == nil {
		t.Fatal("the failure was cached: no retry after TMPDIR became usable")
	}
}

func TestEnsureDirRefusesUnsafeReplacement(t *testing.T) {
	m, err := NewManager("unsafe-" + fmt.Sprint(time.Now().UnixNano()))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Cleanup()
	os.RemoveAll(m.dir)
	elsewhere := t.TempDir()
	if err := os.Symlink(elsewhere, m.dir); err != nil {
		t.Skip(err)
	}
	if err := m.ensureDir(); err == nil {
		t.Fatal("a symlink in place of the task directory must be refused")
	}
	if _, err := m.Spawn(SpawnSpec{Command: "echo x", Kind: KindBash}); err == nil {
		t.Fatal("Spawn must fail, not write through the symlink")
	}
	if ents, _ := os.ReadDir(elsewhere); len(ents) != 0 {
		t.Errorf("wrote through the symlink: %v", ents)
	}
}

func TestSyncManagerConcurrentUse(t *testing.T) {
	defer resetSyncManager()()
	dir := syncDirOf(t)
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			if i == 3 {
				os.RemoveAll(filepath.Dir(dir))
			}
			r, _ := runBashSync(context.Background(), &ToolContext{WorkingDir: t.TempDir()}, fmt.Sprintf("echo job-%d", i), time.Minute)
			if r.IsError && !strings.Contains(r.Flatten(), "job-") {
				t.Errorf("job %d: %q", i, r.Flatten())
			}
		}(i)
	}
	wg.Wait()
}

// The stale sweep leaves a live (leased) idle session alone and removes a dead one.
func TestStaleSweepRespectsLiveLease(t *testing.T) {
	base := t.TempDir()
	os.Chmod(base, 0o700)
	old := time.Now().Add(-100 * 24 * time.Hour)
	mk := func(name string, hold bool) (dir string, lease *os.File) {
		dir = filepath.Join(base, name)
		os.MkdirAll(filepath.Join(dir, "tasks"), 0o700)
		if hold {
			lease = acquireLease(dir)
			if lease == nil {
				t.Fatal("could not take lease")
			}
		}
		os.Chtimes(filepath.Join(dir, "tasks"), old, old)
		os.Chtimes(filepath.Join(dir, leaseName), old, old) // a lease file is created fresh; age it like the rest
		os.Chtimes(dir, old, old)
		return
	}
	live, lease := mk("live-idle", true)
	defer lease.Close()
	dead, _ := mk("dead", false)
	cleanStaleSessions(base, "current")
	if _, err := os.Stat(live); err != nil {
		t.Errorf("live idle session was swept: %v", err)
	}
	if _, err := os.Stat(dead); err == nil {
		t.Error("dead stale session should be swept")
	}
	// Once the holder goes away, the same directory is swept.
	lease.Close()
	if sessionHeld(live) {
		t.Error("lease should be free after Close")
	}
	cleanStaleSessions(base, "current")
	if _, err := os.Stat(live); err == nil {
		t.Error("a released stale session should now be swept")
	}
}

// A captured Bash result is the preview (the last MaxOutputChars bytes) plus the
// omission note and the persisted-output notice. CaptureNoticeBound must cover
// what is really written for any output-directory length, because a host that
// frames the result subtracts it from the cap (#81).
func TestCaptureNoticeBoundCoversRealResult(t *testing.T) {
	const max = 1000
	for _, depth := range []int{0, 1, 8, 20} {
		root := t.TempDir()
		dir := root
		for i := 0; i < depth; i++ {
			dir = filepath.Join(dir, strings.Repeat("d", 11))
		}
		if err := os.MkdirAll(dir, 0o700); err != nil {
			t.Skipf("path too long for this system: %v", err)
		}
		tc := &ToolContext{WorkingDir: t.TempDir(), OutputDir: dir, MaxOutputChars: max}
		text := runSync(t, tc, bigCmd(40000), time.Minute).Flatten()
		path, _ := spillOf(t, text)
		if !strings.HasPrefix(path, dir) {
			t.Fatalf("spill %q is not under %q", path, dir)
		}
		bound := CaptureNoticeBound(dir)
		extra := len(text) - max
		if extra > bound {
			t.Errorf("depth %d: the result is %d bytes over the cap but the bound is %d", depth, extra, bound)
		}
		if bound-extra > 150 { // widest digits and the longest variant, by design
			t.Errorf("depth %d: the bound %d is far looser than the real overhead %d", depth, bound, extra)
		}
	}
	// The longest variant: the spill limit is hit, so the notice says so (and
	// names two sizes). Its overhead is what sets the bound.
	old := maxSpillBytes
	maxSpillBytes = 5000
	defer func() { maxSpillBytes = old }()
	qdir := t.TempDir()
	qtext := runSync(t, &ToolContext{WorkingDir: t.TempDir(), OutputDir: qdir, MaxOutputChars: max}, bigCmd(40000), time.Minute).Flatten()
	if !strings.Contains(qtext, "only the first 5000 bytes") {
		t.Fatalf("spill-limit notice expected: %q", qtext[len(qtext)-200:])
	}
	if extra, bound := len(qtext)-max, CaptureNoticeBound(qdir); extra > bound || bound-extra > 100 {
		t.Errorf("spill limit: real overhead %d, bound %d", extra, bound)
	}
	// No directory: the omission note alone.
	text := runSync(t, &ToolContext{WorkingDir: t.TempDir(), MaxOutputChars: max}, bigCmd(40000), time.Minute).Flatten()
	if extra, bound := len(text)-max, CaptureNoticeBound(""); extra > bound || bound-extra > 20 {
		t.Errorf("no dir: real overhead %d, bound %d", extra, bound)
	}
}
