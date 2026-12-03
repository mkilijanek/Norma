package tool

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// maxSpillBytes bounds how much of one command's output is copied into the
// spill directory. It matches the task output cap; a package variable so tests
// can lower it.
var maxSpillBytes int64 = maxTaskOutputBytes

// captureTaskOutput returns the model-facing text for a foreground task that has
// stopped (its writer has exited), reading from the task's output FILE rather
// than from the already-truncated tail Manager.Output returns.
//
// Three things are kept apart:
//   - the complete bytes the command wrote (the task file, until Forget),
//   - the bounded preview the model sees (the last output-limit bytes), and
//   - the durable copy in tc.OutputDir, advertised as complete only after it was
//     written, synced, size-checked and published under its final name.
//
// A copy that failed or hit maxSpillBytes says so; it never claims to be the full
// output. A file that cannot be read yields an explicit error text, not an empty
// "no output" result.
// The text around the saved preview. Kept as formats so CaptureNoticeBound
// measures exactly what captureTaskOutput writes.
const (
	omittedNoDirFmt   = "[%d bytes of earlier output omitted: no output directory is configured, so it was not saved]\n"
	omittedSavedFmt   = "[%d bytes of earlier output omitted; see the saved copy named at the end]\n"
	spillTruncatedFmt = "\n\n... <persisted-output>[Output too large: %d bytes; only the first %d bytes (the spill limit) were saved to  %s  sha256 %s; the rest was not preserved </persisted-output>"
	spillFullFmt      = "\n\n... <persisted-output>[Output too large: full %d bytes / %d lines.Full output saved to  %s  sha256 %s </persisted-output>"
	spillFailedFmt    = "\n\n[Output too large: %d bytes; saving the full output failed (%v); only this tail is available]"
)

// CaptureNoticeBound is an upper bound on the bytes a captured Bash result adds
// around its preview (the last output-limit bytes): the omission note before it
// and the persisted-output notice after it. dir is the configured output
// directory ("" when none). A host that frames the result (the harness's
// untrusted-output boundary) subtracts this from the cap so the framed result
// still fits. It assumes the widest numbers (20 digits) and a 64-hex digest.
func CaptureNoticeBound(dir string) int {
	const num, sum = int64(math.MaxInt64), "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
	if dir == "" {
		return len(fmt.Sprintf(omittedNoDirFmt, num))
	}
	var abs string
	if a, err := filepath.Abs(dir); err == nil {
		abs = a
	} else {
		abs = dir + strings.Repeat("x", 256) // Abs failed; the host's own fallback pads the same way
	}
	path := filepath.Join(abs, "output-9999999999-18446744073709551615.txt")
	n := len(fmt.Sprintf(omittedSavedFmt, num))
	trunc := len(fmt.Sprintf(spillTruncatedFmt, num, num, path, sum))
	full := len(fmt.Sprintf(spillFullFmt, num, num, path, sum))
	failed := len(fmt.Sprintf(spillFailedFmt, num, strings.Repeat("x", len(path)+128))) // an error text names the file
	m := trunc
	if full > m {
		m = full
	}
	if failed > m {
		m = failed
	}
	return n + m
}

func captureTaskOutput(m *Manager, tc *ToolContext, id string) string {
	t, ok := m.taskByID(id)
	if !ok {
		return "[output unavailable: unknown task]"
	}
	f, err := os.Open(t.OutputPath)
	if err != nil {
		return fmt.Sprintf("[output unavailable: %v]", err)
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return fmt.Sprintf("[output unavailable: %v]", err)
	}
	size := fi.Size()
	max := maxOut(tc)

	// Fits: return it whole. Read max+1 so a file that grew is noticed.
	head, err := io.ReadAll(io.LimitReader(f, int64(max)+1))
	if err != nil {
		return fmt.Sprintf("[output unavailable: reading %s failed: %v]", filepath.Base(t.OutputPath), err)
	}
	if len(head) <= max {
		return string(head)
	}
	// The preview is the tail, as it always was for Bash: what a command printed
	// last (the error, the summary) is what the model needs first. The head is in
	// the saved copy.
	tail, terr := readTailString(f, size, max)
	if terr != nil {
		return fmt.Sprintf("[output unavailable: reading %s failed: %v]", filepath.Base(t.OutputPath), terr)
	}
	omitted := size - int64(len(tail))

	if tc == nil || tc.OutputDir == "" {
		// No place to keep the rest. Say what was lost instead of pointing at a
		// file that Forget is about to delete.
		return fmt.Sprintf(omittedNoDirFmt, omitted) + tail
	}
	preview := fmt.Sprintf(omittedSavedFmt, omitted) + tail

	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return preview + fmt.Sprintf("\n\n[Output too large: %d bytes; saving it failed (%v); only this tail is available]", size, err)
	}
	path, n, lines, sum, err := spillFromReader(tc.OutputDir, f, size)
	switch {
	case err != nil:
		return preview + fmt.Sprintf(spillFailedFmt, size, err)
	case n < size:
		return preview + fmt.Sprintf(
			spillTruncatedFmt,
			size, n, path, sum)
	default:
		return preview + fmt.Sprintf(
			spillFullFmt,
			n, lines, path, sum)
	}
}

// countWriter counts bytes and newlines.
type countWriter struct{ n, lines int64 }

func (c *countWriter) Write(p []byte) (int, error) {
	c.n += int64(len(p))
	for _, b := range p {
		if b == '\n' {
			c.lines++
		}
	}
	return len(p), nil
}

// spillFromReader streams src into a new private file in dir without holding it
// in memory: written to a temporary name (O_EXCL, owner-only), synced, size
// checked, then renamed into place, so a reader never sees a half-written file
// under the advertised name. At most maxSpillBytes are copied. It returns the
// absolute path, bytes written, line count and SHA-256 of the bytes written.
func spillFromReader(dir string, src io.Reader, want int64) (path string, n, lines int64, sum string, err error) {
	abs, err := filepath.Abs(dir)
	if err != nil {
		return "", 0, 0, "", err
	}
	if err := os.MkdirAll(abs, 0o700); err != nil {
		return "", 0, 0, "", err
	}
	name := fmt.Sprintf("output-%d-%d.txt", time.Now().Unix(), spillSeq.Add(1))
	final := filepath.Join(abs, name)
	tmp := filepath.Join(abs, "."+name+".partial")
	f, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return "", 0, 0, "", err
	}
	cleanup := func() { f.Close(); _ = os.Remove(tmp) }

	h := sha256.New()
	cw := &countWriter{}
	limit := maxSpillBytes
	if want < limit {
		limit = want
	}
	written, err := io.Copy(io.MultiWriter(f, h, cw), io.LimitReader(src, limit))
	if err != nil {
		cleanup()
		return "", 0, 0, "", err
	}
	if written < limit {
		cleanup()
		return "", 0, 0, "", errors.New("output file shrank while it was being saved")
	}
	if err := f.Sync(); err != nil {
		cleanup()
		return "", 0, 0, "", err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmp)
		return "", 0, 0, "", err
	}
	if err := os.Rename(tmp, final); err != nil {
		_ = os.Remove(tmp)
		return "", 0, 0, "", err
	}
	return final, written, cw.lines + 1, hex.EncodeToString(h.Sum(nil)), nil
}

// readTailString returns the last n bytes of f (of the given size), starting on
// a rune boundary.
func readTailString(f *os.File, size int64, n int) (string, error) {
	off := size - int64(n)
	if off < 0 {
		off = 0
	}
	if _, err := f.Seek(off, io.SeekStart); err != nil {
		return "", err
	}
	b, err := io.ReadAll(io.LimitReader(f, int64(n)+1))
	if err != nil {
		return "", err
	}
	return string(b)[runeSafeStart(b):], nil
}
