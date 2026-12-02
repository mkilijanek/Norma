package tool

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Ripgrep integration: the Grep tool prefers the ripgrep binary when one is
// already installed (faster, .gitignore-aware, full ripgrep syntax) and falls
// back to the pure-Go implementation otherwise. Resolution runs once:
//
//  1. an `rg` already on PATH is used as-is;
//  2. otherwise the pure-Go grep is used. Nothing is installed.
//
// Installing ripgrep is an explicit opt-in, because it runs a global package
// manager on the host: set NORMA_RIPGREP_INSTALL=1 to run
// `npm install -g @vscode/ripgrep@<pinned version>` when no rg is found. The
// install is bounded by a timeout, and any failure (no npm, offline, error)
// falls back to the Go implementation, so search always works.
//
// Env controls:
//   - NORMA_DISABLE_RIPGREP=1     force the pure-Go implementation (also used by tests)
//   - NORMA_RIPGREP_INSTALL=1     opt in to the pinned npm install when rg is missing
//   - NORMA_RIPGREP_NO_INSTALL=1  kept for compatibility; installing is already off
//     by default, and this overrides NORMA_RIPGREP_INSTALL
//
// Under an ExecBackend the Grep tool is refused before it gets here, so neither
// rg nor npm is ever run on the host on its behalf.

// ripgrepNPMPackage is the exact package an opted-in install fetches. It is
// pinned so a new upstream release is never executed unreviewed.
const ripgrepNPMPackage = "@vscode/ripgrep@1.18.0"

const (
	maxRGOutputBytes = 8 << 20  // bytes of rg output read per search
	maxRGLineBytes   = 64 << 10 // longest single line kept
	maxRGStderrBytes = 64 << 10
)

var (
	// ripgrepTimeout bounds one search; ripgrepInstallTimeout bounds the opt-in
	// install and the lookup that follows it. Variables so tests can shorten them.
	ripgrepTimeout        = 60 * time.Second
	ripgrepInstallTimeout = 3 * time.Minute
)

var (
	rgOnce     sync.Once
	rgResolved string
)

// RipgrepPath returns the resolved ripgrep binary path, or "" when the pure-Go
// grep should be used. Resolution (PATH lookup, and the opt-in install) runs at
// most once per process.
func RipgrepPath() string {
	if os.Getenv("NORMA_DISABLE_RIPGREP") != "" {
		return ""
	}
	rgOnce.Do(func() { rgResolved = resolveRipgrep() })
	return rgResolved
}

// EnsureRipgrep warms ripgrep resolution so a possible (opt-in) install is paid
// at startup rather than on the first Grep call. Returns the resolved path
// ("" = Go fallback). Without NORMA_RIPGREP_INSTALL it never installs anything.
func EnsureRipgrep() string { return RipgrepPath() }

func resolveRipgrep() string {
	if p, err := exec.LookPath("rg"); err == nil {
		return p
	}
	if os.Getenv("NORMA_RIPGREP_INSTALL") == "" || os.Getenv("NORMA_RIPGREP_NO_INSTALL") != "" {
		return ""
	}
	return installRipgrepViaNpm()
}

func installRipgrepViaNpm() string {
	if _, err := exec.LookPath("npm"); err != nil {
		return "" // no npm → Go fallback
	}
	ctx, cancel := context.WithTimeout(context.Background(), ripgrepInstallTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, "npm", "install", "-g", "--no-audit", "--no-fund", ripgrepNPMPackage)
	cmd.WaitDelay = 2 * time.Second
	if err := cmd.Run(); err != nil {
		return ""
	}
	if p, err := exec.LookPath("rg"); err == nil {
		return p
	}
	return npmGlobalRipgrep(ctx)
}

// npmGlobalRipgrep locates the rg binary vendored by @vscode/ripgrep in the npm
// global root (it exposes no `rg` command, so we resolve the path directly).
func npmGlobalRipgrep(ctx context.Context) string {
	cmd := exec.CommandContext(ctx, "npm", "root", "-g")
	cmd.WaitDelay = 2 * time.Second
	out, err := cmd.Output()
	if err != nil {
		return ""
	}
	name := "rg"
	if runtime.GOOS == "windows" {
		name = "rg.exe"
	}
	p := filepath.Join(strings.TrimSpace(string(out)), "@vscode", "ripgrep", "bin", name)
	if st, err := os.Stat(p); err == nil && !st.IsDir() {
		return p
	}
	return ""
}

// ripgrepReq carries the parsed Grep parameters for the ripgrep backend.
type ripgrepReq struct {
	pattern, glob, typ, mode         string
	ignoreCase, multiline, showLines bool
	before, after                    int
	root                             string
	headLimit                        *int
	offset                           int
}

// runWithRipgrep runs the query through the rg binary and formats the result.
// Returns ok=false when rg failed for a real reason (not "no matches", not a
// timeout or cancellation), so the caller falls back to the Go implementation.
//
// The search runs under ctx and ripgrepTimeout, and its output is streamed and
// bounded: reading stops, and rg is killed, as soon as offset+head_limit results
// are in hand or maxRGOutputBytes have been read, so a pattern matching a huge
// tree cannot grow memory without limit.
func runWithRipgrep(ctx context.Context, rg string, r ripgrepReq, tc *ToolContext) (Result, bool) {
	args := []string{"--color", "never"}
	if r.ignoreCase {
		args = append(args, "-i")
	}
	if r.multiline {
		args = append(args, "-U", "--multiline-dotall")
	}
	switch r.mode {
	case "files_with_matches":
		args = append(args, "-l")
	case "count":
		args = append(args, "-c")
	default: // content
		args = append(args, "--no-heading")
		if r.showLines {
			args = append(args, "-n")
		}
		if r.before > 0 {
			args = append(args, "-B", strconv.Itoa(r.before))
		}
		if r.after > 0 {
			args = append(args, "-A", strconv.Itoa(r.after))
		}
	}
	if r.glob != "" {
		args = append(args, "--glob", r.glob)
	}
	if r.typ != "" {
		if _, known := rgFileTypes[strings.ToLower(r.typ)]; known {
			args = append(args, "--type", r.typ)
		} else {
			args = append(args, "--glob", "*."+r.typ) // unknown type → extension glob
		}
	}
	// Run inside root so printed paths are root-relative (matching the Go impl).
	dir, target := r.root, "."
	if st, err := os.Stat(r.root); err == nil && !st.IsDir() {
		dir, target = filepath.Dir(r.root), filepath.Base(r.root)
	}
	// `-e pattern --` keeps a pattern/path starting with '-' from being read as a flag.
	args = append(args, "-e", r.pattern, "--", target)

	rctx, cancel := context.WithTimeout(ctx, ripgrepTimeout)
	defer cancel()
	cmd := exec.CommandContext(rctx, rg, args...)
	cmd.Dir = dir
	cmd.WaitDelay = 2 * time.Second // never wait on pipes a killed rg left open
	var stderr limitedBuffer
	stderr.max = maxRGStderrBytes
	cmd.Stderr = &stderr
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return Result{}, false
	}
	if err := cmd.Start(); err != nil {
		return Result{}, false
	}

	headLimit := 250
	if r.headLimit != nil {
		headLimit = *r.headLimit
	}
	var (
		kept      []string
		seen      int
		total     int
		more      bool // stopped because more results exist beyond the limit
		truncated bool // stopped because the byte cap was reached
	)
	br := bufio.NewReaderSize(stdout, 64<<10)
read:
	for {
		line, err := readCappedLine(br, maxRGLineBytes)
		if err != nil {
			break
		}
		seen++
		total += len(line) + 1
		if total > maxRGOutputBytes {
			truncated = true
			break read
		}
		if seen <= r.offset {
			continue
		}
		if headLimit > 0 && len(kept) >= headLimit {
			more = true
			break read
		}
		kept = append(kept, line)
	}
	stoppedEarly := more || truncated
	if stoppedEarly {
		cancel() // kill rg: we have all we will use
	}
	waitErr := cmd.Wait()
	if !stoppedEarly && waitErr != nil {
		if ctx.Err() != nil {
			return Errorf("Error: search cancelled: " + ctx.Err().Error()), true
		}
		if rctx.Err() != nil {
			return Errorf(fmt.Sprintf("Error: search timed out after %s; narrow the pattern or path", ripgrepTimeout)), true
		}
		var ee *exec.ExitError
		if errors.As(waitErr, &ee) && ee.ExitCode() == 1 && len(kept) == 0 {
			return Text("No matches found"), true // rg exit 1 = no matches
		}
		return Result{}, false // real failure → Go fallback
	}
	if len(kept) == 0 {
		return Text("No matches found"), true
	}
	res := strings.Join(kept, "\n") + "\n"
	if more {
		res += fmt.Sprintf("... [more result(s) available — page with offset=%d, or head_limit=0 for all] ...\n", r.offset+len(kept))
	}
	if truncated {
		res += fmt.Sprintf("... [output stopped at %d MiB; narrow the pattern, path or glob] ...\n", maxRGOutputBytes>>20)
	}
	return Text(Capture(tc, res)), true
}

// readCappedLine reads one line, keeping at most max bytes of it and discarding
// the rest, so a single enormous line cannot exhaust memory.
func readCappedLine(br *bufio.Reader, max int) (string, error) {
	var sb []byte
	for {
		part, isPrefix, err := br.ReadLine()
		if err != nil {
			if len(sb) > 0 && err == io.EOF {
				return string(sb), nil
			}
			return "", err
		}
		if room := max - len(sb); room > 0 {
			if len(part) > room {
				part = part[:room]
			}
			sb = append(sb, part...)
		}
		if !isPrefix {
			return string(sb), nil
		}
	}
}

// limitedBuffer keeps the first max bytes written and drops the rest.
type limitedBuffer struct {
	buf []byte
	max int
}

func (b *limitedBuffer) Write(p []byte) (int, error) {
	if room := b.max - len(b.buf); room > 0 {
		if len(p) > room {
			b.buf = append(b.buf, p[:room]...)
		} else {
			b.buf = append(b.buf, p...)
		}
	}
	return len(p), nil
}
