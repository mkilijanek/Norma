package tool

import (
	"context"
	"fmt"
	"io"
	"os"
)

// maxReadFileBytes is the default bound on how much of one file Read/Grep will
// load. A model-controlled path (or a hostile file in a repo) must not be able
// to exhaust memory with a huge file or hang a tool call on a FIFO / device.
// A host that must handle larger files sets ToolContext.MaxReadFileBytes.
const maxReadFileBytes = 32 << 20

// readFileLimit is the size cap for this call: the host's MaxReadFileBytes, or
// the default when it is unset.
func (tc *ToolContext) readFileLimit() int64 {
	if tc != nil && tc.MaxReadFileBytes > 0 {
		return tc.MaxReadFileBytes
	}
	return maxReadFileBytes
}

// refusedFile is the error for a file readRegularFile declines to read (as
// opposed to one it failed to read). Grep reports these instead of dropping the
// file silently.
type refusedFile struct{ msg string }

func (e *refusedFile) Error() string { return e.msg }

// readRegularFile reads a regular file of at most maxBytes. Anything else
// (FIFO, socket, device, directory) or anything larger is refused rather than
// read: os.ReadFile on a FIFO with no writer blocks forever and ignores the
// tool's context.
//
// The file is opened first (O_NONBLOCK, so opening a FIFO with no writer
// returns at once; O_NOCTTY, so a terminal device cannot become the controlling
// terminal) and then checked through the descriptor, so a path swapped
// between a check and the open cannot be misjudged. A symlink is followed, as
// Read always did; the check applies to what it points at. The size limit is
// also enforced while reading, so files that report size 0 (e.g. /proc) are
// bounded too.
func readRegularFile(path string, maxBytes int64) ([]byte, error) {
	data, _, err := readRegularFileInfo(path, maxBytes)
	return data, err
}

// readRegularFileInfo is readRegularFile that also returns the FileInfo of the
// descriptor it read from, for callers that later need to know whether the file
// was replaced or modified.
func readRegularFileInfo(path string, maxBytes int64) ([]byte, os.FileInfo, error) {
	return readRegularFileFS(context.Background(), localFS{}, path, maxBytes)
}

// readRegularFileFS is readRegularFileInfo over an FS. The regular-file check and
// the size bound are applied here, so they hold whatever the FS reports.
func readRegularFileFS(ctx context.Context, fsys FS, path string, maxBytes int64) ([]byte, os.FileInfo, error) {
	f, fi, err := fsys.ReadFile(ctx, path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	if !fi.Mode().IsRegular() {
		return nil, nil, &refusedFile{fmt.Sprintf("not a regular file (%s)", fi.Mode().Type())}
	}
	data, err := io.ReadAll(io.LimitReader(f, maxBytes+1))
	if err != nil {
		return nil, nil, err
	}
	if int64(len(data)) > maxBytes {
		return nil, nil, &refusedFile{fmt.Sprintf("file larger than %s; use Grep or Bash (sed -n / head) for part of it", sizeStr(maxBytes))}
	}
	return data, fi, nil
}

// sizeStr renders a byte limit without rounding a small one down to "0 MiB".
func sizeStr(n int64) string {
	if n >= 1<<20 && n%(1<<20) == 0 {
		return fmt.Sprintf("%d MiB", n>>20)
	}
	return fmt.Sprintf("%d bytes", n)
}
