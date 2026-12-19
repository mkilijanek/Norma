// Package transcript persists a conversation to an append-only JSONL log on
// disk and reconstructs it for resume. The main session is written to
// <dir>/<sessionID>.jsonl; each
// subagent is written to its own sidechain file under
// <dir>/<sessionID>/subagents/agent-<agentID>.jsonl, so subagent tokens are
// counted and stored separately (aggregate them offline if needed).
//
// The log is the full-fidelity history: every user/assistant/tool message is
// recorded as it is born. When compaction inserts a boundary, the post-boundary
// working set — the boundary marker, the summary, and the kept recent tail — is
// ALSO persisted as messages, so a cold-start resume restores the COMPACTED view
// (via llm.MessagesForAPI, which slices from the last boundary) instead of
// replaying raw history and re-summarizing. The kept tail
// is re-recorded after the boundary (it also exists earlier as births); only the
// post-boundary copy reaches the model. Lightweight working-set edits that do not
// add a boundary (MicroCompact tool-result clearing) stay ephemeral and
// are not persisted. A separate Type=="boundary" record is written for
// observability and is skipped during reconstruction.
//
// Each record is limited to MaxRecordBytes, enforced by both Append and Load.
// Load drops an interrupted final record (a crash or full disk mid-append) and
// keeps everything before it; the next Append (or Recover) truncates that tail
// so new records start on a clean line. Malformed records elsewhere are reported as
// ErrCorruptRecord.
package transcript

import (
	"bufio"
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/mkilijanek/Norma/llm"
)

// Record is one line of a JSONL transcript.
type Record struct {
	UUID        string            `json:"uuid"`
	ParentUUID  string            `json:"parent_uuid,omitempty"`
	SessionID   string            `json:"session_id"`
	AgentID     string            `json:"agent_id,omitempty"`
	IsSidechain bool              `json:"is_sidechain,omitempty"`
	Timestamp   string            `json:"timestamp"`
	Type        string            `json:"type"` // "message" | "boundary"
	Message     *llm.Message      `json:"message,omitempty"`
	Usage       *llm.Usage        `json:"usage,omitempty"`    // assistant turns only
	Boundary    *llm.BoundaryMeta `json:"boundary,omitempty"` // Type=="boundary"
}

// Store is a directory of session transcripts.
type Store struct {
	dir string
	mu  sync.Mutex // serializes appends across writers in this process

	recordLimit int // overrides MaxRecordBytes when > 0 (tests only)
}

// NewStore returns a Store rooted at dir (created lazily on first write).
func NewStore(dir string) *Store { return &Store{dir: dir} }

// MainPath is the JSONL file for a top-level session.
func (s *Store) MainPath(sessionID string) string {
	return filepath.Join(s.dir, sessionID+".jsonl")
}

// AgentPath is the sidechain JSONL file for a subagent of a session.
func (s *Store) AgentPath(sessionID, agentID string) string {
	return filepath.Join(s.dir, sessionID, "subagents", "agent-"+agentID+".jsonl")
}

// MaxRecordBytes is the largest encoded record, in bytes of JSON excluding the
// trailing newline, that Append will write and Load will read. Writer and
// reader share this one limit so that every successful Append stays loadable.
const MaxRecordBytes = 64 << 20

// ErrRecordTooLarge is returned by Append (and recorded by Writer.Err) when a
// record encodes to more than MaxRecordBytes, and by Load when a complete line
// on disk exceeds it. A rejected Append writes nothing.
var ErrRecordTooLarge = errors.New("transcript: record exceeds MaxRecordBytes")

// ErrCorruptRecord is returned by Load for a malformed record that is not an
// interrupted final record (see Load for the recovery policy).
var ErrCorruptRecord = errors.New("transcript: corrupt record")

// LoadReport describes what Load recovered from a transcript file. The zero
// value means the file was read in full (or did not exist).
type LoadReport struct {
	// TruncatedTail is true when an interrupted final record (an unterminated,
	// unparseable last line, e.g. from a crash or a full disk mid-append) was
	// dropped. All records before it were kept.
	TruncatedTail bool
	// DroppedBytes is the size of the dropped tail (0 when nothing was dropped).
	DroppedBytes int64
	// ValidSize is the byte offset just past the last kept record: the length
	// the file would have with the interrupted tail removed.
	ValidSize int64
}

// maxRecord returns the record size limit (overridable in tests).
func (s *Store) maxRecord() int {
	if s.recordLimit > 0 {
		return s.recordLimit
	}
	return MaxRecordBytes
}

// Append writes records to path as JSONL, creating parent directories. It is
// safe for concurrent use within the process.
//
// Every record is encoded and checked against MaxRecordBytes before any byte is
// written: if one is too large, Append returns ErrRecordTooLarge and the file is
// unchanged. Before writing, an interrupted final record left by an earlier
// crash is removed (see Recover), so new records never land on torn bytes. If
// writing fails part-way (e.g. disk full), Append truncates the file back to
// its previous size on a best-effort basis so it does not leave a torn record
// of its own.
func (s *Store) Append(path string, recs ...Record) error {
	if len(recs) == 0 {
		return nil
	}
	limit := s.maxRecord()
	var buf []byte
	for i, r := range recs {
		b, err := json.Marshal(r)
		if err != nil {
			return err
		}
		if len(b) > limit {
			return fmt.Errorf("%w: record %d is %d bytes (limit %d)", ErrRecordTooLarge, i, len(b), limit)
		}
		buf = append(buf, b...)
		buf = append(buf, '\n')
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return err
	}
	size, err := repairTail(f, fi.Size(), limit)
	if err != nil {
		return err
	}
	if _, err := f.Write(buf); err != nil {
		_ = f.Truncate(size) // best effort: drop the torn record
		return err
	}
	return nil
}

// Load reads all records from a transcript file. A missing file yields no
// records and no error (a fresh session). It is LoadWithReport without the
// report.
func (s *Store) Load(path string) ([]Record, error) {
	recs, _, err := s.LoadWithReport(path)
	return recs, err
}

// LoadWithReport reads all records from a transcript file and reports what was
// recovered. Recovery policy:
//
//   - An interrupted final record — trailing bytes with no terminating newline
//     that do not decode as a record (or exceed MaxRecordBytes) — is dropped;
//     the preceding records are returned and the report has TruncatedTail set.
//     Append always terminates records with a newline, so such a tail can only
//     come from a write that never completed.
//   - An unterminated final line that decodes cleanly is kept as a record.
//   - Any other malformed line (newline-terminated, i.e. followed by more data)
//     is interior corruption: LoadWithReport returns ErrCorruptRecord and no
//     records. A complete line larger than MaxRecordBytes returns
//     ErrRecordTooLarge.
//
// Blank lines are ignored. LoadWithReport does not modify the file; the next
// Append (or Recover) removes an interrupted tail before writing.
func (s *Store) LoadWithReport(path string) ([]Record, LoadReport, error) {
	f, err := os.Open(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, LoadReport{}, nil
		}
		return nil, LoadReport{}, err
	}
	defer f.Close()
	return s.load(f)
}

func (s *Store) load(r io.Reader) ([]Record, LoadReport, error) {
	limit := s.maxRecord()
	br := bufio.NewReaderSize(r, 64*1024)
	var (
		recs   []Record
		rep    LoadReport
		offset int64
		lineNo int
	)
	for {
		line, n, terminated, tooLong, err := readLine(br, limit)
		if err != nil {
			return nil, LoadReport{}, err
		}
		if n == 0 {
			return recs, rep, nil // EOF
		}
		lineNo++
		if !terminated {
			// Final segment: keep it if it is a complete record, otherwise it
			// is an interrupted write and is dropped.
			var rec Record
			if !tooLong && len(bytes.TrimSpace(line)) > 0 && json.Unmarshal(line, &rec) == nil {
				recs = append(recs, rec)
				rep.ValidSize = offset + n
				return recs, rep, nil
			}
			if len(bytes.TrimSpace(line)) > 0 || tooLong {
				rep.TruncatedTail = true
				rep.DroppedBytes = n
			} else {
				rep.ValidSize = offset + n // trailing whitespace only
			}
			return recs, rep, nil
		}
		offset += n
		if tooLong {
			return nil, LoadReport{}, fmt.Errorf("%w: line %d is longer than %d bytes", ErrRecordTooLarge, lineNo, limit)
		}
		if len(line) == 0 {
			rep.ValidSize = offset
			continue
		}
		var rec Record
		if err := json.Unmarshal(line, &rec); err != nil {
			return nil, LoadReport{}, fmt.Errorf("%w: line %d: %v", ErrCorruptRecord, lineNo, err)
		}
		recs = append(recs, rec)
		rep.ValidSize = offset
	}
}

// readLine reads one line of at most limit bytes (excluding the newline and an
// optional preceding '\r'). n is the number of bytes consumed from r,
// terminated reports whether the line ended in '\n', and tooLong reports that
// the line exceeded limit (its content is then discarded, not buffered).
// n == 0 with a nil error means EOF.
func readLine(br *bufio.Reader, limit int) (line []byte, n int64, terminated, tooLong bool, err error) {
	for {
		chunk, rerr := br.ReadSlice('\n')
		n += int64(len(chunk))
		if !tooLong {
			line = append(line, chunk...)
			// limit+2 leaves room for "\r\n" on a line of exactly limit bytes.
			if len(line) > limit+2 {
				tooLong = true
				line = nil
			}
		}
		switch {
		case rerr == nil:
			terminated = true
		case errors.Is(rerr, bufio.ErrBufferFull):
			continue
		case errors.Is(rerr, io.EOF):
		default:
			return nil, n, false, false, rerr
		}
		break
	}
	if terminated && !tooLong {
		line = line[:len(line)-1]
		if len(line) > 0 && line[len(line)-1] == '\r' {
			line = line[:len(line)-1]
		}
	}
	if !tooLong && len(line) > limit {
		tooLong = true
		line = nil
	}
	return line, n, terminated, tooLong, nil
}

// Recover loads a transcript like LoadWithReport and then prepares the file
// for further appends: an interrupted final record is truncated away (so the
// next record starts on a clean line instead of being glued onto the torn
// bytes), and a kept final record that lacks its newline is terminated. The
// returned report describes what was dropped; its ValidSize is the repaired
// file size. A missing file is not created. Append performs the same repair on
// its own, so Recover is needed only to learn what was dropped.
func (s *Store) Recover(path string) ([]Record, LoadReport, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := os.OpenFile(path, os.O_RDWR|os.O_APPEND, 0)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, LoadReport{}, nil
		}
		return nil, LoadReport{}, err
	}
	defer f.Close()
	recs, rep, err := s.load(f)
	if err != nil {
		return nil, LoadReport{}, err
	}
	fi, err := f.Stat()
	if err != nil {
		return nil, LoadReport{}, err
	}
	size, err := repairTail(f, fi.Size(), s.maxRecord())
	if err != nil {
		return nil, LoadReport{}, err
	}
	rep.ValidSize = size
	return recs, rep, nil
}

// repairTail makes f end on a record boundary, applying Load's recovery policy
// to the bytes after the last newline: a complete record (or blank space) is
// terminated with '\n'; anything else is an interrupted record and is truncated
// away. It returns the resulting file size. f must be opened O_RDWR|O_APPEND.
// The common case, a file that already ends in '\n', costs a one-byte read.
func repairTail(f *os.File, size int64, limit int) (int64, error) {
	if size == 0 {
		return 0, nil
	}
	var last [1]byte
	if _, err := f.ReadAt(last[:], size-1); err != nil {
		return size, err
	}
	if last[0] == '\n' {
		return size, nil
	}
	// Locate the start of the unterminated final segment.
	const chunk = 64 * 1024
	var start int64
	buf := make([]byte, chunk)
	for end := size; end > 0; {
		off := max(end-chunk, 0)
		b := buf[:end-off]
		if _, err := f.ReadAt(b, off); err != nil {
			return size, err
		}
		if i := bytes.LastIndexByte(b, '\n'); i >= 0 {
			start = off + int64(i) + 1
			break
		}
		end = off
	}
	if n := size - start; n <= int64(limit) {
		seg := make([]byte, n)
		if _, err := f.ReadAt(seg, start); err != nil {
			return size, err
		}
		var rec Record
		if len(bytes.TrimSpace(seg)) == 0 || json.Unmarshal(seg, &rec) == nil {
			if _, err := f.Write([]byte{'\n'}); err != nil {
				return size, err
			}
			return size + 1, nil
		}
	}
	if err := f.Truncate(start); err != nil {
		return size, err
	}
	return start, nil
}

// Messages reconstructs the raw conversation and cumulative usage from records.
// Boundary records are skipped — the working set is rebuilt by compaction on the
// next turn, not replayed from disk.
func Messages(recs []Record) ([]llm.Message, llm.Usage) {
	var msgs []llm.Message
	var total llm.Usage
	for _, r := range recs {
		if r.Type == "boundary" || r.Message == nil {
			continue
		}
		msgs = append(msgs, *r.Message)
		if r.Usage != nil {
			total.Add(*r.Usage)
		}
	}
	return msgs, total
}

// LastUUID returns the UUID of the last record, for continuing the parent chain.
func LastUUID(recs []Record) string {
	if len(recs) == 0 {
		return ""
	}
	return recs[len(recs)-1].UUID
}

// Writer binds a Store, a file path, and a session/agent identity, assigning a
// UUID and parent link to each record. It satisfies harness.Recorder. Append
// errors are retained (see Err) rather than panicking, so a failing disk
// degrades to in-memory operation instead of crashing the agent loop.
type Writer struct {
	store       *Store
	path        string
	sessionID   string
	agentID     string
	isSidechain bool

	mu   sync.Mutex
	last string
	now  func() time.Time
	err  error
}

// NewWriter returns a Writer for a fresh transcript file. agentID == "" writes
// the main session file; a non-empty agentID writes a subagent sidechain.
func (s *Store) NewWriter(sessionID, agentID string) *Writer {
	w := &Writer{store: s, sessionID: sessionID, agentID: agentID, now: time.Now}
	if agentID == "" {
		w.path = s.MainPath(sessionID)
	} else {
		w.path = s.AgentPath(sessionID, agentID)
		w.isSidechain = true
	}
	return w
}

// ResumeWriter returns a Writer that continues an existing main-session file,
// chaining new records after lastUUID.
func (s *Store) ResumeWriter(sessionID, lastUUID string) *Writer {
	w := s.NewWriter(sessionID, "")
	w.last = lastUUID
	return w
}

// Err returns the first append error encountered, if any.
func (w *Writer) Err() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.err
}

func (w *Writer) write(r Record) {
	w.mu.Lock()
	defer w.mu.Unlock()
	r.SessionID = w.sessionID
	r.AgentID = w.agentID
	r.IsSidechain = w.isSidechain
	r.UUID = newID()
	r.ParentUUID = w.last
	r.Timestamp = w.now().UTC().Format(time.RFC3339Nano)
	if err := w.store.Append(w.path, r); err != nil {
		if w.err == nil {
			w.err = err
		}
		return
	}
	w.last = r.UUID
}

// RecordMessage persists a conversation message. usage is attributed to this
// turn (zero for non-assistant messages).
func (w *Writer) RecordMessage(m llm.Message, usage llm.Usage) {
	rec := Record{Type: "message", Message: &m}
	if usage != (llm.Usage{}) {
		u := usage
		rec.Usage = &u
	}
	w.write(rec)
}

// RecordBoundary persists a compaction boundary for observability.
func (w *Writer) RecordBoundary(meta llm.BoundaryMeta) {
	m := meta
	w.write(Record{Type: "boundary", Boundary: &m})
}

// newID returns a random 128-bit hex identifier.
func newID() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		// rand should never fail; fall back to a time-based id to stay unique-ish.
		return hex.EncodeToString([]byte(time.Now().UTC().Format(time.RFC3339Nano)))
	}
	return hex.EncodeToString(b[:])
}

// NewSessionID returns a fresh session identifier.
func NewSessionID() string { return newID() }

// NewAgentID returns a fresh subagent identifier.
func NewAgentID() string { return newID() }
