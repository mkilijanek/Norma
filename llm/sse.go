package llm

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"io"
	"strings"
)

// ErrSSETooLarge reports a streaming response whose single SSE line or single
// event (all its data lines joined) exceeds the configured budget. The stream is
// abandoned at that point: adapters yield the error and stop, so no partial
// frame is parsed. Match it with errors.Is; the wrapped message carries only
// sizes, never stream content.
var ErrSSETooLarge = errors.New("llm: SSE stream exceeds size limit")

const (
	// defaultMaxSSELineBytes bounds one SSE line (terminator excluded). Every
	// provider frame is one JSON object on one data line; the largest legitimate
	// ones are terminal frames that echo the whole output (the Responses API's
	// response.completed / output_item.done) or opaque redacted-thinking blobs,
	// which stay in the low megabytes even at maximum output length. 16 MiB is
	// an order of magnitude of headroom while capping what one hostile or broken
	// line can make us buffer (the non-streaming body cap is maxResponseBytes).
	defaultMaxSSELineBytes = 16 << 20
	// defaultMaxSSEEventBytes bounds one event's assembled data (its data lines
	// joined with "\n"). Providers send one line per event, so this only has to
	// exceed the line cap; it exists so many individually small data lines
	// without a blank-line terminator cannot grow a buffer without bound. Kept
	// below maxResponseBytes: no single event should outweigh a whole
	// non-streaming response.
	defaultMaxSSEEventBytes = 32 << 20
)

// sseScanner reads Server-Sent Events from a response body, yielding the
// (event, data) pair of each message. Anthropic uses named events; OpenAI uses
// bare data lines. Both are handled. Line and event sizes are bounded; an
// oversized one fails with ErrSSETooLarge.
type sseScanner struct {
	r        *bufio.Reader
	maxLine  int
	maxEvent int
	line     []byte // reused line buffer
}

// newSSEScanner returns a scanner with the given line and event budgets in
// bytes; a value <= 0 selects the default.
func newSSEScanner(body io.Reader, maxLine, maxEvent int) *sseScanner {
	if maxLine <= 0 {
		maxLine = defaultMaxSSELineBytes
	}
	if maxEvent <= 0 {
		maxEvent = defaultMaxSSEEventBytes
	}
	return &sseScanner{r: bufio.NewReaderSize(body, 64*1024), maxLine: maxLine, maxEvent: maxEvent}
}

// readLine returns the next line without its "\n" / "\r\n" terminator. It never
// buffers more than maxLine (+1 for a pending '\r') plus one reader chunk. At
// end of input it returns the unterminated remainder (possibly empty) together
// with io.EOF.
func (s *sseScanner) readLine() (string, error) {
	s.line = s.line[:0]
	for {
		chunk, err := s.r.ReadSlice('\n')
		s.line = append(s.line, chunk...)
		switch {
		case err == nil:
			l := bytes.TrimRight(s.line, "\r\n")
			if len(l) > s.maxLine {
				return "", fmt.Errorf("%w: line exceeds %d bytes", ErrSSETooLarge, s.maxLine)
			}
			return string(l), nil
		case errors.Is(err, bufio.ErrBufferFull):
			// No terminator yet; a trailing '\r' may still belong to "\r\n".
			if len(s.line) > s.maxLine+1 {
				return "", fmt.Errorf("%w: line exceeds %d bytes", ErrSSETooLarge, s.maxLine)
			}
		default:
			if len(bytes.TrimRight(s.line, "\r\n")) > s.maxLine {
				return "", fmt.Errorf("%w: line exceeds %d bytes", ErrSSETooLarge, s.maxLine)
			}
			return string(s.line), err
		}
	}
}

// next returns the next event's (type, data). event is "" for bare-data streams.
// Returns io.EOF at end of stream, and an error wrapping ErrSSETooLarge when a
// line or an event's data exceeds its budget.
func (s *sseScanner) next() (event, data string, err error) {
	var buf bytes.Buffer
	for {
		line, rerr := s.readLine()
		if rerr != nil {
			if rerr == io.EOF && (buf.Len() > 0 || event != "") {
				return event, strings.TrimRight(buf.String(), "\n"), nil
			}
			return "", "", rerr
		}
		if line == "" {
			if buf.Len() > 0 || event != "" {
				return event, strings.TrimRight(buf.String(), "\n"), nil
			}
			continue
		}
		switch {
		case strings.HasPrefix(line, "event:"):
			event = strings.TrimSpace(line[len("event:"):])
		case strings.HasPrefix(line, "data:"):
			d := line[len("data:"):]
			d = strings.TrimPrefix(d, " ")
			// buf holds the previous lines each followed by '\n', so this sum is
			// the assembled data length once the new line is joined on.
			if buf.Len()+len(d) > s.maxEvent {
				return "", "", fmt.Errorf("%w: event data exceeds %d bytes", ErrSSETooLarge, s.maxEvent)
			}
			buf.WriteString(d)
			buf.WriteByte('\n')
		default:
			// comment / unknown field — ignore
		}
	}
}
