// Package segment splits a final, provider-neutral llm.CompletionRequest into
// stable, content-addressed segments and computes exact-prefix invalidation
// between two requests (NCE-002, see docs/adr/0001-context-engine-contract.md).
//
// It is observation only: it never edits a request, never replaces the
// Compactor, and keeps no package-level state. A harness host opts in by
// setting harness.QueryInput.Segmenter; with it unset nothing here runs.
//
// Checkpoints (NCE-003, opt-in through harness.QueryInput.Checkpoints) uses
// these exact prefixes to drive a provider's optional llm.Checkpointer
// lifecycle. It too leaves every request unchanged.
//
// # Segment order
//
// Segments are laid out in the order a prompt cache sees the request bytes
// when the strictest built-in adapter (Anthropic: tools, then system, then
// messages) serializes it:
//
//  1. one header segment (request settings that change how the prefix is
//     rendered: Thinking, DynamicBoundary, CacheBreakpoints, and the optional
//     host identity key);
//  2. one tools segment (every tool schema, in request order);
//  3. system segments, one per cache region: System is cut at each
//     CacheBreakpoint and at DynamicBoundary;
//  4. message segments.
//
// Placing tools before system means a schema change invalidates everything,
// which is exact for Anthropic and conservative (never over-claims reuse) for
// the OpenAI formats, where the system message precedes the tool list.
//
// # Message segments
//
//   - An assistant message with tool_use blocks opens a tool group. The group
//     extends over the following messages until every tool_use id in it has
//     a tool_result, so a tool_use and its tool_result never fall in
//     different segments (the #12 pairing guarantee). Results of a group are
//     never left for the next segment.
//   - Every other message is its own segment.
//   - A compaction boundary marker, if one is present, is its own segment and
//     always ends the segment before it. The harness request has markers
//     stripped already; it reports the post-boundary summary through
//     Options.Summary instead, which makes that message a segment start.
//   - Options.Reminder marks message 0 as the per-call system reminder.
//   - A hint never shortens a tool group: a reminder or summary that is an
//     assistant tool_use message keeps its hint kind and still extends over
//     its results.
//
// Segments are cut on provider-neutral messages. An adapter may join
// neighbouring messages on the wire (Anthropic merges adjacent same-role
// messages, e.g. the reminder and the summary), so a segment end is not always
// a wire message end; a backend that physically reuses a prefix must re-render
// it from the request.
//
// Kinds and anchors are hints for where to cut and for diagnostics. They are
// never proof of equality: reuse is decided only by the chained SHA-256 of the
// exact serialized bytes (Diff).
package segment

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strconv"

	"github.com/mkilijanek/Norma/llm"
)

// Kind classifies a segment.
type Kind string

const (
	KindHeader    Kind = "header"     // request settings that shape the prefix
	KindTools     Kind = "tools"      // all tool schemas
	KindSystem    Kind = "system"     // one cache region of System
	KindReminder  Kind = "reminder"   // per-call system reminder message
	KindSummary   Kind = "summary"    // first message after a compaction boundary
	KindBoundary  Kind = "boundary"   // a compaction boundary marker (raw history only)
	KindMessage   Kind = "message"    // one ordinary message
	KindToolGroup Kind = "tool_group" // tool_use message plus the messages carrying its results
)

// Segment is one immutable piece of a request. Start and End are a half-open
// index range: into CompletionRequest.System for KindSystem, into
// CompletionRequest.Messages for message kinds, and into Tools for KindTools
// (header has 0,0).
type Segment struct {
	Kind  Kind
	Start int
	End   int
	// Role is the role of the first message for message kinds, else "".
	Role llm.Role
	// ToolUseIDs lists the tool_use ids the segment's first message opens, in
	// order (a KindToolGroup, or a hinted segment that is a tool_use message).
	ToolUseIDs []string
	// Digest is the SHA-256 (hex) of this segment's own serialized bytes.
	Digest string
	// Prefix is the SHA-256 (hex) chained over every segment up to and
	// including this one. Two segmentations may share a physical prefix
	// through segment i only if their Prefix values at i are equal.
	Prefix string
	// Bytes is the length of the serialized form that Digest covers.
	Bytes int
}

// Segmentation is the immutable result of segmenting one request.
type Segmentation struct {
	// Version is the Segmenter's sequence number for this request (1-based);
	// 0 for a direct Split call.
	Version  int
	Segments []Segment
}

// Options carries hints that are not visible in the request itself.
type Options struct {
	// Identity is an opaque host-supplied key for whatever the request bytes do
	// not capture (provider format, model, revision, tokenizer). It is folded
	// into the header, so a different Identity invalidates everything. Empty
	// is a valid key.
	Identity string
	// Reminder reports that Messages[0] is the per-call system reminder.
	Reminder bool
	// Summary reports that the first message after the reminder (Messages[0]
	// without one) opens the working set after a compaction boundary.
	Summary bool
}

// hintAt returns the message indexes of the reminder and summary hints, -1 for
// none.
func (o Options) hintAt(n int) (reminderAt, summaryAt int) {
	reminderAt, summaryAt = -1, -1
	first := 0
	if o.Reminder && n > 0 {
		reminderAt, first = 0, 1
	}
	if o.Summary && first < n {
		summaryAt = first
	}
	return reminderAt, summaryAt
}

// Split segments req. It does not modify req.
func Split(req llm.CompletionRequest, opts Options) Segmentation {
	var segs []Segment
	prev := ""
	add := func(s Segment, payload any) {
		b, err := json.Marshal(payload)
		if err != nil {
			// Unmarshalable content (e.g. an invalid RawMessage) still gets a
			// stable, distinct digest; it can never match a valid segment.
			b = []byte("!error:" + err.Error())
		}
		h := sha256.Sum256(append([]byte(string(s.Kind)+"\x00"), b...))
		s.Digest = hex.EncodeToString(h[:])
		s.Bytes = len(b)
		p := sha256.Sum256([]byte(prev + s.Digest))
		s.Prefix = hex.EncodeToString(p[:])
		prev = s.Prefix
		segs = append(segs, s)
	}

	add(Segment{Kind: KindHeader}, struct {
		Identity         string
		Thinking         string
		DynamicBoundary  int
		CacheBreakpoints []int
	}{opts.Identity, req.Thinking, req.DynamicBoundary, req.CacheBreakpoints})

	tools := req.Tools
	if tools == nil {
		tools = []llm.ToolSchema{}
	}
	add(Segment{Kind: KindTools, End: len(req.Tools)}, tools)

	for _, r := range systemRegions(req) {
		add(Segment{Kind: KindSystem, Start: r[0], End: r[1]}, req.System[r[0]:r[1]])
	}

	for _, s := range splitMessages(req.Messages, opts) {
		add(s, req.Messages[s.Start:s.End])
	}
	return Segmentation{Segments: segs}
}

// systemRegions cuts System at every in-range CacheBreakpoint and at
// DynamicBoundary, returning half-open [start,end) ranges.
func systemRegions(req llm.CompletionRequest) [][2]int {
	n := len(req.System)
	if n == 0 {
		return nil
	}
	cut := make([]bool, n+1)
	for _, b := range append([]int{req.DynamicBoundary}, req.CacheBreakpoints...) {
		if b > 0 && b < n {
			cut[b] = true
		}
	}
	var out [][2]int
	start := 0
	for i := 1; i <= n; i++ {
		if i == n || cut[i] {
			out = append(out, [2]int{start, i})
			start = i
		}
	}
	return out
}

// splitMessages groups msgs into segments under the rules in the package doc.
func splitMessages(msgs []llm.Message, opts Options) []Segment {
	reminderAt, summaryAt := opts.hintAt(len(msgs))
	var out []Segment
	for i := 0; i < len(msgs); {
		m := msgs[i]
		seg := Segment{Kind: KindMessage, Start: i, End: i + 1, Role: m.Role}
		switch {
		case llm.IsBoundaryMarker(m):
			seg.Kind = KindBoundary
		case i == reminderAt:
			seg.Kind = KindReminder
		case i == summaryAt:
			seg.Kind = KindSummary
		}
		if seg.Kind != KindBoundary {
			if ids := toolUseIDs(m); len(ids) > 0 {
				if seg.Kind == KindMessage {
					seg.Kind = KindToolGroup
				}
				seg.ToolUseIDs = ids
				pending := make(map[string]bool, len(ids))
				for _, id := range ids {
					pending[id] = true
				}
				j := i + 1
				for ; j < len(msgs) && len(pending) > 0; j++ {
					// A boundary or a summary always starts a new segment; a
					// group cut there was already broken by compaction and
					// PairToolBlocks drops it from the request.
					if llm.IsBoundaryMarker(msgs[j]) || j == summaryAt {
						break
					}
					for _, b := range msgs[j].Content {
						if b.Type == llm.BlockToolResult {
							delete(pending, b.ToolUseID)
						}
					}
				}
				seg.End = j
			}
		}
		out = append(out, seg)
		i = seg.End
	}
	return out
}

func toolUseIDs(m llm.Message) []string {
	if m.Role != llm.RoleAssistant {
		return nil
	}
	var ids []string
	for _, b := range m.Content {
		if b.Type == llm.BlockToolUse {
			ids = append(ids, b.ID)
		}
	}
	return ids
}

// Invalidation is the exact-prefix comparison of two segmentations.
type Invalidation struct {
	// Reusable is the number of leading segments of the new segmentation whose
	// chained Prefix equals the previous one at the same position: the exact
	// prefix that may be physically reused.
	Reusable int
	// Invalidated is the number of new segments from Reusable onward. They
	// must be re-sent, even if some of them have a Digest equal to a previous
	// segment (that equality is a hint, never reuse: exact identity of
	// everything before them is required too).
	Invalidated int
	// Dropped is the number of previous segments past Reusable that no longer
	// form part of the prefix (edited, compacted away, or removed).
	Dropped int
	// ReusableMessages is the number of leading request messages covered by
	// the reusable prefix.
	ReusableMessages int
	// ReusableBytes is the total serialized size of the reusable segments.
	ReusableBytes int
}

// Diff compares cur against prev. A zero prev (no earlier request) reuses
// nothing.
func Diff(prev, cur Segmentation) Invalidation {
	n := 0
	for n < len(prev.Segments) && n < len(cur.Segments) && prev.Segments[n].Prefix == cur.Segments[n].Prefix {
		n++
	}
	inv := Invalidation{
		Reusable:    n,
		Invalidated: len(cur.Segments) - n,
		Dropped:     len(prev.Segments) - n,
	}
	for _, s := range cur.Segments[:n] {
		inv.ReusableBytes += s.Bytes
		if isMessageKind(s.Kind) {
			inv.ReusableMessages = s.End
		}
	}
	return inv
}

func isMessageKind(k Kind) bool {
	switch k {
	case KindHeader, KindTools, KindSystem:
		return false
	}
	return true
}

// Segmenter segments successive requests of one session and diffs each
// against the previous one. It is not safe for concurrent use; the harness
// loop calls it from one goroutine. Hold one per session.
type Segmenter struct {
	// Identity is copied into Options.Identity for every request.
	Identity string
	// OnSegment, when non-nil, is called with each new segmentation and its
	// invalidation against the previous request.
	OnSegment func(Segmentation, Invalidation)

	version int
	last    Segmentation
}

// Observe segments req (reminder and summary as in Options; Identity is taken
// from s), diffs it against the previous observed request, stores it, and
// returns both.
func (s *Segmenter) Observe(req llm.CompletionRequest, reminder, summary bool) (Segmentation, Invalidation) {
	seg := Split(req, Options{Identity: s.Identity, Reminder: reminder, Summary: summary})
	s.version++
	seg.Version = s.version
	inv := Diff(s.last, seg)
	s.last = seg
	if s.OnSegment != nil {
		s.OnSegment(seg, inv)
	}
	return seg, inv
}

// Last returns the most recent segmentation (zero value before the first).
func (s *Segmenter) Last() Segmentation { return s.last }

// String renders a compact description, for logs and test failures.
func (s Segment) String() string {
	return string(s.Kind) + "[" + strconv.Itoa(s.Start) + ":" + strconv.Itoa(s.End) + "]@" + s.Digest[:min(8, len(s.Digest))]
}
