package harness

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"unicode/utf8"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/tool"
)

// This file holds the aggregate tool-result budget (QueryInput.MaxToolResultBytes):
// one byte bound over all content blocks of a tool result, on top of the
// per-text-block cap. The helpers are pure (no I/O, no spilling), so they can
// bound any group of blocks, not just one result.

// minToolResultBytes is the smallest aggregate budget enforced. A smaller
// configured value is raised to it: below it the omission marker (and its
// frame) could not fit, and the bound could not hold.
const minToolResultBytes = 4096

// effectiveResultBudget returns the aggregate budget in force for a configured
// value: 0 (off) for n <= 0, otherwise at least minToolResultBytes.
func effectiveResultBudget(n int) int {
	if n <= 0 {
		return 0
	}
	return max(n, minToolResultBytes)
}

// contentSize is the accounting of a list of content blocks. Text is counted in
// bytes (the unit every output cap uses) and runes; any other block — llm has
// no image or audio block, so these are host-defined or provider blocks — is
// counted by its JSON encoding, which includes every payload field (Data,
// Input, nested Content).
type contentSize struct {
	Blocks     int
	TextBlocks int
	TextBytes  int
	TextRunes  int
	OtherBytes int // JSON-encoded size of all non-text blocks
}

// Total is the byte size of the blocks: text bytes plus non-text bytes.
func (s contentSize) Total() int { return s.TextBytes + s.OtherBytes }

// measureContent accounts for blocks without modifying them.
func measureContent(blocks []llm.ContentBlock) contentSize {
	var s contentSize
	for _, b := range blocks {
		s.Blocks++
		if b.Type == llm.BlockText {
			s.TextBlocks++
			s.TextBytes += len(b.Text)
			s.TextRunes += utf8.RuneCountInString(b.Text)
			continue
		}
		s.OtherBytes += blockBytes(b)
	}
	return s
}

// blockBytes is the size charged for one block: its text length for a text
// block, its JSON encoding otherwise. A block that cannot be encoded is
// charged as unbounded, so it is never kept under a budget.
func blockBytes(b llm.ContentBlock) int {
	if b.Type == llm.BlockText {
		return len(b.Text)
	}
	raw, err := json.Marshal(b)
	if err != nil {
		return math.MaxInt / 2
	}
	return len(raw)
}

// budgetReport describes what fitContent removed.
type budgetReport struct {
	Budget       int
	Total        int // blocks before fitting
	Omitted      int // blocks dropped whole
	OmittedBytes int // their size (frame overhead excluded)
	OmittedText  int // how many of them were text blocks
	// Dropped names the non-text blocks dropped whole, as "type N bytes".
	Dropped []string
	// Cut is the index of the text block whose head was kept, or -1; CutFrom
	// and CutTo are its byte length before and after.
	Cut, CutFrom, CutTo int
}

// changed reports whether fitting removed anything.
func (r budgetReport) changed() bool { return r.Omitted > 0 || r.Cut >= 0 }

const (
	markerFmt       = "[Tool result exceeded the aggregate budget of %d bytes: %d of %d content blocks omitted (%d bytes; %d text, %d non-text)%s%s]"
	markerCutFmt    = "; block %d cut from %d to %d bytes"
	markerDropFmt   = "; dropped: %s"
	markerTypeMax   = 32  // bytes of a block type named in the marker
	markerDropMax   = 256 // bytes of the dropped-block list
	markerTruncated = ", ..."
)

// marker is the text of the omission marker block for r. Its length never
// exceeds markerBound().
func (r budgetReport) marker() string {
	var cut, drop string
	if r.Cut >= 0 {
		cut = fmt.Sprintf(markerCutFmt, r.Cut, r.CutFrom, r.CutTo)
	}
	if len(r.Dropped) > 0 {
		var sb strings.Builder
		for i, d := range r.Dropped {
			sep := ""
			if i > 0 {
				sep = ", "
			}
			if sb.Len()+len(sep)+len(d) > markerDropMax-len(markerTruncated) {
				sb.WriteString(markerTruncated)
				break
			}
			sb.WriteString(sep + d)
		}
		drop = fmt.Sprintf(markerDropFmt, sb.String())
	}
	return fmt.Sprintf(markerFmt, r.Budget, r.Omitted, r.Total, r.OmittedBytes,
		r.OmittedText, r.Omitted-r.OmittedText, cut, drop)
}

// markerBound is an upper bound on len(marker()) for any report: the widest
// numbers (20 digits) and a full dropped-block list.
func markerBound() int {
	n := len(fmt.Sprintf("%d", int64(math.MaxInt64)))
	return len(markerFmt) + 6*n + len(markerCutFmt) + 3*n + len(markerDropFmt) + markerDropMax
}

// droppedName renders a dropped non-text block for the marker. The type is
// tool-supplied, so it is clipped and stripped of anything but printable ASCII.
func droppedName(b llm.ContentBlock, size int) string {
	t := strings.Map(func(r rune) rune {
		if r < 0x20 || r > 0x7e || r == '[' || r == ']' {
			return '?'
		}
		return r
	}, string(b.Type))
	if len(t) > markerTypeMax {
		t = t[:markerTypeMax]
	}
	if t == "" {
		t = "?"
	}
	return fmt.Sprintf("%s %d bytes", t, size)
}

// fitContent bounds blocks to budget bytes in total, counting textOverhead extra
// bytes per text block (the untrusted frame added later) and including the
// omission marker it appends. Blocks already within the budget are returned
// unchanged (the same slice). Otherwise it keeps the longest prefix of whole
// blocks that fits, then:
//   - a plain text block that does not fit keeps its head, cut on a rune
//     boundary;
//   - a non-text block, or a text block a capture already bounded (its spill
//     pointer or truncation notice is at its end and would be lost), is dropped
//     whole — structured data is never cut;
//   - every later block is dropped,
//
// and one text marker block is appended saying what was omitted. It never
// writes files and never modifies the caller's slice. budget must be at least
// markerBound()+textOverhead (effectiveResultBudget guarantees it); a caller
// passing a shrinking remaining budget (e.g. across a batch of results) must
// handle exhaustion itself, since budget <= 0 means "no bound" here and a
// smaller positive budget cannot hold the marker.
func fitContent(blocks []llm.ContentBlock, budget, textOverhead int) ([]llm.ContentBlock, budgetReport) {
	r := budgetReport{Budget: budget, Total: len(blocks), Cut: -1}
	if budget <= 0 {
		return blocks, r
	}
	cost := func(b llm.ContentBlock, size int) int {
		if b.Type == llm.BlockText {
			return size + textOverhead
		}
		return size
	}
	sizes := make([]int, len(blocks))
	total := 0
	for i, b := range blocks {
		sizes[i] = blockBytes(b)
		total += cost(b, sizes[i])
	}
	if total <= budget {
		return blocks, r
	}

	room := budget - markerBound() - textOverhead
	out := make([]llm.ContentBlock, 0, len(blocks)+1)
	used := 0
	i := 0
	for ; i < len(blocks); i++ {
		c := cost(blocks[i], sizes[i])
		if used+c > room {
			break
		}
		out = append(out, blocks[i])
		used += c
	}
	if i < len(blocks) {
		b := blocks[i]
		if b.Type == llm.BlockText && !tool.IsCaptured(b.Text) {
			if head := headBytes(b.Text, room-used-textOverhead); head != "" {
				nb := b
				nb.Text = head
				out = append(out, nb)
				r.Cut, r.CutFrom, r.CutTo = i, len(b.Text), len(head)
				i++
			}
		}
	}
	for ; i < len(blocks); i++ {
		b := blocks[i]
		r.Omitted++
		r.OmittedBytes += sizes[i]
		if b.Type == llm.BlockText {
			r.OmittedText++
		} else {
			r.Dropped = append(r.Dropped, droppedName(b, sizes[i]))
		}
	}
	return append(out, llm.TextBlock(r.marker())), r
}

// headBytes returns the longest prefix of s of at most n bytes that ends on a
// rune boundary ("" for n <= 0).
func headBytes(s string, n int) string {
	if n <= 0 {
		return ""
	}
	if len(s) <= n {
		return s
	}
	for n > 0 && !utf8.RuneStart(s[n]) {
		n--
	}
	return s[:n]
}

// frameOverhead is the exact number of bytes wrapUntrusted adds to a text
// block: the neutralizer keeps the payload length, and every nonce is 16 hex
// characters.
var frameOverhead = len(wrapUntrusted(strings.Repeat("0", 16), ""))

// resultBudgetCap returns the per-text-block cap to use under an aggregate
// budget: the budget less what a single block may gain on top of its head (the
// capture notice, the frame) and the omission marker, but never less than half
// of the budget. A block captured under this cap fits the budget whole, so the
// aggregate pass never has to drop a spill pointer for a single block.
func resultBudgetCap(budget int, boundary bool, dir string) int {
	reserve := tool.CaptureNoticeBound(dir) + markerBound()
	if boundary {
		reserve += 2 * frameOverhead
	}
	return boundaryCap(budget, reserve)
}
