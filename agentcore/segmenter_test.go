package agentcore

import (
	"context"
	"testing"

	"github.com/mkilijanek/Norma/segment"
)

// Options.Segmenter observes every request of the session, across Prompt
// calls, so the second Prompt is diffed against the first.
func TestSegmenterSpansPrompts(t *testing.T) {
	var invs []segment.Invalidation
	seg := &segment.Segmenter{OnSegment: func(_ segment.Segmentation, inv segment.Invalidation) {
		invs = append(invs, inv)
	}}
	s := NewSession(Options{
		Provider:     &breakpointProvider{},
		SystemPrompt: []string{"a", "b"},
		WorkingDir:   t.TempDir(),
		Segmenter:    seg,
	})
	defer s.Close()
	for _, in := range []string{"one", "two"} {
		for _, err := range s.Prompt(context.Background(), in) {
			if err != nil {
				t.Fatal(err)
			}
		}
	}
	if len(invs) != 2 || seg.Last().Version != 2 {
		t.Fatalf("observed %d requests, last version %d; want 2, 2", len(invs), seg.Last().Version)
	}
	// Header, tools and the system prompt are unchanged between Prompts.
	if invs[1].Reusable < 3 {
		t.Fatalf("second Prompt reuses %d segments, want at least header+tools+system", invs[1].Reusable)
	}
}
