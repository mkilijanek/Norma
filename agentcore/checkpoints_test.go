package agentcore

import (
	"context"
	"testing"

	"github.com/mkilijanek/Norma/internal/fakeckpt"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/segment"
)

// Options.Checkpoints spans Prompt calls (the second Prompt restores the
// checkpoint of the first) and Session.Close releases what it holds.
func TestCheckpointsSpanPromptsAndCloseReleases(t *testing.T) {
	b := fakeckpt.New(func(int, llm.CompletionRequest) []llm.StreamEvent {
		return []llm.StreamEvent{
			{Type: llm.SETextDelta, Text: "ok"},
			{Type: llm.SEMessageDelta, StopReason: "end_turn"},
			{Type: llm.SEMessageStop},
		}
	})
	s := NewSession(Options{
		Provider:     b,
		SystemPrompt: []string{"a"},
		WorkingDir:   t.TempDir(),
		Checkpoints:  segment.NewCheckpoints(b),
	})
	for _, in := range []string{"one", "two"} {
		for _, err := range s.Prompt(context.Background(), in) {
			if err != nil {
				t.Fatal(err)
			}
		}
	}
	calls := b.Calls()
	if len(calls) != 2 || calls[0].HadCheckpoint || !calls[1].HadCheckpoint || calls[1].Reused == 0 {
		t.Fatalf("calls: %+v", calls)
	}
	if b.Live() != 1 {
		t.Fatalf("live = %d before Close, want 1", b.Live())
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	if b.Live() != 0 {
		t.Fatalf("live = %d after Close", b.Live())
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
}
