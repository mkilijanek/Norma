package llamaserver

import (
	"context"
	"testing"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/segment"
)

// The NCE-003 session driver works with this provider: a checkpoint committed
// after turn 1 is restored, pinned and released across turns.
func TestSegmentCheckpointsDriver(t *testing.T) {
	f, srv := newFake(t)
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true})
	c := segment.NewCheckpoints(p)
	ctx := context.Background()

	r0 := llm.CompletionRequest{System: []string{"s"}, Messages: []llm.Message{llm.UserText("q")}}
	s0 := segment.Split(r0, segment.Options{})
	text(t, p, c.Prepare(ctx, s0), r0)
	c.Commit(ctx, r0, s0)
	h, ok := c.Held()
	if !ok || h.Messages != 1 {
		t.Fatalf("held %+v %v", h, ok)
	}

	r1 := r0
	r1.Messages = []llm.Message{r0.Messages[0], {Role: llm.RoleAssistant, Content: []llm.ContentBlock{{Type: llm.BlockText, Text: "hi"}}}, llm.UserText("more")}
	s1 := segment.Split(r1, segment.Options{})
	if got := text(t, p, c.Prepare(ctx, s1), r1); got != "hi" {
		t.Fatalf("text=%q", got)
	}
	if len(f.calls("restore")) != 1 {
		t.Fatalf("restores=%+v", f.calls("restore"))
	}
	if _, ok := f.lastChat()["id_slot"]; !ok {
		t.Fatal("turn 2 not pinned")
	}
	c.Commit(ctx, r1, s1)
	if err := c.Close(); err != nil {
		t.Fatal(err)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(p.live) != 0 {
		t.Fatalf("live handles after Close: %d", len(p.live))
	}
}
