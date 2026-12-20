package llamaserver

import (
	"context"
	"errors"
	"net/http"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/segment"
)

// NCE-007 state lifecycle tests against the fake server. The token and byte
// counts in these responses are synthetic, not measured.

func (f *fake) setSlot(action string, status int, body string) {
	f.mu.Lock()
	f.slotStatus[action], f.slotBody[action] = status, body
	f.mu.Unlock()
}

func TestSlotStateCounts(t *testing.T) {
	f, srv := newFake(t)
	f.setSlot("save", 0, `{"id_slot":0,"filename":"x","n_saved":12,"n_written":4096}`)
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true})
	ctx := context.Background()
	if u := p.CheckpointUsage(); u != (CheckpointUsage{}) {
		t.Fatalf("usage before create %+v", u)
	}
	cp, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"})
	if err != nil {
		t.Fatal(err)
	}
	fk, _ := p.ForkCheckpoint(ctx, cp)
	if u := p.CheckpointUsage(); u != (CheckpointUsage{Handles: 2, Files: 1, Tokens: 12, Bytes: 4096}) {
		t.Fatalf("usage %+v", u)
	}

	// The same token count restored: pinned.
	f.setSlot("restore", 0, `{"id_slot":1,"n_restored":12,"n_read":4096}`)
	text(t, p, llm.WithCheckpoint(ctx, cp), req2)
	if _, ok := f.lastChat()["id_slot"]; !ok {
		t.Fatal("matching restore not pinned")
	}
	// A different count: the complete request still goes to the slot it
	// holds; the server reuses only cached tokens that match.
	f.setSlot("restore", 0, `{"id_slot":1,"n_restored":11,"n_read":4000}`)
	if got := text(t, p, llm.WithCheckpoint(ctx, cp), req2); got != "hi" {
		t.Fatalf("text=%q", got)
	}
	if m := f.lastChat(); m["id_slot"] == nil || len(m["messages"].([]any)) != 3 {
		t.Fatalf("mismatched restore unpinned or incomplete: %v", m)
	}
	// Restore responses without counts are accepted (lenient parsing).
	f.setSlot("restore", 0, `{"id_slot":1}`)
	text(t, p, llm.WithCheckpoint(ctx, cp), req2)
	if _, ok := f.lastChat()["id_slot"]; !ok {
		t.Fatal("restore without counts not pinned")
	}
	if len(p.slots) != cap(p.slots) {
		t.Fatalf("slots leaked: %d of %d free", len(p.slots), cap(p.slots))
	}

	p.ReleaseCheckpoint(ctx, cp)
	if u := p.CheckpointUsage(); u.Handles != 1 || u.Files != 1 {
		t.Fatalf("usage after one release %+v", u)
	}
	p.ReleaseCheckpoint(ctx, fk)
	if u := p.CheckpointUsage(); u != (CheckpointUsage{}) {
		t.Fatalf("usage after release %+v", u)
	}
}

func TestSlotStateUnreported(t *testing.T) {
	for _, body := range []string{
		`{"id_slot":0}`,
		`{"id_slot":0,"n_saved":"12","n_written":4096}`,
		`{"id_slot":0,"n_saved":12,"n_written":-1}`,
	} {
		f, srv := newFake(t)
		f.setSlot("save", 0, body)
		p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true})
		if _, err := p.CreateCheckpoint(context.Background(), llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"}); err != nil {
			t.Fatalf("%s: %v", body, err)
		}
		if u := p.CheckpointUsage(); u != (CheckpointUsage{Handles: 1, Files: 1, Unreported: 1}) {
			t.Fatalf("%s: usage %+v", body, u)
		}
	}
}

// A save of zero tokens captured no state: no handle is issued and the file
// is free again.
func TestSlotSaveEmpty(t *testing.T) {
	f, srv := newFake(t)
	f.setSlot("save", 0, `{"id_slot":0,"n_saved":0,"n_written":0}`)
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true, MaxCheckpoints: 1})
	ctx := context.Background()
	if _, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"}); err == nil || !strings.Contains(err.Error(), "0 tokens") {
		t.Fatalf("err=%v", err)
	}
	if u := p.CheckpointUsage(); u != (CheckpointUsage{}) {
		t.Fatalf("usage %+v", u)
	}
	f.setSlot("save", 0, "")
	if _, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"}); err != nil {
		t.Fatalf("retry: %v", err)
	}
}

// Cold/warm equivalence: the request sent with a restored checkpoint is the
// request sent without one, plus only the slot pin, and the caller sees the
// same output.
func TestColdWarmEquivalence(t *testing.T) {
	f, srv := newFake(t)
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true})
	ctx := context.Background()
	req := llm.CompletionRequest{
		System:   []string{"sys"},
		Messages: []llm.Message{llm.UserText("a"), {Role: llm.RoleAssistant, Content: []llm.ContentBlock{{Type: llm.BlockText, Text: "b"}}}, llm.UserText("c")},
	}
	cold := text(t, p, ctx, req)
	coldBody := f.lastChat()
	cp, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req, Messages: 2, Prefix: "k"})
	if err != nil {
		t.Fatal(err)
	}
	warm := text(t, p, llm.WithCheckpoint(ctx, cp), req)
	warmBody := f.lastChat()
	if warm != cold {
		t.Fatalf("warm %q != cold %q", warm, cold)
	}
	for name, b := range map[string]map[string]any{"cold": coldBody, "warm": warmBody} {
		if b["id_slot"] == nil || b["cache_prompt"] != true {
			t.Fatalf("%s request not pinned: %v", name, b)
		}
		delete(b, "id_slot")
		delete(b, "cache_prompt")
	}
	if !reflect.DeepEqual(coldBody, warmBody) {
		t.Fatalf("warm body differs beyond the pin:\ncold %v\nwarm %v", coldBody, warmBody)
	}
}

// Cancelling while the slot restore is in flight returns the slot and the
// file reference; nothing leaks and later work proceeds.
func TestSlotRestoreCancelled(t *testing.T) {
	f, srv := newFake(t)
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true})
	cp, err := p.CreateCheckpoint(context.Background(), llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"})
	if err != nil {
		t.Fatal(err)
	}
	started := make(chan struct{})
	f.mu.Lock()
	f.slotHook = func(r *http.Request, action string) {
		if action == "restore" {
			close(started)
			<-r.Context().Done()
		}
	}
	f.mu.Unlock()
	ctx, cancel := context.WithCancel(context.Background())
	go func() { <-started; cancel() }()
	var streamErr error
	for _, err := range p.Stream(llm.WithCheckpoint(ctx, cp), req2) {
		if err != nil {
			streamErr = err
		}
	}
	if !errors.Is(streamErr, context.Canceled) {
		t.Fatalf("stream err=%v", streamErr)
	}
	f.mu.Lock()
	f.slotHook = nil
	f.mu.Unlock()
	deadline := time.Now().Add(2 * time.Second)
	for len(p.slots) != cap(p.slots) && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if len(p.slots) != cap(p.slots) {
		t.Fatalf("slot leaked: %d of %d free", len(p.slots), cap(p.slots))
	}
	if u := p.CheckpointUsage(); u.Handles != 1 || u.Files != 1 {
		t.Fatalf("usage %+v", u)
	}
	p.mu.Lock()
	refs := p.files[0].refs
	p.mu.Unlock()
	if refs != 1 {
		t.Fatalf("file refs %d, want 1 (the handle)", refs)
	}
	text(t, p, llm.WithCheckpoint(context.Background(), cp), req2)
	if _, ok := f.lastChat()["id_slot"]; !ok {
		t.Fatal("checkpoint unusable after a cancelled restore")
	}
}

// A context edit (an earlier message changes) invalidates the checkpoint
// through the segment driver: no restore, no pin, the stale handle released.
func TestContextEditInvalidates(t *testing.T) {
	f, srv := newFake(t)
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true})
	c := segment.NewCheckpoints(p)
	defer c.Close()
	ctx := context.Background()

	r0 := llm.CompletionRequest{System: []string{"s"}, Messages: []llm.Message{llm.UserText("q")}}
	s0 := segment.Split(r0, segment.Options{})
	text(t, p, c.Prepare(ctx, s0), r0)
	c.Commit(ctx, r0, s0)
	old, ok := c.Held()
	if !ok {
		t.Fatal("nothing held")
	}

	r1 := llm.CompletionRequest{System: []string{"s"}, Messages: []llm.Message{llm.UserText("q edited"), llm.UserText("more")}}
	s1 := segment.Split(r1, segment.Options{})
	text(t, p, c.Prepare(ctx, s1), r1)
	if n := len(f.calls("restore")); n != 0 {
		t.Fatalf("restored a stale prefix (%d restores)", n)
	}
	if m := f.lastChat(); m["id_slot"] == nil || len(m["messages"].([]any)) != 3 {
		t.Fatalf("edited request unpinned or incomplete: %v", m)
	}
	if err := p.RestoreCheckpoint(ctx, old); !errors.Is(err, llm.ErrCheckpointStale) {
		t.Fatalf("old handle still live: %v", err)
	}
}

// Branch isolation through the NCE-004 cache: a forked branch shares the
// parent's slot file, but what the branch adds is never restored into the
// parent, and closing the branch leaves the parent's state usable.
func TestBranchIsolationWithCache(t *testing.T) {
	f, srv := newFake(t)
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true})
	cache, err := segment.NewCache(p, segment.CacheOptions{MaxBytes: 1 << 20})
	if err != nil {
		t.Fatal(err)
	}
	defer cache.Close()
	ctx := context.Background()
	turn := func(c *segment.Checkpoints, r llm.CompletionRequest) {
		t.Helper()
		s := segment.Split(r, segment.Options{})
		text(t, p, c.Prepare(ctx, s), r)
		c.Commit(ctx, r, s)
	}
	asst := func(s string) llm.Message {
		return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{{Type: llm.BlockText, Text: s}}}
	}

	parent := cache.Session("main")
	r0 := llm.CompletionRequest{System: []string{"s"}, Messages: []llm.Message{llm.UserText("q")}}
	turn(parent, r0)
	parentFile := f.calls("save")[0].filename

	branch, err := parent.Fork(ctx)
	if err != nil {
		t.Fatal(err)
	}
	rb := r0
	rb.Messages = []llm.Message{r0.Messages[0], asst("x"), llm.UserText("branch")}
	turn(branch, rb)
	if rs := f.calls("restore"); len(rs) != 1 || rs[0].filename != parentFile {
		t.Fatalf("branch did not restore the shared parent state: %+v", rs)
	}
	saves := f.calls("save")
	branchFile := saves[len(saves)-1].filename
	if branchFile == parentFile {
		t.Fatal("branch overwrote the parent's slot file")
	}

	if err := branch.Close(); err != nil {
		t.Fatal(err)
	}
	rp := r0
	rp.Messages = []llm.Message{r0.Messages[0], asst("y"), llm.UserText("parent")}
	turn(parent, rp)
	rs := f.calls("restore")
	if last := rs[len(rs)-1]; last.filename != parentFile {
		t.Fatalf("parent restored %s, want its own %s", last.filename, parentFile)
	}
	for _, r := range rs[1:] {
		if r.filename == branchFile {
			t.Fatal("parent restored the branch's state")
		}
	}
	if _, ok := f.lastChat()["id_slot"]; !ok {
		t.Fatal("parent not pinned after the branch closed")
	}
}
