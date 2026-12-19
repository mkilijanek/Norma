package subagent

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"testing"

	"github.com/mkilijanek/Norma/internal/fakeckpt"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/segment"
	"github.com/mkilijanek/Norma/tool"
)

func ckptReply(int, llm.CompletionRequest) []llm.StreamEvent {
	return []llm.StreamEvent{
		{Type: llm.SETextDelta, Text: "done"},
		{Type: llm.SEMessageDelta, StopReason: "end_turn"},
		{Type: llm.SEMessageStop},
	}
}

// Children of one definition run as branches of the parent's cached session:
// the second child restores the static prefix the first one cached, a child
// with another system prompt does not, requests are unchanged, and every
// branch is closed when its run ends.
func TestChildrenShareCachedStaticPrefix(t *testing.T) {
	b := fakeckpt.New(ckptReply)
	cache, err := segment.NewCache(b, segment.CacheOptions{Scope: segment.CacheScope{Tenant: "t", Task: "x"}, MaxBytes: 1 << 20, ShareStatic: true})
	if err != nil {
		t.Fatal(err)
	}
	parent := cache.Session("parent")
	defs := map[string]Definition{
		"worker": {Prompt: []string{"You are a worker."}, PermissionMode: permission.ModeBypass},
		"other":  {Prompt: []string{"You are someone else."}, PermissionMode: permission.ModeBypass},
	}
	cfg := Config{Provider: b, ParentTools: tool.NewRegistry(), Agents: defs, Checkpoints: parent}
	plainCfg := cfg
	plainCfg.Checkpoints = nil
	ctx := context.Background()
	for _, run := range []struct{ agent, prompt string }{{"worker", "task one"}, {"worker", "task two"}, {"other", "task three"}} {
		if _, err := Run(ctx, cfg, run.agent, run.prompt, t.TempDir()); err != nil {
			t.Fatal(err)
		}
	}
	calls := b.Calls()
	if len(calls) != 3 {
		t.Fatalf("%d calls", len(calls))
	}
	if calls[0].HadCheckpoint || !calls[1].Matched || calls[1].Reused != 0 || calls[2].HadCheckpoint {
		t.Fatalf("sharing: %+v", calls)
	}
	// The same runs without checkpoints send byte-identical requests.
	off := fakeckpt.New(ckptReply)
	plainCfg.Provider = off
	for _, run := range []struct{ agent, prompt string }{{"worker", "task one"}, {"worker", "task two"}, {"other", "task three"}} {
		if _, err := Run(ctx, plainCfg, run.agent, run.prompt, t.TempDir()); err != nil {
			t.Fatal(err)
		}
	}
	for i, c := range off.Calls() {
		if !equalJSON(t, c.Request, calls[i].Request) {
			t.Fatalf("request %d changed by checkpoints", i)
		}
	}
	// Each branch released its own entries; only the shared static prefixes
	// (one per distinct system prompt) remain, owned by the cache.
	if st := cache.Stats(); st.Entries != 2 || st.Pinned != 0 || b.Live() != 2 {
		t.Fatalf("after runs: %+v live %d", st, b.Live())
	}
	if err := parent.Close(); err != nil {
		t.Fatal(err)
	}
	if err := cache.Close(); err != nil || b.Live() != 0 {
		t.Fatalf("close %v live %d", err, b.Live())
	}
}

// A parent driver with nothing to fork (plain driver, nothing held) leaves
// the child to run without checkpoints.
func TestChildWithoutForkableCheckpoint(t *testing.T) {
	b := fakeckpt.New(ckptReply)
	cfg := Config{
		Provider: b, ParentTools: tool.NewRegistry(),
		Agents:      map[string]Definition{"w": {Prompt: []string{"w"}, PermissionMode: permission.ModeBypass}},
		Checkpoints: segment.NewCheckpoints(b),
	}
	if out, err := Run(context.Background(), cfg, "w", "go", t.TempDir()); err != nil || out != "done" {
		t.Fatalf("run: %q %v", out, err)
	}
	if b.Count(fakeckpt.OpCreate) != 0 || b.Live() != 0 {
		t.Fatalf("creates %d live %d", b.Count(fakeckpt.OpCreate), b.Live())
	}
}

func equalJSON(t *testing.T, a, b llm.CompletionRequest) bool {
	t.Helper()
	ja, err1 := json.Marshal(a)
	jb, err2 := json.Marshal(b)
	if err1 != nil || err2 != nil {
		t.Fatal(err1, err2)
	}
	return string(ja) == string(jb)
}

// Parallel child runs fork one cached parent concurrently (run with -race):
// the budget holds and nothing is left live once the cache is closed.
func TestParallelChildrenOnCachedParent(t *testing.T) {
	b := fakeckpt.New(ckptReply)
	cache, err := segment.NewCache(b, segment.CacheOptions{MaxBytes: 1 << 16, MaxEntries: 4, ShareStatic: true})
	if err != nil {
		t.Fatal(err)
	}
	parent := cache.Session("parent")
	cfg := Config{
		Provider: b, ParentTools: tool.NewRegistry(), Checkpoints: parent,
		Agents: map[string]Definition{"w": {Prompt: []string{"w"}, PermissionMode: permission.ModeBypass}},
	}
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			if _, err := Run(context.Background(), cfg, "w", fmt.Sprint("task ", i), t.TempDir()); err != nil {
				errs <- err
			}
			if st := cache.Stats(); st.Bytes > 1<<16 || st.Entries > 4 {
				errs <- fmt.Errorf("over budget: %+v", st)
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
	if st := cache.Stats(); st.Pinned != 0 || st.Entries != b.Live() {
		t.Fatalf("after runs: %+v live %d", st, b.Live())
	}
	parent.Close()
	if err := cache.Close(); err != nil || b.Live() != 0 {
		t.Fatalf("close %v live %d", err, b.Live())
	}
}
