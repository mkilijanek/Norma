package agentcore

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/mkilijanek/Norma/internal/fakeckpt"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/segment"
	"github.com/mkilijanek/Norma/transcript"
)

func textReply(int, llm.CompletionRequest) []llm.StreamEvent {
	return []llm.StreamEvent{
		{Type: llm.SETextDelta, Text: "ok"},
		{Type: llm.SEMessageDelta, StopReason: "end_turn"},
		{Type: llm.SEMessageStop},
	}
}

// resumedRequest resumes sid from store into a new session (with a fresh
// cache when cached), sends one prompt and returns that call.
func resumedRequest(t *testing.T, store *transcript.Store, sid, dir string, cached bool) (fakeckpt.Call, *fakeckpt.Backend) {
	t.Helper()
	b := fakeckpt.New(textReply) // a restarted process: the backend holds nothing
	opts := Options{Provider: b, SystemPrompt: []string{"a"}, WorkingDir: dir, Transcript: store}
	var cache *segment.Cache
	if cached {
		var err error
		cache, err = segment.NewCache(b, segment.CacheOptions{MaxBytes: 1 << 20})
		if err != nil {
			t.Fatal(err)
		}
		opts.Checkpoints = cache.Session(sid)
	}
	s := NewSession(opts)
	if err := s.Resume(sid); err != nil {
		t.Fatal(err)
	}
	for _, err := range s.Prompt(context.Background(), "after restart") {
		if err != nil {
			t.Fatal(err)
		}
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	if cache != nil {
		if err := cache.Close(); err != nil {
			t.Fatal(err)
		}
	}
	return b.Calls()[0], b
}

// The cache is never persisted and the transcript stays authoritative (#98):
// a session resumed from its transcript after a restart starts with an empty
// cache and sends the same full request as one resumed without a cache.
func TestCacheResumeFromTranscript(t *testing.T) {
	storeDir := t.TempDir()
	store := transcript.NewStore(storeDir)
	b := fakeckpt.New(textReply)
	cache, err := segment.NewCache(b, segment.CacheOptions{MaxBytes: 1 << 20})
	if err != nil {
		t.Fatal(err)
	}
	s := NewSession(Options{Provider: b, SystemPrompt: []string{"a"}, WorkingDir: t.TempDir(), Transcript: store, Checkpoints: cache.Session("first")})
	for _, in := range []string{"one", "two"} {
		for _, err := range s.Prompt(context.Background(), in) {
			if err != nil {
				t.Fatal(err)
			}
		}
	}
	if c := b.Calls(); !c[1].HadCheckpoint || c[1].Reused == 0 {
		t.Fatalf("no reuse before the restart: %+v", c)
	}
	sid := s.SessionID()
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	if err := cache.Close(); err != nil || b.Live() != 0 {
		t.Fatalf("close %v live %d", err, b.Live())
	}

	// Each resume appends to its transcript, so resume two identical copies.
	data, err := os.ReadFile(store.MainPath(sid))
	if err != nil {
		t.Fatal(err)
	}
	copyDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(copyDir, filepath.Base(store.MainPath(sid))), data, 0o600); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	plain, _ := resumedRequest(t, store, sid, dir, false)
	cached, cb := resumedRequest(t, transcript.NewStore(copyDir), sid, dir, true)
	pj, _ := json.Marshal(plain.Request)
	cj, _ := json.Marshal(cached.Request)
	if string(pj) != string(cj) {
		t.Fatalf("resumed request differs with the cache:\n%s\n%s", pj, cj)
	}
	if cached.HadCheckpoint || len(cached.Request.Messages) < 5 {
		t.Fatalf("resumed call: checkpoint %v, %d messages", cached.HadCheckpoint, len(cached.Request.Messages))
	}
	if cb.Live() != 0 {
		t.Fatalf("live %d", cb.Live())
	}
}
