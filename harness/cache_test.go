package harness

import (
	"testing"

	"github.com/mkilijanek/Norma/internal/fakeckpt"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/segment"
)

// TestCacheKeepsRequestsAndTools runs the NCE-001 baseline session through a
// cache-backed driver (NCE-004) on the real default path: requests are
// byte-identical to the run without the cache, every tool runs exactly as
// often, later turns reuse earlier ones, and closing the session and cache
// leaves nothing live. A restart (a fresh cache over a backend that lost its
// state) degrades to full requests without retries.
func TestCacheKeepsRequestsAndTools(t *testing.T) {
	for _, nonStreaming := range []bool{false, true} {
		offB := fakeckpt.New(nceScriptFn)
		off := runCheckpointed(t, offB, offB, nil, nonStreaming)

		// The same backend serves the session again after the restart, so its
		// script restarts every len(nceScript) calls.
		b := fakeckpt.New(func(n int, r llm.CompletionRequest) []llm.StreamEvent { return nceScriptFn(n%len(nceScript), r) })
		cache, err := segment.NewCache(b, segment.CacheOptions{Scope: segment.CacheScope{Tenant: "t", Task: "x", Policy: "p1"}, MaxBytes: 1 << 20, ShareStatic: true})
		if err != nil {
			t.Fatal(err)
		}
		on := runCheckpointed(t, b, b, cache.Session("s1"), nonStreaming)
		if on.closeErr != nil {
			t.Fatal(on.closeErr)
		}
		if !equalStrings(on.reqs, off.reqs) {
			t.Fatalf("nonStreaming=%v: requests changed by the cache", nonStreaming)
		}
		if on.counts.runs.Load() != off.counts.runs.Load() || on.counts.perms.Load() != off.counts.perms.Load() {
			t.Fatalf("tool runs %d/%d perms %d/%d", on.counts.runs.Load(), off.counts.runs.Load(), on.counts.perms.Load(), off.counts.perms.Load())
		}
		if on.calls[0].HadCheckpoint || on.calls[1].Reused == 0 || on.calls[2].Reused <= on.calls[1].Reused {
			t.Fatalf("reuse: %+v", on.calls)
		}
		// Only the shared static prefix outlives the closed session.
		if st := cache.Stats(); st.Entries != 1 || st.Pinned != 0 || on.live != 1 || st.Hits != 2 {
			t.Fatalf("after session close: %+v live %d", st, on.live)
		}

		// Restart: the backend lost every handle and a new cache starts empty;
		// the resumed session sends the same full requests and re-runs nothing.
		b.Evict()
		restarted, _ := segment.NewCache(b, segment.CacheOptions{Scope: segment.CacheScope{Tenant: "t", Task: "x", Policy: "p1"}, MaxBytes: 1 << 20})
		before := len(b.Calls())
		again := runCheckpointed(t, b, b, restarted.Session("s1"), nonStreaming)
		if !equalStrings(again.reqs[before:], off.reqs) || again.calls[before].HadCheckpoint {
			t.Fatal("restart changed requests or reused a lost handle")
		}
		if again.counts.runs.Load() != off.counts.runs.Load() {
			t.Fatalf("restart re-ran tools: %d", again.counts.runs.Load())
		}
		if err := cache.Close(); err != nil {
			t.Fatal(err)
		}
		if err := restarted.Close(); err != nil || b.Live() != 0 {
			t.Fatalf("close %v live %d", err, b.Live())
		}
	}
}
