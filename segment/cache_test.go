package segment

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/internal/fakeckpt"
	"github.com/mkilijanek/Norma/llm"
)

func newTestCache(t *testing.T, p llm.Provider, opts CacheOptions) *Cache {
	t.Helper()
	if opts.MaxBytes == 0 {
		opts.MaxBytes = 1 << 20
	}
	c, err := NewCache(p, opts)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// fullSize is the accounted size of a checkpoint covering all of r.
func fullSize(r llm.CompletionRequest) int64 {
	s := Split(r, Options{})
	return cutSize(s, len(s.Segments)-1)
}

// checkAccounting asserts the cache invariants: bytes never exceed the budget,
// the accounted bytes are the sum of the live entries, and (when this cache
// is the backend's only user) every entry is exactly one live backend handle.
func checkAccounting(t *testing.T, k *Cache, b *fakeckpt.Backend) {
	t.Helper()
	k.mu.Lock()
	var sum int64
	for _, e := range k.entries {
		sum += e.size
		if e.dead {
			t.Errorf("dead entry %s still indexed", e.cp.ID)
		}
	}
	bytes, n := k.bytes, len(k.entries)
	k.mu.Unlock()
	if bytes > k.opts.MaxBytes || bytes != sum || bytes < 0 {
		t.Fatalf("accounted %d bytes, entries sum %d, budget %d", bytes, sum, k.opts.MaxBytes)
	}
	if b != nil && b.Live() != n {
		t.Fatalf("backend has %d live handles, cache %d entries", b.Live(), n)
	}
}

// send makes the model call for req on ctx, as the harness would.
func send(b *fakeckpt.Backend, ctx context.Context, req llm.CompletionRequest) fakeckpt.Call {
	for range b.Stream(ctx, req) {
	}
	calls := b.Calls()
	return calls[len(calls)-1]
}

func TestNewCacheValidates(t *testing.T) {
	b := fakeckpt.New(noEvents)
	for _, o := range []CacheOptions{{}, {MaxBytes: -1}, {MaxBytes: 1, MaxEntries: -1}, {MaxBytes: 1, TTL: -time.Second}} {
		if _, err := NewCache(b, o); err == nil {
			t.Fatalf("accepted %+v", o)
		}
	}
}

// A session keeps several prefixes and restores the longest one the request
// extends; every request goes out unchanged.
func TestCacheReuseAndAccounting(t *testing.T) {
	b := fakeckpt.New(noEvents)
	k := newTestCache(t, b, CacheOptions{Scope: CacheScope{Tenant: "t", Task: "x"}})
	s := k.Session("s1")
	ctx := context.Background()
	r0, r1, r2 := ckReq("a"), ckReq("a", "b"), ckReq("a", "b", "c")

	if restored(s.Prepare(ctx, Split(r0, Options{}))) {
		t.Fatal("restored from an empty cache")
	}
	s.Commit(ctx, r0, Split(r0, Options{}))
	s.Commit(ctx, r0, Split(r0, Options{})) // same prefix: no new create
	if b.Count(fakeckpt.OpCreate) != 1 {
		t.Fatalf("creates = %d", b.Count(fakeckpt.OpCreate))
	}
	got := s.Prepare(ctx, Split(r1, Options{}))
	if c := send(b, got, r1); !c.Matched || c.Reused != len(r0.Messages) {
		t.Fatalf("r1 call: %+v", c)
	}
	s.Commit(ctx, r1, Split(r1, Options{}))
	checkAccounting(t, k, b)
	if st := k.Stats(); st.Entries != 2 || st.Pinned != 1 || st.Bytes != fullSize(r0)+fullSize(r1) || st.Hits != 1 || st.Misses != 1 {
		t.Fatalf("stats %+v", st)
	}
	// A request that diverges after r0 still reuses r0's entry.
	alt := ckReq("a", "z")
	if c := send(b, s.Prepare(ctx, Split(alt, Options{})), alt); !c.Matched || c.Reused != len(r0.Messages) {
		t.Fatalf("diverged call: %+v", c)
	}
	// The longest prefix wins.
	if c := send(b, s.Prepare(ctx, Split(r2, Options{})), r2); c.Reused != len(r1.Messages) {
		t.Fatalf("r2 reused %d, want %d", c.Reused, len(r1.Messages))
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	if st := k.Stats(); st.Entries != 0 || st.Bytes != 0 || b.Live() != 0 {
		t.Fatalf("after close: %+v live %d", st, b.Live())
	}
}

// Eviction is LRU among unpinned entries; pinned entries are never evicted, a
// checkpoint that cannot fit is not created, and the accounted bytes never
// exceed the budget.
func TestCacheEvictionAndBudget(t *testing.T) {
	b := fakeckpt.New(noEvents)
	r := func(id string) llm.CompletionRequest { return ckReq(id) }
	size := fullSize(r("a"))
	var evs []CacheEvent
	k := newTestCache(t, b, CacheOptions{MaxBytes: 2 * size, OnEvent: func(e CacheEvent) { evs = append(evs, e) }})
	ctx := context.Background()
	sa, sb, sc := k.Session("a"), k.Session("b"), k.Session("c")
	var created []CheckpointEvent
	sc.OnEvent = func(e CheckpointEvent) { created = append(created, e) }

	sa.Commit(ctx, r("a"), Split(r("a"), Options{}))
	sb.Commit(ctx, r("b"), Split(r("b"), Options{}))
	checkAccounting(t, k, b)
	// Both entries are pinned by their sessions: c does not fit.
	sc.Commit(ctx, r("c"), Split(r("c"), Options{}))
	checkAccounting(t, k, b)
	if b.Count(fakeckpt.OpCreate) != 2 || len(created) != 1 || !errors.Is(created[0].Err, ErrCacheFull) {
		t.Fatalf("over-budget create: creates %d events %+v", b.Count(fakeckpt.OpCreate), created)
	}
	// a moves on to an unrelated request: its entry is unpinned (still cached).
	if restored(sa.Prepare(ctx, Split(r("z"), Options{}))) {
		t.Fatal("unrelated request restored")
	}
	if st := k.Stats(); st.Entries != 2 || st.Pinned != 1 {
		t.Fatalf("stats %+v", st)
	}
	sc.Commit(ctx, r("c"), Split(r("c"), Options{}))
	checkAccounting(t, k, b)
	if st := k.Stats(); st.Entries != 2 || st.Evicted != 1 || st.Rejected != 1 {
		t.Fatalf("stats %+v", st)
	}
	if len(evs) != 1 || evs[0].Reason != ReasonEvicted || evs[0].Session != "a" || evs[0].Err != nil {
		t.Fatalf("events %+v", evs)
	}
	// A checkpoint larger than the whole budget is never created.
	big := ckReq("a", "b", "c", "d")
	sb.Commit(ctx, big, Split(big, Options{}))
	if b.Count(fakeckpt.OpCreate) != 3 {
		t.Fatalf("creates = %d", b.Count(fakeckpt.OpCreate))
	}
	for _, s := range []*Checkpoints{sa, sb, sc} {
		if err := s.Close(); err != nil {
			t.Fatal(err)
		}
	}
	checkAccounting(t, k, b)
	if b.Live() != 0 {
		t.Fatalf("live %d", b.Live())
	}
}

func TestCacheMaxEntriesEvictsLRU(t *testing.T) {
	b := fakeckpt.New(noEvents)
	k := newTestCache(t, b, CacheOptions{MaxEntries: 2})
	s := k.Session("s")
	ctx := context.Background()
	reqs := []llm.CompletionRequest{ckReq("a"), ckReq("a", "b"), ckReq("a", "b", "c")}
	for _, r := range reqs {
		s.Commit(ctx, r, Split(r, Options{}))
		checkAccounting(t, k, b)
	}
	if st := k.Stats(); st.Entries != 2 || st.Evicted != 1 {
		t.Fatalf("stats %+v", st)
	}
	// The oldest prefix (reqs[0]) was evicted: a request diverging right
	// after it finds nothing.
	alt := ckReq("a", "z")
	if restored(s.Prepare(ctx, Split(alt, Options{}))) {
		t.Fatal("evicted entry restored")
	}
	s.Close()
}

func TestCacheTTL(t *testing.T) {
	b := fakeckpt.New(noEvents)
	now := time.Unix(1000, 0)
	k := newTestCache(t, b, CacheOptions{TTL: time.Minute, Now: func() time.Time { return now }})
	s := k.Session("s")
	ctx := context.Background()
	r0, r1 := ckReq("a"), ckReq("a", "b")
	s.Commit(ctx, r0, Split(r0, Options{}))
	s.Commit(ctx, r1, Split(r1, Options{})) // r0 is now unpinned
	now = now.Add(time.Minute)
	k.Sweep(ctx)
	if st := k.Stats(); st.Entries != 2 {
		t.Fatalf("expired too early: %+v", st)
	}
	now = now.Add(time.Second)
	k.Sweep(ctx)
	checkAccounting(t, k, b)
	// Only the unpinned entry expires; the session's current one stays.
	if st := k.Stats(); st.Entries != 1 || st.Expired != 1 || st.Pinned != 1 {
		t.Fatalf("stats %+v", st)
	}
	if !restored(s.Prepare(ctx, Split(ckReq("a", "b", "c"), Options{}))) {
		t.Fatal("pinned entry not restored")
	}
	s.Close()
	if b.Live() != 0 {
		t.Fatalf("live %d", b.Live())
	}
}

// Sessions, tenants and tasks never restore each other's entries; a policy
// revision or model identity change releases everything cached before it.
func TestCacheIsolationAndInvalidation(t *testing.T) {
	ctx := context.Background()
	r0, r1 := ckReq("a"), ckReq("a", "b")
	s0, s1 := Split(r0, Options{}), Split(r1, Options{})

	t.Run("sessions", func(t *testing.T) {
		b := fakeckpt.New(noEvents)
		k := newTestCache(t, b, CacheOptions{Scope: CacheScope{Tenant: "t", Task: "x"}})
		a, other := k.Session("a"), k.Session("b")
		a.Commit(ctx, r0, s0)
		if restored(other.Prepare(ctx, s1)) {
			t.Fatal("session b restored session a's entry")
		}
		a.Close()
		other.Close()
	})
	t.Run("tenants and tasks", func(t *testing.T) {
		b := fakeckpt.New(noEvents)
		mine := newTestCache(t, b, CacheOptions{Scope: CacheScope{Tenant: "t1", Task: "x"}, ShareStatic: true})
		m := mine.Session("s")
		m.Commit(ctx, r0, s0)
		for _, sc := range []CacheScope{{Tenant: "t2", Task: "x"}, {Tenant: "t1", Task: "y"}} {
			k := newTestCache(t, b, CacheOptions{Scope: sc, ShareStatic: true})
			o := k.Session("s") // same session id, other scope
			if restored(o.Prepare(ctx, s1)) {
				t.Fatalf("scope %+v restored another scope's entry", sc)
			}
			o.Close()
			k.Close()
		}
		m.Close()
		mine.Close()
		if b.Live() != 0 {
			t.Fatalf("live %d", b.Live())
		}
	})
	t.Run("policy revision", func(t *testing.T) {
		b := fakeckpt.New(noEvents)
		k := newTestCache(t, b, CacheOptions{Scope: CacheScope{Policy: "p1"}})
		a := k.Session("a")
		a.Commit(ctx, r0, s0)
		k.SetPolicy(ctx, "p1") // unchanged: nothing happens
		if b.Live() != 1 {
			t.Fatal("same revision invalidated")
		}
		k.SetPolicy(ctx, "p2")
		checkAccounting(t, k, b)
		if st := k.Stats(); b.Live() != 0 || st.Entries != 0 || st.Invalidated != 1 {
			t.Fatalf("policy change kept entries: %+v live %d", st, b.Live())
		}
		if c := send(b, a.Prepare(ctx, s1), r1); c.HadCheckpoint {
			t.Fatal("restored across a policy change")
		}
		a.Commit(ctx, r1, s1) // caching resumes under the new revision
		if b.Live() != 1 || !restored(a.Prepare(ctx, Split(ckReq("a", "b", "c"), Options{}))) {
			t.Fatal("no reuse under the new revision")
		}
		a.Close()
	})
	t.Run("model identity", func(t *testing.T) {
		b := fakeckpt.New(noEvents)
		k := newTestCache(t, b, CacheOptions{})
		a := k.Session("a")
		a.Commit(ctx, r0, s0)
		swapped := fakeckpt.Identity
		swapped.Tokenizer = "other-tok"
		b.SetIdentity(swapped)
		if restored(a.Prepare(ctx, s1)) {
			t.Fatal("restored across a model identity change")
		}
		checkAccounting(t, k, b)
		if b.Live() != 0 {
			t.Fatalf("live %d after identity change", b.Live())
		}
		a.Close()
	})
}

// Fork shares the parent's entry by reference count (no backend copy): the
// branch restores it, and it is released only when both have let go.
func TestCacheForkSharesByRefcount(t *testing.T) {
	b := fakeckpt.New(noEvents)
	k := newTestCache(t, b, CacheOptions{})
	ctx := context.Background()
	parent := k.Session("p")
	r0, r1 := ckReq("a"), ckReq("a", "b")
	parent.Commit(ctx, r0, Split(r0, Options{}))
	h, _ := parent.Held()

	child, err := parent.Fork(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if b.Count(fakeckpt.OpFork) != 0 || b.Live() != 1 {
		t.Fatalf("fork copied on the backend: forks %d live %d", b.Count(fakeckpt.OpFork), b.Live())
	}
	if ch, ok := child.Held(); !ok || ch != h {
		t.Fatalf("branch holds %+v", ch)
	}
	if err := parent.Close(); err != nil {
		t.Fatal(err)
	}
	if b.Live() != 1 {
		t.Fatal("shared entry released while the branch holds it")
	}
	if c := send(b, child.Prepare(ctx, Split(r1, Options{})), r1); !c.Matched || c.Checkpoint.ID != h.ID {
		t.Fatalf("branch did not reuse the parent's entry: %+v", c)
	}
	// The branch diverges: it creates its own entry, the shared one is let go.
	child.Commit(ctx, r1, Split(r1, Options{}))
	checkAccounting(t, k, b)
	if b.Live() != 1 {
		t.Fatalf("live %d, want only the branch's own entry", b.Live())
	}
	// Another session never sees the branch's entries.
	other := k.Session("o")
	if restored(other.Prepare(ctx, Split(ckReq("a", "b", "c"), Options{}))) {
		t.Fatal("unrelated session restored the branch's entry")
	}
	other.Close()
	child.Close()
	if b.Live() != 0 {
		t.Fatalf("live %d", b.Live())
	}
	if _, err := child.Fork(ctx); !errors.Is(err, llm.ErrCheckpointStale) {
		t.Fatalf("fork of a closed driver: %v", err)
	}
}

// With ShareStatic, a sibling session with the identical system and tools
// restores the static prefix on its first request; without it, it does not.
func TestCacheShareStatic(t *testing.T) {
	ctx := context.Background()
	for _, share := range []bool{false, true} {
		b := fakeckpt.New(noEvents)
		k := newTestCache(t, b, CacheOptions{ShareStatic: share})
		a, sib := k.Session("a"), k.Session("b")
		ra := ckReq("a")
		a.Commit(ctx, ra, Split(ra, Options{}))
		if want := map[bool]int{false: 1, true: 2}[share]; b.Count(fakeckpt.OpCreate) != want {
			t.Fatalf("share=%v creates %d", share, b.Count(fakeckpt.OpCreate))
		}
		rb := ckReq("b")
		c := send(b, sib.Prepare(ctx, Split(rb, Options{})), rb)
		if c.Matched != share || c.Reused != 0 {
			t.Fatalf("share=%v sibling call %+v", share, c)
		}
		// A different system prompt never matches the shared prefix.
		other := ckReq("b")
		other.System = []string{"different"}
		if restored(sib.Prepare(ctx, Split(other, Options{}))) {
			t.Fatal("static prefix restored for a different system prompt")
		}
		a.Close()
		sib.Close()
		checkAccounting(t, k, b)
		if err := k.Close(); err != nil || b.Live() != 0 {
			t.Fatalf("close %v live %d", err, b.Live())
		}
	}
}

// A handle the backend no longer serves is invalidated and the request goes
// out in full, without a retry.
func TestCacheStaleRestore(t *testing.T) {
	b := fakeckpt.New(noEvents)
	k := newTestCache(t, b, CacheOptions{})
	ctx := context.Background()
	s := k.Session("s")
	r0, r1 := ckReq("a"), ckReq("a", "b")
	s.Commit(ctx, r0, Split(r0, Options{}))
	b.Evict()
	var ops []CheckpointEvent
	s.OnEvent = func(e CheckpointEvent) { ops = append(ops, e) }
	if c := send(b, s.Prepare(ctx, Split(r1, Options{})), r1); c.HadCheckpoint {
		t.Fatal("stale checkpoint attached")
	}
	if len(ops) != 1 || !errors.Is(ops[0].Err, llm.ErrCheckpointStale) || b.Count(fakeckpt.OpRestore) != 1 {
		t.Fatalf("events %+v restores %d", ops, b.Count(fakeckpt.OpRestore))
	}
	if st := k.Stats(); st.Entries != 0 || st.Invalidated != 1 {
		t.Fatalf("stats %+v", st)
	}
	s.Commit(ctx, r1, Split(r1, Options{}))
	checkAccounting(t, k, b)
	s.Close()
}

// A restore cancelled with the turn attaches nothing but keeps the entry
// (cancellation is not staleness); a create under a cancelled context admits
// nothing.
func TestCacheCancelled(t *testing.T) {
	b := fakeckpt.New(noEvents)
	k := newTestCache(t, b, CacheOptions{})
	s := k.Session("s")
	r0, r1 := ckReq("a"), ckReq("a", "b")
	s.Commit(context.Background(), r0, Split(r0, Options{}))

	ctx, cancel := context.WithCancel(context.Background())
	b.Block(fakeckpt.OpRestore, true)
	b.Blocked = make(chan fakeckpt.Op, 1)
	go func() { <-b.Blocked; cancel() }()
	if restored(s.Prepare(ctx, Split(r1, Options{}))) {
		t.Fatal("cancelled restore attached a checkpoint")
	}
	checkAccounting(t, k, b)
	if st := k.Stats(); st.Entries != 1 || b.Live() != 1 {
		t.Fatalf("stats %+v live %d", st, b.Live())
	}
	s.Commit(ctx, r1, Split(r1, Options{}))
	if st := k.Stats(); st.Entries != 1 || st.Created != 1 {
		t.Fatalf("cancelled create admitted: %+v", st)
	}
	b.Block(fakeckpt.OpRestore, false)
	if !restored(s.Prepare(context.Background(), Split(r1, Options{}))) {
		t.Fatal("entry lost after a cancelled restore")
	}
	s.Close()
	if b.Live() != 0 {
		t.Fatalf("live %d", b.Live())
	}
}

// Closing the cache revokes it: every handle is released, even held ones, and
// every driver becomes inert.
func TestCacheCloseRevokes(t *testing.T) {
	b := fakeckpt.New(noEvents)
	k := newTestCache(t, b, CacheOptions{ShareStatic: true})
	ctx := context.Background()
	s := k.Session("s")
	r0, r1 := ckReq("a"), ckReq("a", "b")
	s.Commit(ctx, r0, Split(r0, Options{}))
	child, _ := s.Fork(ctx)
	if err := k.Close(); err != nil {
		t.Fatal(err)
	}
	if b.Live() != 0 {
		t.Fatalf("live %d after revoke", b.Live())
	}
	if restored(s.Prepare(ctx, Split(r1, Options{}))) || restored(child.Prepare(ctx, Split(r1, Options{}))) {
		t.Fatal("revoked cache restored")
	}
	s.Commit(ctx, r1, Split(r1, Options{}))
	late := k.Session("late")
	late.Commit(ctx, r1, Split(r1, Options{}))
	if b.Count(fakeckpt.OpCreate) != 2 || b.Live() != 0 {
		t.Fatalf("revoked cache created: creates %d live %d", b.Count(fakeckpt.OpCreate), b.Live())
	}
	for _, d := range []*Checkpoints{s, child, late} {
		if err := d.Close(); err != nil {
			t.Fatal(err)
		}
	}
	if err := k.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Fork(ctx); err == nil {
		t.Fatal("fork after revoke")
	}
}

func TestCacheUnsupportedAndMislabelled(t *testing.T) {
	ctx := context.Background()
	r := ckReq("a")
	sp := Split(r, Options{})

	k := newTestCache(t, plainProvider{}, CacheOptions{})
	var evs []CheckpointEvent
	s := k.Session("s")
	s.OnEvent = func(e CheckpointEvent) { evs = append(evs, e) }
	s.Commit(ctx, r, sp)
	if restored(s.Prepare(ctx, sp)) || len(evs) != 1 || !errors.Is(evs[0].Err, llm.ErrCheckpointUnsupported) {
		t.Fatalf("unsupported: %+v", evs)
	}
	if _, err := s.Fork(ctx); !errors.Is(err, llm.ErrCheckpointUnsupported) {
		t.Fatalf("fork: %v", err)
	}
	if s.Close() != nil || k.Close() != nil {
		t.Fatal("close")
	}

	b := fakeckpt.New(noEvents)
	k = newTestCache(t, mislabelling{b}, CacheOptions{})
	m := k.Session("m")
	m.Commit(ctx, r, sp)
	if _, ok := m.Held(); ok || b.Live() != 0 || k.Stats().Entries != 0 {
		t.Fatalf("mislabelled handle kept, live %d", b.Live())
	}

	b = fakeckpt.New(noEvents)
	b.SetIdentity(llm.ModelIdentity{Adapter: "fake"})
	k = newTestCache(t, b, CacheOptions{})
	u := k.Session("u")
	u.Commit(ctx, r, sp)
	if b.Count(fakeckpt.OpCreate) != 0 {
		t.Fatal("checkpoint created under an unknown identity")
	}
}

// Many sessions and branches share one cache and one backend concurrently
// under a tight budget. Run with -race. The budget holds at every step and
// nothing is left live at the end.
func TestCacheConcurrent(t *testing.T) {
	b := fakeckpt.New(noEvents)
	k := newTestCache(t, b, CacheOptions{MaxBytes: 3 * fullSize(ckReq("a", "b")), MaxEntries: 5, ShareStatic: true})
	ctx := context.Background()
	var wg sync.WaitGroup
	errs := make(chan error, 64)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			s := k.Session(fmt.Sprint("s", g))
			ids := []string{fmt.Sprint("g", g)}
			for i := 0; i < 6; i++ {
				ids = append(ids, fmt.Sprint(i))
				r := ckReq(ids...)
				sp := Split(r, Options{})
				send(b, s.Prepare(ctx, sp), r)
				s.Commit(ctx, r, sp)
				if i == 2 {
					br, err := s.Fork(ctx)
					if err != nil {
						errs <- err
						return
					}
					rb := ckReq(append(append([]string(nil), ids...), "branch")...)
					send(b, br.Prepare(ctx, Split(rb, Options{})), rb)
					br.Commit(ctx, rb, Split(rb, Options{}))
					if err := br.Close(); err != nil {
						errs <- err
					}
				}
				if st := k.Stats(); st.Bytes > k.opts.MaxBytes || st.Entries > 5 {
					errs <- fmt.Errorf("over budget: %+v", st)
				}
			}
			if err := s.Close(); err != nil {
				errs <- err
			}
		}(g)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
	checkAccounting(t, k, b)
	if st := k.Stats(); st.Hits == 0 || st.Evicted+st.Rejected == 0 {
		t.Fatalf("the run exercised neither reuse nor the budget: %+v", st)
	}
	if err := k.Close(); err != nil {
		t.Fatal(err)
	}
	if st := k.Stats(); b.Live() != 0 || st.Entries != 0 || st.Bytes != 0 {
		t.Fatalf("leaked: live %d stats %+v", b.Live(), st)
	}
}

// TailEvery spaces out full-prefix checkpoints: between them a growing
// session restores the longest older prefix it holds, and every request goes
// out unchanged.
func TestCacheTailEvery(t *testing.T) {
	ctx := context.Background()
	ids := []string{"a", "b", "c", "d", "e", "f"}
	for _, tc := range []struct {
		every   int
		share   bool
		creates int
		reused  []int // Reused per turn from the 2nd (-1 = nothing restored)
	}{
		{every: 0, creates: 7, reused: []int{1, 3, 5, 7, 9, 11}},
		{every: 1, creates: 7, reused: []int{1, 3, 5, 7, 9, 11}},
		{every: 3, creates: 3, reused: []int{1, 1, 1, 7, 7, 7}},
		{every: -1, creates: 0, reused: []int{-1, -1, -1, -1, -1, -1}},
		{every: -1, share: true, creates: 1, reused: []int{0, 0, 0, 0, 0, 0}},
	} {
		t.Run(fmt.Sprintf("every=%d,share=%v", tc.every, tc.share), func(t *testing.T) {
			b := fakeckpt.New(noEvents)
			k := newTestCache(t, b, CacheOptions{TailEvery: tc.every, ShareStatic: tc.share})
			s := k.Session("s")
			for turn := 0; turn <= len(ids); turn++ {
				r := ckReq(ids[:turn]...)
				seg := Split(r, Options{})
				pctx := s.Prepare(ctx, seg)
				c := send(b, pctx, r)
				if turn > 0 {
					want := tc.reused[turn-1]
					if got := c.Reused; (want < 0) != !restored(pctx) || want >= 0 && (!c.Matched || got != want) {
						t.Errorf("turn %d: restored=%v matched=%v reused=%d, want reused %d", turn, restored(pctx), c.Matched, got, want)
					}
				}
				if len(c.Request.Messages) != len(r.Messages) {
					t.Fatalf("turn %d: request changed", turn)
				}
				s.Commit(ctx, r, seg)
			}
			if n := b.Count(fakeckpt.OpCreate); n != tc.creates {
				t.Errorf("creates = %d, want %d", n, tc.creates)
			}
			s.Close()
			checkAccounting(t, k, b)
			if err := k.Close(); err != nil || b.Live() != 0 {
				t.Fatalf("close %v live %d", err, b.Live())
			}
		})
	}
}

func TestTailDue(t *testing.T) {
	for _, tc := range []struct {
		every int
		due   string // commits 1..7
	}{{0, "yyyyyyy"}, {1, "yyyyyyy"}, {2, "ynynyny"}, {3, "ynnynny"}, {-1, "nnnnnnn"}} {
		got := ""
		for n := 1; n <= 7; n++ {
			got += map[bool]string{true: "y", false: "n"}[tailDue(tc.every, n)]
		}
		if got != tc.due {
			t.Errorf("every=%d: %s, want %s", tc.every, got, tc.due)
		}
	}
}
