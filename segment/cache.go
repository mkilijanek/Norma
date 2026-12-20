package segment

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"sync"
	"time"

	"github.com/mkilijanek/Norma/llm"
)

// Bounded context cache (NCE-004, docs/adr/0001-context-engine-contract.md
// section 2).
//
// A Cache keeps several backend checkpoints (llm.Checkpointer handles) for
// one top-level session and its branches, under a byte budget, an entry cap
// and an idle TTL, and lets a branch of a session (Checkpoints.Fork, for example a
// sub-agent) share the parent's checkpoint by reference count instead of
// copying it. It only ever holds opaque backend handles keyed by exact
// prefixes: never a request, a model response, a tool result, a permission
// decision or a hook outcome. Every request still goes out complete and
// byte-identical; losing an entry costs latency, never correctness.
//
// It is in memory only and never persisted. It is opt-in: nothing in the
// harness creates one.

// CacheScope binds every entry of a Cache. Entries are keyed by the scope, the
// session, the provider's complete llm.ModelIdentity (adapter, model,
// revision, tokenizer, template) and the exact segment prefix, so nothing is
// reused across tenants, tasks, policy revisions or model identities. Empty
// strings are valid values.
type CacheScope struct {
	// Tenant identifies the tenant the task runs for.
	Tenant string
	// Task identifies the task the session belongs to. A session and its
	// branches (forks, sub-agents) may share entries as described on
	// Checkpoints.Fork and CacheOptions.ShareStatic; nothing is shared across
	// Caches, so different sessions and tasks never share.
	Task string
	// Policy is the host's policy/schema revision at construction time.
	// Cache.SetPolicy changes it and releases every entry keyed under the
	// old one.
	Policy string
}

// CacheOptions configures NewCache.
type CacheOptions struct {
	Scope CacheScope
	// MaxBytes is the byte budget and must be > 0. The size of an entry is a
	// local estimate (ADR 0001 section 3): the serialized length of the request
	// prefix it covers (the sum of Segment.Bytes up to its cut), not the
	// backend's real memory use. The accounted total never exceeds MaxBytes:
	// a checkpoint that does not fit even after evicting every unpinned entry
	// is not created (or is released at once).
	MaxBytes int64
	// MaxEntries caps the number of entries; 0 means no cap beyond MaxBytes.
	MaxEntries int
	// TTL, when > 0, expires an entry that no session is currently holding
	// once it has been idle (neither created nor restored) for longer than
	// TTL. A held (pinned) entry is bounded by MaxBytes and released when its
	// last holder closes.
	TTL time.Duration
	// ShareStatic additionally checkpoints the static prefix of a request
	// (header, tools and system, no messages) under a key shared by every
	// branch of this Cache (the key has no session; tenant, task, policy,
	// identity and the exact prefix still bind it), so a sibling sub-agent
	// that sends the identical system prompt and tool schemas restores it on
	// its first request. Off by default: then branches share nothing except
	// through Fork.
	ShareStatic bool
	// TailEvery spaces out the checkpoints of a session's full request
	// prefix (through its last segment), which a backend may make expensive:
	// llama-server prefills and writes a slot file for each one. With N > 1,
	// Commit creates one only on a session's 1st, (N+1)th, (2N+1)th, ...
	// commit; between those the session keeps restoring the longest older
	// prefix it holds, and the backend prefills only the rest. A negative
	// value never creates them, so only the ShareStatic static prefix (if
	// set) is checkpointed. 0 and 1 create one on every commit. A prefix
	// that is already cached is reused on any commit; a fork counts its own
	// commits from zero.
	TailEvery int
	// Now is the clock used for TTL; nil means time.Now.
	Now func() time.Time
	// OnEvent, when non-nil, receives every release of a cached handle (with
	// its reason). It is called without the cache's lock held but, from a
	// driver's Prepare, Commit, Fork or Close, with that driver's lock held,
	// possibly concurrently from several branches: it must not call back into
	// the driver and must not block for long.
	OnEvent func(CacheEvent)
}

// Release reasons reported in CacheEvent.Reason.
const (
	ReasonEvicted     = "evicted"     // LRU eviction to stay within MaxBytes / MaxEntries
	ReasonExpired     = "expired"     // idle longer than TTL
	ReasonInvalidated = "invalidated" // policy revision or model identity changed
	ReasonStale       = "stale"       // the backend refused to restore it
	ReasonClosed      = "closed"      // its session or the cache was closed
	ReasonRejected    = "rejected"    // created but over budget, or a duplicate
)

// CacheEvent reports the release of one cached handle. Like CheckpointEvent it
// carries the handle only, never request content.
type CacheEvent struct {
	Session    string
	Checkpoint llm.Checkpoint
	Reason     string
	// Err is the backend's ReleaseCheckpoint error, if any.
	Err error
}

// CacheStats is a snapshot of a Cache's accounting.
type CacheStats struct {
	Entries int   // live entries
	Pinned  int   // entries held by at least one session
	Bytes   int64 // accounted bytes of live entries (never above MaxBytes)

	Hits   int64 // requests that restored a cached checkpoint
	Misses int64 // requests that went out without one

	Created     int64 // entries admitted
	Evicted     int64
	Expired     int64
	Invalidated int64 // policy/identity changes and stale restores
	Rejected    int64 // checkpoints not admitted (over budget or duplicate)
	Released    int64 // backend releases issued, for any reason
}

// ErrCacheFull reports that a checkpoint was not created because it cannot fit
// in the cache's budget next to the entries sessions are holding.
var ErrCacheFull = errors.New("segment: context cache budget exhausted")

// Cache is a bounded, session-scoped store of backend checkpoints (NCE-004).
// Hold one Cache per top-level session (ADR 0001 section 1): create it with
// NewCache, get the session's driver with Session, pass that driver as
// harness.QueryInput.Checkpoints (or agentcore.Options.Checkpoints), and let
// its branches (Checkpoints.Fork, subagent.Config.Checkpoints) become further
// sessions of the same Cache. Close the Cache when the session ends or its
// authorization is revoked. A Cache is safe for concurrent use; backend calls
// are never made while its lock is held.
type Cache struct {
	p    llm.Provider
	ck   llm.Checkpointer // nil when p does not implement it
	opts CacheOptions

	mu       sync.Mutex
	policy   string
	entries  map[cacheKey]*cacheEntry
	sessions map[string]int // open drivers per session id
	bytes    int64
	seq      uint64
	forks    uint64
	closed   bool
	stats    CacheStats
}

type cacheKey struct {
	tenant, task, policy string
	session              string // "" for a ShareStatic entry
	identity             string // llm.ModelIdentity.Key()
	messages             int
	prefix               string
}

type cacheEntry struct {
	key    cacheKey
	cp     llm.Checkpoint
	size   int64
	refs   int    // drivers holding it
	used   uint64 // LRU sequence of the last create/restore
	at     time.Time
	dead   bool // removed from the cache; its handle is released
	orphan bool // its session closed while held; release at refs 0
}

// NewCache returns an empty cache for provider p. When p does not implement
// llm.Checkpointer the cache's drivers report ErrCheckpointUnsupported and
// requests go out exactly as without them.
func NewCache(p llm.Provider, opts CacheOptions) (*Cache, error) {
	if opts.MaxBytes <= 0 {
		return nil, errors.New("segment: CacheOptions.MaxBytes must be > 0")
	}
	if opts.MaxEntries < 0 || opts.TTL < 0 {
		return nil, errors.New("segment: CacheOptions.MaxEntries and TTL must not be negative")
	}
	if opts.Now == nil {
		opts.Now = time.Now
	}
	c, _ := llm.CheckpointerOf(p)
	return &Cache{
		p: p, ck: c, opts: opts,
		policy:   opts.Scope.Policy,
		entries:  map[cacheKey]*cacheEntry{},
		sessions: map[string]int{},
	}, nil
}

// Session returns a new checkpoint driver for session id backed by the cache.
// Its entries are keyed by id; other sessions of the cache cannot restore them
// (a branch created by its Fork shares only the held entry, and ShareStatic
// entries have no session). Close the driver when
// the session ends: its unheld entries are released then, and entries still
// shared with a branch are released when the branch closes. Use one driver per
// session id.
func (c *Cache) Session(id string) *Checkpoints {
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.closed {
		c.sessions[id]++
	}
	return &Checkpoints{p: c.p, cp: c.ck, cache: c, session: id}
}

// Stats returns a snapshot of the cache's accounting.
func (c *Cache) Stats() CacheStats {
	c.mu.Lock()
	defer c.mu.Unlock()
	s := c.stats
	s.Entries, s.Bytes = len(c.entries), c.bytes
	for _, e := range c.entries {
		if e.refs > 0 {
			s.Pinned++
		}
	}
	return s
}

// SetPolicy records a new policy/schema revision. Every entry keyed under the
// previous revision, held or not, is released: nothing cached under one
// revision is ever restored under another.
func (c *Cache) SetPolicy(ctx context.Context, revision string) {
	c.mu.Lock()
	if c.closed || revision == c.policy {
		c.mu.Unlock()
		return
	}
	c.policy = revision
	var rel []release
	for _, e := range c.entries {
		rel = c.remove(rel, e, ReasonInvalidated)
	}
	c.mu.Unlock()
	c.release(ctx, rel)
}

// Sweep releases the entries that have expired (TTL) or that belong to a model
// identity other than the provider's current one. The cache also sweeps on
// every Prepare and Commit; call Sweep to reclaim memory without traffic.
func (c *Cache) Sweep(ctx context.Context) {
	id := llm.IdentityOf(c.p).Key()
	c.mu.Lock()
	rel := c.sweep(nil, id)
	c.mu.Unlock()
	c.release(ctx, rel)
}

// Close revokes the cache: every entry is released, whether or not a session
// holds it, and every driver of the cache becomes inert (requests go out in
// full). It returns the first release error other than ErrCheckpointStale. It
// is idempotent.
func (c *Cache) Close() error {
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return nil
	}
	c.closed = true
	var rel []release
	for _, e := range c.entries {
		rel = c.remove(rel, e, ReasonClosed)
	}
	c.mu.Unlock()
	return c.release(context.Background(), rel)
}

type release struct {
	e      *cacheEntry
	reason string
}

// remove takes e out of the cache and queues its release. c.mu held.
func (c *Cache) remove(rel []release, e *cacheEntry, reason string) []release {
	if e.dead {
		return rel
	}
	e.dead = true
	delete(c.entries, e.key)
	c.bytes -= e.size
	switch reason {
	case ReasonEvicted:
		c.stats.Evicted++
	case ReasonExpired:
		c.stats.Expired++
	case ReasonInvalidated, ReasonStale:
		c.stats.Invalidated++
	}
	return append(rel, release{e, reason})
}

// release frees queued handles on the backend, outside c.mu and not cancelled
// by ctx, and reports them. It returns the first non-stale error.
func (c *Cache) release(ctx context.Context, rel []release) error {
	var first error
	for _, r := range rel {
		err := c.ck.ReleaseCheckpoint(context.WithoutCancel(ctx), r.e.cp)
		c.mu.Lock()
		c.stats.Released++
		c.mu.Unlock()
		if c.opts.OnEvent != nil {
			c.opts.OnEvent(CacheEvent{Session: r.e.key.session, Checkpoint: r.e.cp, Reason: r.reason, Err: err})
		}
		if err != nil && first == nil && !errors.Is(err, llm.ErrCheckpointStale) {
			first = err
		}
	}
	return first
}

// sweep removes expired unpinned entries and entries under another identity.
// c.mu held.
func (c *Cache) sweep(rel []release, identity string) []release {
	now := c.opts.Now()
	for _, e := range c.entries {
		switch {
		case e.key.identity != identity:
			rel = c.remove(rel, e, ReasonInvalidated)
		case c.opts.TTL > 0 && e.refs == 0 && now.Sub(e.at) > c.opts.TTL:
			rel = c.remove(rel, e, ReasonExpired)
		}
	}
	return rel
}

func (c *Cache) touch(e *cacheEntry) {
	c.seq++
	e.used, e.at = c.seq, c.opts.Now()
}

// unpin drops one holder of e. c.mu held.
func (c *Cache) unpin(rel []release, e *cacheEntry) []release {
	if e == nil {
		return rel
	}
	e.refs--
	if e.refs <= 0 && e.orphan {
		rel = c.remove(rel, e, ReasonClosed)
	}
	return rel
}

func (c *Cache) key(session, identity string, messages int, prefix string) cacheKey {
	return cacheKey{
		tenant: c.opts.Scope.Tenant, task: c.opts.Scope.Task, policy: c.policy,
		session: session, identity: identity, messages: messages, prefix: prefix,
	}
}

// fits reports whether size more bytes can be admitted after evicting
// unpinned entries, counting except as unpinned. c.mu held.
func (c *Cache) fits(size int64, except *cacheEntry) bool {
	pinned, n := int64(0), 0
	for _, e := range c.entries {
		if e.refs > 0 && e != except {
			pinned += e.size
			n++
		}
	}
	if c.opts.MaxEntries > 0 && n+1 > c.opts.MaxEntries {
		return false
	}
	return pinned+size <= c.opts.MaxBytes
}

// makeRoom evicts least recently used unpinned entries until size more bytes
// and one more entry fit. c.mu held; the caller checked fits.
func (c *Cache) makeRoom(rel []release, size int64) []release {
	for c.bytes+size > c.opts.MaxBytes || (c.opts.MaxEntries > 0 && len(c.entries)+1 > c.opts.MaxEntries) {
		var lru *cacheEntry
		for _, e := range c.entries {
			if e.refs == 0 && (lru == nil || e.used < lru.used) {
				lru = e
			}
		}
		if lru == nil {
			return rel
		}
		rel = c.remove(rel, lru, ReasonEvicted)
	}
	return rel
}

// admit inserts a freshly created handle for k (pinned when pin is set) unless
// it no longer fits or k is already present. It returns the entry now serving
// k (nil if rejected) and whether cp itself was admitted. c.mu held.
func (c *Cache) admit(rel []release, k cacheKey, cp llm.Checkpoint, size int64, pin bool, except *cacheEntry) (*cacheEntry, bool, []release) {
	if e, ok := c.entries[k]; ok {
		c.stats.Rejected++
		if pin {
			e.refs++
		}
		c.touch(e)
		return e, false, rel
	}
	if c.closed || !c.fits(size, except) {
		c.stats.Rejected++
		return nil, false, rel
	}
	if except != nil {
		except.refs-- // let the caller's previous entry be evicted if needed
	}
	rel = c.makeRoom(rel, size)
	if except != nil {
		except.refs++
	}
	e := &cacheEntry{key: k, cp: cp, size: size}
	if pin {
		e.refs = 1
	}
	c.touch(e)
	c.entries[k] = e
	c.bytes += size
	c.stats.Created++
	return e, true, rel
}

// cutSize returns the accounted size of the prefix through segment i.
func cutSize(seg Segmentation, i int) int64 {
	var n int64
	for _, s := range seg.Segments[:i+1] {
		n += int64(s.Bytes)
	}
	return n
}

// staticCut returns the index of the last non-message segment, or -1.
func staticCut(seg Segmentation) int {
	at := -1
	for i, s := range seg.Segments {
		if isMessageKind(s.Kind) {
			break
		}
		at = i
	}
	return at
}

// cutEnd is the number of messages covered through segment s.
func cutEnd(s Segment) int {
	if isMessageKind(s.Kind) {
		return s.End
	}
	return 0
}

// prepareCached is Prepare for a cache-backed driver. c.mu held.
func (c *Checkpoints) prepareCached(ctx context.Context, seg Segmentation) context.Context {
	k := c.cache
	id := llm.IdentityOf(c.p)
	idKey := id.Key()
	k.mu.Lock()
	if k.closed || c.cp == nil {
		k.mu.Unlock()
		return ctx
	}
	rel := k.sweep(nil, idKey)
	var hit *cacheEntry
	prefix := ""
	if id.Complete() {
		static := staticCut(seg)
		for i := len(seg.Segments) - 1; i >= 0 && hit == nil; i-- {
			s := seg.Segments[i]
			if !isMessageKind(s.Kind) && i != static {
				continue
			}
			n := cutEnd(s)
			want := k.key(c.session, idKey, n, s.Prefix)
			switch {
			case c.cur != nil && !c.cur.dead && c.cur.key.identity == idKey && c.cur.key.policy == k.policy &&
				c.cur.cp.Messages == n && c.cur.cp.Prefix == s.Prefix:
				hit = c.cur
			case k.entries[want] != nil:
				hit = k.entries[want]
			case n == 0 && k.opts.ShareStatic:
				want.session = ""
				hit = k.entries[want]
			}
			prefix = s.Prefix
		}
	}
	if hit == nil {
		// Nothing matches: the held entry stays cached for other prefixes but
		// is no longer this session's current one.
		k.stats.Misses++
		rel = k.unpin(rel, c.cur)
		c.cur = nil
		k.mu.Unlock()
		k.release(ctx, rel)
		return ctx
	}
	hit.refs++ // pinned while it is restored and in flight
	k.touch(hit)
	k.mu.Unlock()
	k.release(ctx, rel)
	rel = nil

	err := hit.cp.ValidFor(id, prefix)
	if err == nil {
		err = c.cp.RestoreCheckpoint(ctx, hit.cp)
	}
	c.event(CheckpointRestore, hit.cp, err)

	k.mu.Lock()
	if err != nil || hit.dead {
		hit.refs--
		if err != nil && ctx.Err() == nil {
			rel = k.remove(rel, hit, ReasonStale) // the backend no longer serves it
		}
		k.stats.Misses++
		k.mu.Unlock()
		k.release(ctx, rel)
		return ctx
	}
	if hit == c.cur {
		hit.refs-- // already held as current
	} else {
		rel = k.unpin(rel, c.cur)
		c.cur = hit
	}
	k.stats.Hits++
	k.mu.Unlock()
	k.release(ctx, rel)
	return llm.WithCheckpoint(ctx, hit.cp)
}

// commitCached is Commit for a cache-backed driver. c.mu held.
func (c *Checkpoints) commitCached(ctx context.Context, req llm.CompletionRequest, seg Segmentation) {
	k := c.cache
	if c.cp == nil {
		c.event(CheckpointCreate, llm.Checkpoint{}, llm.ErrCheckpointUnsupported)
		return
	}
	if len(seg.Segments) == 0 {
		return
	}
	id := llm.IdentityOf(c.p)
	if !id.Complete() {
		c.event(CheckpointCreate, llm.Checkpoint{}, fmt.Errorf("%w: model identity unknown", llm.ErrCheckpointUnsupported))
		return
	}
	last := len(seg.Segments) - 1
	c.commits++
	if tailDue(k.opts.TailEvery, c.commits) {
		c.commitAt(ctx, req, seg, last, c.session, true, id)
	}
	if k.opts.ShareStatic {
		if s := staticCut(seg); s >= 0 && s != last {
			c.commitAt(ctx, req, seg, s, "", false, id)
		}
	}
}

// tailDue reports whether commit number n (1-based) of a session creates
// the full-prefix checkpoint under CacheOptions.TailEvery = every.
func tailDue(every, n int) bool {
	switch {
	case every < 0:
		return false
	case every <= 1:
		return true
	default:
		return (n-1)%every == 0
	}
}

// commitAt makes sure the prefix through segment i is cached under session
// (pinned as the driver's current entry when pin is set), creating a backend
// checkpoint only when no entry serves it yet. c.mu held.
func (c *Checkpoints) commitAt(ctx context.Context, req llm.CompletionRequest, seg Segmentation, i int, session string, pin bool, id llm.ModelIdentity) {
	k := c.cache
	s := seg.Segments[i]
	n := cutEnd(s)
	size := cutSize(seg, i)

	k.mu.Lock()
	if k.closed {
		k.mu.Unlock()
		return
	}
	rel := k.sweep(nil, id.Key())
	key := k.key(session, id.Key(), n, s.Prefix)
	if e := k.entries[key]; e != nil {
		// Already cached (this exact prefix): reuse it, create nothing.
		k.touch(e)
		if pin && e != c.cur {
			e.refs++
			rel = k.unpin(rel, c.cur)
			c.cur = e
		}
		k.mu.Unlock()
		k.release(ctx, rel)
		return
	}
	var except *cacheEntry
	if pin {
		except = c.cur
	}
	ok := k.fits(size, except)
	if !ok {
		k.stats.Rejected++
	}
	k.mu.Unlock()
	k.release(ctx, rel)
	if !ok {
		c.event(CheckpointCreate, llm.Checkpoint{}, fmt.Errorf("%w: %d bytes do not fit", ErrCacheFull, size))
		return
	}

	cp, err := c.cp.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req, Messages: n, Prefix: s.Prefix})
	if err == nil && (cp.ID == "" || cp.Prefix != s.Prefix || cp.Messages != n) {
		c.event(CheckpointRelease, cp, c.cp.ReleaseCheckpoint(context.WithoutCancel(ctx), cp))
		err = errors.New("segment: backend returned a checkpoint for a different prefix")
	}
	c.event(CheckpointCreate, cp, err)
	if err != nil {
		return
	}

	k.mu.Lock()
	e, admitted, rel := k.admit(nil, key, cp, size, pin, except)
	if pin && e != nil && e != c.cur {
		rel = k.unpin(rel, c.cur)
		c.cur = e
	}
	if !admitted {
		rel = append(rel, release{&cacheEntry{key: key, cp: cp, dead: true}, ReasonRejected})
	}
	k.mu.Unlock()
	k.release(ctx, rel)
}

// forkCached is Fork for a cache-backed driver: the branch is a new session of
// the same cache that shares the current entry by reference count (no backend
// copy; an entry is immutable, so a branch that diverges creates its own
// entries and never changes the shared one). c.mu held.
func (c *Checkpoints) forkCached() (*Checkpoints, error) {
	k := c.cache
	k.mu.Lock()
	defer k.mu.Unlock()
	if k.closed || c.closed {
		return nil, fmt.Errorf("%w: cache closed", llm.ErrCheckpointStale)
	}
	k.forks++
	child := &Checkpoints{p: c.p, cp: c.cp, cache: k, session: c.session + "/fork-" + strconv.FormatUint(k.forks, 10)}
	child.OnEvent = c.OnEvent
	k.sessions[child.session]++
	if c.cur != nil && !c.cur.dead {
		c.cur.refs++
		child.cur = c.cur
		c.event(CheckpointFork, c.cur.cp, nil)
	}
	return child, nil
}

// closeCached is Close for a cache-backed driver. c.mu held.
func (c *Checkpoints) closeCached() error {
	k := c.cache
	k.mu.Lock()
	rel := k.unpin(nil, c.cur)
	c.cur = nil
	if !k.closed {
		k.sessions[c.session]--
		if k.sessions[c.session] <= 0 {
			delete(k.sessions, c.session)
			for _, e := range k.entries {
				if e.key.session != c.session {
					continue
				}
				if e.refs > 0 {
					e.orphan = true // still shared with a branch
				} else {
					rel = k.remove(rel, e, ReasonClosed)
				}
			}
		}
	}
	k.mu.Unlock()
	return k.release(context.Background(), rel)
}
