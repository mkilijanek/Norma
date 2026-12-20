package llamaserver

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/llm"
)

// occupancy wraps a fake server and records every chat request or slot action
// that reaches a slot while another one is still using it, and every chat
// request that is not pinned at all (the server would place it on any idle
// slot, including one under a restore).
type occupancy struct {
	next http.Handler

	mu         sync.Mutex
	busy       map[int]bool
	violations []string
}

func (o *occupancy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	slot, ok := -1, false
	switch {
	case r.Method == http.MethodPost && strings.HasPrefix(r.URL.Path, "/slots/"):
		slot, _ = strconv.Atoi(strings.TrimPrefix(r.URL.Path, "/slots/"))
		ok = true
	case r.Method == http.MethodPost && r.URL.Path == "/v1/chat/completions":
		raw, _ := io.ReadAll(r.Body)
		r.Body = io.NopCloser(bytes.NewReader(raw))
		var m struct {
			IDSlot *int `json:"id_slot"`
		}
		_ = json.Unmarshal(raw, &m)
		if m.IDSlot == nil {
			o.mu.Lock()
			o.violations = append(o.violations, "unpinned chat request")
			o.mu.Unlock()
		} else {
			slot, ok = *m.IDSlot, true
		}
	}
	if ok {
		o.mu.Lock()
		if o.busy[slot] {
			o.violations = append(o.violations, fmt.Sprintf("%s %s on busy slot %d", r.URL.Path, r.URL.RawQuery, slot))
		}
		o.busy[slot] = true
		o.mu.Unlock()
		time.Sleep(2 * time.Millisecond) // widen the window a collision needs
		defer func() { o.mu.Lock(); o.busy[slot] = false; o.mu.Unlock() }()
	}
	o.next.ServeHTTP(w, r)
}

// sessions runs n concurrent checkpoint sessions against srv, one provider
// each, all built with pool (nil = a pool per provider).
func sessions(t *testing.T, url string, pool *SlotPool, n int) {
	t.Helper()
	var wg sync.WaitGroup
	errs := make(chan error, n)
	for g := range n {
		p := mustNew(t, Config{BaseURL: url, Revision: "r", SlotCheckpoints: true, SlotPool: pool})
		wg.Add(1)
		go func() {
			defer wg.Done()
			ctx := context.Background()
			for i := range 4 {
				cp, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: fmt.Sprint(g, i)})
				if err != nil {
					errs <- err
					return
				}
				for _, err := range p.Stream(llm.WithCheckpoint(ctx, cp), req2) {
					if err != nil {
						errs <- err
						return
					}
				}
				for _, err := range p.Stream(ctx, req2) { // no checkpoint
					if err != nil {
						errs <- err
						return
					}
				}
				p.ReleaseCheckpoint(ctx, cp)
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
}

// Providers that share one SlotPool never send a request or a slot action to
// a slot another of them is using, and never send an unpinned request.
func TestSharedSlotPoolNoOverlap(t *testing.T) {
	f, _ := newFake(t)
	o := &occupancy{next: f, busy: map[int]bool{}}
	srv := httptest.NewServer(o)
	t.Cleanup(srv.Close)
	pool := NewSlotPool()
	sessions(t, srv.URL, pool, 4)
	if len(o.violations) != 0 {
		t.Fatalf("%d slot collisions, first: %s", len(o.violations), o.violations[0])
	}
	if len(pool.ch) != cap(pool.ch) || cap(pool.ch) != 2 {
		t.Fatalf("pool %d of %d free, want 2 of 2", len(pool.ch), cap(pool.ch))
	}
}

// The check above can see a collision: providers with a pool each collide.
func TestSeparateSlotPoolsCollide(t *testing.T) {
	f, _ := newFake(t)
	o := &occupancy{next: f, busy: map[int]bool{}}
	srv := httptest.NewServer(o)
	t.Cleanup(srv.Close)
	sessions(t, srv.URL, nil, 4)
	if len(o.violations) == 0 {
		t.Fatal("no collision seen with one pool per provider; the occupancy check is blind")
	}
}

func TestSlotPoolMismatch(t *testing.T) {
	_, srv1 := newFake(t)
	f2, srv2 := newFake(t)
	pool := NewSlotPool()
	mustNew(t, Config{BaseURL: srv1.URL, Revision: "r", SlotCheckpoints: true, SlotPool: pool})
	_, err := New(context.Background(), Config{BaseURL: srv2.URL, Revision: "r", SlotCheckpoints: true, SlotPool: pool})
	if err == nil || !strings.Contains(err.Error(), "slot pool belongs to") {
		t.Fatalf("other server err=%v", err)
	}

	pool2 := NewSlotPool()
	mustNew(t, Config{BaseURL: srv2.URL, Revision: "r", SlotCheckpoints: true, SlotPool: pool2})
	f2.mu.Lock()
	f2.props = `{"chat_template":"t","build_info":"b","total_slots":3}`
	f2.mu.Unlock()
	_, err = New(context.Background(), Config{BaseURL: srv2.URL, Revision: "r", SlotCheckpoints: true, SlotPool: pool2})
	if err == nil || !strings.Contains(err.Error(), "server reports 3") {
		t.Fatalf("slot count err=%v", err)
	}

	// The pool is ignored with checkpoints off.
	if _, err := New(context.Background(), Config{BaseURL: srv2.URL, SlotPool: pool}); err != nil {
		t.Fatalf("checkpoints off: %v", err)
	}
}

// With every slot of the pool taken, a request waits; when its ctx ends
// first it fails with the ctx error and takes no slot.
func TestStreamWaitsForSlot(t *testing.T) {
	f, srv := newFake(t)
	f.props = `{"chat_template":"t","build_info":"b","total_slots":1}`
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true})
	slot := <-p.slots
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	var err error
	for _, e := range p.Stream(ctx, req2) {
		if e != nil {
			err = e
		}
	}
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err=%v", err)
	}
	if n := len(f.chats); n != 0 {
		t.Fatalf("%d chat requests sent without a slot", n)
	}
	done := make(chan string)
	go func() { done <- text(t, p, context.Background(), req2) }()
	select {
	case <-done:
		t.Fatal("request ran while the only slot was taken")
	case <-time.After(30 * time.Millisecond):
	}
	p.slots <- slot
	if got := <-done; got != "hi" {
		t.Fatalf("text=%q", got)
	}
	if s := f.lastChat()["id_slot"]; s != float64(0) {
		t.Fatalf("id_slot=%v", s)
	}
}
