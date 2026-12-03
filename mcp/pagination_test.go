package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// listPage builds a tools/list result frame body with n tools named after the page.
func listPage(page, n int, next string) string {
	var tools []string
	for i := 0; i < n; i++ {
		tools = append(tools, fmt.Sprintf(`{"name":"p%dt%d","inputSchema":{"type":"object"}}`, page, i))
	}
	body := `"tools":[` + strings.Join(tools, ",") + `]`
	if next != "" {
		body += `,"nextCursor":` + next
	}
	return `{` + body + `}`
}

// serveList answers the client's tools/list requests with reply(i, req), where i
// counts the requests from 0; reply returns a ready frame, or "" to stay silent.
// It records the cursor of each request.
type listServer struct {
	mu      sync.Mutex
	cursors []any
	done    chan struct{}
}

func serveList(t *testing.T, p *peer, reply func(i int) string) *listServer {
	ls := &listServer{done: make(chan struct{})}
	go func() {
		defer close(ls.done)
		for i := 0; ; i++ {
			line, err := p.in.ReadBytes('\n')
			if err != nil {
				return
			}
			var req map[string]any
			if json.Unmarshal(line, &req) != nil || req["method"] != "tools/list" {
				return
			}
			params, _ := req["params"].(map[string]any)
			ls.mu.Lock()
			ls.cursors = append(ls.cursors, params["cursor"])
			ls.mu.Unlock()
			body := reply(i)
			if body == "" {
				continue
			}
			if strings.HasPrefix(body, "ERR") {
				p.out.Write([]byte(`{"jsonrpc":"2.0","id":` + jsonNum(req["id"]) + `,"error":{"code":-32000,"message":"page failed"}}` + "\n"))
				continue
			}
			p.out.Write([]byte(`{"jsonrpc":"2.0","id":` + jsonNum(req["id"]) + `,"result":` + body + "}\n"))
		}
	}()
	return ls
}

func (l *listServer) got() []any {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]any(nil), l.cursors...)
}

func TestToolsFollowsCursorsInOrder(t *testing.T) {
	c, p, err := startClient(t, toolsInit, true)
	if err != nil {
		t.Fatal(err)
	}
	pages := []string{listPage(1, 2, `"c1"`), listPage(2, 1, `"c2"`), listPage(3, 2, "")}
	ls := serveList(t, p, func(i int) string { return pages[i] })
	ts, err := c.Tools(ctxT(t))
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, tl := range ts {
		got = append(got, tl.Name())
	}
	want := []string{"mcp__srv__p1t0", "mcp__srv__p1t1", "mcp__srv__p2t0", "mcp__srv__p3t0", "mcp__srv__p3t1"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("tools = %v, want %v", got, want)
	}
	cur := ls.got()
	if len(cur) != 3 || cur[0] != nil || cur[1] != "c1" || cur[2] != "c2" {
		t.Fatalf("cursors sent = %v, want [nil c1 c2]", cur)
	}
}

// One page without a usable cursor is the old behaviour: one request, no error.
func TestToolsSinglePageUnchanged(t *testing.T) {
	for name, next := range map[string]string{"absent": "", "empty": `""`, "null": "null"} {
		c, p, err := startClient(t, toolsInit, true)
		if err != nil {
			t.Fatal(err)
		}
		ls := serveList(t, p, func(i int) string { return listPage(1, 2, next) })
		ts, err := c.Tools(ctxT(t))
		if err != nil || len(ts) != 2 || len(ls.got()) != 1 {
			t.Errorf("%s: %d tools, %v, %d requests", name, len(ts), err, len(ls.got()))
		}
	}
}

func TestToolsLaterPageErrorIsIncomplete(t *testing.T) {
	c, p, err := startClient(t, toolsInit, true)
	if err != nil {
		t.Fatal(err)
	}
	serveList(t, p, func(i int) string {
		if i == 0 {
			return listPage(1, 3, `"c1"`)
		}
		return "ERR"
	})
	ts, err := c.Tools(ctxT(t))
	var re *rpcError
	if !errors.Is(err, ErrIncompleteDiscovery) || !errors.As(err, &re) || re.Message != "page failed" {
		t.Fatalf("err = %v, want incomplete wrapping the page error", err)
	}
	if len(ts) != 3 {
		t.Fatalf("the tools read so far must come back with the error, got %d", len(ts))
	}
	if !strings.Contains(err.Error(), "3 tools") {
		t.Errorf("the error should say how much was found: %v", err)
	}
}

// A first-page failure is a plain failure: nothing was discovered.
func TestToolsFirstPageErrorIsNotIncomplete(t *testing.T) {
	c, p, err := startClient(t, toolsInit, true)
	if err != nil {
		t.Fatal(err)
	}
	serveList(t, p, func(i int) string { return "ERR" })
	ts, err := c.Tools(ctxT(t))
	if err == nil || errors.Is(err, ErrIncompleteDiscovery) || ts != nil {
		t.Fatalf("tools=%v err=%v", ts, err)
	}
}

func TestToolsRepeatedCursorIsRejected(t *testing.T) {
	for name, second := range map[string]string{"same as current": `"c1"`, "seen earlier": `"c1"`} {
		c, p, err := startClient(t, toolsInit, true)
		if err != nil {
			t.Fatal(err)
		}
		ls := serveList(t, p, func(i int) string {
			switch i {
			case 0:
				return listPage(1, 1, `"c1"`)
			case 1:
				if name == "seen earlier" {
					return listPage(2, 1, `"c2"`)
				}
				return listPage(2, 1, second)
			default:
				return listPage(3, 1, `"c1"`) // loops back to the first cursor
			}
		})
		ts, err := c.Tools(ctxT(t))
		if !errors.Is(err, ErrIncompleteDiscovery) || !errors.Is(err, ErrRepeatedCursor) {
			t.Errorf("%s: err = %v", name, err)
		}
		if len(ts) == 0 {
			t.Errorf("%s: the tools read before the loop must be returned", name)
		}
		if want := map[string]string{"same as current": "on 2 page(s)", "seen earlier": "on 3 page(s)"}[name]; !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v should report %q", name, err, want)
		}
		// The loop is cut at the first repeat, not one page later.
		if want := map[string]int{"same as current": 2, "seen earlier": 3}[name]; len(ls.got()) != want {
			t.Errorf("%s: %d requests, want %d", name, len(ls.got()), want)
		}
	}
}

func TestToolsDiscoveryLimits(t *testing.T) {
	oldP, oldE := maxToolPages, maxToolEntries
	defer func() { maxToolPages, maxToolEntries = oldP, oldE }()

	// Endless fresh cursors stop at the page limit.
	maxToolPages = 3
	c, p, err := startClient(t, toolsInit, true)
	if err != nil {
		t.Fatal(err)
	}
	ls := serveList(t, p, func(i int) string { return listPage(i, 1, fmt.Sprintf(`"c%d"`, i)) })
	ts, err := c.Tools(ctxT(t))
	if !errors.Is(err, ErrIncompleteDiscovery) || !errors.Is(err, ErrDiscoveryLimit) || len(ts) != 3 || len(ls.got()) != 3 {
		t.Errorf("page limit: %d tools, %d requests, %v", len(ts), len(ls.got()), err)
	}

	// A page that pushes the total past the entry limit is not taken.
	maxToolPages, maxToolEntries = 100, 4
	c, p, err = startClient(t, toolsInit, true)
	if err != nil {
		t.Fatal(err)
	}
	serveList(t, p, func(i int) string { return listPage(i, 3, fmt.Sprintf(`"more%d"`, i)) })
	ts, err = c.Tools(ctxT(t))
	if !errors.Is(err, ErrIncompleteDiscovery) || !errors.Is(err, ErrDiscoveryLimit) || len(ts) != 3 {
		t.Errorf("entry limit: %d tools, %v", len(ts), err)
	}
	// ...and on the very first page the whole answer is refused (nothing to keep).
	maxToolEntries = 2
	c, p, err = startClient(t, toolsInit, true)
	if err != nil {
		t.Fatal(err)
	}
	serveList(t, p, func(i int) string { return listPage(1, 3, "") })
	ts, err = c.Tools(ctxT(t))
	if !errors.Is(err, ErrDiscoveryLimit) || errors.Is(err, ErrIncompleteDiscovery) || ts != nil {
		t.Errorf("first page over the limit: %d tools, %v", len(ts), err)
	}
}

func TestToolsContextCancellationBetweenPages(t *testing.T) {
	c, p, err := startClient(t, toolsInit, true)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	serveList(t, p, func(i int) string {
		if i == 0 {
			return listPage(1, 2, `"c1"`)
		}
		cancel() // the server never answers page 2; the host gives up
		return ""
	})
	type out struct {
		n   int
		err error
	}
	done := make(chan out, 1)
	go func() { ts, err := c.Tools(ctx); done <- out{len(ts), err} }()
	select {
	case o := <-done:
		if !errors.Is(o.err, ErrIncompleteDiscovery) || !errors.Is(o.err, context.Canceled) || o.n != 2 {
			t.Fatalf("%d tools, %v", o.n, o.err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Tools ignored the cancelled context")
	}
}

func TestToolsBadCursorType(t *testing.T) {
	c, p, err := startClient(t, toolsInit, true)
	if err != nil {
		t.Fatal(err)
	}
	serveList(t, p, func(i int) string {
		if i == 0 {
			return listPage(1, 1, `"c1"`)
		}
		return listPage(2, 1, `7`)
	})
	ts, err := c.Tools(ctxT(t))
	if !errors.Is(err, ErrIncompleteDiscovery) || !errors.Is(err, ErrMalformedResponse) || len(ts) != 1 {
		t.Fatalf("%d tools, %v", len(ts), err)
	}
}

// ctxT bounds a discovery in a test, so a regression fails instead of hanging.
func ctxT(t *testing.T) context.Context {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	t.Cleanup(cancel)
	return ctx
}

// flipCtx reports cancellation from its second Err call on, without closing Done:
// the state of a host that cancels right after a page arrived, before the next
// request is built. Only the explicit check between pages can notice it.
type flipCtx struct {
	context.Context
	calls atomic.Int32
}

func (f *flipCtx) Err() error {
	if f.calls.Add(1) >= 2 {
		return context.Canceled
	}
	return nil
}

func TestToolsStopsBetweenPagesWhenCancelled(t *testing.T) {
	c, p, err := startClient(t, toolsInit, true)
	if err != nil {
		t.Fatal(err)
	}
	ls := serveList(t, p, func(i int) string { return listPage(i, 1, fmt.Sprintf(`"c%d"`, i)) })
	ts, err := c.Tools(&flipCtx{Context: ctxT(t)})
	if !errors.Is(err, ErrIncompleteDiscovery) || !errors.Is(err, context.Canceled) || len(ts) != 1 {
		t.Fatalf("%d tools, %v", len(ts), err)
	}
	if n := len(ls.got()); n != 1 {
		t.Fatalf("a request for page 2 was sent after cancellation (%d requests)", n)
	}
}
