package mcp

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"strings"
	"sync"
	"testing"
	"time"
)

// peer is a scripted server on the other end of a pair of pipes: the test reads
// the client's frames and writes whatever it wants back.
type peer struct {
	t      *testing.T
	in     *bufio.Reader // frames from the client
	out    io.Writer     // frames to the client
	cr, sr io.Closer
	cw, sw io.Closer
}

func newPeer(t *testing.T) (*peer, io.Reader, io.Writer, io.Closer) {
	t.Helper()
	cr, sw := io.Pipe() // server -> client
	sr, cw := io.Pipe() // client -> server
	p := &peer{t: t, in: bufio.NewReader(sr), out: sw, cr: cr, sr: sr, cw: cw, sw: sw}
	closer := closerFunc(func() error { cw.Close(); sw.Close(); return nil })
	t.Cleanup(func() { cw.Close(); sw.Close(); sr.Close(); cr.Close() })
	return p, cr, cw, closer
}

type closerFunc func() error

func (f closerFunc) Close() error { return f() }

// read returns the next frame from the client, failing the test after a timeout.
func (p *peer) read() map[string]any {
	p.t.Helper()
	type res struct {
		m   map[string]any
		err error
	}
	ch := make(chan res, 1)
	go func() {
		line, err := p.in.ReadBytes('\n')
		var m map[string]any
		if err == nil {
			err = json.Unmarshal(line, &m)
		}
		ch <- res{m, err}
	}()
	select {
	case r := <-ch:
		if r.err != nil {
			p.t.Fatalf("reading a frame from the client: %v", r.err)
		}
		return r.m
	case <-time.After(5 * time.Second):
		p.t.Fatal("timed out waiting for a frame from the client")
		return nil
	}
}

func (p *peer) send(frame string) {
	p.t.Helper()
	done := make(chan error, 1)
	go func() { _, err := io.WriteString(p.out, frame+"\n"); done <- err }()
	select {
	case err := <-done:
		if err != nil {
			p.t.Fatalf("writing %q: %v", frame, err)
		}
	case <-time.After(5 * time.Second):
		p.t.Fatalf("timed out writing %q: the client stopped reading", frame)
	}
}

// handshake answers initialize with the given result and consumes the
// initialized notification when the handshake succeeds.
func (p *peer) handshake(result string, wantInitialized bool) {
	p.t.Helper()
	req := p.read()
	if req["method"] != "initialize" {
		p.t.Fatalf("first frame is %v, want initialize", req["method"])
	}
	p.send(`{"jsonrpc":"2.0","id":` + jsonNum(req["id"]) + `,"result":` + result + `}`)
	if wantInitialized {
		if n := p.read(); n["method"] != "notifications/initialized" {
			p.t.Fatalf("after initialize the client sent %v", n)
		}
	}
}

func jsonNum(v any) string { b, _ := json.Marshal(v); return string(b) }

const toolsInit = `{"protocolVersion":"2024-11-05","capabilities":{"tools":{}}}`

// startClient connects a Client to a scripted peer and returns it.
func startClient(t *testing.T, init string, wantOK bool) (*Client, *peer, error) {
	t.Helper()
	p, r, w, closer := newPeer(t)
	type out struct {
		c   *Client
		err error
	}
	ch := make(chan out, 1)
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		c, err := newClientWithConn(ctx, "srv", r, w, closer)
		ch <- out{c, err}
	}()
	p.handshake(init, wantOK)
	o := <-ch
	if o.c != nil {
		t.Cleanup(func() { o.c.Close() })
	}
	return o.c, p, o.err
}

// A frame addressed to a call that is not a valid response fails that call with
// ErrMalformedResponse, deterministically, and leaves the connection usable.
func TestMalformedResponsesFailTheirCall(t *testing.T) {
	cases := map[string]string{
		"wrong version":      `{"jsonrpc":"1.0","id":%d,"result":{}}`,
		"missing version":    `{"id":%d,"result":{}}`,
		"result and error":   `{"jsonrpc":"2.0","id":%d,"result":{},"error":{"code":-1,"message":"x"}}`,
		"neither":            `{"jsonrpc":"2.0","id":%d}`,
		"error not object":   `{"jsonrpc":"2.0","id":%d,"error":"boom"}`,
		"error code string":  `{"jsonrpc":"2.0","id":%d,"error":{"code":"-1","message":"x"}}`,
		"error no message":   `{"jsonrpc":"2.0","id":%d,"error":{"code":-1}}`,
		"error null message": `{"jsonrpc":"2.0","id":%d,"error":{"code":-1,"message":null}}`,
	}
	c, p, err := startClient(t, toolsInit, true)
	if err != nil {
		t.Fatal(err)
	}
	for name, tmpl := range cases {
		done := make(chan error, 1)
		go func() { _, err := c.conn.call(context.Background(), "tools/list", map[string]any{}); done <- err }()
		req := p.read()
		p.send(strings.Replace(tmpl, "%d", jsonNum(req["id"]), 1))
		select {
		case err := <-done:
			if !errors.Is(err, ErrMalformedResponse) {
				t.Errorf("%s: err = %v, want ErrMalformedResponse", name, err)
			}
			// The reason is deterministic and names the defect.
			for key, word := range map[string]string{"wrong version": "jsonrpc", "missing version": "jsonrpc", "result and error": "both", "neither": "neither", "error not object": "error must be"} {
				if name == key && (err == nil || !strings.Contains(err.Error(), word)) {
					t.Errorf("%s: %v should mention %q", name, err, word)
				}
			}
		case <-time.After(3 * time.Second):
			t.Fatalf("%s: the call hung on a malformed response", name)
		}
	}
	// Valid replies still work afterwards: a result, a null result, and an error.
	for _, c2 := range []struct {
		frame string
		check func(json.RawMessage, error) bool
	}{
		{`{"jsonrpc":"2.0","id":%d,"result":{"ok":1}}`, func(r json.RawMessage, err error) bool { return err == nil && string(r) == `{"ok":1}` }},
		{`{"jsonrpc":"2.0","id":%d,"result":null}`, func(r json.RawMessage, err error) bool { return err == nil && string(r) == "null" }},
		{`{"jsonrpc":"2.0","id":%d,"error":{"code":-32000,"message":"nope"}}`, func(r json.RawMessage, err error) bool {
			var re *rpcError
			return errors.As(err, &re) && re.Code == -32000 && re.Message == "nope"
		}},
	} {
		type out struct {
			r   json.RawMessage
			err error
		}
		done := make(chan out, 1)
		go func() {
			r, err := c.conn.call(context.Background(), "tools/list", map[string]any{})
			done <- out{r, err}
		}()
		req := p.read()
		p.send(strings.Replace(c2.frame, "%d", jsonNum(req["id"]), 1))
		if o := <-done; !c2.check(o.r, o.err) {
			t.Errorf("%s: got %s, %v", c2.frame, o.r, o.err)
		}
	}
}

// A request or notification from the server never completes one of our calls,
// even when its id equals the pending one. The client answers requests.
func TestServerRequestsAreNotResponses(t *testing.T) {
	c, p, err := startClient(t, toolsInit, true)
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { _, err := c.conn.call(context.Background(), "tools/list", map[string]any{}); done <- err }()
	req := p.read()
	id := jsonNum(req["id"])

	// A ping with the same id: answered with {} and the pending call stays pending.
	p.send(`{"jsonrpc":"2.0","id":` + id + `,"method":"ping"}`)
	if r := p.read(); jsonNum(r["id"]) != id || r["error"] != nil || r["result"] == nil {
		t.Fatalf("ping reply = %v", r)
	}
	// An unknown method with the same id: method not found.
	p.send(`{"jsonrpc":"2.0","id":` + id + `,"method":"sampling/createMessage","params":{"result":{}}}`)
	if r := p.read(); jsonNum(r["id"]) != id || r["error"] == nil || r["error"].(map[string]any)["code"].(float64) != -32601 {
		t.Fatalf("unknown method reply = %v", r)
	}
	// A notification that carries result-looking fields completes nothing and gets no reply.
	p.send(`{"jsonrpc":"2.0","method":"notifications/message","id":null,"result":{}}`)
	p.send(`{"jsonrpc":"2.0","method":"notifications/tools/list_changed"}`)
	select {
	case err := <-done:
		t.Fatalf("a server request or notification completed the call: %v", err)
	case <-time.After(200 * time.Millisecond):
	}
	// A string id is not ours.
	p.send(`{"jsonrpc":"2.0","id":"` + id + `","result":{}}`)
	select {
	case err := <-done:
		t.Fatalf("a string id completed the call: %v", err)
	case <-time.After(200 * time.Millisecond):
	}
	// The real response completes it.
	p.send(`{"jsonrpc":"2.0","id":` + id + `,"result":{"tools":[]}}`)
	if err := <-done; err != nil {
		t.Fatalf("the valid response: %v", err)
	}
}

// Concurrent calls are correlated by id: each caller gets the answer to its own
// request even though the server answers in reverse order.
func TestConcurrentResponsesCorrelateByID(t *testing.T) {
	c, p, err := startClient(t, toolsInit, true)
	if err != nil {
		t.Fatal(err)
	}
	const n = 8
	var wg sync.WaitGroup
	got := make([]int, n)
	errs := make([]error, n)
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			raw, err := c.conn.call(context.Background(), "x", map[string]any{"n": i})
			var r struct{ N int }
			if err == nil {
				err = json.Unmarshal(raw, &r)
			}
			got[i], errs[i] = r.N, err
		}()
	}
	type sent struct{ id, n string }
	reqs := make([]sent, 0, n)
	for i := 0; i < n; i++ {
		req := p.read()
		params, _ := req["params"].(map[string]any)
		reqs = append(reqs, sent{jsonNum(req["id"]), jsonNum(params["n"])})
	}
	for i := n - 1; i >= 0; i-- {
		p.send(`{"jsonrpc":"2.0","id":` + reqs[i].id + `,"result":{"N":` + reqs[i].n + `}}`)
	}
	waited := make(chan struct{})
	go func() { wg.Wait(); close(waited) }()
	select {
	case <-waited:
	case <-time.After(5 * time.Second):
		t.Fatal("callers were not all answered: a response went to the wrong call")
	}
	for i := 0; i < n; i++ {
		if errs[i] != nil || got[i] != i {
			t.Errorf("caller %d got %d, %v", i, got[i], errs[i])
		}
	}
}

// The server's selected revision must be one the client implements; anything
// else (or a missing one) closes the connection.
func TestInitializeVersionAndShape(t *testing.T) {
	for name, tc := range map[string]struct {
		result string
		want   error
	}{
		"newer unknown revision": {`{"protocolVersion":"2099-01-01","capabilities":{"tools":{}}}`, ErrUnsupportedProtocolVersion},
		"older unknown revision": {`{"protocolVersion":"2023-01-01","capabilities":{"tools":{}}}`, ErrUnsupportedProtocolVersion},
		"missing version":        {`{"capabilities":{"tools":{}}}`, ErrMalformedResponse},
		"empty version":          {`{"protocolVersion":"","capabilities":{}}`, ErrMalformedResponse},
		"not an object":          {`"hello"`, ErrMalformedResponse},
	} {
		c, _, err := startClient(t, tc.result, false)
		if c != nil || !errors.Is(err, tc.want) {
			t.Errorf("%s: client=%v err=%v, want %v", name, c, err, tc.want)
		}
	}
}

// Without the tools capability the client never asks for tools; with it, it does.
func TestToolsCapabilityGatesDiscovery(t *testing.T) {
	for name, tc := range map[string]struct {
		init  string
		tools bool
	}{
		"declared":     {toolsInit, true},
		"with options": {`{"protocolVersion":"2024-11-05","capabilities":{"tools":{"listChanged":true}}}`, true},
		"absent":       {`{"protocolVersion":"2024-11-05","capabilities":{"logging":{}}}`, false},
		"no caps":      {`{"protocolVersion":"2024-11-05"}`, false},
		"null tools":   {`{"protocolVersion":"2024-11-05","capabilities":{"tools":null}}`, false},
	} {
		c, p, err := startClient(t, tc.init, true)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if c.ProtocolVersion() != "2024-11-05" || c.HasTools() != tc.tools {
			t.Errorf("%s: version %q hasTools %v", name, c.ProtocolVersion(), c.HasTools())
		}
		done := make(chan []string, 1)
		go func() {
			ts, err := c.Tools(context.Background())
			if err != nil {
				done <- []string{"err: " + err.Error()}
				return
			}
			var names []string
			for _, t := range ts {
				names = append(names, t.Name())
			}
			done <- names
		}()
		if tc.tools {
			req := p.read()
			if req["method"] != "tools/list" {
				t.Fatalf("%s: client sent %v", name, req["method"])
			}
			p.send(`{"jsonrpc":"2.0","id":` + jsonNum(req["id"]) + `,"result":{"tools":[{"name":"a","description":"d","inputSchema":{"type":"object"}}]}}`)
			if got := <-done; len(got) != 1 || got[0] != "mcp__srv__a" {
				t.Errorf("%s: tools = %v", name, got)
			}
			continue
		}
		select {
		case got := <-done:
			if len(got) != 0 {
				t.Errorf("%s: tools = %v, want none", name, got)
			}
		case <-time.After(2 * time.Second):
			t.Fatalf("%s: Tools blocked without the capability", name)
		}
		// Nothing was sent: a frame arriving now is only a later one we trigger.
		gone := make(chan struct{})
		go func() { c.conn.notify(context.Background(), "probe", nil); close(gone) }()
		if f := p.read(); f["method"] != "probe" {
			t.Errorf("%s: the client sent %v without the tools capability", name, f["method"])
		}
		<-gone
	}
}
