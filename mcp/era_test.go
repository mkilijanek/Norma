package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/tool"
)

// startEra connects a client of the given era to a scripted peer. script runs in
// the test goroutine against the peer and must answer the handshake; the client
// (or the error) is returned once it has.
func startEra(t *testing.T, ctx context.Context, era string, script func(p *peer)) (*Client, *peer, error) {
	t.Helper()
	p, r, w, closer := newPeer(t)
	type out struct {
		c   *Client
		err error
	}
	ch := make(chan out, 1)
	go func() {
		c, err := newClientWithEra(ctx, era, "srv", r, w, closer)
		ch <- out{c, err}
	}()
	script(p)
	select {
	case o := <-ch:
		if o.c != nil {
			t.Cleanup(func() { o.c.Close() })
		}
		return o.c, p, o.err
	case <-time.After(10 * time.Second):
		t.Fatal("the handshake did not finish")
		return nil, nil, nil
	}
}

func id(req map[string]any) string { return jsonNum(req["id"]) }

func meta(t *testing.T, req map[string]any) map[string]any {
	t.Helper()
	params, _ := req["params"].(map[string]any)
	m, _ := params["_meta"].(map[string]any)
	return m
}

const discoverOK = `{"resultType":"complete","supportedVersions":["2026-07-28","2025-11-25"],"capabilities":{"tools":{}},"_meta":{"io.modelcontextprotocol/serverInfo":{"name":"s","version":"1"}}}`

func answer(p *peer, req map[string]any, result string) {
	p.send(`{"jsonrpc":"2.0","id":` + id(req) + `,"result":` + result + `}`)
}

func fail(p *peer, req map[string]any, code int, data string) {
	d := ""
	if data != "" {
		d = `,"data":` + data
	}
	p.send(`{"jsonrpc":"2.0","id":` + id(req) + `,"error":{"code":` + jsonNum(code) + `,"message":"refused"` + d + `}}`)
}

// next returns the next frame the client writes; a probe lets a test prove that
// nothing else was written in between.
func nextMethod(t *testing.T, p *peer, c *Client) string {
	t.Helper()
	go func() { _ = c.conn.notify(context.Background(), "probe", nil) }()
	return p.read()["method"].(string)
}

// A modern-only client never sends initialize, puts the metadata on every
// request, advertises no capability, and treats an empty cursor as a cursor.
func TestModernProfile(t *testing.T) {
	var methods []string
	c, p, err := startEra(t, context.Background(), EraModern, func(p *peer) {
		req := p.read()
		methods = append(methods, req["method"].(string))
		m := meta(t, req)
		if req["method"] != "server/discover" || m["io.modelcontextprotocol/protocolVersion"] != "2026-07-28" {
			t.Errorf("first frame: %v", req)
		}
		if caps, ok := m["io.modelcontextprotocol/clientCapabilities"].(map[string]any); !ok || len(caps) != 0 {
			t.Errorf("a client with no optional capability must send {}, got %v", m["io.modelcontextprotocol/clientCapabilities"])
		}
		if info, _ := m["io.modelcontextprotocol/clientInfo"].(map[string]any); info["name"] == "" || info["version"] == "" || info["name"] == nil || info["version"] == nil {
			t.Errorf("clientInfo needs name and version: %v", info)
		}
		answer(p, req, discoverOK)
	})
	if err != nil {
		t.Fatal(err)
	}
	if c.Era() != EraModern || c.ProtocolVersion() != "2026-07-28" || !c.HasTools() {
		t.Fatalf("era %q version %q tools %v", c.Era(), c.ProtocolVersion(), c.HasTools())
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	go func() {
		first := p.read()
		methods = append(methods, first["method"].(string))
		if m := meta(t, first); m["io.modelcontextprotocol/protocolVersion"] != "2026-07-28" {
			t.Errorf("tools/list lacks the metadata: %v", first)
		}
		if params, _ := first["params"].(map[string]any); params["cursor"] != nil {
			t.Errorf("the first page has no cursor: %v", params)
		}
		answer(p, first, `{"resultType":"complete","tools":[{"name":"a","inputSchema":{"type":"object"}}],"nextCursor":""}`)
		second := p.read() // an empty cursor is a valid cursor in this era
		methods = append(methods, second["method"].(string))
		if params, _ := second["params"].(map[string]any); params["cursor"] != "" {
			t.Errorf("the empty cursor must be sent back: %v", params)
		}
		answer(p, second, `{"resultType":"complete","tools":[{"name":"b","inputSchema":{"type":"object"}}]}`)
		call := p.read()
		methods = append(methods, call["method"].(string))
		if m := meta(t, call); m["io.modelcontextprotocol/protocolVersion"] != "2026-07-28" {
			t.Errorf("tools/call lacks the metadata: %v", call)
		}
		answer(p, call, `{"resultType":"complete","content":[{"type":"text","text":"ok"}]}`)
	}()
	ts, err := c.Tools(ctx)
	if err != nil || len(ts) != 2 {
		t.Fatalf("%d tools, %v", len(ts), err)
	}
	r, err := ts[0].Call(ctx, json.RawMessage(`{}`), &tool.ToolContext{})
	if err != nil || r.Flatten() != "ok" {
		t.Fatalf("%v %v", r.Flatten(), err)
	}
	for _, m := range methods {
		if m == "initialize" || m == "notifications/initialized" {
			t.Errorf("a modern client sent %s (%v)", m, methods)
		}
	}
	// A request from the server is a violation of the profile and gets no answer.
	p.send(`{"jsonrpc":"2.0","id":9,"method":"ping"}`)
	if m := nextMethod(t, p, c); m != "probe" {
		t.Errorf("the client answered a server request: next frame is %q", m)
	}
}

func TestModernVersionNegotiation(t *testing.T) {
	old := modernVersions
	defer func() { modernVersions = old }()

	// The server supports only the older of two versions we implement: we ask again.
	modernVersions = []string{"2026-12-01", "2026-07-28"}
	var asked []string
	c, _, err := startEra(t, context.Background(), EraModern, func(p *peer) {
		for i := 0; i < 2; i++ {
			req := p.read()
			v, _ := meta(t, req)["io.modelcontextprotocol/protocolVersion"].(string)
			asked = append(asked, v)
			if v == "2026-12-01" {
				fail(p, req, -32022, `{"supported":["2026-07-28"],"requested":"2026-12-01"}`)
				continue
			}
			answer(p, req, `{"supportedVersions":["2026-07-28"],"capabilities":{}}`)
			return
		}
	})
	if err != nil || c.ProtocolVersion() != "2026-07-28" || len(asked) != 2 || asked[0] != "2026-12-01" {
		t.Fatalf("err=%v asked=%v", err, asked)
	}
	if c.HasTools() {
		t.Error("no tools capability was declared")
	}
	modernVersions = old

	// No common version: refused, with a single request and no fallback.
	for name, h := range map[string]func(p *peer, req map[string]any){
		"-32022 with other versions": func(p *peer, req map[string]any) {
			fail(p, req, -32022, `{"supported":["2099-01-01"],"requested":"x"}`)
		},
		"-32022 without data": func(p *peer, req map[string]any) { fail(p, req, -32022, ``) },
		"result without ours": func(p *peer, req map[string]any) { answer(p, req, `{"supportedVersions":["2025-11-25"]}`) },
	} {
		var frames []string
		c, p, err := startEra(t, context.Background(), EraModern, func(p *peer) {
			req := p.read()
			frames = append(frames, req["method"].(string))
			h(p, req)
		})
		_ = c
		_ = p
		if !errors.Is(err, ErrUnsupportedProtocolVersion) || len(frames) != 1 {
			t.Errorf("%s: err=%v frames=%v", name, err, frames)
		}
	}
	// Malformed discover results.
	for name, result := range map[string]string{
		"not an object":        `"x"`,
		"no supportedVersions": `{"resultType":"complete"}`,
		"empty list":           `{"supportedVersions":[]}`,
		"wrong resultType":     `{"resultType":"input_required","supportedVersions":["2026-07-28"]}`,
	} {
		_, _, err := startEra(t, context.Background(), EraModern, func(p *peer) { answer(p, p.read(), result) })
		if !errors.Is(err, ErrMalformedResponse) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	// A modern-only client does not fall back to initialize against a legacy server.
	var frames []string
	_, _, err = startEra(t, context.Background(), EraModern, func(p *peer) {
		req := p.read()
		frames = append(frames, req["method"].(string))
		fail(p, req, -32601, ``)
	})
	if err == nil || len(frames) != 1 {
		t.Errorf("modern-only against a legacy server: err=%v frames=%v", err, frames)
	}
}

func TestLegacyEraNeverProbes(t *testing.T) {
	for _, era := range []string{"", EraLegacy} {
		var first string
		c, _, err := startEra(t, context.Background(), era, func(p *peer) {
			req := p.read()
			first = req["method"].(string)
			if params, _ := req["params"].(map[string]any); params["_meta"] != nil || params["protocolVersion"] != "2024-11-05" {
				t.Errorf("legacy initialize params: %v", params)
			}
			answer(p, req, toolsInit)
			if n := p.read(); n["method"] != "notifications/initialized" {
				t.Errorf("after initialize: %v", n)
			}
		})
		if err != nil || first != "initialize" || c.Era() != EraLegacy {
			t.Errorf("era %q: first=%q err=%v", era, first, err)
		}
	}
}

func TestAutoEra(t *testing.T) {
	old := probeTimeout
	defer func() { probeTimeout = old }()

	t.Run("modern server", func(t *testing.T) {
		var frames []string
		c, p, err := startEra(t, context.Background(), EraAuto, func(p *peer) {
			req := p.read()
			frames = append(frames, req["method"].(string))
			answer(p, req, discoverOK)
		})
		if err != nil || c.Era() != EraModern || len(frames) != 1 || frames[0] != "server/discover" {
			t.Fatalf("era=%v err=%v frames=%v", c, err, frames)
		}
		if m := nextMethod(t, p, c); m != "probe" {
			t.Errorf("next frame %q", m)
		}
	})

	// A legacy server answers the probe with an error (or nonsense): initialize
	// follows, and a call afterwards is sent exactly once, without metadata.
	for name, probe := range map[string]func(p *peer, req map[string]any){
		"method not found": func(p *peer, req map[string]any) { fail(p, req, -32601, ``) },
		"invalid params":   func(p *peer, req map[string]any) { fail(p, req, -32602, ``) },
		"internal error":   func(p *peer, req map[string]any) { fail(p, req, -32603, ``) },
		"null result":      func(p *peer, req map[string]any) { answer(p, req, `null`) },
	} {
		t.Run("legacy server: "+name, func(t *testing.T) {
			var frames []string
			c, p, err := startEra(t, context.Background(), EraAuto, func(p *peer) {
				req := p.read()
				frames = append(frames, req["method"].(string))
				probe(p, req)
				init := p.read()
				frames = append(frames, init["method"].(string))
				answer(p, init, toolsInit)
				frames = append(frames, p.read()["method"].(string))
			})
			if err != nil || c.Era() != EraLegacy || strings.Join(frames, ",") != "server/discover,initialize,notifications/initialized" {
				t.Fatalf("err=%v frames=%v", err, frames)
			}
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			calls := 0
			go func() {
				req := p.read()
				calls++
				if req["method"] != "tools/call" || meta(t, req) != nil {
					t.Errorf("legacy call: %v", req)
				}
				answer(p, req, `{"content":[{"type":"text","text":"ok"}]}`)
			}()
			if _, err := c.call(ctx, "tools/call", map[string]any{"name": "x"}); err != nil || calls != 1 {
				t.Fatalf("err=%v calls=%d", err, calls)
			}
		})
	}

	t.Run("silent server", func(t *testing.T) {
		probeTimeout = 100 * time.Millisecond
		var frames []string
		c, p, err := startEra(t, context.Background(), EraAuto, func(p *peer) {
			probeReq := p.read() // never answered in time
			frames = append(frames, probeReq["method"].(string))
			init := p.read()
			frames = append(frames, init["method"].(string))
			answer(p, init, toolsInit)
			frames = append(frames, p.read()["method"].(string))
			// The probe answer finally arrives: it is ignored.
			fail(p, probeReq, -32601, ``)
		})
		if err != nil || c.Era() != EraLegacy || strings.Join(frames, ",") != "server/discover,initialize,notifications/initialized" {
			t.Fatalf("err=%v frames=%v", err, frames)
		}
		if m := nextMethod(t, p, c); m != "probe" {
			t.Errorf("the late probe answer provoked %q", m)
		}
	})

	// A modern server that refuses us must not be retried through initialize.
	for name, probe := range map[string]func(p *peer, req map[string]any){
		"unsupported version": func(p *peer, req map[string]any) {
			fail(p, req, -32022, `{"supported":["2099-01-01"],"requested":"2026-07-28"}`)
		},
		"missing capability":  func(p *peer, req map[string]any) { fail(p, req, -32021, `{"requiredCapabilities":{}}`) },
		"no mutual in result": func(p *peer, req map[string]any) { answer(p, req, `{"supportedVersions":["2025-11-25"]}`) },
	} {
		t.Run("refusing modern server: "+name, func(t *testing.T) {
			var frames []string
			_, _, err := startEra(t, context.Background(), EraAuto, func(p *peer) {
				req := p.read()
				frames = append(frames, req["method"].(string))
				probe(p, req)
			})
			if err == nil || len(frames) != 1 {
				t.Fatalf("err=%v frames=%v: initialize must not follow", err, frames)
			}
		})
	}

	t.Run("cancelled while probing", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		var frames []string
		_, _, err := startEra(t, ctx, EraAuto, func(p *peer) {
			frames = append(frames, p.read()["method"].(string))
			cancel()
			time.Sleep(200 * time.Millisecond) // an initialize would be written by now
		})
		if !errors.Is(err, context.Canceled) || len(frames) != 1 {
			t.Fatalf("err=%v frames=%v", err, frames)
		}
	})
}

// Giving up on a request that is on the wire tells the server, in both eras, and
// cleans up locally; the late answer is ignored. initialize is never cancelled.
func TestProtocolCancellation(t *testing.T) {
	for _, era := range []string{EraLegacy, EraModern} {
		t.Run(era, func(t *testing.T) {
			c, p, err := startEra(t, context.Background(), era, func(p *peer) {
				req := p.read()
				if era == EraModern {
					answer(p, req, discoverOK)
					return
				}
				answer(p, req, toolsInit)
				p.read() // initialized
			})
			if err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithCancel(context.Background())
			done := make(chan error, 1)
			go func() { _, err := c.call(ctx, "tools/call", map[string]any{"name": "slow"}); done <- err }()
			req := p.read()
			cancel()
			if err := <-done; !errors.Is(err, context.Canceled) {
				t.Fatalf("err = %v", err)
			}
			n := p.read()
			params, _ := n["params"].(map[string]any)
			if n["method"] != "notifications/cancelled" || jsonNum(params["requestId"]) != id(req) || params["reason"] == "" || n["id"] != nil {
				t.Fatalf("cancellation frame: %v", n)
			}
			c.conn.bg.Wait() // the cancellation write has finished: no goroutine outlives the test
			if pendingLen(c.conn) != 0 {
				t.Error("the pending entry outlived the call")
			}
			// The stale answer changes nothing; the next call gets its own.
			answer(p, req, `{"content":[{"type":"text","text":"stale"}]}`)
			go func() { r := p.read(); answer(p, r, `{"content":[{"type":"text","text":"fresh"}]}`) }()
			ctx2, cancel2 := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel2()
			raw, err := c.call(ctx2, "tools/call", map[string]any{"name": "x"})
			if err != nil || !strings.Contains(string(raw), "fresh") {
				t.Fatalf("%s %v", raw, err)
			}
		})
	}

	// initialize may not be cancelled: a timeout during the handshake writes nothing more.
	p, r, w, _ := newPeer(t)
	cn := newConn(r, w, nil)
	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()
	seen := make(chan struct{})
	go func() { p.read(); close(seen) }()
	if _, err := cn.call(ctx, "initialize", map[string]any{}); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v", err)
	}
	<-seen
	go func() { _ = cn.notify(context.Background(), "probe", nil) }()
	if m := p.read()["method"]; m != "probe" {
		t.Errorf("a cancelled initialize produced %v", m)
	}
}

// Resource and protocol failures of the modern profile reach the caller as errors.
func TestModernResultTypes(t *testing.T) {
	c, p, err := startEra(t, context.Background(), EraModern, func(p *peer) { answer(p, p.read(), discoverOK) })
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	go func() {
		r := p.read()
		answer(p, r, `{"resultType":"input_required","inputRequests":{},"requestState":"s"}`)
	}()
	if _, err := c.Tools(ctx); !errors.Is(err, ErrMalformedResponse) {
		t.Errorf("tools/list with resultType input_required: %v", err)
	}
}

// Structured output end to end in the modern era: the descriptor's outputSchema
// is kept, a conforming structuredContent is rendered, a violating one is an error.
func TestModernStructuredOutputEndToEnd(t *testing.T) {
	c, p, err := startEra(t, context.Background(), EraModern, func(p *peer) { answer(p, p.read(), discoverOK) })
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	go func() {
		r := p.read()
		answer(p, r, `{"resultType":"complete","tools":[{"name":"calc","inputSchema":{"type":"object"},"outputSchema":{"type":"object","required":["sum"],"properties":{"sum":{"type":"integer"}}}}]}`)
		for _, result := range []string{
			`{"resultType":"complete","structuredContent":{"sum":3}}`,
			`{"resultType":"complete","content":[{"type":"text","text":"done"}],"structuredContent":{"sum":"three"}}`,
			`{"resultType":"complete","structuredContent":[1,2]}`,
		} {
			call := p.read()
			answer(p, call, result)
		}
	}()
	ts, err := c.Tools(ctx)
	if err != nil || len(ts) != 1 {
		t.Fatalf("%v %v", ts, err)
	}
	call := func() tool.Result {
		r, err := ts[0].Call(ctx, json.RawMessage(`{}`), &tool.ToolContext{})
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	if r := call(); r.IsError || r.Flatten() != `structuredContent: {"sum":3}` {
		t.Errorf("conforming result: %+v", r)
	}
	if r := call(); !r.IsError || !strings.Contains(r.Flatten(), "does not match the tool's outputSchema") {
		t.Errorf("violating result: %+v", r)
	}
	if r := call(); !r.IsError || !strings.Contains(r.Flatten(), "outputSchema") {
		t.Errorf("a non-object where the schema wants an object: %+v", r)
	}
}

// Against a server that speaks both eras, the scripted frames show that a legacy
// client never probes and an auto client never sends initialize.
func TestDualEraFrames(t *testing.T) {
	t.Run("legacy", func(t *testing.T) {
		c, p, err := startEra(t, context.Background(), EraLegacy, func(p *peer) {
			req := p.read()
			if req["method"] != "initialize" {
				t.Errorf("first frame %v", req["method"])
			}
			answer(p, req, toolsInit)
			p.read()
		})
		if err != nil {
			t.Fatal(err)
		}
		if m := nextMethod(t, p, c); m != "probe" {
			t.Errorf("legacy client sent %q", m)
		}
	})
	t.Run("auto", func(t *testing.T) {
		c, p, err := startEra(t, context.Background(), EraAuto, func(p *peer) {
			req := p.read()
			if req["method"] != "server/discover" {
				t.Errorf("first frame %v", req["method"])
			}
			answer(p, req, `{"resultType":"complete","supportedVersions":["2026-07-28","2024-11-05"],"capabilities":{"tools":{}}}`)
		})
		if err != nil || c.Era() != EraModern {
			t.Fatalf("%v", err)
		}
		if m := nextMethod(t, p, c); m != "probe" {
			t.Errorf("auto client sent %q after the probe", m)
		}
	})
}
