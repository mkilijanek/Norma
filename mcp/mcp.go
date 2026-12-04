// Package mcp integrates Model Context Protocol tools (FR-10). It speaks
// JSON-RPC 2.0 over a newline-delimited stdio transport to external MCP servers
// and also supports in-process servers (Go functions). Every MCP tool is
// adapted to a tool.CoreTool named mcp__<server>__<tool> (FR-10.2/10.3).
package mcp

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

// ToolName builds the three-segment MCP tool name.
func ToolName(server, name string) string { return "mcp__" + server + "__" + name }

// --- in-process server ---

// InProcessTool is a Go-native tool exposed under the MCP naming convention.
type InProcessTool struct {
	Name        string
	Description string
	Schema      map[string]any
	Handler     func(ctx context.Context, args json.RawMessage) (string, error)
}

// InProcessServer adapts a set of in-process tools to CoreTools (FR-10.3).
func InProcessServer(server string, tools []InProcessTool) []tool.CoreTool {
	out := make([]tool.CoreTool, 0, len(tools))
	for _, it := range tools {
		it := it
		out = append(out, tool.Build(tool.Spec{
			Name:        ToolName(server, it.Name),
			Description: it.Description,
			Schema:      it.Schema,
			Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
				return permission.AskUser("call MCP tool " + ToolName(server, it.Name) + "?")
			},
			Run: func(ctx context.Context, in json.RawMessage, tc *tool.ToolContext) (tool.Result, error) {
				text, err := it.Handler(ctx, in)
				if err != nil {
					return tool.Errorf("Error: " + err.Error()), nil
				}
				return tool.Text(tool.Capture(tc, text)), nil
			},
		}))
	}
	return out
}

// --- JSON-RPC transport ---

type rpcRequest struct {
	JSONRPC string `json:"jsonrpc"`
	ID      int    `json:"id,omitempty"`
	Method  string `json:"method"`
	Params  any    `json:"params,omitempty"`
}

// rpcResponse is what a pending call receives: a validated response, or the
// reason its frame could not be accepted (Err).
type rpcResponse struct {
	Result json.RawMessage
	Error  *rpcError
	Err    error // the frame addressed to this call was not a valid response
}

// rpcReply is a response this client sends to a request from the server.
type rpcReply struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Result  any             `json:"result,omitempty"`
	Error   *rpcError       `json:"error,omitempty"`
}

type rpcError struct {
	Code    int             `json:"code"`
	Message string          `json:"message"`
	Data    json.RawMessage `json:"data,omitempty"`
}

func (e *rpcError) Error() string { return fmt.Sprintf("mcp rpc error %d: %s", e.Code, e.Message) }

// ErrMalformedResponse marks a frame the server addressed to one of our calls
// that is not a valid JSON-RPC 2.0 response (wrong version, both or neither of
// result and error, a malformed error object), and an initialize result that
// lacks what the handshake requires. The call that frame answered fails with it;
// the connection stays usable.
var ErrMalformedResponse = errors.New("mcp: malformed response")

// ErrUnsupportedProtocolVersion is returned when the server selects a protocol
// revision this client does not implement. The connection is closed.
var ErrUnsupportedProtocolVersion = errors.New("mcp: unsupported protocol version")

// Protocol eras (https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning).
// The legacy era opens with an initialize handshake; the modern era (2026-07-28
// and later) has no handshake and carries its version and capabilities in the
// metadata of every request.
const (
	// EraLegacy speaks the initialize handshake. It is the default.
	EraLegacy = "legacy"
	// EraModern speaks the 2026-07-28 profile only and fails against a server that
	// does not: there is no fallback.
	EraModern = "modern"
	// EraAuto probes with server/discover, as the specification recommends for
	// stdio clients that support both eras, and falls back to the legacy
	// handshake only when the server does not answer like a modern one.
	EraAuto = "auto"
)

// protocolVersions lists, newest first, the legacy revisions this client
// implements. The first is offered in initialize; the server's choice must be in
// the list. Only 2024-11-05 is implemented: a later legacy revision is added only
// together with what differs in it.
var protocolVersions = []string{"2024-11-05"}

// modernVersions lists, newest first, the modern revisions this client implements.
var modernVersions = []string{"2026-07-28"}

// probeTimeout bounds how long auto waits for server/discover before taking the
// silence as a legacy server (a variable so tests can shorten it).
var probeTimeout = 5 * time.Second

func supportedVersion(v string) bool {
	for _, s := range protocolVersions {
		if s == v {
			return true
		}
	}
	return false
}

// JSON-RPC error codes of the modern profile.
const (
	codeMissingClientCapability = -32021
	codeUnsupportedVersion      = -32022
)

// maxPendingReplies bounds the replies queued for server-initiated requests; a
// server that floods requests faster than they can be written loses the excess.
const maxPendingReplies = 16

// writeTimeout bounds one frame write. A server that stops reading its stdin
// fills the pipe and would otherwise block the write (and the caller) forever.
// A variable so tests can shorten it.
var writeTimeout = 30 * time.Second

// writeSettle is how long a cancelled caller waits for a write that may just have
// finished before treating the frame as half written.
const writeSettle = 25 * time.Millisecond

// errClosed is the base error for a connection that has ended.
var errClosed = errors.New("mcp: connection closed")

// conn is a JSON-RPC 2.0 connection over a newline-delimited byte stream. It is
// transport-agnostic (stdio, pipe, socket) for testability.
//
// Lifecycle, which the stdio transport and any other (for example remote)
// transport must honour:
//   - A call registers a pending entry and always removes it again, whatever the
//     outcome: response, error, context cancellation, write failure or close.
//   - Writes are serialized by a semaphore that is NOT the state mutex, so a
//     blocked write never stops the read loop from delivering responses. Waiting
//     for the semaphore is cancellable.
//   - A write that fails, times out or is cancelled part-way may have left half a
//     frame on the wire, so the connection is then unusable: it is failed (all
//     pending calls return an error, later calls fail fast) and the transport's
//     abort function is invoked to unblock the stuck write (for stdio: close the
//     pipe and kill the server's process group).
//   - Failing is idempotent and safe to call concurrently.
type conn struct {
	w        io.Writer
	abort    func() // unblocks a stuck write by tearing the transport down; may be nil
	wsem     chan struct{}
	mu       sync.Mutex // guards nextID, pending, err
	nextID   int
	pending  map[int]chan rpcResponse
	err      error
	closeCh  chan struct{}
	once     sync.Once
	replies  chan rpcReply  // answers to server-initiated requests, written by replyLoop
	modern   atomic.Bool    // the modern era: a server request is a violation and is not answered
	bg       sync.WaitGroup // background cancellation writes, so tests can wait for them
	wTimeout time.Duration  // writeTimeout as it was when the connection was made
}

func newConn(r io.Reader, w io.Writer, abort func()) *conn {
	c := &conn{
		w: w, abort: abort,
		wsem:     make(chan struct{}, 1),
		pending:  map[int]chan rpcResponse{},
		closeCh:  make(chan struct{}),
		replies:  make(chan rpcReply, maxPendingReplies),
		wTimeout: writeTimeout,
	}
	go c.replyLoop()
	go c.readLoop(r)
	return c
}

// fail ends the connection with cause. Pending calls observe closeCh; the
// transport is aborted exactly once.
func (c *conn) fail(cause error) { c.end(cause, true) }

// end ends the connection. abort=false is for an orderly Close, where the
// transport is shut down gracefully by its owner instead of being torn down.
func (c *conn) end(cause error, abort bool) {
	c.once.Do(func() {
		c.mu.Lock()
		c.err = cause
		c.mu.Unlock()
		close(c.closeCh)
		if abort && c.abort != nil {
			c.abort()
		}
	})
}

// closedErr is the error returned to callers once the connection has ended.
func (c *conn) closedErr() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.err == nil || errors.Is(c.err, errClosed) {
		return errClosed
	}
	return fmt.Errorf("%w: %v", errClosed, c.err)
}

func (c *conn) readLoop(r io.Reader) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64*1024), 8*1024*1024)
	for sc.Scan() {
		line := sc.Bytes()
		if len(line) == 0 {
			continue
		}
		c.dispatch(line)
	}
	cause := sc.Err()
	if cause == nil {
		cause = io.EOF
	}
	c.fail(cause)
}

// dispatch classifies one frame before routing it. A frame with a method is a
// request (with an id) or a notification (without), whatever its id is, so a
// server request can never complete one of our calls. Only a frame without a
// method is a response. A line that is not a JSON object cannot be attributed to
// a call and is ignored, since servers sometimes log to stdout.
func (c *conn) dispatch(line []byte) {
	var m map[string]json.RawMessage
	if json.Unmarshal(line, &m) != nil || m == nil {
		return
	}
	id, hasID := m["id"]
	hasID = hasID && string(id) != "null"
	if raw, ok := m["method"]; ok {
		var method string
		if json.Unmarshal(raw, &method) != nil || method == "" || !hasID {
			return // a notification, or a request too broken to answer
		}
		c.answerRequest(id, method)
		return
	}
	if !hasID {
		return // a response must carry the id of its request
	}
	n, ok := intID(id)
	if !ok {
		return // not an id this client issued
	}
	c.mu.Lock()
	ch := c.pending[n]
	delete(c.pending, n)
	c.mu.Unlock()
	if ch != nil {
		ch <- checkResponse(m) // buffered: never blocks
	}
}

// intID parses a JSON number id. A string id is not one of ours.
func intID(raw json.RawMessage) (int, bool) {
	if len(raw) == 0 || raw[0] == '"' {
		return 0, false
	}
	n, err := strconv.Atoi(string(raw))
	return n, err == nil
}

// checkResponse validates the envelope of a response: JSON-RPC 2.0, exactly one
// of result and error, and a well-formed error object.
func checkResponse(m map[string]json.RawMessage) rpcResponse {
	bad := func(format string, a ...any) rpcResponse {
		return rpcResponse{Err: fmt.Errorf("%w: %s", ErrMalformedResponse, fmt.Sprintf(format, a...))}
	}
	var version string
	if json.Unmarshal(m["jsonrpc"], &version) != nil || version != "2.0" {
		return bad(`"jsonrpc" is %s, want "2.0"`, orMissing(m["jsonrpc"]))
	}
	result, hasResult := m["result"]
	errRaw, hasError := m["error"]
	switch {
	case hasResult && hasError:
		return bad("both result and error are present")
	case !hasResult && !hasError:
		return bad("neither result nor error is present")
	case hasResult:
		return rpcResponse{Result: result}
	}
	var e struct {
		Code    *int            `json:"code"`
		Message *string         `json:"message"`
		Data    json.RawMessage `json:"data"`
	}
	if json.Unmarshal(errRaw, &e) != nil || e.Code == nil || e.Message == nil {
		return bad("error must be an object with an integer code and a string message")
	}
	return rpcResponse{Error: &rpcError{Code: *e.Code, Message: *e.Message, Data: e.Data}}
}

func orMissing(raw json.RawMessage) string {
	if len(raw) == 0 {
		return "missing"
	}
	if len(raw) > 40 {
		raw = raw[:40]
	}
	return string(raw)
}

// answerRequest queues the reply to a request from the server. This client
// advertises no server-facing capabilities, so it answers ping and refuses
// everything else with "method not found" (JSON-RPC requires some response).
func (c *conn) answerRequest(id json.RawMessage, method string) {
	if c.modern.Load() {
		// The modern profile forbids server-to-client requests and forbids the
		// client to write responses, so there is nothing legal to say.
		return
	}
	reply := rpcReply{JSONRPC: "2.0", ID: append(json.RawMessage(nil), id...)}
	if method == "ping" {
		reply.Result = struct{}{}
	} else {
		reply.Error = &rpcError{Code: -32601, Message: "method not found"}
	}
	select {
	case c.replies <- reply:
	default: // flooded: drop rather than block the read loop
	}
}

// replyLoop writes the queued replies. It is separate from the read loop so a
// stuck write never stops responses to our own calls from being delivered; a
// failed write ends the connection like any other.
func (c *conn) replyLoop() {
	for {
		select {
		case <-c.closeCh:
			return
		case r := <-c.replies:
			if err := c.send(context.Background(), r); err != nil {
				return
			}
		}
	}
}

// cancelRequest sends notifications/cancelled for a request whose caller gave up.
// Best effort: bounded, and skipped once the connection has ended.
func (c *conn) cancelRequest(id int, cause error) {
	select {
	case <-c.closeCh:
		return
	default:
	}
	ctx, cancel := context.WithTimeout(context.Background(), cancelTimeout)
	defer cancel()
	_ = c.notify(ctx, "notifications/cancelled", map[string]any{"requestId": id, "reason": cause.Error()})
}

// cancelTimeout bounds one cancellation write.
var cancelTimeout = 5 * time.Second

func (c *conn) notify(ctx context.Context, method string, params any) error {
	return c.send(ctx, rpcRequest{JSONRPC: "2.0", Method: method, Params: params})
}

func (c *conn) call(ctx context.Context, method string, params any) (json.RawMessage, error) {
	select {
	case <-c.closeCh:
		return nil, c.closedErr()
	default:
	}
	c.mu.Lock()
	c.nextID++
	id := c.nextID
	ch := make(chan rpcResponse, 1)
	c.pending[id] = ch
	c.mu.Unlock()
	// Whatever happens next, the entry must not outlive this call.
	defer func() {
		c.mu.Lock()
		delete(c.pending, id)
		c.mu.Unlock()
	}()

	if err := c.send(ctx, rpcRequest{JSONRPC: "2.0", ID: id, Method: method, Params: params}); err != nil {
		return nil, err
	}
	select {
	case <-ctx.Done():
		// The request is on the wire: tell the server we stopped waiting. Local
		// cleanup does not depend on it (the pending entry is removed above and a
		// late response is ignored). initialize may not be cancelled, and the
		// internal era probe stays quiet.
		if method != "initialize" && method != "server/discover" {
			c.bg.Add(1)
			go func() { defer c.bg.Done(); c.cancelRequest(id, ctx.Err()) }()
		}
		return nil, ctx.Err()
	case <-c.closeCh:
		// A response that raced with the close is still honoured.
		select {
		case resp := <-ch:
			return result(resp)
		default:
		}
		return nil, c.closedErr()
	case resp := <-ch:
		return result(resp)
	}
}

func result(resp rpcResponse) (json.RawMessage, error) {
	if resp.Err != nil {
		return nil, resp.Err
	}
	if resp.Error != nil {
		return nil, resp.Error
	}
	return resp.Result, nil
}

// send writes one frame, bounded by ctx and writeTimeout.
func (c *conn) send(ctx context.Context, v any) error {
	data, err := json.Marshal(v)
	if err != nil {
		return err
	}
	data = append(data, '\n')

	// Wait for our turn to write. Giving up here writes nothing, so the stream is
	// intact and the connection stays usable.
	select {
	case c.wsem <- struct{}{}:
	case <-ctx.Done():
		return ctx.Err()
	case <-c.closeCh:
		return c.closedErr()
	}
	// From here the write runs in its own goroutine, which releases the semaphore
	// only when the Write really returns, so two frames can never interleave.
	done := make(chan error, 1)
	go func() {
		_, err := c.w.Write(data)
		<-c.wsem
		done <- err
	}()
	timer := time.NewTimer(c.wTimeout)
	defer timer.Stop()
	finished := func(err error) error {
		if err != nil {
			c.fail(fmt.Errorf("write: %w", err))
			return fmt.Errorf("mcp: write failed: %w", err)
		}
		return nil
	}
	select {
	case err := <-done:
		return finished(err)
	case <-ctx.Done():
		// A write that completed a moment before the caller gave up has left a whole
		// frame on the wire: the connection is intact, and the caller's own select
		// handles the cancellation (and tells the server). Only an unfinished write
		// leaves half a frame.
		select {
		case err := <-done:
			return finished(err)
		case <-time.After(writeSettle): // the writer may be a scheduling quantum away from reporting
		}
		c.fail(fmt.Errorf("write interrupted: %w", ctx.Err()))
		return ctx.Err()
	case <-timer.C:
		c.fail(fmt.Errorf("write timed out after %s", c.wTimeout))
		return fmt.Errorf("mcp: write timed out after %s; the server is not reading its input", c.wTimeout)
	case <-c.closeCh:
		return c.closedErr()
	}
}

// --- client ---

// Client is a connection to one MCP server.
type Client struct {
	server    string
	conn      *conn
	closer    io.Closer
	closeOnce sync.Once
	closeErr  error

	era      string // EraLegacy or EraModern, once the handshake has settled it
	version  string // negotiated protocol revision
	hasTools bool   // the server declared the tools capability
}

// Era reports which protocol era the connection speaks: EraLegacy or EraModern.
func (c *Client) Era() string { return c.era }

// ProtocolVersion is the protocol revision negotiated with the server.
func (c *Client) ProtocolVersion() string { return c.version }

// HasTools reports whether the server declared the tools capability. Without it
// Tools returns an empty list and never sends tools/list.
func (c *Client) HasTools() bool { return c.hasTools }

type remoteTool struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
	// OutputSchema is declared by revisions with structured output; when present,
	// a result's structuredContent is validated against it. It is not advertised
	// to the model.
	OutputSchema map[string]any `json:"outputSchema"`
}

// initialize performs the MCP handshake and checks the server's answer: it must
// select a revision this client implements (otherwise the connection is
// refused, as the specification asks) and says whether it offers tools.
func (c *Client) initialize(ctx context.Context) error {
	raw, err := c.conn.call(ctx, "initialize", map[string]any{
		"protocolVersion": protocolVersions[0],
		"capabilities":    map[string]any{},
		"clientInfo":      map[string]any{"name": "norma", "version": "0.2"},
	})
	if err != nil {
		return err
	}
	var res struct {
		ProtocolVersion string                     `json:"protocolVersion"`
		Capabilities    map[string]json.RawMessage `json:"capabilities"`
	}
	if err := json.Unmarshal(raw, &res); err != nil || res.ProtocolVersion == "" {
		return fmt.Errorf("%w: initialize result must be an object with a protocolVersion", ErrMalformedResponse)
	}
	if !supportedVersion(res.ProtocolVersion) {
		return fmt.Errorf("%w: server selected %q, this client implements %v", ErrUnsupportedProtocolVersion, res.ProtocolVersion, protocolVersions)
	}
	c.version = res.ProtocolVersion
	c.era = EraLegacy
	if t, ok := res.Capabilities["tools"]; ok && string(t) != "null" {
		c.hasTools = true
	}
	return c.conn.notify(ctx, "notifications/initialized", map[string]any{})
}

// handshake settles the era and negotiates the revision. EraLegacy (and the
// empty string) is the initialize handshake; EraModern is server/discover alone;
// EraAuto probes with server/discover and falls back to initialize.
func (c *Client) handshake(ctx context.Context, era string) error {
	switch era {
	case "", EraLegacy:
		return c.initialize(ctx)
	case EraModern:
		return c.discover(ctx)
	case EraAuto:
		pctx, cancel := context.WithTimeout(ctx, probeTimeout)
		err := c.discover(pctx)
		cancel()
		if err == nil {
			return nil
		}
		// A caller that gave up, or a connection that ended, is not a legacy
		// answer; neither is a modern server that refuses us: it was recognised
		// as modern, and the specification forbids falling back then.
		if ctx.Err() != nil || errors.Is(err, errClosed) || isModernRefusal(err) {
			return err
		}
		// Any other outcome (an error, a malformed answer, or silence) means a
		// legacy server. Only the side-effect-free probe has been sent, so the
		// handshake below is the first request that can change anything.
		return c.initialize(ctx)
	}
	return fmt.Errorf("mcp: unknown protocol era %q (want %q, %q or %q)", era, EraLegacy, EraModern, EraAuto)
}

// isModernRefusal reports whether err is a modern-profile error that identifies
// the peer as a modern server (so the legacy fallback must not follow).
func isModernRefusal(err error) bool {
	if errors.Is(err, ErrUnsupportedProtocolVersion) {
		return true
	}
	var re *rpcError
	return errors.As(err, &re) && (re.Code == codeUnsupportedVersion || re.Code == codeMissingClientCapability)
}

// requestMeta is the per-request metadata the modern profile requires. This
// client implements no optional client capability, so it advertises none.
func (c *Client) requestMeta(version string) map[string]any {
	return map[string]any{
		"io.modelcontextprotocol/protocolVersion":    version,
		"io.modelcontextprotocol/clientInfo":         map[string]any{"name": "norma", "version": "0.2"},
		"io.modelcontextprotocol/clientCapabilities": map[string]any{},
	}
}

// discover is the modern profile's opening request. server/discover has no side
// effect, so it is also the only thing a probe sends. A server that does not
// support the version we ask for answers -32022 with the versions it supports; we
// pick one we implement and ask again, or give up if there is none.
func (c *Client) discover(ctx context.Context) error {
	version := modernVersions[0]
	var tried []string
	for {
		tried = append(tried, version)
		raw, err := c.conn.call(ctx, "server/discover", map[string]any{"_meta": c.requestMeta(version)})
		var re *rpcError
		if errors.As(err, &re) && re.Code == codeUnsupportedVersion {
			var d struct {
				Supported []string `json:"supported"`
			}
			if json.Unmarshal(re.Data, &d) != nil || len(d.Supported) == 0 {
				return fmt.Errorf("%w: the server refused version %q without saying which it supports", ErrUnsupportedProtocolVersion, version)
			}
			next := pickVersion(modernVersions, d.Supported)
			if next == "" || contains(tried, next) {
				return fmt.Errorf("%w: the server supports %v, this client implements %v", ErrUnsupportedProtocolVersion, d.Supported, modernVersions)
			}
			version = next
			continue
		}
		if err != nil {
			return err
		}
		var res struct {
			ResultType        string                     `json:"resultType"`
			SupportedVersions []string                   `json:"supportedVersions"`
			Capabilities      map[string]json.RawMessage `json:"capabilities"`
		}
		if err := json.Unmarshal(raw, &res); err != nil || len(res.SupportedVersions) == 0 {
			return fmt.Errorf("%w: server/discover result must be an object with supportedVersions", ErrMalformedResponse)
		}
		if res.ResultType != "" && res.ResultType != "complete" {
			return fmt.Errorf("%w: server/discover answered with resultType %q", ErrMalformedResponse, truncate(res.ResultType, 60))
		}
		chosen := pickVersion(modernVersions, res.SupportedVersions)
		if chosen == "" {
			return fmt.Errorf("%w: the server supports %v, this client implements %v", ErrUnsupportedProtocolVersion, res.SupportedVersions, modernVersions)
		}
		c.version, c.era = chosen, EraModern
		c.conn.modern.Store(true)
		if t, ok := res.Capabilities["tools"]; ok && string(t) != "null" {
			c.hasTools = true
		}
		return nil // no initialized notification: the modern profile has none
	}
}

// pickVersion returns the first of ours (newest first) that the peer lists.
func pickVersion(ours, theirs []string) string {
	for _, o := range ours {
		if contains(theirs, o) {
			return o
		}
	}
	return ""
}

func contains(list []string, v string) bool {
	for _, x := range list {
		if x == v {
			return true
		}
	}
	return false
}

// call sends a request with the metadata the era requires: in the modern era
// every request carries the version and capabilities in params._meta.
func (c *Client) call(ctx context.Context, method string, params map[string]any) (json.RawMessage, error) {
	if c.era == EraModern {
		params["_meta"] = c.requestMeta(c.version)
	}
	return c.conn.call(ctx, method, params)
}

// Discovery limits. A server that pages forever, or answers with an unbounded
// catalog, ends discovery as incomplete instead of exhausting the host. Variables
// so tests can lower them.
var (
	maxToolPages   = 100
	maxToolEntries = 10000
)

// ErrIncompleteDiscovery marks a Tools result that is only part of the server's
// catalog. Tools then returns the tools of the pages read so far together with
// this error (wrapping the cause: a page error, ErrRepeatedCursor, a limit, or
// the cancelled context), so a host cannot mistake the list for the full one.
var ErrIncompleteDiscovery = errors.New("mcp: tool discovery incomplete")

// ErrRepeatedCursor is the cause when a server returns a cursor it already
// returned, which would loop forever.
var ErrRepeatedCursor = errors.New("mcp: tools/list repeated a cursor")

// ErrDiscoveryLimit is the cause when discovery hits maxToolPages or maxToolEntries.
var ErrDiscoveryLimit = errors.New("mcp: tools/list exceeds the discovery limits")

// Tools lists the server's tools and adapts them to CoreTools, following the
// opaque nextCursor of each page in order. A single-page server behaves as
// before. If a later page fails, the cursor repeats, a limit is hit or ctx ends,
// the tools read so far are returned together with an error wrapping
// ErrIncompleteDiscovery; a failure of the first page returns no tools.
func (c *Client) Tools(ctx context.Context) ([]tool.CoreTool, error) {
	if !c.hasTools {
		return nil, nil // the server did not declare tools; asking would be a protocol error
	}
	var out []tool.CoreTool
	seen := map[string]bool{}
	cursor, haveCursor := "", false
	pagesRead := 0
	for page := 1; ; page++ {
		incomplete := func(cause error) ([]tool.CoreTool, error) {
			if pagesRead == 0 {
				return nil, cause
			}
			return out, fmt.Errorf("%w after %d tools on %d page(s): %w", ErrIncompleteDiscovery, len(out), pagesRead, cause)
		}
		if err := ctx.Err(); err != nil {
			return incomplete(err)
		}
		params := map[string]any{}
		if haveCursor {
			params["cursor"] = cursor
		}
		raw, err := c.call(ctx, "tools/list", params)
		if err != nil {
			return incomplete(err)
		}
		var res struct {
			ResultType string          `json:"resultType"`
			Tools      []remoteTool    `json:"tools"`
			NextCursor json.RawMessage `json:"nextCursor"`
		}
		if err := json.Unmarshal(raw, &res); err != nil {
			return incomplete(fmt.Errorf("%w: tools/list result: %v", ErrMalformedResponse, err))
		}
		if res.ResultType != "" && res.ResultType != "complete" {
			return incomplete(fmt.Errorf("%w: tools/list answered with resultType %q", ErrMalformedResponse, truncate(res.ResultType, 60)))
		}
		next, more := "", false
		if n := string(res.NextCursor); n != "" && n != "null" {
			if err := json.Unmarshal(res.NextCursor, &next); err != nil {
				return incomplete(fmt.Errorf("%w: nextCursor must be a string", ErrMalformedResponse))
			}
			// The modern profile makes an empty cursor a valid one; before it, an
			// empty cursor meant the end.
			more = next != "" || c.era == EraModern
		}
		if len(out)+len(res.Tools) > maxToolEntries {
			return incomplete(fmt.Errorf("%w: more than %d tools", ErrDiscoveryLimit, maxToolEntries))
		}
		for _, rt := range res.Tools {
			out = append(out, c.wrap(rt))
		}
		pagesRead++
		if !more {
			return out, nil
		}
		if seen[next] || (haveCursor && next == cursor) {
			return incomplete(fmt.Errorf("%w: %q", ErrRepeatedCursor, truncate(next, 40)))
		}
		if page >= maxToolPages {
			return incomplete(fmt.Errorf("%w: more than %d pages", ErrDiscoveryLimit, maxToolPages))
		}
		seen[next] = true
		cursor, haveCursor = next, true
	}
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}

func (c *Client) wrap(rt remoteTool) tool.CoreTool {
	schema := rt.InputSchema
	if schema == nil {
		schema = map[string]any{"type": "object"}
	}
	full := ToolName(c.server, rt.Name)
	return tool.Build(tool.Spec{
		Name:        full,
		Description: rt.Description,
		Schema:      schema,
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.AskUser("call MCP tool " + full + "?")
		},
		Run: func(ctx context.Context, in json.RawMessage, tc *tool.ToolContext) (tool.Result, error) {
			// Invalid arguments are refused before anything is sent.
			args, err := outboundArguments(in)
			if err != nil {
				return tool.Errorf("Error: invalid arguments for " + full + ": " + err.Error()), nil
			}
			if err := tool.ValidateInput(schema, args); err != nil {
				return tool.Errorf("Error: invalid arguments for " + full + ": " + err.Error()), nil
			}
			raw, err := c.call(ctx, "tools/call", map[string]any{"name": rt.Name, "arguments": args})
			if err != nil {
				return tool.Errorf("Error: " + err.Error()), nil
			}
			return decodeToolResult(raw, rt.OutputSchema, tc), nil
		},
	})
}

// Close ends the connection and shuts down the transport. Calls still in flight
// return an error at once. It is safe to call more than once and from several
// goroutines; the transport is closed exactly once, and every call returns the
// same result.
//
// For a server started through a backend, the result is nil only when the backend
// confirmed the end of the program; otherwise the error wraps ErrCleanupUnconfirmed
// (see there). A local server's Close returns nil.
func (c *Client) Close() error {
	if c.conn != nil {
		c.conn.end(errClosed, false) // the closer below does the (graceful) teardown
	}
	if c.closer == nil {
		return nil
	}
	c.closeOnce.Do(func() { c.closeErr = c.closer.Close() })
	return c.closeErr
}
