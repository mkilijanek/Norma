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
	"sync"
	"time"

	"github.com/mkilijanek/Norma/llm"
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

type rpcResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      int             `json:"id"`
	Result  json.RawMessage `json:"result"`
	Error   *rpcError       `json:"error"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

func (e *rpcError) Error() string { return fmt.Sprintf("mcp rpc error %d: %s", e.Code, e.Message) }

// writeTimeout bounds one frame write. A server that stops reading its stdin
// fills the pipe and would otherwise block the write (and the caller) forever.
// A variable so tests can shorten it.
var writeTimeout = 30 * time.Second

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
	w       io.Writer
	abort   func() // unblocks a stuck write by tearing the transport down; may be nil
	wsem    chan struct{}
	mu      sync.Mutex // guards nextID, pending, err
	nextID  int
	pending map[int]chan rpcResponse
	err     error
	closeCh chan struct{}
	once    sync.Once
}

func newConn(r io.Reader, w io.Writer, abort func()) *conn {
	c := &conn{
		w: w, abort: abort,
		wsem:    make(chan struct{}, 1),
		pending: map[int]chan rpcResponse{},
		closeCh: make(chan struct{}),
	}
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
		var resp rpcResponse
		if err := json.Unmarshal(line, &resp); err != nil {
			continue // notifications / non-response frames are ignored
		}
		if resp.ID == 0 {
			continue
		}
		c.mu.Lock()
		ch := c.pending[resp.ID]
		delete(c.pending, resp.ID)
		c.mu.Unlock()
		if ch != nil {
			ch <- resp // buffered: never blocks
		}
	}
	cause := sc.Err()
	if cause == nil {
		cause = io.EOF
	}
	c.fail(cause)
}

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
	timer := time.NewTimer(writeTimeout)
	defer timer.Stop()
	select {
	case err := <-done:
		if err != nil {
			c.fail(fmt.Errorf("write: %w", err))
			return fmt.Errorf("mcp: write failed: %w", err)
		}
		return nil
	case <-ctx.Done():
		c.fail(fmt.Errorf("write interrupted: %w", ctx.Err()))
		return ctx.Err()
	case <-timer.C:
		c.fail(fmt.Errorf("write timed out after %s", writeTimeout))
		return fmt.Errorf("mcp: write timed out after %s; the server is not reading its input", writeTimeout)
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
}

type remoteTool struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
}

// initialize performs the MCP handshake.
func (c *Client) initialize(ctx context.Context) error {
	_, err := c.conn.call(ctx, "initialize", map[string]any{
		"protocolVersion": "2024-11-05",
		"capabilities":    map[string]any{},
		"clientInfo":      map[string]any{"name": "norma", "version": "0.2"},
	})
	if err != nil {
		return err
	}
	return c.conn.notify(ctx, "notifications/initialized", map[string]any{})
}

// Tools lists the server's tools and adapts them to CoreTools.
func (c *Client) Tools(ctx context.Context) ([]tool.CoreTool, error) {
	raw, err := c.conn.call(ctx, "tools/list", map[string]any{})
	if err != nil {
		return nil, err
	}
	var res struct {
		Tools []remoteTool `json:"tools"`
	}
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, err
	}
	out := make([]tool.CoreTool, 0, len(res.Tools))
	for _, rt := range res.Tools {
		out = append(out, c.wrap(rt))
	}
	return out, nil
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
			var args any
			if len(in) > 0 {
				_ = json.Unmarshal(in, &args)
			}
			raw, err := c.conn.call(ctx, "tools/call", map[string]any{"name": rt.Name, "arguments": args})
			if err != nil {
				return tool.Errorf("Error: " + err.Error()), nil
			}
			var res struct {
				Content []struct {
					Type string `json:"type"`
					Text string `json:"text"`
				} `json:"content"`
				IsError bool `json:"isError"`
			}
			if err := json.Unmarshal(raw, &res); err != nil {
				return tool.Errorf("Error: bad MCP response: " + err.Error()), nil
			}
			var text string
			for _, blk := range res.Content {
				text += blk.Text
			}
			return tool.Result{Content: []llm.ContentBlock{llm.TextBlock(tool.Capture(tc, text))}, IsError: res.IsError}, nil
		},
	})
}

// Close ends the connection and shuts down the transport. Calls still in flight
// return an error at once. It is safe to call more than once and from several
// goroutines; the transport is closed exactly once.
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
