//go:build ignore

// mcp-reference-check connects mcp.Client to a real stdio MCP server in every
// era and checks discovery, a tool call, a tool that is refused for lack of a
// capability, and protocol cancellation. Run it through
// scripts/mcp-reference-check.sh, which installs the server.
//
//	go run scripts/mcp-reference-check.go /path/to/server/dist/index.js
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/mkilijanek/Norma/mcp"
	"github.com/mkilijanek/Norma/tool"
)

var failed bool

func check(era, what string, ok bool, detail string) {
	status := "ok  "
	if !ok {
		status, failed = "FAIL", true
	}
	fmt.Printf("%s %-6s %-34s %s\n", status, era, what, detail)
}

func call(t tool.CoreTool, timeout time.Duration, args string) (tool.Result, error, time.Duration) {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	start := time.Now()
	r, err := t.Call(ctx, json.RawMessage(args), &tool.ToolContext{})
	return r, err, time.Since(start)
}

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, "usage: mcp-reference-check SERVER_ENTRYPOINT.js")
		os.Exit(2)
	}
	// Era -> the era the connection must end up in.
	for _, tc := range []struct{ era, want string }{
		{mcp.EraLegacy, mcp.EraLegacy}, {mcp.EraAuto, mcp.EraModern}, {mcp.EraModern, mcp.EraModern},
	} {
		era := tc.era
		ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
		c, err := mcp.NewStdioClientWith(ctx, mcp.StdioOptions{Era: era}, "ref", "node", nil, os.Args[1], "stdio")
		if err != nil {
			check(era, "connect", false, err.Error())
			cancel()
			continue
		}
		check(era, "connect", c.Era() == tc.want && c.HasTools(), fmt.Sprintf("era=%s version=%s", c.Era(), c.ProtocolVersion()))
		ts, err := c.Tools(ctx)
		check(era, "tools/list", err == nil && len(ts) > 0, fmt.Sprintf("%d tools, err=%v", len(ts), err))
		by := map[string]tool.CoreTool{}
		for _, t := range ts {
			by[strings.TrimPrefix(t.Name(), "mcp__ref__")] = t
		}
		if t, ok := by["echo"]; ok {
			r, err, _ := call(t, 10*time.Second, `{"message":"hello"}`)
			check(era, "tools/call echo", err == nil && !r.IsError && r.Flatten() == "Echo: hello", fmt.Sprintf("%q", r.Flatten()))
		} else {
			check(era, "tools/call echo", false, "no echo tool")
		}
		if t, ok := by["trigger-elicitation-request"]; ok { // needs a client capability we do not declare
			r, err, _ := call(t, 10*time.Second, `{}`)
			check(era, "capability refusal is an error", err == nil && r.IsError && strings.Contains(r.Flatten(), "-32021"), strings.SplitN(r.Flatten(), "\n", 2)[0])
		}
		if t, ok := by["trigger-long-running-operation"]; ok {
			_, _, d := call(t, time.Second, `{"duration":20,"steps":5}`)
			check(era, "cancelled call returns promptly", d < 3*time.Second, d.Round(10*time.Millisecond).String())
			if e, ok := by["echo"]; ok {
				r, err, _ := call(e, 5*time.Second, `{"message":"after"}`)
				check(era, "connection usable after cancel", err == nil && r.Flatten() == "Echo: after", fmt.Sprintf("%q", r.Flatten()))
			}
		}
		c.Close()
		cancel()
	}
	if failed {
		os.Exit(1)
	}
}
