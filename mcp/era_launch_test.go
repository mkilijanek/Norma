//go:build !windows

package mcp

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/tool"
)

func TestEraThroughBothLaunchPaths(t *testing.T) {
	shortGrace(t)
	t.Setenv("GO_WANT_MCP_HELPER", "1")
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	cmd, args := helperCommand(t)

	const (
		legacyOnly = "legacy-only"
		modernOnly = "modern-only"
		dual       = "dual"
	)
	type launch func(t *testing.T, kind, era string) (*Client, *fakeStdioBackend, error)
	local := func(t *testing.T, kind, era string) (*Client, *fakeStdioBackend, error) {
		t.Setenv("MCP_HELPER_ERA", map[string]string{legacyOnly: "", modernOnly: "modern", dual: "dual"}[kind])
		c, err := NewStdioClientWith(ctx, StdioOptions{Era: era}, "proc", cmd, nil, args...)
		return c, nil, err
	}
	backend := func(t *testing.T, kind, era string) (*Client, *fakeStdioBackend, error) {
		be := &fakeStdioBackend{modern: kind == modernOnly, dual: kind == dual}
		c, err := NewStdioClientWith(ctx, StdioOptions{Era: era, Backend: be}, "srv", "x", nil)
		return c, be, err
	}
	for name, l := range map[string]launch{"local process": local, "backend": backend} {
		for _, tc := range []struct {
			kind, era string
			want      string // "" = the connection must fail
		}{
			{legacyOnly, EraLegacy, EraLegacy}, {legacyOnly, "", EraLegacy}, {legacyOnly, EraAuto, EraLegacy}, {legacyOnly, EraModern, ""},
			{modernOnly, EraModern, EraModern}, {modernOnly, EraAuto, EraModern}, {modernOnly, EraLegacy, ""},
			// A server that speaks both: legacy stays legacy and never probes; auto and modern take the modern profile.
			{dual, EraLegacy, EraLegacy}, {dual, "", EraLegacy}, {dual, EraAuto, EraModern}, {dual, EraModern, EraModern},
		} {
			t.Run(name+"/"+tc.kind+"/"+tc.era, func(t *testing.T) {
				c, be, err := l(t, tc.kind, tc.era)
				if tc.want == "" {
					if err == nil {
						c.Close()
						t.Fatal("expected a failed connection")
					}
					return
				}
				if err != nil {
					t.Fatal(err)
				}
				defer c.Close()
				if c.Era() != tc.want {
					t.Fatalf("era %q, want %q", c.Era(), tc.want)
				}
				ts, err := c.Tools(ctx)
				if err != nil || len(ts) != 1 {
					t.Fatalf("%v %v", ts, err)
				}
				res, err := ts[0].Call(ctx, json.RawMessage(`{}`), &tool.ToolContext{})
				if err != nil || !strings.Contains(res.Flatten(), "echoed!") {
					t.Fatalf("%v %v", res.Flatten(), err)
				}
				if be == nil || tc.kind != dual {
					return
				}
				// What the dual server saw: the era chosen decides the opening, and the
				// other era's opening is never sent.
				seen := strings.Join(be.methods(), ",")
				switch tc.era {
				case EraLegacy, "":
					if strings.Contains(seen, "server/discover") || !strings.HasPrefix(seen, "initialize,notifications/initialized") {
						t.Errorf("legacy era sent %s", seen)
					}
				default:
					if strings.Contains(seen, "initialize") || !strings.HasPrefix(seen, "server/discover,tools/list") {
						t.Errorf("%s era sent %s", tc.era, seen)
					}
				}
			})
		}
	}
	// An unknown era is refused before anything is started.
	be := &fakeStdioBackend{}
	if _, err := NewStdioClientWith(ctx, StdioOptions{Era: "future", Backend: be}, "srv", "x", nil); err == nil || be.started() != 0 {
		t.Errorf("unknown era: err=%v starts=%d", err, be.started())
	}
}
