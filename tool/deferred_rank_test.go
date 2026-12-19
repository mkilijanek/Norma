package tool

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"testing"
)

// namedTool is a deferred tool with a given name, description and schema.
func namedTool(name, desc string, schema map[string]any) CoreTool {
	if schema == nil {
		schema = map[string]any{"type": "object", "properties": map[string]any{}}
	}
	return Build(Spec{
		Name:        name,
		Description: desc,
		Schema:      schema,
		Run: func(context.Context, json.RawMessage, *ToolContext) (Result, error) {
			return Text("ran " + name), nil
		},
	})
}

// searchOrder returns the names of the "## <name>" entries of a search result,
// in order.
func searchOrder(txt string) []string {
	var out []string
	for _, line := range strings.Split(txt, "\n") {
		if name, ok := strings.CutPrefix(line, "## "); ok {
			out = append(out, name)
		}
	}
	return out
}

func runSearch(t *testing.T, search CoreTool, query string) string {
	t.Helper()
	in, _ := json.Marshal(map[string]string{"query": query})
	r, err := search.Call(context.Background(), in, nil)
	if err != nil || r.IsError {
		t.Fatalf("search %q: err=%v result=%+v", query, err, r)
	}
	return r.Content[0].Text
}

func TestSearchExtraToolsRanking(t *testing.T) {
	tools := []CoreTool{
		namedTool("mcp__alpha__list_projects", "List projects on alpha.", nil),
		namedTool("mcp__beta__list_projects", "List projects on beta.", nil),
		namedTool("mcp__beta__list_projects_archived", "List archived projects.", nil),
		namedTool("mcp__gamma__search", "Find things; can list projects too.", nil),
		namedTool("list_projects", "Local project lister.", nil),
		namedTool("mcp__café__lire_données", "Lit les DONNÉES du café.", nil),
		namedTool("not_deferred_projects", "Never surfaces.", nil),
	}
	reg := NewRegistry(tools...)
	var deferred []string
	for _, tl := range tools {
		if tl.Name() != "not_deferred_projects" {
			deferred = append(deferred, tl.Name())
		}
	}
	// Duplicates and names missing from the registry must not surface twice or at all.
	deferred = append(deferred, "mcp__alpha__list_projects", "mcp__missing__tool")
	search := NewSearchExtraTools(reg, deferred)

	cases := []struct {
		name, query string
		want        []string
	}{
		{"select exact full name resolves alone", "select:list_projects", []string{"list_projects"}},
		{"select short name is ambiguous across servers", "select:LIST_PROJECTS", []string{
			"list_projects", "mcp__alpha__list_projects", "mcp__beta__list_projects", "mcp__beta__list_projects_archived"}},
		{"select multiple, deduplicated and ranked", "select:mcp__beta__list_projects,mcp__alpha__list_projects,mcp__beta__list_projects",
			[]string{"mcp__alpha__list_projects", "mcp__beta__list_projects"}},
		{"keyword exact full name ranks first", "mcp__beta__list_projects", []string{
			"mcp__beta__list_projects", "mcp__beta__list_projects_archived"}},
		{"keyword exact, then short name, then name", "list_projects", []string{
			"list_projects", "mcp__alpha__list_projects", "mcp__beta__list_projects", "mcp__beta__list_projects_archived"}},
		{"keywords in name before description", "list projects", []string{
			"list_projects", "mcp__alpha__list_projects", "mcp__beta__list_projects", "mcp__beta__list_projects_archived", "mcp__gamma__search"}},
		{"unicode case folding", "CAFÉ données", []string{"mcp__café__lire_données"}},
		{"unicode exact name", "mcp__café__lire_données", []string{"mcp__café__lire_données"}},
		{"non-deferred and unknown never surface", "select:not_deferred_projects,mcp__missing__tool", nil},
		{"non-deferred keyword never surfaces", "never surfaces", nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			txt := runSearch(t, search, tc.query)
			if len(tc.want) == 0 {
				if !strings.Contains(txt, "No matching") {
					t.Fatalf("want no match, got:\n%s", txt)
				}
				return
			}
			if got := searchOrder(txt); strings.Join(got, ",") != strings.Join(tc.want, ",") {
				t.Fatalf("order\n got %v\nwant %v", got, tc.want)
			}
			if again := runSearch(t, search, tc.query); again != txt {
				t.Fatal("search is not deterministic")
			}
		})
	}
}

func TestSearchExtraToolsKeywordTiers(t *testing.T) {
	reg := NewRegistry(
		namedTool("mcp__a__zeta", "Mentions widget in the description.", nil),
		namedTool("mcp__b__widget_get", "Gets one.", nil),
		namedTool("mcp__c__widget", "Short name equals the query.", nil),
	)
	search := NewSearchExtraTools(reg, []string{"mcp__a__zeta", "mcp__b__widget_get", "mcp__c__widget"})
	got := searchOrder(runSearch(t, search, "widget"))
	want := []string{"mcp__c__widget", "mcp__b__widget_get", "mcp__a__zeta"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("tiers\n got %v\nwant %v", got, want)
	}
}

func TestSearchExtraToolsBoundedThousandTools(t *testing.T) {
	var tools []CoreTool
	var names []string
	for i := 0; i < 1000; i++ {
		n := fmt.Sprintf("mcp__srv%03d__tool_%04d", i%37, i)
		names = append(names, n)
		tools = append(tools, namedTool(n, fmt.Sprintf("Shared keyword tool number %d.", i), map[string]any{
			"type":       "object",
			"properties": map[string]any{"x": map[string]any{"type": "string", "description": strings.Repeat("d", i%200)}},
		}))
	}
	sorted := append([]string(nil), names...)
	sort.Strings(sorted)
	reg := NewRegistry(tools...)
	opts := SearchExtraToolsOptions{MaxResults: 5, MaxBytes: 4096}
	search := NewSearchExtraToolsWithOptions(reg, names, opts)

	txt := runSearch(t, search, "shared keyword")
	if !strings.HasPrefix(txt, "Found 1000 deferred tool(s).") {
		t.Fatalf("header should count all matches:\n%.200s", txt)
	}
	entries := searchOrder(txt)
	if len(entries) == 0 || len(entries) > opts.MaxResults {
		t.Fatalf("want 1..%d full entries, got %d", opts.MaxResults, len(entries))
	}
	for i, e := range entries {
		if e != sorted[i] {
			t.Fatalf("entry %d = %s, want %s (ties sorted by name)", i, e, sorted[i])
		}
	}
	// Everything after the fixed first line, remainder count included, stays
	// within MaxBytes.
	if body := txt[strings.Index(txt, "\n")+1:]; len(body) > opts.MaxBytes {
		t.Fatalf("body %d bytes > budget %d", len(body), opts.MaxBytes)
	}
	if !strings.Contains(txt, "More matches (names only") || !strings.Contains(txt, "more match(es) not shown") {
		t.Fatalf("bounded result must list candidates and the remainder:\n%s", txt)
	}
	if n := strings.Count(txt, "\nmcp__"); n == 0 || n > maxSearchCandidateNames {
		t.Fatalf("names-only list has %d names, want 1..%d", n, maxSearchCandidateNames)
	}
	if again := runSearch(t, search, "shared keyword"); again != txt {
		t.Fatal("bounded search is not deterministic")
	}

	// MaxResults alone still caps the names-only list.
	countOnly := NewSearchExtraToolsWithOptions(reg, names, SearchExtraToolsOptions{MaxResults: 3})
	txt = runSearch(t, countOnly, "shared")
	if n := len(searchOrder(txt)); n != 3 {
		t.Fatalf("want 3 entries, got %d", n)
	}
	if n := strings.Count(txt, "\nmcp__"); n != maxSearchCandidateNames {
		t.Fatalf("want %d candidate names, got %d", maxSearchCandidateNames, n)
	}
	if !strings.Contains(txt, fmt.Sprintf("\n%d more match(es) not shown", 1000-3-maxSearchCandidateNames)) {
		t.Fatalf("missing remainder count:\n%s", txt[len(txt)-200:])
	}

	// An exact name is found among 1000 tools under tight bounds.
	exact := names[777]
	tight := NewSearchExtraToolsWithOptions(reg, names, SearchExtraToolsOptions{MaxResults: 1, MaxBytes: 1024})
	for _, q := range []string{exact, "select:" + exact} {
		if got := searchOrder(runSearch(t, tight, q)); len(got) != 1 || got[0] != exact {
			t.Fatalf("exact lookup %q: got %v", q, got)
		}
	}
}

func TestSearchExtraToolsOversizedSchema(t *testing.T) {
	big := map[string]any{"type": "object", "properties": map[string]any{
		"blob": map[string]any{"type": "string", "description": strings.Repeat("é", 2000)},
	}}
	reg := NewRegistry(
		namedTool("mcp__x__huge", "Huge schema.", big),
		namedTool("mcp__x__small", "Small schema.", nil),
	)
	deferred := []string{"mcp__x__huge", "mcp__x__small"}
	search := NewSearchExtraToolsWithOptions(reg, deferred, SearchExtraToolsOptions{MaxBytes: 1000})

	for _, q := range []string{"select:mcp__x__huge", "mcp__x"} {
		txt := runSearch(t, search, q)
		if !strings.Contains(txt, "## mcp__x__huge\nschema omitted:") {
			t.Fatalf("%q: oversized schema must be reported as omitted:\n%s", q, txt)
		}
		if strings.Contains(txt, "ééé") {
			t.Fatalf("%q: oversized schema leaked into the result", q)
		}
		for _, line := range strings.Split(txt, "\n") {
			if s, ok := strings.CutPrefix(line, "params schema: "); ok && !json.Valid([]byte(s)) {
				t.Fatalf("%q: invalid schema JSON emitted: %s", q, s)
			}
		}
	}
	// The small tool still comes back whole next to the omitted one.
	if txt := runSearch(t, search, "mcp__x"); !strings.Contains(txt, "## mcp__x__small\nSmall schema.\nparams schema: {") {
		t.Fatalf("small schema missing:\n%s", txt)
	}
	// Unbounded search keeps returning the full schema.
	if txt := runSearch(t, NewSearchExtraTools(reg, deferred), "select:mcp__x__huge"); !strings.Contains(txt, "params schema: {") {
		t.Fatalf("unbounded search must return the schema:\n%.200s", txt)
	}
}

// A tool found by search is still only runnable when unlocked: search never
// unlocks, and an unknown name stays unknown.
func TestSearchExtraToolsDoesNotUnlock(t *testing.T) {
	reg := NewRegistry(echoTool())
	unlock := NewUnlockSet()
	search := NewSearchExtraToolsWithOptions(reg, []string{"echo"}, SearchExtraToolsOptions{MaxResults: 1, MaxBytes: 2048})
	if txt := runSearch(t, search, "select:echo"); !strings.Contains(txt, "## echo") {
		t.Fatalf("echo not found:\n%s", txt)
	}
	if unlock.Has("echo") {
		t.Fatal("search must not unlock")
	}
	exec := NewExecuteExtraTool(reg, unlock)
	tc := directDispatch(reg)
	r, _ := exec.Call(context.Background(), json.RawMessage(`{"tool_name":"echo","params":{"msg":"hi"}}`), tc)
	if !r.IsError || !strings.Contains(r.Content[0].Text, "not unlocked") {
		t.Fatalf("searched tool must stay locked, got %+v", r)
	}
	r, _ = exec.Call(context.Background(), json.RawMessage(`{"tool_name":"mcp__nope__x","params":{}}`), tc)
	if !r.IsError || !strings.Contains(r.Content[0].Text, "unknown tool") {
		t.Fatalf("unknown tool must be rejected, got %+v", r)
	}
}

func TestRenderDeferredToolsBlockLimit(t *testing.T) {
	names := []string{"mcp__c__z", "mcp__a__x", "mcp__b__y", "mcp__a__x"}
	if RenderDeferredToolsBlockLimit(nil, 2) != "" {
		t.Fatal("empty names should render empty")
	}
	// Unbounded or fitting: identical to RenderDeferredToolsBlock of the unique names.
	full := RenderDeferredToolsBlock([]string{"mcp__a__x", "mcp__b__y", "mcp__c__z"})
	for _, max := range []int{0, -1, 3, 10} {
		if got := RenderDeferredToolsBlockLimit(names, max); got != full {
			t.Fatalf("max=%d differs from the unbounded block:\n%s", max, got)
		}
	}
	got := RenderDeferredToolsBlockLimit(names, 2)
	if !strings.Contains(got, "<available-deferred-tools>\nmcp__a__x\nmcp__b__y\n</available-deferred-tools>\n") {
		t.Fatalf("want the first two sorted names:\n%s", got)
	}
	if strings.Contains(got, "mcp__c__z") {
		t.Fatalf("omitted name listed:\n%s", got)
	}
	if !strings.Contains(got, "1 more deferred tool(s) are not listed") || !strings.Contains(got, SearchExtraToolsName) {
		t.Fatalf("missing discoverability note:\n%s", got)
	}
	if RenderDeferredToolsBlockLimit([]string{"mcp__b__y", "mcp__c__z", "mcp__a__x"}, 2) != got {
		t.Fatal("bounded block depends on input order")
	}
}
