package tool

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/mkilijanek/Norma/permission"
)

// Deferred tools: a mechanism to keep a tool callable while withholding its schema
// from the model's tool list (saving context tokens). Only the tool NAME surfaces
// (via RenderDeferredToolsBlock, placed by the host in the cached system prompt).
// The model discovers a deferred tool's schema with SearchExtraTools, then invokes
// it with ExecuteExtraTool. Both access tools stay in the model's list (never
// deferred). See the MCP deferred-tools design doc.

// Fixed names of the two always-loaded access tools.
const (
	SearchExtraToolsName = "SearchExtraTools"
	ExecuteExtraToolName = "ExecuteExtraTool"
)

// UnlockSet is a session-scoped, concurrency-safe set of deferred-tool names that
// are currently callable via ExecuteExtraTool. Globally-available deferred tools
// are seeded at construction; skill-gated ones are added at runtime when their
// skill loads. Withholding the schema (deferred) is separate from gating the call
// (unlock): a name may be listed yet locked until its skill is invoked.
type UnlockSet struct {
	mu    sync.RWMutex
	names map[string]bool
}

// NewUnlockSet builds an unlock set seeded with the given tool names.
func NewUnlockSet(initial ...string) *UnlockSet {
	s := &UnlockSet{names: make(map[string]bool, len(initial))}
	for _, n := range initial {
		s.names[n] = true
	}
	return s
}

// Add unlocks the given tool names (idempotent).
func (s *UnlockSet) Add(names ...string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, n := range names {
		s.names[n] = true
	}
}

// Has reports whether name is currently unlocked (callable).
func (s *UnlockSet) Has(name string) bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.names[name]
}

// List returns the unlocked names, sorted.
func (s *UnlockSet) List() []string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]string, 0, len(s.names))
	for n := range s.names {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}

// RenderDeferredToolsBlock renders the <available-deferred-tools> block: the given
// tool names (one per line, sorted) plus the fixed usage instruction. Returns "" if
// names is empty. Hosts place this in the CACHED system-prompt prefix (a SystemPrompt
// segment before DynamicBoundary) — see design doc §2.1 / C1. The block lists every
// name; use RenderDeferredToolsBlockLimit to bound it for large registries.
func RenderDeferredToolsBlock(names []string) string {
	if len(names) == 0 {
		return ""
	}
	sorted := append([]string(nil), names...)
	sort.Strings(sorted)
	return renderDeferredBlock(sorted, 0)
}

// RenderDeferredToolsBlockLimit is RenderDeferredToolsBlock with a bounded
// catalog: names are deduplicated and sorted, and only the first maxNames are
// listed. The block then states how many deferred tools were left out and that
// SearchExtraTools finds them by keyword, so every deferred tool stays
// discoverable (search covers all deferred tools, listed or not). The output
// depends only on the set of names and maxNames, so it stays cache-stable.
// maxNames <= 0, or a list that fits, renders exactly what
// RenderDeferredToolsBlock renders for the deduplicated names.
func RenderDeferredToolsBlockLimit(names []string, maxNames int) string {
	if len(names) == 0 {
		return ""
	}
	sorted := append([]string(nil), names...)
	sort.Strings(sorted)
	uniq := sorted[:0]
	for i, n := range sorted {
		if i == 0 || n != sorted[i-1] {
			uniq = append(uniq, n)
		}
	}
	omitted := 0
	if maxNames > 0 && len(uniq) > maxNames {
		omitted = len(uniq) - maxNames
		uniq = uniq[:maxNames]
	}
	return renderDeferredBlock(uniq, omitted)
}

// renderDeferredBlock writes the catalog for already sorted names; omitted is
// the number of deferred tools not listed.
func renderDeferredBlock(sorted []string, omitted int) string {
	var b strings.Builder
	b.WriteString("<available-deferred-tools>\n")
	for _, n := range sorted {
		b.WriteString(n)
		b.WriteByte('\n')
	}
	b.WriteString("</available-deferred-tools>\n")
	if omitted > 0 {
		fmt.Fprintf(&b, "%d more deferred tool(s) are not listed above; find them with %s keyword queries.\n",
			omitted, SearchExtraToolsName)
	}
	b.WriteString("IMPORTANT: The tools listed above are deferred — they are NOT in your tool list. ")
	b.WriteString("To use one you MUST first discover it via " + SearchExtraToolsName +
		" (returns its schema), then invoke it via " + ExecuteExtraToolName + ".\n")
	b.WriteString("Tool priority: use core tools for core tasks (e.g. bash/curl for HTTP); " +
		"only use " + ExecuteExtraToolName + " for a deferred tool when the task truly needs it.")
	return b.String()
}

// SearchExtraToolsOptions bounds what one SearchExtraTools call returns. The
// zero value means no bounds (every match is returned with its schema).
type SearchExtraToolsOptions struct {
	// MaxResults caps how many matches are returned as full entries (name,
	// description and params schema). Further matches are listed by name only.
	// <= 0 means no cap.
	MaxResults int
	// MaxBytes caps the bytes of the result after its fixed first line ("Found
	// N deferred tool(s)..."): the full entries, omission notes, the names-only
	// list and the "more not shown" line. An entry is returned whole or not at
	// all, so a schema is never cut into invalid JSON: an entry larger than
	// MaxBytes is reported by name as omitted, and an entry that no longer fits
	// moves to the names-only list. A budget too small for even those degrades
	// to names only, or to the remainder count alone (which is always emitted,
	// even when it alone exceeds a tiny budget). <= 0 means no cap.
	MaxBytes int
}

// maxSearchCandidateNames caps the names-only list of a bounded search, so a
// broad query over a large registry cannot return every name.
const maxSearchCandidateNames = 50

// Match tiers of a deferred-tool search, best first. A tool keeps its best tier;
// ties sort by name.
const (
	tierExactName = iota // exact full name (case-sensitive)
	tierShortName        // full name ignoring case, or exact short name (after the last "__")
	tierNameMatch        // every token occurs in the name
	tierDescMatch        // every token occurs in the name or description
)

// NewSearchExtraTools builds the always-loaded discovery tool. deferred is the set
// of tool names whose schemas are withheld; the tool searches those names in reg
// and returns each match's name + description + params schema, unbounded. It is
// NewSearchExtraToolsWithOptions with zero options.
func NewSearchExtraTools(reg *Registry, deferred []string) CoreTool {
	return NewSearchExtraToolsWithOptions(reg, deferred, SearchExtraToolsOptions{})
}

// NewSearchExtraToolsWithOptions builds the discovery tool with result bounds.
//
// Matches are ranked: an exact full name first, then an exact short name (the
// part after the last "__", ignoring case, so "list_projects" finds
// "mcp__srv__list_projects"; the same short name on several servers returns all
// of them), then tools whose name contains every keyword, then tools whose name
// or description does. Ties sort by name and each tool appears once, so results
// are deterministic. Matching is lexical only: no network or embeddings.
//
// Search only describes tools. Whether a tool can run is decided by
// ExecuteExtraTool (unlock set) and the harness permission pipeline; an unknown
// or non-deferred name is never returned.
func NewSearchExtraToolsWithOptions(reg *Registry, deferred []string, opts SearchExtraToolsOptions) CoreTool {
	deferredSet := make(map[string]bool, len(deferred))
	for _, n := range deferred {
		deferredSet[n] = true
	}
	ordered := make([]string, 0, len(deferredSet))
	for n := range deferredSet {
		ordered = append(ordered, n)
	}
	sort.Strings(ordered)
	return Build(Spec{
		Name: SearchExtraToolsName,
		Description: "Discover deferred tools (not in your tool list) and get their schemas, then invoke via " +
			ExecuteExtraToolName + ". Query forms: \"select:Name\" exact, \"select:A,B\" multiple, or free keywords to match name/description.",
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"query": map[string]any{
					"type":        "string",
					"description": "\"select:<name>\" exact (comma-separated for multiple), or keywords.",
				},
			},
			"required": []any{"query"},
		},
		ReadOnly: func(json.RawMessage) bool { return true },
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(_ context.Context, in json.RawMessage, _ *ToolContext) (Result, error) {
			var args struct {
				Query string `json:"query"`
			}
			_ = json.Unmarshal(in, &args)
			q := strings.TrimSpace(args.Query)
			if q == "" {
				return Errorf("Error: query is required"), nil
			}
			matches := searchDeferred(reg, ordered, deferredSet, q)
			if len(matches) == 0 {
				return Text("No matching deferred tools for query: " + q), nil
			}
			return Text(renderSearchResult(matches, opts)), nil
		},
	})
}

// deferredShortName returns the part of name after its last "__" (the MCP tool
// name of "mcp__server__tool"), or name itself.
func deferredShortName(name string) string {
	if i := strings.LastIndex(name, "__"); i >= 0 {
		return name[i+2:]
	}
	return name
}

// searchDeferred resolves query q against the sorted deferred names and returns
// the matching tools ranked by tier, then name.
func searchDeferred(reg *Registry, ordered []string, deferredSet map[string]bool, q string) []CoreTool {
	best := map[string]int{}
	tools := map[string]CoreTool{}
	add := func(name string, tier int) {
		if !deferredSet[name] {
			return
		}
		if prev, ok := best[name]; ok {
			if tier < prev {
				best[name] = tier
			}
			return
		}
		t, ok := reg.Get(name)
		if !ok {
			return
		}
		best[name] = tier
		tools[name] = t
	}
	if strings.HasPrefix(q, "select:") {
		for _, token := range strings.Split(strings.TrimPrefix(q, "select:"), ",") {
			token = strings.TrimSpace(token)
			if token == "" {
				continue
			}
			// An exact full name resolves the token on its own.
			if deferredSet[token] {
				if _, ok := reg.Get(token); ok {
					add(token, tierExactName)
					continue
				}
			}
			lower := strings.ToLower(token)
			for _, name := range ordered {
				lname := strings.ToLower(name)
				switch {
				case lname == lower || strings.HasSuffix(lname, "__"+lower):
					add(name, tierShortName)
				case strings.Contains(lname, lower):
					add(name, tierNameMatch)
				}
			}
		}
	} else {
		// Every keyword must occur in the name or description. "__" is
		// normalised to a space on both sides, so "scopesentry list_projects"
		// and "mcp__scopesentry__list_projects" both find that tool.
		lowerQ := strings.ToLower(q)
		tokens := strings.Fields(strings.ReplaceAll(lowerQ, "__", " "))
		add(q, tierExactName)
		for _, name := range ordered {
			t, ok := reg.Get(name)
			if !ok {
				continue
			}
			lname := strings.ToLower(name)
			if lname == lowerQ || strings.ToLower(deferredShortName(name)) == lowerQ {
				add(name, tierShortName)
				continue
			}
			if len(tokens) == 0 {
				continue
			}
			nameHay := strings.ReplaceAll(lname, "__", " ")
			if containsAll(nameHay, tokens) {
				add(name, tierNameMatch)
				continue
			}
			hay := nameHay + " " + strings.ReplaceAll(strings.ToLower(t.Description()), "__", " ")
			if containsAll(hay, tokens) {
				add(name, tierDescMatch)
			}
		}
	}
	names := make([]string, 0, len(best))
	for n := range best {
		names = append(names, n)
	}
	sort.Slice(names, func(i, j int) bool {
		if best[names[i]] != best[names[j]] {
			return best[names[i]] < best[names[j]]
		}
		return names[i] < names[j]
	})
	out := make([]CoreTool, len(names))
	for i, n := range names {
		out[i] = tools[n]
	}
	return out
}

func containsAll(hay string, tokens []string) bool {
	for _, tok := range tokens {
		if !strings.Contains(hay, tok) {
			return false
		}
	}
	return true
}

// renderSearchResult formats ranked matches within opts (see
// SearchExtraToolsOptions).
func renderSearchResult(matches []CoreTool, opts SearchExtraToolsOptions) string {
	var b strings.Builder
	fmt.Fprintf(&b, "Found %d deferred tool(s). Invoke with %s({\"tool_name\":\"<name>\",\"params\":{...}}):\n",
		len(matches), ExecuteExtraToolName)
	bounded := opts.MaxResults > 0 || opts.MaxBytes > 0
	// The remainder line is reserved up front (at its longest, for every
	// match left out), so it always fits within MaxBytes with the body.
	used := 0
	if opts.MaxBytes > 0 {
		used = len(remainderLine(len(matches)))
	}
	fits := func(s string) bool { return opts.MaxBytes <= 0 || used+len(s) <= opts.MaxBytes }
	write := func(s string) {
		b.WriteString(s)
		used += len(s)
	}
	i, entries := 0, 0
	for ; i < len(matches); i++ {
		if opts.MaxResults > 0 && entries >= opts.MaxResults {
			break
		}
		t := matches[i]
		schemaJSON, _ := json.Marshal(t.InputSchema())
		entry := fmt.Sprintf("\n## %s\n%s\nparams schema: %s\n", t.Name(), t.Description(), string(schemaJSON))
		if fits(entry) {
			write(entry)
			entries++
			continue
		}
		if len(entry) <= opts.MaxBytes {
			// Fits on its own: leave it, and every lower-ranked match, to
			// the names-only list so the ranking order is kept.
			break
		}
		note := fmt.Sprintf("\n## %s\nschema omitted: its entry is %d bytes, over the %d-byte search budget. It can still be invoked by this exact name; %s validates params.\n",
			t.Name(), len(entry), opts.MaxBytes, ExecuteExtraToolName)
		if !fits(note) {
			break
		}
		write(note)
		entries++
	}
	if !bounded || i >= len(matches) {
		return b.String()
	}
	listed := 0
	head := "\nMore matches (names only; get a schema with select:<exact name>):\n"
	if fits(head) {
		write(head)
		for ; i < len(matches) && listed < maxSearchCandidateNames; i++ {
			line := matches[i].Name() + "\n"
			if !fits(line) {
				break
			}
			write(line)
			listed++
		}
	}
	if rest := len(matches) - i; rest > 0 {
		b.WriteString(remainderLine(rest))
	}
	return b.String()
}

// remainderLine tells the model how many matches a bounded search left out.
func remainderLine(rest int) string {
	return fmt.Sprintf("\n%d more match(es) not shown; refine the query or use select:<exact name>.\n", rest)
}

// NewExecuteExtraTool builds the always-loaded invoker for deferred tools. It runs
// the named tool from reg, but only if it is currently in the unlock set. Schema is
// validated before the call. unlock may be nil (then every registry tool is
// callable — no gating).
func NewExecuteExtraTool(reg *Registry, unlock *UnlockSet) CoreTool {
	return Build(Spec{
		Name: ExecuteExtraToolName,
		Description: "Invoke a deferred tool discovered via " + SearchExtraToolsName +
			". tool_name is the deferred tool's exact name; params must match its schema.",
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"tool_name": map[string]any{
					"type":        "string",
					"description": "Exact name of the deferred tool (from " + SearchExtraToolsName + " / <available-deferred-tools>).",
				},
				"params": map[string]any{
					"type":        "object",
					"description": "Parameters for the tool, matching its schema.",
				},
			},
			"required": []any{"tool_name"},
		},
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(ctx context.Context, in json.RawMessage, tc *ToolContext) (Result, error) {
			var args struct {
				ToolName string          `json:"tool_name"`
				Params   json.RawMessage `json:"params"`
			}
			if err := json.Unmarshal(in, &args); err != nil {
				return Errorf("Error: " + err.Error()), nil
			}
			if args.ToolName == "" {
				return Errorf("Error: tool_name is required"), nil
			}
			t, ok := reg.Get(args.ToolName)
			if !ok {
				return Errorf("Error: unknown tool " + args.ToolName), nil
			}
			if args.ToolName == ExecuteExtraToolName {
				return Errorf("Error: " + ExecuteExtraToolName + " cannot invoke itself"), nil
			}
			if unlock != nil && !unlock.Has(args.ToolName) {
				return Errorf("Error: tool " + args.ToolName +
					" is not unlocked in this session — load the skill that provides it first."), nil
			}
			params := args.Params
			if len(params) == 0 {
				params = json.RawMessage("{}")
			}
			if err := ValidateInput(t.InputSchema(), params); err != nil {
				return Errorf("Error: invalid params for " + args.ToolName + ": " + err.Error()), nil
			}
			// Unlocking is discovery only: it decides which tools the model may name,
			// not which calls are allowed. The target is authorized, hooked and run
			// by the caller's dispatcher under its own name. With no dispatcher this
			// fails closed instead of calling the tool unchecked.
			if tc == nil || tc.Dispatch == nil {
				return Errorf("Error: " + ExecuteExtraToolName + " has no dispatcher; deferred tools run only through the harness, which authorizes them"), nil
			}
			return tc.Dispatch(ctx, args.ToolName, params)
		},
	})
}
