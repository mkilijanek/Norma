package skill

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

const (
	searchToolName = "SkillSearch"
	// DefaultSearchResults is the number of matches Search returns when limit <= 0.
	DefaultSearchResults = 10
	// MaxSearchResults caps the matches one Search returns.
	MaxSearchResults = 50
)

// Metadata is the discovery view of a skill: what a catalog search discloses
// before the skill is invoked. It carries no instructions, directory or MCP
// names.
type Metadata struct {
	Name        string
	Description string // Description, else legacy WhenToUse; clipped
}

// Search returns metadata for at most limit skills (DefaultSearchResults when
// limit <= 0, never more than MaxSearchResults) whose name or description
// contains every whitespace-separated term of query, case-insensitively. An
// empty query matches every skill. An exact name match comes first; the rest
// keep registration order.
//
// Search is metadata-only progressive disclosure: it never returns instructions,
// never reads files and never calls OnInvoke, so it unlocks no MCP servers.
// Loading a skill's instructions still requires invoking it by exact name
// through the Skill tool.
func (r *Registry) Search(query string, limit int) []Metadata {
	if limit <= 0 {
		limit = DefaultSearchResults
	}
	if limit > MaxSearchResults {
		limit = MaxSearchResults
	}
	terms := strings.Fields(strings.ToLower(query))
	var out []Metadata
	for _, name := range r.order {
		s := r.byName[name]
		md := Metadata{Name: s.Name, Description: discoveryDesc(s)}
		if !matchesAll(strings.ToLower(md.Name+" "+md.Description), terms) {
			continue
		}
		if strings.EqualFold(s.Name, strings.TrimSpace(query)) {
			out = append([]Metadata{md}, out...)
		} else {
			out = append(out, md)
		}
		if len(out) > limit {
			// Keep an exact match at the front; drop the newest non-exact one.
			out = out[:limit]
		}
	}
	return out
}

func matchesAll(hay string, terms []string) bool {
	for _, t := range terms {
		if !strings.Contains(hay, t) {
			return false
		}
	}
	return true
}

// discoveryDesc is the description shown before invocation: Description, else
// the legacy WhenToUse, with whitespace collapsed and clipped on a rune boundary.
func discoveryDesc(s Skill) string {
	d := s.Description
	if d == "" {
		d = s.WhenToUse
	}
	d = strings.Join(strings.Fields(d), " ")
	if len(d) > maxSkillDescChars {
		cut := maxSkillDescChars
		for cut > 0 && !utf8.RuneStart(d[cut]) {
			cut--
		}
		d = d[:cut] + "…"
	}
	return d
}

// SearchTool returns the read-only SkillSearch tool bound to this registry. It
// lets the model discover skills by keyword when the Skill tool's listing is
// bounded (see BoundedListing) and returns metadata only — invoking the chosen
// skill by exact name through the Skill tool is still what loads its
// instructions and fires OnInvoke.
func (r *Registry) SearchTool() tool.CoreTool {
	return tool.Build(tool.Spec{
		Name:        searchToolName,
		Description: "Searches the available skills by keyword and returns matching skill names with short descriptions only. To use a skill, invoke it by its exact name with the Skill tool.",
		Prompt:      fmt.Sprintf("Returns at most %d matches per call; refine the query to narrow results. An empty query lists skills in registration order.", MaxSearchResults),
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"query": map[string]any{"type": "string", "description": "Keywords matched against skill names and descriptions."},
				"limit": map[string]any{"type": "integer", "description": fmt.Sprintf("Maximum matches to return (default %d, max %d).", DefaultSearchResults, MaxSearchResults)},
			},
		},
		ReadOnly:   func(json.RawMessage) bool { return true },
		Concurrent: func(json.RawMessage) bool { return true },
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(_ context.Context, input json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			var in struct {
				Query string `json:"query"`
				Limit int    `json:"limit"`
			}
			if len(input) > 0 {
				if err := json.Unmarshal(input, &in); err != nil {
					return tool.Result{}, err
				}
			}
			found := r.Search(in.Query, in.Limit)
			if len(found) == 0 {
				return tool.Text("No skills matched. Try fewer or different keywords."), nil
			}
			var b strings.Builder
			b.WriteString("Matching skills (metadata only; invoke one by exact name with the Skill tool):")
			for _, m := range found {
				b.WriteString("\n- ")
				b.WriteString(m.Name)
				if m.Description != "" {
					b.WriteString(": ")
					b.WriteString(m.Description)
				}
			}
			return tool.Text(b.String()), nil
		},
	})
}
