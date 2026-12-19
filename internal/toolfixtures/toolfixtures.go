// Package toolfixtures holds tool contracts used to regression-test tool
// selection by small models (AH-15, #124).
//
// Distinct is a toolset written to the authoring checklist: short
// descriptions that say when to use each tool and what it returns, units in
// every numeric parameter, concrete example values and error examples, and no
// two tools sharing a job. It must lint clean with tool.LintTools.
//
// Ambiguous is the opposite: tools carrying the contract defects the linter
// detects mechanically, so its diagnostics can be pinned. Semantic overlap
// between differently worded tools is not something the linter claims to
// detect.
//
// The tools are pure and deterministic. They keep Build's fail-closed
// defaults: not read-only, not concurrency-safe, and approval required.
// SelectionCase and Check classify a scripted tool call against a registry,
// so selection outcomes can be checked offline, with no live model.
// SelectionTask expresses a case as an eval.Task: ScriptedAgent replays the
// scripted call through harness.Query, and ProviderAgent runs the same task
// against a real model when a host opts in.
package toolfixtures

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/mkilijanek/Norma/tool"
)

// Distinct returns three tools with clearly separate responsibilities.
func Distinct() []tool.CoreTool {
	return []tool.CoreTool{convertLength(), getForecast(), findOrder()}
}

func convertLength() tool.CoreTool {
	return tool.Build(tool.Spec{
		Name: "convert_length",
		Description: "Converts a length between metres, feet and inches and returns the converted value as a number with 6 significant digits. " +
			`Use it for unit conversion only, not for weather or orders. Example: {"value": 3, "from": "ft", "to": "m"} returns 0.9144. ` +
			`An unknown unit returns an error such as: unknown unit "yd"; use m, ft or in.`,
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"value": map[string]any{"type": "number", "description": "The length to convert, in the unit named by from. Example: 3."},
				"from":  map[string]any{"type": "string", "enum": []any{"m", "ft", "in"}, "description": "Unit of value: m (metres), ft (feet) or in (inches)."},
				"to":    map[string]any{"type": "string", "enum": []any{"m", "ft", "in"}, "description": "Unit to convert to: m, ft or in."},
			},
			"required": []any{"value", "from", "to"},
		},
		Run: func(_ context.Context, in json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			var a struct {
				Value float64 `json:"value"`
				From  string  `json:"from"`
				To    string  `json:"to"`
			}
			if err := json.Unmarshal(in, &a); err != nil {
				return tool.Errorf("invalid input: " + err.Error()), nil
			}
			metres := map[string]float64{"m": 1, "ft": 0.3048, "in": 0.0254}
			from, okFrom := metres[a.From]
			to, okTo := metres[a.To]
			if !okFrom {
				return tool.Errorf(fmt.Sprintf("unknown unit %q; use m, ft or in", a.From)), nil
			}
			if !okTo {
				return tool.Errorf(fmt.Sprintf("unknown unit %q; use m, ft or in", a.To)), nil
			}
			return tool.Text(fmt.Sprintf("%.6g", a.Value*from/to)), nil
		},
	})
}

func getForecast() tool.CoreTool {
	return tool.Build(tool.Spec{
		Name: "get_forecast",
		Description: "Returns the daily maximum temperature forecast in degrees Celsius for a city, one line per day. " +
			`Use it for weather questions only. Example: {"city": "Oslo", "days": 2}. ` +
			`days outside 1-7 returns an error such as: days must be between 1 and 7, got 10.`,
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"city": map[string]any{"type": "string", "description": `City name in English. Example: "Oslo".`},
				"days": map[string]any{"type": "integer", "minimum": 1, "maximum": 7, "description": "Number of days to forecast, 1-7. Example: 3."},
			},
			"required": []any{"city", "days"},
		},
		Run: func(_ context.Context, in json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			var a struct {
				City string `json:"city"`
				Days int    `json:"days"`
			}
			if err := json.Unmarshal(in, &a); err != nil {
				return tool.Errorf("invalid input: " + err.Error()), nil
			}
			if a.Days < 1 || a.Days > 7 {
				return tool.Errorf(fmt.Sprintf("days must be between 1 and 7, got %d", a.Days)), nil
			}
			var b strings.Builder
			for d := 1; d <= a.Days; d++ {
				// Deterministic stand-in data: no network, same answer every run.
				fmt.Fprintf(&b, "%s day %d: %d C\n", a.City, d, 10+len(a.City)+d)
			}
			return tool.Text(b.String()), nil
		},
	})
}

func findOrder() tool.CoreTool {
	return tool.Build(tool.Spec{
		Name: "find_order",
		Description: "Looks up one customer order by its order id and returns its status and total in EUR. " +
			`Use it for order questions only. Example: {"order_id": "ORD-1042"}. ` +
			`An id not shaped ORD-<digits> returns the error: order id must look like ORD-1042.`,
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"order_id": map[string]any{"type": "string", "description": `Order id shaped ORD-<digits>. Example: "ORD-1042".`},
			},
			"required": []any{"order_id"},
		},
		Run: func(_ context.Context, in json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			var a struct {
				OrderID string `json:"order_id"`
			}
			if err := json.Unmarshal(in, &a); err != nil {
				return tool.Errorf("invalid input: " + err.Error()), nil
			}
			digits, ok := strings.CutPrefix(a.OrderID, "ORD-")
			if !ok || digits == "" || strings.Trim(digits, "0123456789") != "" {
				return tool.Errorf("order id must look like ORD-1042"), nil
			}
			return tool.Text(a.OrderID + ": shipped, total 42.00 EUR"), nil
		},
	})
}

// Ambiguous returns a toolset whose contracts carry defects tool.LintTools
// detects: a duplicate name, a name differing only in case, a copied
// description, a missing description, a required name with no property, a
// oneOf, a nullable type union, a nil schema, a non-object root and an
// undescribed property. The tools are lint-only: Run returns an error.
func Ambiguous() []tool.CoreTool {
	obj := func(props map[string]any, required ...any) map[string]any {
		s := map[string]any{"type": "object", "properties": props}
		if len(required) > 0 {
			s["required"] = required
		}
		return s
	}
	q := map[string]any{"q": map[string]any{"type": "string", "description": "Search text."}}
	return []tool.CoreTool{
		stub("lookup", "Looks something up.", obj(q)),
		stub("lookup", "Looks something up in another place.", obj(q)),
		stub("Lookup", "Looks  something UP.", obj(q)),
		stub("fetch_data", "", obj(map[string]any{
			"id": map[string]any{"type": "string", "description": "Record id."},
		}, "id", "key")),
		stub("update_record", "Updates a record.", obj(map[string]any{
			"value": map[string]any{"oneOf": []any{map[string]any{"type": "string"}, map[string]any{"type": "number"}}, "description": "New value."},
			"note":  map[string]any{"type": []any{"string", "null"}, "description": "Optional note."},
		})),
		stub("ping", "Checks that the service is up.", nil),
		stub("run_query", "Runs a query.", map[string]any{
			"type":       "string",
			"properties": map[string]any{"sql": map[string]any{"type": "string"}},
		}),
	}
}

func stub(name, desc string, schema map[string]any) tool.CoreTool {
	return tool.Build(tool.Spec{
		Name: name, Description: desc, Schema: schema,
		Run: func(context.Context, json.RawMessage, *tool.ToolContext) (tool.Result, error) {
			return tool.Errorf("fixture " + name + " is lint-only and does not run"), nil
		},
	})
}

// Outcome classifies a scripted tool call against the expected selection.
type Outcome string

const (
	// OutcomeOK: the call names the expected tool and its input passes the
	// tool's schema.
	OutcomeOK Outcome = "ok"
	// OutcomeUnknownTool: the call names a tool the registry does not hold.
	OutcomeUnknownTool Outcome = "unknown_tool"
	// OutcomeWrongTool: the call names a registered tool other than the
	// expected one.
	OutcomeWrongTool Outcome = "wrong_tool"
	// OutcomeInvalidInput: the expected tool was chosen but its input fails
	// tool.ValidateInput (a missing or mistyped argument).
	OutcomeInvalidInput Outcome = "invalid_input"
)

// Call is one scripted tool call: what a model emitted for a prompt.
type Call struct {
	Tool  string          `json:"tool"`
	Input json.RawMessage `json:"input"`
}

// SelectionCase is one regression fixture: a user prompt, the tool that should
// answer it, a scripted call standing in for the model's choice, and the
// outcome Check must report for that call.
type SelectionCase struct {
	Name     string  `json:"name"`
	Prompt   string  `json:"prompt"`
	WantTool string  `json:"want_tool"`
	Call     Call    `json:"call"`
	Want     Outcome `json:"want"`
}

// Check classifies c.Call against reg and c.WantTool without executing any
// tool. The error says why the outcome is not OutcomeOK.
func Check(reg *tool.Registry, c SelectionCase) (Outcome, error) {
	t, ok := reg.Get(c.Call.Tool)
	if !ok {
		return OutcomeUnknownTool, fmt.Errorf("tool %q is not registered", c.Call.Tool)
	}
	if c.Call.Tool != c.WantTool {
		return OutcomeWrongTool, fmt.Errorf("selected %q, want %q", c.Call.Tool, c.WantTool)
	}
	if err := tool.ValidateInput(t.InputSchema(), c.Call.Input); err != nil {
		return OutcomeInvalidInput, err
	}
	return OutcomeOK, nil
}
