package tool

import (
	"context"
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/mkilijanek/Norma/permission"
)

// builtinTools is every tool package tool that can be built without network,
// credentials or a live session.
func builtinTools(t *testing.T) []CoreTool {
	t.Helper()
	ws, err := NewWebSearch(WebSearchConfig{})
	if err != nil {
		t.Fatal(err)
	}
	reg := NewRegistry()
	tools := append(DefaultTools(),
		NewWebFetch(WebFetchConfig{}), ws, NewTodoStore().Tool(), NewAskUserQuestion(nil),
		NewMonitor(), NewTaskList(), NewTaskOutput(), NewTaskStop(),
		NewSearchExtraTools(reg, nil), NewExecuteExtraTool(reg, NewUnlockSet()))
	return append(tools, ShellSessionTools()...)
}

func TestLintBuiltinToolsPassSupportedSubset(t *testing.T) {
	ds := LintTools(builtinTools(t))
	if errs := LintErrors(ds); len(errs) != 0 {
		t.Fatalf("built-in tools have lint errors:\n%v", errs)
	}
	// Pinned advice: TodoWrite explains its todos array in Prompt, not in the
	// property. A new warning here should be fixed or deliberately pinned.
	var got []string
	for _, d := range ds {
		got = append(got, d.String())
	}
	want := []string{"TodoWrite: warning [missing-property-description] properties.todos: property has no description; state its meaning, unit and an example value"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("built-in warnings changed:\ngot  %q\nwant %q", got, want)
	}
}

func lintSpec(name, desc string, schema map[string]any) CoreTool {
	return Build(Spec{Name: name, Description: desc, Schema: schema})
}

func TestLintToolsCodes(t *testing.T) {
	obj := func(props map[string]any, extra ...any) map[string]any {
		s := map[string]any{"type": "object", "properties": props}
		for i := 0; i+1 < len(extra); i += 2 {
			s[extra[i].(string)] = extra[i+1]
		}
		return s
	}
	str := map[string]any{"type": "string", "description": "d"}
	cases := []struct {
		name  string
		tools []CoreTool
		want  []string // "tool|code|path"
	}{
		{"clean", []CoreTool{lintSpec("a", "A.", obj(map[string]any{"x": str}, "required", []any{"x"}))}, nil},
		{"no-arg tool", []CoreTool{lintSpec("a", "A.", obj(map[string]any{}))}, nil},
		{"required as []string", []CoreTool{lintSpec("a", "A.", obj(map[string]any{"x": str}, "required", []string{"x"}))}, nil},
		{"nil tool", []CoreTool{nil}, []string{"|nil-tool|"}},
		{"invalid name", []CoreTool{lintSpec("has space", "A.", obj(nil))}, []string{"has space|invalid-name|"}},
		{"empty name", []CoreTool{lintSpec("", "A.", obj(nil))}, []string{"|invalid-name|"}},
		{"long name", []CoreTool{lintSpec(strings.Repeat("x", 65), "A.", obj(nil))}, []string{strings.Repeat("x", 65) + "|invalid-name|"}},
		{"duplicate name", []CoreTool{lintSpec("a", "A.", obj(nil)), lintSpec("a", "B.", obj(nil))}, []string{"a|duplicate-name|"}},
		{"case collision", []CoreTool{lintSpec("read", "A.", obj(nil)), lintSpec("Read", "B.", obj(nil))}, []string{"Read|name-case-collision|"}},
		{"missing description", []CoreTool{lintSpec("a", "  \n", obj(nil))}, []string{"a|missing-description|"}},
		{"duplicate description", []CoreTool{lintSpec("a", "Does X.", obj(nil)), lintSpec("b", " does   x. ", obj(nil))}, []string{"b|duplicate-description|"}},
		{"nil schema", []CoreTool{lintSpec("a", "A.", nil)}, []string{"a|missing-schema|"}},
		{"root not object", []CoreTool{lintSpec("a", "A.", map[string]any{"type": "string"})}, []string{"a|root-not-object|"}},
		{"root without type", []CoreTool{lintSpec("a", "A.", map[string]any{"properties": map[string]any{}})}, []string{"a|root-not-object|"}},
		{"type union", []CoreTool{lintSpec("a", "A.", obj(map[string]any{"x": map[string]any{"type": []any{"string", "null"}, "description": "d"}}))},
			[]string{"a|unsupported-type|properties.x"}},
		{"unknown type", []CoreTool{lintSpec("a", "A.", obj(map[string]any{"x": map[string]any{"type": "null", "description": "d"}}))},
			[]string{"a|unsupported-type|properties.x"}},
		{"composition keywords", []CoreTool{lintSpec("a", "A.", obj(map[string]any{
			"x": map[string]any{"anyOf": []any{str}, "description": "d"},
		}, "$ref", "#/defs/x"))}, []string{"a|unsupported-keyword|", "a|unsupported-keyword|properties.x"}},
		{"nested items walked", []CoreTool{lintSpec("a", "A.", obj(map[string]any{
			"xs": map[string]any{"type": "array", "description": "d", "items": map[string]any{"type": "object",
				"properties": map[string]any{"k": map[string]any{"oneOf": []any{}}}, "required": []any{"k", "z"}}},
		}))}, []string{"a|required-not-declared|properties.xs.items", "a|unsupported-keyword|properties.xs.items.properties.k"}},
		{"required not declared", []CoreTool{lintSpec("a", "A.", obj(map[string]any{"x": str}, "required", []any{"x", "y"}))},
			[]string{"a|required-not-declared|"}},
		{"required malformed", []CoreTool{lintSpec("a", "A.", obj(map[string]any{"x": str}, "required", "x"))},
			[]string{"a|malformed-schema|"}},
		{"required non-string element", []CoreTool{lintSpec("a", "A.", obj(map[string]any{"x": str}, "required", []any{"x", 3}))},
			[]string{"a|malformed-schema|"}},
		{"properties malformed", []CoreTool{lintSpec("a", "A.", map[string]any{"type": "object", "properties": []any{}})},
			[]string{"a|malformed-schema|"}},
		{"property schema malformed", []CoreTool{lintSpec("a", "A.", obj(map[string]any{"x": "string"}))},
			[]string{"a|malformed-schema|properties.x"}},
		{"items malformed", []CoreTool{lintSpec("a", "A.", obj(map[string]any{"x": map[string]any{"type": "array", "description": "d", "items": []any{str}}}))},
			[]string{"a|malformed-schema|properties.x.items"}},
		{"missing property description", []CoreTool{lintSpec("a", "A.", obj(map[string]any{"x": map[string]any{"type": "string"}}))},
			[]string{"a|missing-property-description|properties.x"}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var got []string
			for _, d := range LintTools(c.tools) {
				got = append(got, d.Tool+"|"+string(d.Code)+"|"+d.Path)
				if d.Message == "" {
					t.Errorf("diagnostic without message: %+v", d)
				}
				if d.Severity != severityOf(d.Code) {
					t.Errorf("severity %q for %s", d.Severity, d.Code)
				}
			}
			if !reflect.DeepEqual(got, c.want) {
				t.Fatalf("got  %q\nwant %q", got, c.want)
			}
		})
	}
}

func TestLintSeverity(t *testing.T) {
	ds := LintTools([]CoreTool{
		lintSpec("a", "", map[string]any{"type": "object", "properties": map[string]any{"x": map[string]any{"type": "string"}}}),
	})
	if len(ds) != 2 {
		t.Fatalf("diagnostics: %v", ds)
	}
	errs := LintErrors(ds)
	if len(errs) != 1 || errs[0].Code != LintMissingDescription || errs[0].Severity != LintError {
		t.Fatalf("errors: %v", errs)
	}
	if !strings.HasPrefix(ds[1].String(), "a: warning [missing-property-description] properties.x: ") {
		t.Fatalf("string: %q", ds[1].String())
	}
	if got := (LintDiagnostic{Severity: LintError, Code: LintNilTool, Message: "m"}).String(); got != "<unnamed>: error [nil-tool] m" {
		t.Fatalf("string: %q", got)
	}
}

func TestLintDeterministic(t *testing.T) {
	schema := map[string]any{"type": "object", "oneOf": []any{}, "anyOf": []any{}, "not": map[string]any{},
		"properties": map[string]any{"z": map[string]any{}, "a": map[string]any{}, "m": map[string]any{}}}
	tools := []CoreTool{lintSpec("a", "", schema), lintSpec("A", "", schema), lintSpec("a", "", schema)}
	first := LintTools(tools)
	for i := 0; i < 20; i++ {
		if got := LintTools(tools); !reflect.DeepEqual(got, first) {
			t.Fatalf("run %d differs:\n%v\n%v", i, got, first)
		}
	}
}

// explodingTool fails the test if lint touches anything beyond the contract.
type explodingTool struct {
	CoreTool
	t *testing.T
}

func (e explodingTool) Call(context.Context, json.RawMessage, *ToolContext) (Result, error) {
	e.t.Fatal("lint executed a tool")
	return Result{}, nil
}
func (e explodingTool) CheckPermissions(context.Context, json.RawMessage, permission.Context) permission.Decision {
	e.t.Fatal("lint checked permissions")
	return permission.Decision{}
}
func (e explodingTool) IsReadOnly(json.RawMessage) bool {
	e.t.Fatal("lint asked IsReadOnly")
	return false
}
func (e explodingTool) IsConcurrencySafe(json.RawMessage) bool {
	e.t.Fatal("lint asked IsConcurrencySafe")
	return false
}

func TestLintNeverExecutesAndLeavesRegistryUnchanged(t *testing.T) {
	var tools []CoreTool
	for _, tl := range builtinTools(t) {
		tools = append(tools, explodingTool{CoreTool: tl, t: t})
	}
	dup := explodingTool{CoreTool: lintSpec("Read", "Replacement read.", map[string]any{"type": "object", "properties": map[string]any{}}), t: t}
	tools = append(tools, dup)
	reg := NewRegistry(tools...)
	before := reg.Schemas()
	ds := LintTools(tools)
	if len(LintErrors(ds)) != 1 || LintErrors(ds)[0].Code != LintDuplicateName {
		t.Fatalf("want one duplicate-name error, got %v", LintErrors(ds))
	}
	// Add's override semantics are unchanged: the later Read wins, in place.
	if got, _ := reg.Get("Read"); got != CoreTool(dup) {
		t.Fatal("registry no longer keeps the later duplicate")
	}
	if !reflect.DeepEqual(reg.Schemas(), before) || reg.List()[0].Name() != "Read" {
		t.Fatal("lint changed the registry")
	}
}

// A required list written as a Go []string literal (as NewSleep and the
// shell-session tools do) must be enforced like a decoded []any one.
func TestValidateInputRequiredStringSlice(t *testing.T) {
	schema := map[string]any{"type": "object", "properties": map[string]any{"n": map[string]any{"type": "integer"}}, "required": []string{"n"}}
	if err := ValidateInput(schema, json.RawMessage(`{}`)); err == nil || !strings.Contains(err.Error(), `"n"`) {
		t.Fatalf("missing required not rejected: %v", err)
	}
	if err := ValidateInput(schema, json.RawMessage(`{"n":1}`)); err != nil {
		t.Fatal(err)
	}
	if err := ValidateInput(NewSleep().InputSchema(), json.RawMessage(`{}`)); err == nil {
		t.Fatal("sleep without seconds passed validation")
	}
}
