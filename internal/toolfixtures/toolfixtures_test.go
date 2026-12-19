package toolfixtures

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

func TestDistinctLintsClean(t *testing.T) {
	if ds := tool.LintTools(Distinct()); ds != nil {
		t.Fatalf("Distinct must lint clean, got:\n%v", ds)
	}
}

func TestAmbiguousFailsLint(t *testing.T) {
	var got []string
	for _, d := range tool.LintTools(Ambiguous()) {
		got = append(got, d.Tool+": "+string(d.Severity)+" "+string(d.Code)+" "+d.Path)
	}
	want := []string{
		"fetch_data: error missing-description ",
		"fetch_data: error required-not-declared ",
		"update_record: error unsupported-type properties.note",
		"update_record: error unsupported-keyword properties.value",
		"ping: error missing-schema ",
		"run_query: error root-not-object ",
		"run_query: warning missing-property-description properties.sql",
		"lookup: error duplicate-name ",
		"Lookup: error name-case-collision ",
		"Lookup: error duplicate-description ",
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("diagnostics changed:\ngot  %q\nwant %q", got, want)
	}
}

func TestDistinctKeepsFailClosedDefaults(t *testing.T) {
	for _, tl := range Distinct() {
		if tl.IsReadOnly(nil) || tl.IsConcurrencySafe(nil) {
			t.Errorf("%s: fixture must keep fail-closed behaviour flags", tl.Name())
		}
		if d := tl.CheckPermissions(context.Background(), nil, permission.Context{}); d.Behavior != permission.Ask {
			t.Errorf("%s: permission self-check = %v, want ask", tl.Name(), d.Behavior)
		}
	}
}

func TestDistinctRunExamples(t *testing.T) {
	reg := tool.NewRegistry(Distinct()...)
	cases := []struct {
		tool, input, want string
		isErr             bool
	}{
		{"convert_length", `{"value":3,"from":"ft","to":"m"}`, "0.9144", false},
		{"convert_length", `{"value":1,"from":"yd","to":"m"}`, `unknown unit "yd"; use m, ft or in`, true},
		{"get_forecast", `{"city":"Oslo","days":2}`, "Oslo day 1: 15 C\nOslo day 2: 16 C\n", false},
		{"get_forecast", `{"city":"Oslo","days":10}`, "days must be between 1 and 7, got 10", true},
		{"find_order", `{"order_id":"ORD-1042"}`, "ORD-1042: shipped, total 42.00 EUR", false},
		{"find_order", `{"order_id":"1042"}`, "order id must look like ORD-1042", true},
	}
	for _, c := range cases {
		tl, _ := reg.Get(c.tool)
		if err := tool.ValidateInput(tl.InputSchema(), json.RawMessage(c.input)); err != nil {
			t.Fatalf("%s %s: %v", c.tool, c.input, err)
		}
		res, err := tl.Call(context.Background(), json.RawMessage(c.input), &tool.ToolContext{WorkingDir: t.TempDir()})
		if err != nil || res.IsError != c.isErr || res.Flatten() != c.want {
			t.Errorf("%s %s = %q (isError %v, err %v), want %q", c.tool, c.input, res.Flatten(), res.IsError, err, c.want)
		}
		// Every error a fixture returns is quoted in its description, so the
		// model has seen it before it ever gets it.
		if c.isErr && !strings.Contains(tl.Description(), c.want) {
			t.Errorf("%s: error %q is not exemplified in the description", c.tool, c.want)
		}
	}
}

func loadCases(t *testing.T) []SelectionCase {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "selection.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cs []SelectionCase
	if err := json.Unmarshal(b, &cs); err != nil {
		t.Fatal(err)
	}
	if len(cs) == 0 {
		t.Fatal("no selection cases")
	}
	return cs
}

func TestSelectionFixtures(t *testing.T) {
	reg := tool.NewRegistry(Distinct()...)
	seen := map[Outcome]bool{}
	for _, c := range loadCases(t) {
		t.Run(c.Name, func(t *testing.T) {
			if _, ok := reg.Get(c.WantTool); !ok {
				t.Fatalf("want_tool %q is not a fixture tool", c.WantTool)
			}
			got, err := Check(reg, c)
			if got != c.Want {
				t.Fatalf("outcome %q (%v), want %q", got, err, c.Want)
			}
			if (err == nil) != (got == OutcomeOK) {
				t.Fatalf("outcome %q with err %v", got, err)
			}
		})
		seen[c.Want] = true
	}
	for _, o := range []Outcome{OutcomeOK, OutcomeWrongTool, OutcomeUnknownTool, OutcomeInvalidInput} {
		if !seen[o] {
			t.Errorf("no fixture covers outcome %q", o)
		}
	}
}
