package tool

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
)

// LintCode identifies the kind of problem a LintDiagnostic reports. Codes are
// stable strings so hosts can filter or allow-list them.
type LintCode string

// Lint codes reported by LintTools.
const (
	// LintNilTool: the tool list holds a nil entry.
	LintNilTool LintCode = "nil-tool"
	// LintInvalidName: the name is empty or outside ^[A-Za-z0-9_-]{1,64}$, the
	// subset every provider accepts for tool names.
	LintInvalidName LintCode = "invalid-name"
	// LintDuplicateName: two tools share a name. Registry.Add silently keeps the
	// later one, so the earlier one is never offered to the model.
	LintDuplicateName LintCode = "duplicate-name"
	// LintNameCaseCollision: two names differ only in letter case ("Read" and
	// "read"); a model can easily pick the wrong one.
	LintNameCaseCollision LintCode = "name-case-collision"
	// LintMissingDescription: the tool description is empty.
	LintMissingDescription LintCode = "missing-description"
	// LintDuplicateDescription: two tools carry the same description, so the
	// model has nothing to tell them apart by.
	LintDuplicateDescription LintCode = "duplicate-description"
	// LintMissingSchema: InputSchema returned nil.
	LintMissingSchema LintCode = "missing-schema"
	// LintRootNotObject: the top-level schema type is not "object".
	LintRootNotObject LintCode = "root-not-object"
	// LintUnsupportedType: "type" is not one of the six ValidateInput checks
	// (object, string, number, integer, boolean, array) or is not a string,
	// e.g. a ["string","null"] union.
	LintUnsupportedType LintCode = "unsupported-type"
	// LintUnsupportedKeyword: a keyword outside the supported subset, such as
	// oneOf, anyOf, allOf, not or $ref. ValidateInput ignores it, so the model is
	// told about a constraint that is never checked.
	LintUnsupportedKeyword LintCode = "unsupported-keyword"
	// LintMalformedSchema: a keyword has the wrong shape (properties is not an
	// object, required is not a list of strings, a property schema is not an
	// object, ...).
	LintMalformedSchema LintCode = "malformed-schema"
	// LintRequiredNotDeclared: a name in "required" has no entry in
	// "properties", so the model is asked for an argument it is never described.
	LintRequiredNotDeclared LintCode = "required-not-declared"
	// LintMissingPropertyDescription: a top-level property has no description.
	// It is the only warning-level code; every other code is an error.
	LintMissingPropertyDescription LintCode = "missing-property-description"
)

// LintSeverity grades a diagnostic.
type LintSeverity string

const (
	// LintError marks a contract the model cannot use reliably: the tool is
	// shadowed, unnamed, undescribed, or its schema leaves the supported subset.
	LintError LintSeverity = "error"
	// LintWarning marks authoring advice: the contract works but gives a small
	// model less to go on than it should.
	LintWarning LintSeverity = "warning"
)

// LintDiagnostic is one problem found in a tool contract. Path locates it
// inside the input schema ("" for the tool itself, "properties.file_path",
// "properties.edits.items", ...).
type LintDiagnostic struct {
	Tool     string
	Severity LintSeverity
	Code     LintCode
	Path     string
	Message  string
}

// String renders the diagnostic as `tool: severity [code] path: message`.
func (d LintDiagnostic) String() string {
	name := d.Tool
	if name == "" {
		name = "<unnamed>"
	}
	if d.Path == "" {
		return fmt.Sprintf("%s: %s [%s] %s", name, d.Severity, d.Code, d.Message)
	}
	return fmt.Sprintf("%s: %s [%s] %s: %s", name, d.Severity, d.Code, d.Path, d.Message)
}

// LintErrors returns only the diagnostics of severity LintError.
func LintErrors(ds []LintDiagnostic) []LintDiagnostic {
	var out []LintDiagnostic
	for _, d := range ds {
		if d.Severity == LintError {
			out = append(out, d)
		}
	}
	return out
}

// severityOf maps each code to its severity.
func severityOf(c LintCode) LintSeverity {
	switch c {
	case LintMissingPropertyDescription:
		return LintWarning
	}
	return LintError
}

func diag(tool string, code LintCode, path, msg string) LintDiagnostic {
	return LintDiagnostic{Tool: tool, Severity: severityOf(code), Code: code, Path: path, Message: msg}
}

var toolNameRE = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)

// supportedTypes are the schema types ValidateInput checks.
var supportedTypes = map[string]bool{
	"object": true, "string": true, "number": true, "integer": true, "boolean": true, "array": true,
}

// supportedKeywords is the schema subset a tool may use. The structural ones
// (type, properties, required, items) are enforced by ValidateInput; the rest
// are annotations that guide the model and are allowed even though
// ValidateInput does not check them (a tool must still validate its own
// ranges and enums in Run).
var supportedKeywords = map[string]bool{
	"type": true, "properties": true, "required": true, "items": true,
	"description": true, "title": true, "enum": true, "default": true, "examples": true,
	"minimum": true, "maximum": true, "minLength": true, "maxLength": true,
	"minItems": true, "maxItems": true, "format": true, "pattern": true,
	"additionalProperties": true,
}

// LintTools checks tool contracts against the schema subset Norma supports and
// reports what a model would trip over: duplicate or near-duplicate names,
// missing descriptions, unsupported schema constructs and required names that
// are not declared as properties.
//
// Pass the same list a host hands to NewRegistry (or agentcore Options.Tools):
// duplicates are detected on the list, before Registry.Add would silently keep
// only the last one. LintTools is opt-in, never changes the tools or the
// registry, and never executes a tool: it reads only Name, Description and
// InputSchema.
//
// Diagnostics are deterministic: tools in list order, schema paths in sorted
// key order, cross-tool findings after per-tool ones. A nil result means the
// list is clean. Lint detects only mechanical problems; it cannot tell that two
// differently worded tools overlap in purpose.
func LintTools(tools []CoreTool) []LintDiagnostic {
	var out []LintDiagnostic
	seenName := map[string]int{}    // exact name -> first index
	seenFold := map[string]string{} // lower-cased name -> first spelling
	seenDesc := map[string]string{} // normalized description -> first tool
	var cross []LintDiagnostic
	for i, t := range tools {
		if t == nil {
			out = append(out, diag("", LintNilTool, "", fmt.Sprintf("tool at index %d is nil", i)))
			continue
		}
		name := t.Name()
		if !toolNameRE.MatchString(name) {
			out = append(out, diag(name, LintInvalidName, "", fmt.Sprintf("name %q must match ^[A-Za-z0-9_-]{1,64}$", name)))
		}
		if first, dup := seenName[name]; dup {
			cross = append(cross, diag(name, LintDuplicateName, "", fmt.Sprintf("tool at index %d reuses the name of the tool at index %d; the registry keeps only the later one", i, first)))
		} else {
			seenName[name] = i
			fold := strings.ToLower(name)
			if other, clash := seenFold[fold]; clash {
				cross = append(cross, diag(name, LintNameCaseCollision, "", fmt.Sprintf("name differs from %q only in letter case; rename one of them", other)))
			} else {
				seenFold[fold] = name
			}
		}

		desc := strings.TrimSpace(t.Description())
		if desc == "" {
			out = append(out, diag(name, LintMissingDescription, "", "description is empty; say what the tool does, when to use it and what it returns"))
		} else {
			key := strings.ToLower(strings.Join(strings.Fields(desc), " "))
			if other, dup := seenDesc[key]; dup && other != name {
				cross = append(cross, diag(name, LintDuplicateDescription, "", fmt.Sprintf("description is identical to that of %q; describe what sets the two apart", other)))
			} else if !dup {
				seenDesc[key] = name
			}
		}

		out = append(out, lintSchema(name, t.InputSchema())...)
	}
	return append(out, cross...)
}

func lintSchema(name string, schema map[string]any) []LintDiagnostic {
	if schema == nil {
		return []LintDiagnostic{diag(name, LintMissingSchema, "",
			`input schema is nil; use {"type":"object","properties":{}} for a tool without arguments`)}
	}
	l := &schemaLinter{tool: name}
	if typ, ok := schema["type"].(string); !ok || typ != "object" {
		l.add(LintRootNotObject, "", fmt.Sprintf(`top-level "type" must be "object", got %s`, describe(schema["type"])))
	}
	l.walk(schema, "", true)
	return l.out
}

type schemaLinter struct {
	tool string
	out  []LintDiagnostic
}

func (l *schemaLinter) add(code LintCode, path, msg string) {
	l.out = append(l.out, diag(l.tool, code, path, msg))
}

func (l *schemaLinter) walk(s map[string]any, path string, root bool) {
	for _, k := range sortedKeys(s) {
		if !supportedKeywords[k] {
			l.add(LintUnsupportedKeyword, path, fmt.Sprintf("keyword %q is outside the supported subset and is not validated; express the constraint with type/properties/required/items/enum", k))
		}
	}
	if raw, ok := s["type"]; ok {
		if typ, isStr := raw.(string); !isStr || !supportedTypes[typ] {
			l.add(LintUnsupportedType, path, fmt.Sprintf("type %s is not one of object, string, number, integer, boolean, array", describe(raw)))
		}
	}

	var props map[string]any
	if raw, ok := s["properties"]; ok {
		if props, ok = raw.(map[string]any); !ok {
			l.add(LintMalformedSchema, path, fmt.Sprintf(`"properties" must be an object, got %T`, raw))
		}
	}
	if raw, ok := s["required"]; ok {
		req, ok := requiredNames(raw)
		if !ok {
			l.add(LintMalformedSchema, path, fmt.Sprintf(`"required" must be a list of strings, got %T`, raw))
		}
		for _, r := range req {
			if _, declared := props[r]; !declared {
				l.add(LintRequiredNotDeclared, path, fmt.Sprintf("required property %q is not declared in properties", r))
			}
		}
	}
	for _, k := range sortedKeys(props) {
		p := join(path, "properties."+k)
		ps, ok := props[k].(map[string]any)
		if !ok {
			l.add(LintMalformedSchema, p, fmt.Sprintf("property schema must be an object, got %T", props[k]))
			continue
		}
		if root {
			if d, _ := ps["description"].(string); strings.TrimSpace(d) == "" {
				l.add(LintMissingPropertyDescription, p, "property has no description; state its meaning, unit and an example value")
			}
		}
		l.walk(ps, p, false)
	}
	if raw, ok := s["items"]; ok {
		if is, ok := raw.(map[string]any); ok {
			l.walk(is, join(path, "items"), false)
		} else {
			l.add(LintMalformedSchema, join(path, "items"), fmt.Sprintf(`"items" must be a single schema object, got %T`, raw))
		}
	}
}

// requiredNames reads a "required" list. Both []any (decoded JSON) and
// []string (Go literals) are accepted; ValidateInput enforces both forms.
func requiredNames(v any) ([]string, bool) {
	switch r := v.(type) {
	case []string:
		return r, true
	case []any:
		out := make([]string, 0, len(r))
		for _, e := range r {
			s, ok := e.(string)
			if !ok {
				return out, false
			}
			out = append(out, s)
		}
		return out, true
	}
	return nil, false
}

func sortedKeys(m map[string]any) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func describe(v any) string {
	if v == nil {
		return "nothing"
	}
	if s, ok := v.(string); ok {
		return fmt.Sprintf("%q", s)
	}
	return fmt.Sprintf("%v (%T)", v, v)
}
