package skill

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mkilijanek/Norma/compaction"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/tool"
)

func manifest(name, desc, body string) string {
	return "---\nname: " + name + "\ndescription: " + desc + "\n---\n" + body
}

// writeTree writes rel-path → content files under dir.
func writeTree(t *testing.T, dir string, files map[string]string) {
	t.Helper()
	for rel, content := range files {
		p := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func TestLoadDirStrictAcceptsSmallUTF8Catalog(t *testing.T) {
	dir := t.TempDir()
	writeTree(t, dir, map[string]string{
		"deploy/SKILL.md":        manifest("deploy", `"Ship a release: build, tag, push."`, "Run make deploy from ${SKILL_DIR}."),
		"deploy/scripts/run.sh":  "#!/bin/sh\ntouch " + filepath.Join(dir, "EXECUTED") + "\n",
		"deploy/reference.md":    "SECRET REFERENCE TEXT",
		"übersetzen.md":          "\uFEFF" + manifest("translate", "Übersetzt Texte — ins Deutsche.", "Translate carefully. 日本語"),
		"notes.txt":              "ignored",
		"empty-dir/readme.txt":   "no SKILL.md here",
		"multi/SKILL.md":         "---\nname: multi\ndescription: >\n  folded\n  description\nmcps: [browser]\n---\nBody.",
		"multi/assets/data.json": "{}",
	})
	r, err := LoadDirStrict(dir, LoadOptions{})
	if err != nil {
		t.Fatalf("LoadDirStrict: %v", err)
	}
	if got := len(r.List()); got != 3 {
		t.Fatalf("want 3 skills, got %d: %+v", got, r.List())
	}
	d, _ := r.Get("deploy")
	if !strings.Contains(d.Instructions, "make deploy") || strings.Contains(d.Instructions, "SECRET REFERENCE") {
		t.Fatalf("deploy instructions should be SKILL.md only: %q", d.Instructions)
	}
	if real, _ := filepath.EvalSymlinks(filepath.Join(dir, "deploy")); d.Dir != real {
		t.Fatalf("deploy Dir = %q, want %q", d.Dir, real)
	}
	tr, ok := r.Get("translate")
	if !ok || !strings.Contains(tr.Instructions, "日本語") || tr.Description != "Übersetzt Texte — ins Deutsche." {
		t.Fatalf("UTF-8 skill (with BOM) mishandled: %+v ok=%v", tr, ok)
	}
	m, _ := r.Get("multi")
	if m.Description != "folded description" || strings.Join(m.MCPs, ",") != "browser" {
		t.Fatalf("multi skill: %+v", m)
	}
	// Bundled scripts are never executed — not at load and not on invocation.
	if _, err := r.Tool().Call(context.Background(), json.RawMessage(`{"name":"deploy"}`), &tool.ToolContext{}); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "EXECUTED")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("bundled script must not run (stat err=%v)", err)
	}
}

func TestLoadDirStrictRejects(t *testing.T) {
	big := strings.Repeat("x", 600)
	cases := []struct {
		name  string
		files map[string]string
		opts  LoadOptions
		want  error
		hint  string // substring the actionable message must contain
	}{
		{"malformed YAML", map[string]string{"a/SKILL.md": "---\nname: a\ndescription: [unclosed\n---\nbody"}, LoadOptions{}, ErrInvalidSkill, "malformed YAML"},
		{"wrong YAML type", map[string]string{"a/SKILL.md": "---\nname: [a, b]\ndescription: d\n---\nbody"}, LoadOptions{}, ErrInvalidSkill, "malformed YAML"},
		{"no frontmatter", map[string]string{"README.md": "# Just a readme"}, LoadOptions{}, ErrInvalidSkill, "missing YAML frontmatter"},
		{"unclosed frontmatter", map[string]string{"a.md": "---\nname: a\ndescription: d\nbody"}, LoadOptions{}, ErrInvalidSkill, "missing YAML frontmatter"},
		{"missing name", map[string]string{"a/SKILL.md": "---\ndescription: d\n---\nbody"}, LoadOptions{}, ErrInvalidSkill, "missing name"},
		{"missing description", map[string]string{"a/SKILL.md": "---\nname: a\n---\nbody"}, LoadOptions{}, ErrInvalidSkill, "no description"},
		{"blank description", map[string]string{"a/SKILL.md": "---\nname: a\ndescription: \"  \"\n---\nbody"}, LoadOptions{}, ErrInvalidSkill, "no description"},
		{"quote in name", map[string]string{"a/SKILL.md": "---\nname: 'a\"b'\ndescription: d\n---\nbody"}, LoadOptions{}, ErrInvalidSkill, "may only contain"},
		{"space in name", map[string]string{"a/SKILL.md": manifest("\"a b\"", "d", "body")}, LoadOptions{}, ErrInvalidSkill, "may only contain"},
		{"leading dash name", map[string]string{"a/SKILL.md": manifest("\"-a\"", "d", "body")}, LoadOptions{}, ErrInvalidSkill, "must start"},
		{"long name", map[string]string{"a/SKILL.md": manifest(strings.Repeat("n", 65), "d", "body")}, LoadOptions{}, ErrInvalidSkill, "longer than"},
		{"control char description", map[string]string{"a/SKILL.md": "---\nname: a\ndescription: \"x\\u0007y\"\n---\nbody"}, LoadOptions{}, ErrInvalidSkill, "control characters"},
		{"long description", map[string]string{"a/SKILL.md": manifest("a", big, "body")}, LoadOptions{MaxDescriptionBytes: 100}, ErrInvalidSkill, "MaxDescriptionBytes"},
		{"invalid UTF-8", map[string]string{"a/SKILL.md": "---\nname: a\ndescription: \xff\xfe\n---\nbody"}, LoadOptions{}, ErrInvalidSkill, "UTF-8"},
		{"duplicate names", map[string]string{
			"a/SKILL.md": manifest("same", "d", "one"),
			"b/SKILL.md": manifest("same", "d", "two"),
		}, LoadOptions{}, ErrDuplicateSkill, "already declared by"},
		{"oversized manifest", map[string]string{"a/SKILL.md": manifest("a", "d", big)}, LoadOptions{MaxFileBytes: 256}, ErrSkillTooLarge, "MaxFileBytes"},
		{"too many skills", map[string]string{
			"a/SKILL.md": manifest("a", "d", "x"),
			"b/SKILL.md": manifest("b", "d", "x"),
			"c/SKILL.md": manifest("c", "d", "x"),
		}, LoadOptions{MaxSkills: 2}, ErrCatalogTooLarge, "MaxSkills"},
		{"oversized catalog", map[string]string{
			"a/SKILL.md": manifest("a", "d", big),
			"b/SKILL.md": manifest("b", "d", big),
		}, LoadOptions{MaxTotalBytes: 1000}, ErrCatalogTooLarge, "MaxTotalBytes"},
		{"too many entries", map[string]string{
			"1.txt": "", "2.txt": "", "3.txt": "",
		}, LoadOptions{MaxDirEntries: 2}, ErrCatalogTooLarge, "MaxDirEntries"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			writeTree(t, dir, tc.files)
			r, err := LoadDirStrict(dir, tc.opts)
			if !errors.Is(err, tc.want) {
				t.Fatalf("err = %v, want %v", err, tc.want)
			}
			if r != nil {
				t.Fatal("registry must be nil on error")
			}
			if !strings.Contains(err.Error(), tc.hint) {
				t.Fatalf("error %q lacks actionable hint %q", err, tc.hint)
			}
		})
	}
}

func TestLoadDirStrictRejectsEscapingPaths(t *testing.T) {
	outside := t.TempDir()
	writeTree(t, outside, map[string]string{
		"evil/SKILL.md": manifest("evil", "outside the root", "pwn"),
		"evil.md":       manifest("evil", "outside the root", "pwn"),
	})
	cases := []struct {
		name string
		link string // path under root
		to   string // target
	}{
		{"symlinked bare manifest", "evil.md", filepath.Join(outside, "evil.md")},
		{"symlinked skill directory", "evil", filepath.Join(outside, "evil")},
		{"symlinked SKILL.md", "inner/SKILL.md", filepath.Join(outside, "evil", "SKILL.md")},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			root := t.TempDir()
			writeTree(t, root, map[string]string{"ok/SKILL.md": manifest("ok", "d", "fine")})
			link := filepath.Join(root, tc.link)
			os.MkdirAll(filepath.Dir(link), 0o755)
			if err := os.Symlink(tc.to, link); err != nil {
				t.Skipf("symlinks unavailable: %v", err)
			}
			_, err := LoadDirStrict(root, LoadOptions{})
			if !errors.Is(err, ErrUnsafeSkillPath) {
				t.Fatalf("err = %v, want ErrUnsafeSkillPath", err)
			}
			// Legacy LoadDir behaviour is unchanged: it still follows the bare-file link.
			if tc.name == "symlinked bare manifest" {
				r, err := LoadDir(root)
				if err != nil {
					t.Fatal(err)
				}
				if _, ok := r.Get("evil"); !ok {
					t.Fatal("legacy LoadDir behaviour changed")
				}
			}
		})
	}
}

// The trusted root itself may be a symlink: it is resolved once and skills are
// loaded from (and their Dir reported under) the real directory.
func TestLoadDirStrictSymlinkedRoot(t *testing.T) {
	real := t.TempDir()
	writeTree(t, real, map[string]string{"ok/SKILL.md": manifest("ok", "d", "fine")})
	link := filepath.Join(t.TempDir(), "skills")
	if err := os.Symlink(real, link); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	r, err := LoadDirStrict(link, LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	s, ok := r.Get("ok")
	resolved, _ := filepath.EvalSymlinks(filepath.Join(real, "ok"))
	if !ok || s.Dir != resolved {
		t.Fatalf("skill %+v ok=%v, want Dir %q", s, ok, resolved)
	}
}

func TestLoadDirStrictMissingRoot(t *testing.T) {
	if _, err := LoadDirStrict(filepath.Join(t.TempDir(), "nope"), LoadOptions{}); err == nil {
		t.Fatal("missing root should error")
	}
}

// Files LoadDir accepts can be rejected by strict mode; LoadDir is unchanged.
func TestLoadDirLegacyUnchanged(t *testing.T) {
	dir := t.TempDir()
	writeTree(t, dir, map[string]string{
		"README.md":  "# readme",
		"a/SKILL.md": manifest("dup", "first", "one"),
		"b/SKILL.md": manifest("dup", "second", "two"),
		"c/SKILL.md": "---\nname: c\ndescription: [broken\n---\nbody",
	})
	r, err := LoadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := r.Get("README"); !ok {
		t.Fatal("legacy LoadDir should load README.md under its filename")
	}
	if d, _ := r.Get("dup"); d.Instructions != "two" {
		t.Fatalf("legacy LoadDir: later duplicate should win, got %q", d.Instructions)
	}
	if _, err := LoadDirStrict(dir, LoadOptions{}); err == nil {
		t.Fatal("strict mode should reject this directory")
	}
}

func TestSearchIsMetadataOnlyAndBounded(t *testing.T) {
	r := NewRegistry()
	for i := 0; i < 120; i++ {
		r.Add(Skill{Name: "gen" + string(rune('a'+i%26)) + string(rune('a'+i/26)), Description: "generic helper", Instructions: "SECRET BODY", MCPs: []string{"browser"}})
	}
	r.Add(Skill{Name: "deploy", Description: "Ship a release to production", Instructions: "SECRET BODY", MCPs: []string{"k8s"}})
	r.Add(Skill{Name: "legacy", WhenToUse: "when the  user\nwants legacy things"})
	fired := 0
	r.OnInvoke = func(Skill) string { fired++; return "UNLOCKED" }

	if got := r.Search("", 0); len(got) != DefaultSearchResults {
		t.Fatalf("default limit: got %d", len(got))
	}
	if got := r.Search("helper", 1000); len(got) != MaxSearchResults {
		t.Fatalf("limit not capped: got %d", len(got))
	}
	got := r.Search("RELEASE production", 5)
	if len(got) != 1 || got[0].Name != "deploy" {
		t.Fatalf("multi-term search: %+v", got)
	}
	if got := r.Search("legacy things", 5); len(got) != 1 || got[0].Description != "when the user wants legacy things" {
		t.Fatalf("WhenToUse fallback: %+v", got)
	}
	// An exact name match is first even when many others match.
	r.Add(Skill{Name: "helper", Description: "generic helper"})
	if got := r.Search("helper", 3); len(got) != 3 || got[0].Name != "helper" {
		t.Fatalf("exact match not first: %+v", got)
	}

	res, err := r.SearchTool().Call(context.Background(), json.RawMessage(`{"query":"deploy"}`), &tool.ToolContext{})
	if err != nil {
		t.Fatal(err)
	}
	out := res.Flatten()
	if !strings.Contains(out, "- deploy: Ship a release") {
		t.Fatalf("search tool output: %q", out)
	}
	for _, leak := range []string{"SECRET BODY", "k8s", "UNLOCKED"} {
		if strings.Contains(out, leak) {
			t.Fatalf("search disclosed %q: %q", leak, out)
		}
	}
	if len(res.Extra) != 0 {
		t.Fatal("search must not inject skill instructions")
	}
	if res, _ := r.SearchTool().Call(context.Background(), json.RawMessage(`{"query":"zzz"}`), &tool.ToolContext{}); !strings.Contains(res.Flatten(), "No skills matched") {
		t.Fatalf("no-match output: %q", res.Flatten())
	}
	_ = r.Tool().Prompt() // rendering the listing must not unlock either
	if fired != 0 {
		t.Fatalf("OnInvoke fired %d times from metadata search/listing", fired)
	}
	// Exact invocation still loads instructions and fires the hook.
	if res, _ := r.Tool().Call(context.Background(), json.RawMessage(`{"name":"deploy"}`), &tool.ToolContext{}); len(res.Extra) != 1 || fired != 1 {
		t.Fatalf("invocation: extra=%d fired=%d", len(res.Extra), fired)
	}
}

func TestBoundedListingIsHardCapped(t *testing.T) {
	r := NewRegistry()
	for i := 0; i < 300; i++ {
		r.Add(Skill{Name: "skill" + string(rune('a'+i%26)) + string(rune('a'+i/26)), Description: strings.Repeat("d", 400)})
	}
	legacy := r.Tool().Prompt()
	r.BoundedListing = true
	bounded := r.Tool().Prompt()
	if len(bounded) > maxSkillListingChars+len("Available skills:") {
		t.Fatalf("bounded listing %d chars exceeds cap", len(bounded))
	}
	if len(legacy) <= len(bounded) {
		t.Fatalf("legacy listing (%d) should keep listing names past the cap (bounded %d)", len(legacy), len(bounded))
	}
	if !strings.Contains(bounded, "more skill(s) not listed") || !strings.Contains(bounded, searchToolName) {
		t.Fatalf("bounded listing lacks omitted trailer: ...%s", bounded[len(bounded)-200:])
	}
	// An omitted skill is still invocable by exact name.
	last := r.List()[len(r.List())-1].Name
	if strings.Contains(bounded, "- "+last+":") {
		t.Fatalf("expected %q to be omitted", last)
	}
	res, _ := r.Tool().Call(context.Background(), json.RawMessage(`{"name":"`+last+`"}`), &tool.ToolContext{})
	if res.IsError || len(res.Extra) != 1 {
		t.Fatalf("omitted skill not invocable: %q", res.Flatten())
	}
	// Unknown-skill errors no longer dump every name in bounded mode.
	res, _ = r.Tool().Call(context.Background(), json.RawMessage(`{"name":"nope"}`), &tool.ToolContext{})
	if !res.IsError || strings.Contains(res.Flatten(), last) || !strings.Contains(res.Flatten(), searchToolName) {
		t.Fatalf("bounded unknown-skill error: %q", res.Flatten())
	}
}

// A skill loaded by the strict loader and invoked through the Skill tool keeps
// its instructions across an AutoCompact boundary.
func TestStrictSkillSurvivesCompaction(t *testing.T) {
	dir := t.TempDir()
	writeTree(t, dir, map[string]string{"deploy/SKILL.md": manifest("deploy", "ship it", "1. build\n2. ship")})
	r, err := LoadDirStrict(dir, LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	res, err := r.Tool().Call(context.Background(), json.RawMessage(`{"name":"deploy"}`), &tool.ToolContext{})
	if err != nil || len(res.Extra) != 1 {
		t.Fatalf("invoke: err=%v extra=%d", err, len(res.Extra))
	}
	msgs := []llm.Message{res.Extra[0]}
	for i := 0; i < 8; i++ {
		msgs = append(msgs, llm.UserText(strings.Repeat("x", 4000)))
	}
	c := compaction.New(compaction.Config{ContextWindow: 16000, MaxOutputTokens: 1000, KeepRecent: 2},
		func(context.Context, []llm.Message) (string, error) { return "DIGEST", nil })
	out := c.Pre(context.Background(), msgs, 15000)
	var summarized, found bool
	for _, m := range llm.MessagesForAPI(out) {
		if strings.Contains(m.Text(), "DIGEST") {
			summarized = true
		}
		if name, ok := llm.SkillInvocationName(m); ok && name == "deploy" && strings.Contains(m.Text(), "2. ship") {
			found = true
		}
	}
	if !summarized {
		t.Fatal("compaction did not run")
	}
	if !found {
		t.Fatal("strict-loaded skill instructions were not re-injected after compaction")
	}
}
