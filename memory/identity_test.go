package memory

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mkilijanek/Norma/tool"
)

func TestSaveRejectsInvalidNames(t *testing.T) {
	for _, name := range []string{
		"",
		"   ",
		"日本語",       // no ASCII letter or digit: the slug would be empty (".md")
		"—…!?",      // punctuation only
		"a\nb",      // would inject a frontmatter line
		"tab\tname", // control character
		"Memory",    // would map onto MEMORY.md on a case-insensitive file system
		" memory! ",
	} {
		t.Run(name, func(t *testing.T) {
			s := NewStore(t.TempDir())
			err := s.Save(Memory{Name: name, Content: "x"})
			if !errors.Is(err, ErrInvalidName) {
				t.Fatalf("Save(%q) err=%v, want ErrInvalidName", name, err)
			}
			if _, err := s.Read(name); !errors.Is(err, ErrInvalidName) {
				t.Fatalf("Read(%q) err=%v, want ErrInvalidName", name, err)
			}
			if entries, _ := os.ReadDir(s.Dir); len(entries) != 0 {
				t.Fatalf("Save(%q) wrote %d entries", name, len(entries))
			}
		})
	}
}

func TestSaveRejectsCollisions(t *testing.T) {
	for _, tc := range []struct{ first, second, file string }{
		{"C++", "C#", "c.md"},
		{"Foo Bar", "foo-bar", "foo-bar.md"},
		{"Foo Bar", "foo bar", "foo-bar.md"},
		{"Café", "Cafà", "caf.md"},
		{"Café notes", "Caf notes", "caf-notes.md"},
		{"naïve", "na ve", "na-ve.md"},
		{"x/y", "x.y", "x-y.md"},
	} {
		t.Run(tc.first+"|"+tc.second, func(t *testing.T) {
			s := NewStore(t.TempDir())
			if err := s.Save(Memory{Name: tc.first, Content: "original"}); err != nil {
				t.Fatalf("save first: %v", err)
			}
			err := s.Save(Memory{Name: tc.second, Content: "intruder"})
			if !errors.Is(err, ErrNameCollision) || !strings.Contains(err.Error(), tc.first) {
				t.Fatalf("Save(%q) err=%v, want ErrNameCollision naming %q", tc.second, err, tc.first)
			}
			data, _ := os.ReadFile(filepath.Join(s.Dir, tc.file))
			if !strings.Contains(string(data), "name: "+tc.first+"\n") || !strings.Contains(string(data), "original") {
				t.Fatalf("first memory changed:\n%s", data)
			}
			m, err := s.Read(tc.first)
			if err != nil || m.Name != tc.first || !strings.Contains(m.Content, "original") {
				t.Fatalf("Read(%q)=%+v err=%v", tc.first, m, err)
			}
			// A different name that maps to the same file is not that memory
			// (the slug itself still resolves, as documented).
			if tc.second != slug(tc.second) {
				if _, err := s.Read(tc.second); !errors.Is(err, ErrNameCollision) || !errors.Is(err, fs.ErrNotExist) {
					t.Fatalf("Read(%q) err=%v, want ErrNameCollision and fs.ErrNotExist", tc.second, err)
				}
			}
		})
	}
}

func TestSaveUpdateAndRoundTrip(t *testing.T) {
	s := NewStore(t.TempDir())
	for _, name := range []string{"Café notes", "  Deploy  ", "C++", "naïve résumé"} {
		if err := s.Save(Memory{Name: name, Description: "v1", Content: "first"}); err != nil {
			t.Fatalf("save %q: %v", name, err)
		}
		// Saving the same name again is a deliberate update.
		if err := s.Save(Memory{Name: name, Description: "v2", Type: TypeProject, Content: "second"}); err != nil {
			t.Fatalf("update %q: %v", name, err)
		}
		want := strings.TrimSpace(name)
		m, err := s.Read(name)
		if err != nil || m.Name != want || m.Description != "v2" || m.Type != TypeProject || strings.TrimSpace(m.Content) != "second" {
			t.Fatalf("Read(%q)=%+v err=%v", name, m, err)
		}
		// The slug still resolves to the same record.
		if bySlug, err := s.Read(slug(want)); err != nil || bySlug.Name != want {
			t.Fatalf("Read(slug %q)=%+v err=%v", slug(want), bySlug, err)
		}
	}
	mems, _ := s.Scan()
	if len(mems) != 4 {
		t.Fatalf("scan=%d, want 4", len(mems))
	}
	if idx := s.Index(); !strings.Contains(idx, "[Café notes](caf-notes.md)") || !strings.Contains(idx, "[Deploy](deploy.md)") {
		t.Fatalf("index:\n%s", idx)
	}
}

// Memories written before names were validated keep resolving to the same
// files, including a hand-written file without frontmatter.
func TestExistingFilesKeepResolving(t *testing.T) {
	dir := t.TempDir()
	write := func(file, body string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, file), []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write("user-role.md", "---\nname: User Role\ndescription: job\ntype: user\n---\n\nGo engineer.\n")
	write("caf-notes.md", "---\nname: Café notes\ndescription: d\n---\n\nold\n")
	write("legacy-note.md", "plain body without frontmatter\n")
	s := NewStore(dir)

	for name, file := range map[string]string{
		"User Role":   "user-role.md",
		"user-role":   "user-role.md",
		"Café notes":  "caf-notes.md",
		"legacy-note": "legacy-note.md",
	} {
		m, err := s.Read(name)
		if err != nil || filepath.Base(m.Path) != file {
			t.Fatalf("Read(%q)=%+v err=%v, want %s", name, m, err, file)
		}
	}
	if err := s.Save(Memory{Name: "Café notes", Content: "new"}); err != nil {
		t.Fatalf("update existing: %v", err)
	}
	if err := s.Save(Memory{Name: "legacy-note", Content: "rewritten"}); err != nil {
		t.Fatalf("update frontmatter-less file by its base name: %v", err)
	}
	if err := s.Save(Memory{Name: "Legacy Note", Content: "x"}); !errors.Is(err, ErrNameCollision) {
		t.Fatalf("Save(Legacy Note) err=%v, want ErrNameCollision", err)
	}
	if m, _ := s.Read("caf-notes"); strings.TrimSpace(m.Content) != "new" || m.Name != "Café notes" {
		t.Fatalf("caf-notes=%+v", m)
	}
	if entries, _ := os.ReadDir(dir); len(entries) != 4 { // 3 memories + MEMORY.md
		t.Fatalf("entries=%d, want 4", len(entries))
	}
}

func TestRecordToolReportsCollision(t *testing.T) {
	s := NewStore(t.TempDir())
	rec := RecordTool(s)
	call := func(input string) tool.Result {
		t.Helper()
		res, err := rec.Call(context.Background(), []byte(input), &tool.ToolContext{})
		if err != nil {
			t.Fatalf("call: %v", err)
		}
		return res
	}
	if res := call(`{"name":"C++","content":"original"}`); res.IsError {
		t.Fatalf("record: %q", res.Flatten())
	}
	res := call(`{"name":"C#","content":"intruder"}`)
	if !res.IsError || !strings.Contains(res.Flatten(), `"C++"`) {
		t.Fatalf("collision not reported: %q", res.Flatten())
	}
	if res := call(`{"name":"日本語","content":"x"}`); !res.IsError || !strings.Contains(res.Flatten(), "ASCII letter or digit") {
		t.Fatalf("invalid name not reported: %q", res.Flatten())
	}
	if m, err := s.Read("C++"); err != nil || strings.TrimSpace(m.Content) != "original" {
		t.Fatalf("Read(C++)=%+v err=%v", m, err)
	}
}

// A description or type cannot smuggle a second name line into the
// frontmatter and so change the record's identity.
func TestFrontmatterFieldsCannotForgeName(t *testing.T) {
	s := NewStore(t.TempDir())
	if err := s.Save(Memory{Name: "C++", Description: "x\nname: C#", Type: Type("user\r\nname: C#"), Content: "original"}); err != nil {
		t.Fatalf("save: %v", err)
	}
	m, err := s.Read("C++")
	if err != nil || m.Name != "C++" || strings.ContainsAny(m.Description+string(m.Type), "\r\n") {
		t.Fatalf("Read(C++)=%+v err=%v", m, err)
	}
	if err := s.Save(Memory{Name: "C#", Content: "intruder"}); !errors.Is(err, ErrNameCollision) {
		t.Fatalf("Save(C#) err=%v, want ErrNameCollision", err)
	}
	if err := s.Save(Memory{Name: "C++", Content: "updated"}); err != nil {
		t.Fatalf("update C++: %v", err)
	}
}
