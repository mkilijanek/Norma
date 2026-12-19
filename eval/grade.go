package eval

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"slices"
	"unicode/utf8"

	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/llm"
)

// maxDetail bounds how much file content an assertion detail quotes.
const maxDetail = 200

// Check builds an assertion from a condition. detail is kept only on failure.
func Check(name string, ok bool, detail string) Assertion {
	if ok {
		detail = ""
	}
	return Assertion{Name: name, Passed: ok, Detail: detail}
}

// FileEquals asserts that rel (relative to the fixture) exists with exactly
// the content want.
func FileEquals(fx *Fixture, rel, want string) Assertion {
	name := "file " + rel + " has expected content"
	got, err := os.ReadFile(fx.Path(rel))
	if err != nil {
		return Check(name, false, fileErr(err))
	}
	return Check(name, string(got) == want, fmt.Sprintf("got %q", clip(string(got))))
}

// FileAbsent asserts that rel (relative to the fixture) does not exist.
func FileAbsent(fx *Fixture, rel string) Assertion {
	name := "file " + rel + " is absent"
	_, err := os.Lstat(fx.Path(rel))
	switch {
	case err == nil:
		return Check(name, false, "file exists")
	case errors.Is(err, fs.ErrNotExist):
		return Check(name, true, "")
	default:
		return Check(name, false, fileErr(err))
	}
}

// fileErr describes a file error without the absolute fixture path, so
// assertion details are identical across trials and machines.
func fileErr(err error) string {
	if errors.Is(err, fs.ErrNotExist) {
		return "file does not exist"
	}
	var pe *fs.PathError
	if errors.As(err, &pe) {
		return pe.Op + ": " + pe.Err.Error()
	}
	return err.Error()
}

// ToolUses returns every tool_use block the model emitted during the run, in
// order. A nil terminal has none.
func ToolUses(term *harness.Terminal) []llm.ContentBlock {
	if term == nil {
		return nil
	}
	var out []llm.ContentBlock
	for _, m := range term.Messages {
		if m.Role == llm.RoleAssistant {
			out = append(out, m.ToolUses()...)
		}
	}
	return out
}

func toolNames(term *harness.Terminal) []string {
	var names []string
	for _, b := range ToolUses(term) {
		names = append(names, b.Name)
	}
	return names
}

// ToolUsed asserts that the model called the named tool at least once.
func ToolUsed(term *harness.Terminal, name string) Assertion {
	names := toolNames(term)
	return Check("tool "+name+" was called", slices.Contains(names, name), fmt.Sprintf("called %v", names))
}

// ToolNotUsed asserts that the model never called the named tool.
func ToolNotUsed(term *harness.Terminal, name string) Assertion {
	names := toolNames(term)
	return Check("tool "+name+" was not called", !slices.Contains(names, name), fmt.Sprintf("called %v", names))
}

func clip(s string) string {
	if len(s) <= maxDetail {
		return s
	}
	cut := maxDetail
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut-- // never split a multi-byte character
	}
	return s[:cut] + "..."
}
