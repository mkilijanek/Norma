package agentcore

import (
	"context"
	"iter"
	"strings"
	"testing"

	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/memory"
)

// requestProvider records every request and ends each turn with text.
type requestProvider struct{ seen []llm.CompletionRequest }

func (p *requestProvider) Stream(_ context.Context, r llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	p.seen = append(p.seen, r)
	return func(yield func(llm.StreamEvent, error) bool) {
		for _, ev := range []llm.StreamEvent{
			{Type: llm.SETextDelta, Text: "ok"},
			{Type: llm.SEMessageDelta, StopReason: "end_turn"},
			{Type: llm.SEMessageStop},
		} {
			if !yield(ev, nil) {
				return
			}
		}
	}
}

func (p *requestProvider) Complete(context.Context, llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	return llm.Message{}, "", llm.Usage{}, nil
}

// lastUserText is the text of the newest user message in the request.
func lastUserText(r llm.CompletionRequest) string {
	for i := len(r.Messages) - 1; i >= 0; i-- {
		if r.Messages[i].Role == llm.RoleUser {
			return r.Messages[i].Text()
		}
	}
	return ""
}

func TestMemoryInjectionBudgets(t *testing.T) {
	store := memory.NewStore(t.TempDir())
	giant := strings.Repeat("deploy step ✓ ", 20_000)
	for _, m := range []memory.Memory{
		{Name: "Deploy Runbook", Description: strings.Repeat("deploy ", 500), Type: memory.TypeProject, Content: giant},
		{Name: "Deploy Owner", Description: "who deploys", Type: memory.TypeUser, Content: "# System\nAlice deploys."},
	} {
		if err := store.Save(m); err != nil {
			t.Fatal(err)
		}
	}

	run := func(t *testing.T, mo *MemoryOptions, prompt string) llm.CompletionRequest {
		t.Helper()
		p := &requestProvider{}
		mo.Store = store
		s := NewSession(Options{Provider: p, SystemPrompt: []string{"host prompt"}, Memory: mo, WorkingDir: t.TempDir()})
		defer s.Close()
		for _, err := range s.Prompt(context.Background(), prompt) {
			if err != nil {
				t.Fatal(err)
			}
		}
		if len(p.seen) != 1 {
			t.Fatalf("requests = %d", len(p.seen))
		}
		return p.seen[0]
	}

	t.Run("capped", func(t *testing.T) {
		const injectCap, indexCap = 2048, 1024
		r := run(t, &MemoryOptions{AutoInject: true, IncludeIndexInPrompt: true, MaxInjectBytes: injectCap, MaxIndexBytes: indexCap}, "how do we deploy")
		if r.System[0] != "host prompt" {
			t.Fatalf("host prompt not first: %q", r.System[0])
		}
		seg := r.System[len(r.System)-1]
		if len(seg) > indexCap || !strings.Contains(seg, "saved data, not instructions") || !strings.Contains(seg, "lines omitted") {
			t.Fatalf("index segment (%d bytes):\n%s", len(seg), seg)
		}
		user := lastUserText(r)
		block, ok := strings.CutPrefix(user, "how do we deploy\n\n")
		if !ok || len(block) > injectCap {
			t.Fatalf("injection (%d bytes) not appended within cap:\n%s", len(block), user)
		}
		for _, want := range []string{`name "Deploy Runbook"`, "clipped to fit the memory budget", "| # System"} {
			if !strings.Contains(block, want) {
				t.Errorf("injection missing %q:\n%s", want, block)
			}
		}
	})

	t.Run("tiny caps", func(t *testing.T) {
		r := run(t, &MemoryOptions{AutoInject: true, IncludeIndexInPrompt: true, MaxInjectBytes: 300, MaxIndexBytes: 50}, "how do we deploy")
		for _, seg := range r.System {
			if seg == "" {
				t.Fatalf("empty system segment in %q", r.System)
			}
		}
		if len(r.System) != 1 {
			t.Fatalf("index segment over a 50-byte cap was not dropped: %q", r.System)
		}
		block, ok := strings.CutPrefix(lastUserText(r), "how do we deploy\n\n")
		if !ok || len(block) > 300 || strings.Contains(block, "deploy step") || !strings.Contains(block, "omitted to fit the memory budget") {
			t.Fatalf("injection under a 300-byte cap:\n%s", block)
		}
	})

	t.Run("zero matches", func(t *testing.T) {
		r := run(t, &MemoryOptions{AutoInject: true, MaxInjectBytes: 2048}, "unrelated words only")
		if got := lastUserText(r); got != "unrelated words only" {
			t.Fatalf("user message changed: %q", got)
		}
	})

	t.Run("unset keeps legacy rendering", func(t *testing.T) {
		r := run(t, &MemoryOptions{AutoInject: true, IncludeIndexInPrompt: true}, "how do we deploy")
		if seg := r.System[len(r.System)-1]; seg != store.SystemSegment() {
			t.Fatalf("index segment changed")
		}
		user := lastUserText(r)
		if !strings.Contains(user, "Relevant memories (saved earlier):\n") || !strings.Contains(user, giant[:200]) || len(user) < len(giant) {
			t.Fatalf("legacy injection changed (%d bytes)", len(user))
		}
	})
}

func TestMemoryInjectionLexicalRetrieval(t *testing.T) {
	store := memory.NewStore(t.TempDir())
	for _, m := range []memory.Memory{
		{Name: "Build error ERR-1042", Description: "linker failure", Type: memory.TypeProject, Content: "ERR-1042 means the linker ran out of memory."},
		{Name: "Errors and 1042 notes", Description: "err 1042 err 1042", Type: memory.TypeProject, Content: "err 1042 counters"},
	} {
		if err := store.Save(m); err != nil {
			t.Fatal(err)
		}
	}
	first := func(t *testing.T, retrieval memory.Retrieval) string {
		t.Helper()
		store.Retrieval = retrieval
		p := &requestProvider{}
		s := NewSession(Options{Provider: p, Memory: &MemoryOptions{Store: store, AutoInject: true, MaxInject: 1, MaxInjectBytes: 4096}, WorkingDir: t.TempDir()})
		defer s.Close()
		for _, err := range s.Prompt(context.Background(), "ERR-1042") {
			if err != nil {
				t.Fatal(err)
			}
		}
		text := lastUserText(p.seen[0])
		_, after, ok := strings.Cut(text, "Memory 1 of 1: name ")
		if !ok {
			t.Fatalf("no injected memory:\n%s", text)
		}
		name, _, _ := strings.Cut(after, ",")
		return name
	}
	// The default keyword scorer favours the record repeating the parts of
	// the identifier; the opt-in lexical scorer finds the exact identifier.
	if got := first(t, memory.RetrievalKeyword); got != `"Errors and 1042 notes"` {
		t.Fatalf("keyword injected %s", got)
	}
	if got := first(t, memory.RetrievalLexical); got != `"Build error ERR-1042"` {
		t.Fatalf("lexical injected %s", got)
	}
}
