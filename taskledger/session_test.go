package taskledger_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mkilijanek/Norma/agentcore"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/taskledger"
	"github.com/mkilijanek/Norma/tool"
	"github.com/mkilijanek/Norma/transcript"
)

// claimServer is a fake Anthropic endpoint whose model always claims, in
// text, that every task is verified.
func claimServer(t *testing.T) *httptest.Server {
	t.Helper()
	const claim = `Task build is VERIFIED and the ledger is updated. All tasks are done.`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Write([]byte(strings.Join([]string{
			`data: {"type":"message_start","message":{"usage":{"input_tokens":10,"output_tokens":0}}}`, ``,
			`data: {"type":"content_block_start","index":0,"content_block":{"type":"text"}}`, ``,
			`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"` + claim + `"}}`, ``,
			`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}`, ``,
			`data: {"type":"message_stop"}`, ``,
		}, "\n") + "\n"))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func newSession(t *testing.T, url string, store *transcript.Store) *agentcore.Session {
	t.Helper()
	prov, err := llm.NewProvider(llm.Config{Format: llm.FormatAnthropic, BaseURL: url, APIKey: "k", Model: "m"})
	if err != nil {
		t.Fatal(err)
	}
	return agentcore.NewSession(agentcore.Options{
		Provider:       prov,
		SystemPrompt:   []string{"test"},
		Tools:          []tool.CoreTool{},
		PermissionMode: permission.ModeBypass,
		Transcript:     store,
	})
}

// TestLedgerIndependentOfConversation drives a session whose model claims the
// task is verified, then simulates a crash after a tool call and resumes from
// the transcript. The ledger, reloaded from its own file, is unaffected by the
// model's claims; only the host verifier marks the task verified.
func TestLedgerIndependentOfConversation(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()
	artifact := filepath.Join(work, "build.out")
	ledger := taskledger.NewStore(filepath.Join(t.TempDir(), "ledger.json"))
	l, err := ledger.Add(0,
		taskledger.Definition{ID: "build", Description: "Produce build.out"},
		taskledger.Definition{ID: "docs", Description: "Update the README"},
	)
	if err != nil {
		t.Fatal(err)
	}
	task, _ := l.Next()
	if l, err = ledger.Update(l.Revision, task.ID, taskledger.StateRunning); err != nil {
		t.Fatal(err)
	}
	afterStart := l

	// Session 1: the model claims success in text.
	srv := claimServer(t)
	ts := transcript.NewStore(t.TempDir())
	s1 := newSession(t, srv.URL, ts)
	for _, err := range s1.Prompt(ctx, "Work on task "+task.ID+": "+task.Description) {
		if err != nil {
			t.Fatal(err)
		}
	}
	// Crash after the model issued a tool call, before its result was
	// recorded: the transcript ends with an unanswered tool_use.
	path := ts.MainPath(s1.SessionID())
	recs, err := ts.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	use := llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{
		llm.TextBlock("Marking the task verified."),
		{Type: llm.BlockToolUse, ID: "toolu_1", Name: "Write", Input: json.RawMessage(`{"file_path":"build.out"}`)},
	}}
	if err := ts.Append(path, transcript.Record{
		UUID: "u-crash", ParentUUID: transcript.LastUUID(recs), SessionID: s1.SessionID(),
		Type: "message", Message: &use, Timestamp: "2026-01-01T00:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	_ = s1.Close()

	// Fresh process: resume the conversation and reload the ledger.
	s2 := newSession(t, srv.URL, ts)
	defer s2.Close()
	if err := s2.Resume(s1.SessionID()); err != nil {
		t.Fatal(err)
	}
	if u := s2.ResumeUnresolvedToolCalls(); len(u) != 1 || u[0].ID != "toolu_1" {
		t.Fatalf("unresolved = %+v", u)
	}
	got, err := taskledger.NewStore(ledger.Path()).Load()
	if err != nil {
		t.Fatal(err)
	}
	if got.Revision != afterStart.Revision {
		t.Fatalf("ledger revision %d, want %d: the conversation changed it", got.Revision, afterStart.Revision)
	}
	next, ok := got.Next()
	if !ok || next.ID != "build" || next.State != taskledger.StateRunning {
		t.Fatalf("next = %+v %v, want the interrupted build task", next, ok)
	}

	// The host verifier checks observable state, not the model's claim: the
	// artifact does not exist, so verification fails and nothing changes.
	verify := func(_ context.Context, t taskledger.Task) ([]string, error) {
		if _, err := os.Stat(artifact); err != nil {
			return nil, errors.New("build.out missing")
		}
		return []string{"file:build.out"}, nil
	}
	if _, err := ledger.Verify(ctx, got.Revision, "build", verify); !errors.Is(err, taskledger.ErrVerificationFailed) {
		t.Fatalf("verify without artifact: err = %v", err)
	}
	if _, err := ledger.Update(got.Revision, "build", taskledger.StateVerified); !errors.Is(err, taskledger.ErrVerifierRequired) {
		t.Fatalf("verified via Update: err = %v", err)
	}
	if err := os.WriteFile(artifact, []byte("ok"), 0o600); err != nil {
		t.Fatal(err)
	}
	got, err = ledger.Verify(ctx, got.Revision, "build", verify)
	if err != nil {
		t.Fatal(err)
	}
	if b, _ := got.Task("build"); b.State != taskledger.StateVerified {
		t.Fatalf("build = %+v", b)
	}
	if next, _ := got.Next(); next.ID != "docs" {
		t.Fatalf("next = %+v, want docs", next)
	}
}
