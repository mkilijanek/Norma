package eval

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"runtime"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/tool"
)

// pinnedManifest is the configuration fixture for the manifest tests; its
// JSON form is pinned in TestManifestPinnedJSON.
func pinnedManifest() *Manifest {
	return &Manifest{
		Commit:    "0123456789abcdef",
		GoVersion: "go1.26.0",
		OS:        "linux",
		Arch:      "amd64",
		Provider:  "scripted",
		Model:     "fixture-model",
		Limits: &Limits{
			MaxTurns:      4,
			MaxDurationMS: 30000,
			MaxTokens:     1024,
			Tools:         []string{"Read", "Glob"},
		},
		Resources:      []Resource{{"memory", "2Gi"}, {"cpu", "2"}},
		FixtureVersion: "eval-fixtures-v1",
	}
}

func TestManifestPinnedJSON(t *testing.T) {
	rep, err := (&Runner{Agent: doneAgent, Trials: 2, TrialTimeout: 5 * time.Second, FixtureRoot: t.TempDir(), Manifest: pinnedManifest()}).
		Run(context.Background(), Task{Name: "a", Grade: passGrade})
	if err != nil {
		t.Fatal(err)
	}
	got, err := json.Marshal(rep.Manifest)
	if err != nil {
		t.Fatal(err)
	}
	const want = `{"manifest_version":1,"commit":"0123456789abcdef","go_version":"go1.26.0","os":"linux","arch":"amd64",` +
		`"provider":"scripted","model":"fixture-model",` +
		`"limits":{"max_turns":4,"max_duration_ms":30000,"max_tokens":1024,"max_concurrency":0,"max_tool_output_chars":0,"max_tool_result_bytes":0,"context_window_tokens":0,"tools":["Glob","Read"]},` +
		`"resources":[{"name":"cpu","value":"2"},{"name":"memory","value":"2Gi"}],` +
		`"fixture_version":"eval-fixtures-v1","trials":2,"trial_timeout_ms":5000}`
	if string(got) != want {
		t.Fatalf("manifest JSON\n got: %s\nwant: %s", got, want)
	}
}

func TestManifestMissingFieldsStayUnknown(t *testing.T) {
	rep, err := (&Runner{Agent: doneAgent, FixtureRoot: t.TempDir(), Manifest: &Manifest{}}).
		Run(context.Background(), Task{Name: "a", Grade: passGrade})
	if err != nil {
		t.Fatal(err)
	}
	got, _ := json.Marshal(rep.Manifest)
	if want := `{"manifest_version":1,"trials":1,"trial_timeout_ms":0}`; string(got) != want {
		t.Fatalf("got %s, want %s", got, want)
	}

	// Without Runner.Manifest the report has none.
	rep, err = (&Runner{Agent: doneAgent, FixtureRoot: t.TempDir()}).Run(context.Background(), Task{Name: "a", Grade: passGrade})
	if err != nil {
		t.Fatal(err)
	}
	if b, _ := json.Marshal(rep); strings.Contains(string(b), "manifest\"") {
		t.Fatalf("manifest present without Runner.Manifest: %s", b)
	}
}

func TestCaptureEnvironment(t *testing.T) {
	m := CaptureEnvironment()
	if m.ManifestVersion != ManifestVersion || m.GoVersion != runtime.Version() || m.OS != runtime.GOOS || m.Arch != runtime.GOARCH {
		t.Fatalf("captured %+v", m)
	}
	if m.Provider != "" || m.Model != "" || m.Limits != nil || m.Resources != nil || m.FixtureVersion != "" {
		t.Fatalf("CaptureEnvironment guessed configuration: %+v", m)
	}
}

func TestLimitsFromQuery(t *testing.T) {
	l := LimitsFromQuery(harness.QueryInput{
		MaxTurns: 3, MaxDuration: 2 * time.Second, MaxTokens: 100, MaxConcurrency: 2, MaxToolOutputChars: 500, MaxToolResultBytes: 8192,
		Tools: tool.NewRegistry(tool.NewWrite(), tool.NewRead()),
	})
	want := Limits{MaxTurns: 3, MaxDurationMS: 2000, MaxTokens: 100, MaxConcurrency: 2, MaxToolOutputChars: 500, MaxToolResultBytes: 8192, Tools: []string{"Write", "Read"}}
	if l.MaxTurns != want.MaxTurns || l.MaxDurationMS != want.MaxDurationMS || l.MaxTokens != want.MaxTokens ||
		l.MaxConcurrency != want.MaxConcurrency || l.MaxToolOutputChars != want.MaxToolOutputChars || l.MaxToolResultBytes != want.MaxToolResultBytes || !slices.Equal(l.Tools, want.Tools) {
		t.Fatalf("got %+v, want %+v", l, want)
	}
}

func TestManifestRedaction(t *testing.T) {
	const (
		envSecret = "sk-env-secret-value"
		prompt    = "PROMPT-TEXT-must-not-appear"
	)
	t.Setenv("NORMA_EVAL_TEST_API_KEY", envSecret)
	m := CaptureEnvironment()
	m.Provider = "https://alice:hunter2@llm.example/v1?api_key=sk-query#frag"
	m.Model = "fixture-model"
	m.Resources = []Resource{{"memory", "2Gi"}, {"API_Token", "sk-resource"}, {"auth_header", "Bearer sk-hdr"}}
	orig := *m

	prov := NewScriptedProvider(TextTurn("done"))
	rep, err := (&Runner{FixtureRoot: t.TempDir(), Manifest: m}).Run(context.Background(), Task{
		Name:  "r",
		Input: prompt,
		Agent: QueryAgent(func(*Fixture) (harness.QueryInput, harness.QueryDeps, error) {
			return harness.QueryInput{Provider: prov, PermissionMode: permission.ModePlan}, harness.QueryDeps{}, nil
		}),
		Grade: passGrade,
	})
	if err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(Summarize(rep))
	if err != nil {
		t.Fatal(err)
	}
	rb, _ := json.Marshal(rep)
	for _, out := range []string{string(b), string(rb)} {
		for _, secret := range []string{envSecret, "hunter2", "alice", "sk-query", "frag", "sk-resource", "sk-hdr", prompt} {
			if strings.Contains(out, secret) {
				t.Fatalf("%q leaked into %s", secret, out)
			}
		}
	}
	if rep.Manifest.Provider != "https://llm.example/v1" {
		t.Fatalf("provider = %q", rep.Manifest.Provider)
	}
	want := []Resource{{"API_Token", "[redacted]"}, {"auth_header", "[redacted]"}, {"memory", "2Gi"}}
	if !slices.Equal(rep.Manifest.Resources, want) {
		t.Fatalf("resources = %+v", rep.Manifest.Resources)
	}
	if m.Provider != orig.Provider || m.Resources[1].Value != "sk-resource" {
		t.Fatal("Runner mutated the caller's manifest")
	}
}

func TestCompatible(t *testing.T) {
	mod := func(f func(*Manifest)) *Manifest {
		m := pinnedManifest()
		f(m)
		return m
	}
	cases := []struct {
		name string
		b    *Manifest
		want []string
	}{
		{"identical", pinnedManifest(), nil},
		{"commit ignored", mod(func(m *Manifest) { m.Commit = "fedcba" }), nil},
		{"tool and resource order ignored", mod(func(m *Manifest) {
			m.Limits.Tools = []string{"Glob", "Read"}
			m.Resources = []Resource{{"cpu", "2"}, {"memory", "2Gi"}}
		}), nil},
		{"model", mod(func(m *Manifest) { m.Model = "other" }), []string{"model"}},
		{"platform", mod(func(m *Manifest) { m.OS, m.GoVersion = "darwin", "go1.25.0" }), []string{"go_version", "os"}},
		{"turn limit", mod(func(m *Manifest) { m.Limits.MaxTurns = 8 }), []string{"limits.max_turns"}},
		{"tool set", mod(func(m *Manifest) { m.Limits.Tools = []string{"Read"} }), []string{"limits.tools"}},
		{"limits undeclared", mod(func(m *Manifest) { m.Limits = nil }), []string{"limits"}},
		{"resources", mod(func(m *Manifest) { m.Resources[0].Value = "4Gi" }), []string{"resources"}},
		{"fixtures and trials", mod(func(m *Manifest) { m.FixtureVersion, m.Trials = "v2", 5 }), []string{"fixture_version", "trials"}},
		{"missing", nil, []string{"manifest"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := Compatible(pinnedManifest(), tc.b); !slices.Equal(got, tc.want) {
				t.Fatalf("got %v, want %v", got, tc.want)
			}
		})
	}
	if got := Compatible(nil, nil); !slices.Equal(got, []string{"manifest"}) {
		t.Fatalf("nil manifests compatible: %v", got)
	}
}

func TestErrorClassification(t *testing.T) {
	agentErr := func(err error) AgentFunc {
		return func(context.Context, *Fixture, string) (*harness.Terminal, error) { return nil, err }
	}
	cases := []struct {
		name  string
		r     Runner
		task  Task
		phase Phase
		class ErrorClass
	}{
		{"setup", Runner{Agent: doneAgent}, Task{Setup: func(context.Context, *Fixture) error { return errors.New("seed") }}, PhaseSetup, ClassSetup},
		{"setup oom", Runner{Agent: doneAgent}, Task{Setup: func(context.Context, *Fixture) error {
			return &os.PathError{Op: "mmap", Path: "x", Err: syscall.ENOMEM}
		}}, PhaseSetup, ClassOOM},
		{"agent oom", Runner{}, Task{Agent: agentErr(fmt.Errorf("sandbox killed: %w", ErrOutOfMemory))}, PhaseAgent, ClassOOM},
		{"oom text is not oom", Runner{}, Task{Agent: agentErr(errors.New("out of memory"))}, PhaseAgent, ClassAgentError},
		{"agent", Runner{}, Task{Agent: agentErr(errors.New("backend down"))}, PhaseAgent, ClassAgentError},
		{"model error terminal", Runner{}, Task{Agent: func(context.Context, *Fixture, string) (*harness.Terminal, error) {
			return &harness.Terminal{Reason: harness.ReasonModelError, Err: errors.New("503")}, nil
		}}, PhaseAgent, ClassAgentError},
		{"timeout", Runner{TrialTimeout: 10 * time.Millisecond}, Task{Agent: func(ctx context.Context, _ *Fixture, _ string) (*harness.Terminal, error) {
			<-ctx.Done()
			return nil, ctx.Err()
		}}, PhaseAgent, ClassTimeout},
		{"grader", Runner{Agent: doneAgent}, Task{Grade: func(context.Context, *Fixture, *harness.Terminal) ([]Assertion, error) {
			return nil, nil
		}}, PhaseGrade, ClassGrader},
		{"cleanup", Runner{Agent: doneAgent}, Task{Setup: func(_ context.Context, fx *Fixture) error {
			fx.Cleanup(func() error { return errors.New("teardown") })
			return nil
		}}, PhaseCleanup, ClassCleanup},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			tc.task.Name = "c"
			if tc.task.Grade == nil {
				tc.task.Grade = passGrade
			}
			res := runOne(t, &tc.r, tc.task)
			if res.Status != StatusError || len(res.Errors) == 0 {
				t.Fatalf("not an infra error: %+v", res)
			}
			if e := res.Errors[0]; e.Phase != tc.phase || e.Class != tc.class {
				t.Fatalf("error %+v, want phase=%s class=%s", e, tc.phase, tc.class)
			}
		})
	}
}

// A loop that stops on its own turn or time budget is the agent's outcome: it
// is graded, not reported as an infrastructure error.
func TestBudgetTerminationIsGraded(t *testing.T) {
	for _, reason := range []harness.TerminalReason{harness.ReasonMaxTurns, harness.ReasonTimeout} {
		res := runOne(t, &Runner{}, Task{
			Name: "budget",
			Agent: func(context.Context, *Fixture, string) (*harness.Terminal, error) {
				return &harness.Terminal{Reason: reason, Turns: 4}, nil
			},
			Grade: func(context.Context, *Fixture, *harness.Terminal) ([]Assertion, error) {
				return []Assertion{Check("done", false, "")}, nil
			},
		})
		if res.Status != StatusFail || len(res.Errors) != 0 || res.TerminalReason != reason {
			t.Fatalf("%s: %+v", reason, res)
		}
	}
}
