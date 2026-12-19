package eval

import (
	"encoding/json"
	"testing"

	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/llm"
)

func TestStatsNearestRank(t *testing.T) {
	seq := func(n int) []int64 {
		s := make([]int64, n)
		for i := range s {
			s[i] = int64(n - i) // reversed: Stats must sort
		}
		return s
	}
	cases := []struct {
		n           int
		median, p95 int64
	}{
		{1, 1, 1},
		{2, 1, 2},
		{3, 2, 3},
		{20, 10, 19},
		{100, 50, 95},
	}
	for _, tc := range cases {
		s := newStats(seq(tc.n))
		if s.N != tc.n || *s.Median != tc.median || *s.P95 != tc.p95 {
			t.Fatalf("n=%d: got n=%d median=%d p95=%d, want %d/%d", tc.n, s.N, *s.Median, *s.P95, tc.median, tc.p95)
		}
	}
	if s := newStats(nil); s.N != 0 || s.Median != nil || s.P95 != nil {
		t.Fatalf("empty stats fabricated values: %+v", s)
	}
	in := seq(20)
	if s := NewStats(in); s.N != 20 || *s.Median != 10 || *s.P95 != 19 || in[0] != 20 {
		t.Fatalf("NewStats = %+v (input modified: %v)", s, in[0] != 20)
	}
	if s := NewStats(nil); s.Median != nil || s.P95 != nil {
		t.Fatalf("NewStats(nil) fabricated values: %+v", s)
	}
}

func usage(in, out int) *llm.Usage { return &llm.Usage{InputTokens: in, OutputTokens: out} }

func sampleReport(m *Manifest) *Report {
	return &Report{
		FormatVersion: FormatVersion,
		Manifest:      m,
		Tasks: []TaskReport{
			{Task: "edit", Results: []TrialResult{
				{Task: "edit", Trial: 1, Status: StatusPass, TerminalReason: harness.ReasonCompleted, Usage: usage(10, 5), ElapsedMS: 30},
				{Task: "edit", Trial: 2, Status: StatusFail, TerminalReason: harness.ReasonMaxTurns, Usage: usage(40, 10), ElapsedMS: 10},
				{Task: "edit", Trial: 3, Status: StatusError, TerminalReason: harness.ReasonModelError, Usage: usage(1, 0), ElapsedMS: 20,
					Errors: []TrialError{{Phase: PhaseAgent, Class: ClassAgentError, Message: "503"}}},
			}},
			{Task: "seed", Results: []TrialResult{
				{Task: "seed", Trial: 1, Status: StatusError, ElapsedMS: 1,
					Errors: []TrialError{{Phase: PhaseSetup, Class: ClassSetup, Message: "seed"}}},
				{Task: "seed", Trial: 2, Status: StatusError, ElapsedMS: 2,
					Errors: []TrialError{{Phase: PhaseAgent, Class: ClassOOM, Message: "oom"}}},
			}},
		},
	}
}

func TestSummarizeStableJSON(t *testing.T) {
	rep := sampleReport(nil)
	a, err := json.Marshal(Summarize(rep))
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(Summarize(rep))
	if string(a) != string(b) {
		t.Fatalf("unstable JSON:\n%s\n%s", a, b)
	}
	const want = `{"format_version":1,` +
		`"counts":{"trials":5,"passed":1,"failed":1,"errored":3,` +
		`"elapsed_ms":{"n":5,"median":10,"p95":30},"tokens":{"n":3,"median":15,"p95":50},` +
		`"terminal_reasons":{"completed":1,"max_turns":1,"model_error":1},"infra_errors":{"agent_error":1,"oom":1,"setup":1}},` +
		`"tasks":[` +
		`{"task":"edit","trials":3,"passed":1,"failed":1,"errored":1,` +
		`"elapsed_ms":{"n":3,"median":20,"p95":30},"tokens":{"n":3,"median":15,"p95":50},` +
		`"terminal_reasons":{"completed":1,"max_turns":1,"model_error":1},"infra_errors":{"agent_error":1}},` +
		`{"task":"seed","trials":2,"passed":0,"failed":0,"errored":2,` +
		`"elapsed_ms":{"n":2,"median":1,"p95":2},"tokens":{"n":0,"median":null,"p95":null},` +
		`"terminal_reasons":{},"infra_errors":{"oom":1,"setup":1}}]}`
	if string(a) != want {
		t.Fatalf("summary JSON\n got: %s\nwant: %s", a, want)
	}
}

// A terminal with all-zero usage means the provider reported none; it is not a
// zero-token sample.
func TestSummarizeSkipsUnreportedUsage(t *testing.T) {
	rep := &Report{Tasks: []TaskReport{{Task: "x", Results: []TrialResult{
		{Status: StatusPass, TerminalReason: harness.ReasonCompleted, Usage: &llm.Usage{}, ElapsedMS: 4},
	}}}}
	c := Summarize(rep).Counts
	if c.Tokens.N != 0 || c.Tokens.Median != nil || c.Tokens.P95 != nil {
		t.Fatalf("tokens = %+v", c.Tokens)
	}
	if c.ElapsedMS.N != 1 || *c.ElapsedMS.Median != 4 {
		t.Fatalf("elapsed = %+v", c.ElapsedMS)
	}
}

func TestSummarizeUnclassifiedError(t *testing.T) {
	rep := &Report{Tasks: []TaskReport{{Task: "x", Results: []TrialResult{{Status: StatusError}}}}}
	if got := Summarize(rep).Counts.InfraErrors; got["unknown"] != 1 {
		t.Fatalf("infra errors = %v", got)
	}
}

func TestCompare(t *testing.T) {
	base := sampleReport(pinnedManifest())
	cand := sampleReport(pinnedManifest())
	cand.Manifest.Commit = "newer"
	cand.Tasks = cand.Tasks[:1]

	cmp := Compare(base, cand)
	if !cmp.Compatible || len(cmp.Differences) != 0 || len(cmp.Tasks) != 1 || cmp.Tasks[0].Task != "edit" {
		t.Fatalf("compatible comparison: %+v", cmp)
	}
	if cmp.Tasks[0].Base.Passed != 1 || cmp.Tasks[0].Candidate.Trials != 3 {
		t.Fatalf("delta: %+v", cmp.Tasks[0])
	}

	cand.Manifest.Model = "other-model"
	cmp = Compare(base, cand)
	if cmp.Compatible || len(cmp.Tasks) != 0 || len(cmp.Differences) != 1 || cmp.Differences[0] != "model" {
		t.Fatalf("incompatible comparison: %+v", cmp)
	}
	b, _ := json.Marshal(cmp)
	if string(b) != `{"compatible":false,"differences":["model"]}` {
		t.Fatalf("incompatible JSON: %s", b)
	}

	if cmp := Compare(sampleReport(nil), sampleReport(nil)); cmp.Compatible {
		t.Fatalf("reports without manifests compared: %+v", cmp)
	}
}
