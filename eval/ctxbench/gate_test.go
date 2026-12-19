package ctxbench

import (
	"context"
	"iter"
	"strings"
	"testing"

	"github.com/mkilijanek/Norma/eval"
	"github.com/mkilijanek/Norma/llm"
)

// mutatingProvider sits between the loop and the request recorder and
// changes the system prompt of every request after the first, as a feature
// that edited requests would.
type mutatingProvider struct {
	llm.Provider
	n int
}

func (p *mutatingProvider) Stream(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	p.n++
	if p.n > 1 {
		req.System = append(append([]string(nil), req.System...), "injected")
	}
	return p.Provider.Stream(ctx, req)
}

// The requests gate must catch a candidate whose requests differ while
// everything else about the run (pairing, tools, terminal) is unchanged.
func TestGateRequestsCatchesMutation(t *testing.T) {
	ws := []Workload{{Rounds: 2, ContextTokens: 256, Case: CaseWarm}}
	base, cand := runPair(t, ws, 1, Candidate(), func(r *Runner) {
		r.wrap = func(p llm.Provider) llm.Provider { return &mutatingProvider{Provider: p} }
	})
	c := Compare(base, cand)
	if c.Passed || gate(c, GateRequests).Status != GateFail {
		t.Fatalf("requests gate = %+v, passed = %v", gate(c, GateRequests), c.Passed)
	}
	for _, g := range []string{GatePairing, GateAuthorization, GateTerminal, GateProvenance} {
		if gate(c, g).Status != GatePass {
			t.Errorf("gate %s = %+v, want pass", g, gate(c, g))
		}
	}
}

func TestGatesCatchReportRegressions(t *testing.T) {
	ws := []Workload{{Rounds: 3, ContextTokens: 256, Case: CaseCold}, {Rounds: 3, ContextTokens: 256, Case: CaseBranched}}
	cases := []struct {
		name   string
		gate   string
		mutate func(base, cand *Report)
	}{
		{"manifest", GateManifest, func(_, c *Report) { c.Manifest.Model = "other" }},
		{"workloads", GateManifest, func(_, c *Report) { c.Workloads = c.Workloads[:1] }},
		{"baseline on", GateBaselineOff, func(b, _ *Report) { b.Config.Features.Segmenter = true }},
		{"sample error", GateSamplesOK, func(_, c *Report) { c.Workloads[0].Samples[0].Status = eval.StatusError }},
		{"request count", GateRequests, func(_, c *Report) { s := &c.Workloads[1].Samples[0]; s.Requests = s.Requests[1:] }},
		{"pairing differs", GatePairing, func(_, c *Report) { c.Workloads[0].Samples[0].PairingSHA256 = "x" }},
		{"pairing orphan", GatePairing, func(b, _ *Report) {
			b.Workloads[0].Samples[0].PairingErrors = []string{"orphan tool_result x"}
		}},
		{"extra permission check", GateAuthorization, func(_, c *Report) { c.Workloads[1].Samples[0].PermissionChecks++ }},
		{"unapproved run", GateAuthorization, func(_, c *Report) { c.Workloads[0].Samples[0].ToolRuns++ }},
		{"terminal", GateTerminal, func(_, c *Report) { c.Workloads[0].Samples[0].FinalTextSHA256 = "x" }},
		{"zero for unknown", GateProvenance, func(_, c *Report) {
			var zero int64
			c.Workloads[0].Samples[0].Metrics[MetricMemoryBytes] = Metric{Kind: KindUnknown, Value: &zero, Unit: "bytes"}
		}},
		{"fabricated memory", GateProvenance, func(_, c *Report) {
			v := int64(1 << 30)
			c.Workloads[0].Samples[0].Metrics[MetricMemoryBytes] = Metric{Kind: KindMeasured, Value: &v, Unit: "bytes"}
		}},
		{"provider counter in scripted mode", GateProvenance, func(_, c *Report) {
			v := int64(100)
			c.Workloads[0].Samples[0].Metrics[MetricCacheReadTokens] = Metric{Kind: KindProviderReported, Value: &v, Unit: "tokens"}
		}},
		{"estimate as measurement", GateProvenance, func(_, c *Report) {
			m := c.Workloads[0].Samples[0].Metrics[MetricContextTokens]
			m.Kind = KindMeasured
			c.Workloads[0].Samples[0].Metrics[MetricContextTokens] = m
		}},
		{"missing metric", GateProvenance, func(_, c *Report) { delete(c.Workloads[0].Samples[0].Metrics, MetricWallUS) }},
		{"extra metric", GateProvenance, func(_, c *Report) {
			v := int64(1)
			c.Workloads[0].Samples[0].Metrics["speedup"] = Metric{Kind: KindEstimated, Value: &v}
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			base, cand := runPair(t, ws, 1, Candidate(), nil)
			mustPass(t, Compare(base, cand))
			tc.mutate(base, cand)
			c := Compare(base, cand)
			if g := gate(c, tc.gate); g.Status != GateFail || c.Passed {
				t.Fatalf("gate %s = %+v, passed = %v", tc.gate, g, c.Passed)
			}
			if d := gate(c, tc.gate).Detail; d == "" {
				t.Fatal("failing gate has no detail")
			}
		})
	}
}

// An invariant failure inside a sample (here: the loop stops before the
// script is consumed) marks the sample and fails the samples gate.
func TestSampleInvariantFailure(t *testing.T) {
	ws := []Workload{{Rounds: 3, ContextTokens: 256, Case: CaseCold}}
	base, cand := runPair(t, ws, 1, Candidate(), func(r *Runner) {
		r.wrap = func(p llm.Provider) llm.Provider { return stopEarly{p} }
	})
	s := cand.Workloads[0].Samples[0]
	if s.Status != eval.StatusFail || !strings.Contains(strings.Join(s.Errors, ","), "script fully consumed") {
		t.Fatalf("sample = %s %v", s.Status, s.Errors)
	}
	if c := Compare(base, cand); c.Passed || gate(c, GateSamplesOK).Status != GateFail {
		t.Fatalf("samples gate = %+v", gate(c, GateSamplesOK))
	}
}

// stopEarly answers every call with a final text, so the loop ends after one
// call (the recorder still sees the call).
type stopEarly struct{ llm.Provider }

func (p stopEarly) Stream(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	for range p.Provider.Stream(ctx, req) {
	}
	return func(yield func(llm.StreamEvent, error) bool) {
		for _, ev := range eval.TextTurn("early") {
			if !yield(ev, nil) {
				return
			}
		}
	}
}

func TestRunValidation(t *testing.T) {
	r := &Runner{}
	for _, tc := range []struct {
		cfg Config
		ws  []Workload
	}{
		{Baseline(), nil},
		{Baseline(), []Workload{{Rounds: 1, ContextTokens: 10, Case: CaseCold}}},
		{Baseline(), []Workload{{Rounds: 2, ContextTokens: 0, Case: CaseCold}}},
		{Baseline(), []Workload{{Rounds: 2, ContextTokens: 10, Case: "hot"}}},
		{Baseline(), []Workload{{Rounds: 2, ContextTokens: 10, Case: CaseCold}, {Rounds: 2, ContextTokens: 10, Case: CaseCold}}},
		{Config{}, []Workload{{Rounds: 2, ContextTokens: 10, Case: CaseCold}}},
		{Config{Name: "c", Features: Features{Cache: true}}, []Workload{{Rounds: 2, ContextTokens: 10, Case: CaseCold}}},
	} {
		if _, err := r.Run(context.Background(), tc.cfg, tc.ws); err == nil {
			t.Errorf("Run(%+v, %+v) = nil error", tc.cfg, tc.ws)
		}
	}
	if _, err := (&Runner{Live: &Live{}}).Run(context.Background(), Baseline(), Matrix([]int{2}, []int{10}, Cases[:1])); err == nil {
		t.Error("live without NewProvider: nil error")
	}
}

func TestWorkloadNames(t *testing.T) {
	ws := StandardMatrix()
	if len(ws) != 45 {
		t.Fatalf("standard matrix = %d workloads", len(ws))
	}
	for _, w := range append(ws, Workload{Rounds: 7, ContextTokens: 1000, Case: CaseEdited}) {
		got, err := ParseWorkload(w.Name())
		if err != nil || got != w {
			t.Errorf("ParseWorkload(%s) = %+v, %v", w.Name(), got, err)
		}
	}
	if ws[0].Name() != "r10-c4k-cold" || ws[44].Name() != "r100-c32k-branched" {
		t.Errorf("names: %s .. %s", ws[0].Name(), ws[44].Name())
	}
	for _, bad := range []string{"", "r10-c4k", "x10-c4k-cold", "r1-c4k-cold", "r10-cxk-cold", "r10-c4k-hot"} {
		if _, err := ParseWorkload(bad); err == nil {
			t.Errorf("ParseWorkload(%q) = nil error", bad)
		}
	}
	if !Baseline().Features.Off() || Candidate().Features.Off() {
		t.Error("Baseline must be all off and Candidate not")
	}
}

// The standard 45-workload matrix passes every gate. Skipped with -short (the
// race run): 100 rounds over a 32k-token context re-serializes large requests.
func TestStandardMatrixGates(t *testing.T) {
	if testing.Short() {
		t.Skip("full matrix skipped in -short mode")
	}
	base, cand := runPair(t, StandardMatrix(), 1, Candidate(), nil)
	mustPass(t, Compare(base, cand))
}
