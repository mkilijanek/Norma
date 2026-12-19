package ctxbench

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/eval"
)

// fixedManifest is a manifest that does not depend on the machine, so the
// golden report is reproducible.
func fixedManifest() *eval.Manifest {
	return &eval.Manifest{
		ManifestVersion: eval.ManifestVersion,
		Commit:          "test",
		GoVersion:       "go-test",
		OS:              "test-os",
		Arch:            "test-arch",
		Provider:        "fakeckpt",
		Model:           "fake-model",
		FixtureVersion:  FixtureVersion,
	}
}

// fakeClock advances by one millisecond per reading.
func fakeClock() func() time.Time {
	var mu sync.Mutex
	t := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	return func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		t = t.Add(time.Millisecond)
		return t
	}
}

func runPair(t *testing.T, ws []Workload, samples int, cand Config, mutate func(*Runner)) (*Report, *Report) {
	t.Helper()
	run := func(cfg Config, m func(*Runner)) *Report {
		r := &Runner{Samples: samples, Manifest: fixedManifest(), Now: fakeClock()}
		if m != nil {
			m(r)
		}
		rep, err := r.Run(context.Background(), cfg, ws)
		if err != nil {
			t.Fatalf("%s: %v", cfg.Name, err)
		}
		return rep
	}
	return run(Baseline(), nil), run(cand, mutate)
}

func gate(c Comparison, name string) GateResult {
	for _, g := range c.Gates {
		if g.Name == name {
			return g
		}
	}
	return GateResult{}
}

func mustPass(t *testing.T, c Comparison) {
	t.Helper()
	if !c.Passed {
		for _, g := range c.Gates {
			if g.Status != GatePass {
				t.Errorf("gate %s: %s %s", g.Name, g.Status, g.Detail)
			}
		}
		t.FailNow()
	}
}

func metric(t *testing.T, r *Report, workload, name string) Metric {
	t.Helper()
	for _, w := range r.Workloads {
		if w.Name == workload {
			return w.Samples[0].Metrics[name]
		}
	}
	t.Fatalf("no workload %s", workload)
	return Metric{}
}

func TestScriptedGatesPass(t *testing.T) {
	ws := Matrix([]int{10}, []int{4096}, Cases)
	for _, cand := range []Config{
		Candidate(),
		{Name: "segmenter", Features: Features{Segmenter: true}},
		{Name: "checkpoints", Features: Features{Checkpoints: true}},
		{Name: "off", Features: Features{}},
	} {
		t.Run(cand.Name, func(t *testing.T) {
			base, c := runPair(t, ws, 2, cand, nil)
			mustPass(t, Compare(base, c))
		})
	}
}

func TestScriptedMetricsProvenance(t *testing.T) {
	ws := Matrix([]int{10}, []int{4096}, Cases)
	base, cand := runPair(t, ws, 1, Candidate(), nil)

	// Nothing a fake can not know is reported: provider counters, client
	// call timing, server timing, memory and cost stay null in scripted mode.
	for _, r := range []*Report{base, cand} {
		for _, w := range r.Workloads {
			for _, name := range []string{MetricTTFTUS, MetricGenerationUS, MetricModelTimeUS, MetricPrefillUS, MetricDecodeUS,
				MetricInputTokens, MetricOutputTokens, MetricCacheReadTokens, MetricCacheWriteTokens, MetricMemoryBytes, MetricCostMicroUSD} {
				if m := w.Samples[0].Metrics[name]; m.Kind != KindUnknown || m.Value != nil {
					t.Errorf("%s %s %s = %+v, want unknown/null", r.Config.Name, w.Name, name, m)
				}
			}
		}
	}
	// Baseline: features off, so their metrics are unknown (not zero).
	for _, name := range []string{MetricCheckpointHits, MetricReusablePrefixBytes, MetricCacheBytes} {
		if m := metric(t, base, "r10-c4k-warm", name); m.Value != nil {
			t.Errorf("baseline %s = %+v, want null", name, m)
		}
	}
	// Candidate warm: the follow-up extends the primed prefix, so both
	// measured calls carry a restored checkpoint and reuse a prefix.
	if m := metric(t, cand, "r10-c4k-warm", MetricCheckpointHits); m.Kind != KindMeasured || *m.Value != 2 {
		t.Errorf("warm checkpoint hits = %+v, want measured 2", m)
	}
	// Cold: the first request of a fresh session has nothing to restore.
	if m := metric(t, cand, "r10-c4k-cold", MetricCheckpointHits); *m.Value != int64(10) {
		t.Errorf("cold checkpoint hits = %d, want 10 (every call after the first)", *m.Value)
	}
	warm := *metric(t, cand, "r10-c4k-warm", MetricReusablePrefixBytes).Value
	edited := *metric(t, cand, "r10-c4k-edited", MetricReusablePrefixBytes).Value
	compacted := *metric(t, cand, "r10-c4k-compacted", MetricReusablePrefixBytes).Value
	if !(warm > edited && warm > compacted && edited > 0) {
		t.Errorf("reusable bytes warm=%d edited=%d compacted=%d: want warm largest and the static prefix kept", warm, edited, compacted)
	}
	if m := metric(t, cand, "r10-c4k-warm", MetricContextTokens); m.Kind != KindEstimated || *m.Value < 4096 {
		t.Errorf("context estimate = %+v, want estimated >= 4096", m)
	}
	if m := metric(t, cand, "r10-c4k-warm", MetricCacheBytes); m.Kind != KindEstimated || *m.Value <= 0 {
		t.Errorf("cache bytes = %+v", m)
	}
}
