package ctxbench

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/llm"
)

func TestTelemetryMetrics(t *testing.T) {
	ok := llm.CallTelemetry{
		Outcome: llm.CallOK, TimeToFirstEvent: 3 * time.Millisecond, Generation: 5 * time.Millisecond, Duration: 9 * time.Millisecond,
		Usage:             llm.Usage{InputTokens: 100, OutputTokens: 10, CacheReadTokens: 60},
		CacheReadReported: llm.CapabilityYes, CacheWriteReported: llm.CapabilityNo,
	}
	val := func(m Metric) any {
		if m.Value == nil {
			return nil
		}
		return *m.Value
	}
	cases := []struct {
		name  string
		calls []llm.CallTelemetry
		want  map[string]any // nil = unknown
	}{
		{"no telemetry", nil, map[string]any{
			MetricTTFTUS: nil, MetricGenerationUS: nil, MetricModelTimeUS: nil, MetricInputTokens: nil,
			MetricOutputTokens: nil, MetricCacheReadTokens: nil, MetricCacheWriteTokens: nil,
		}},
		{"two calls", []llm.CallTelemetry{ok, ok}, map[string]any{
			MetricTTFTUS: int64(3000), MetricGenerationUS: int64(10000), MetricModelTimeUS: int64(18000),
			MetricInputTokens: int64(200), MetricOutputTokens: int64(20), MetricCacheReadTokens: int64(120),
			MetricCacheWriteTokens: nil, // the key was absent: 0 would be a guess
		}},
		{"zero means not measured", []llm.CallTelemetry{func() llm.CallTelemetry {
			c := ok
			c.TimeToFirstEvent, c.Generation = 0, 0
			return c
		}()}, map[string]any{MetricTTFTUS: nil, MetricGenerationUS: nil, MetricModelTimeUS: int64(9000)}},
		{"one call without usage", []llm.CallTelemetry{ok, func() llm.CallTelemetry {
			c := ok
			c.Usage = llm.Usage{}
			c.CacheReadReported = llm.CapabilityUnknown
			return c
		}()}, map[string]any{MetricInputTokens: nil, MetricCacheReadTokens: nil, MetricModelTimeUS: int64(18000)}},
		{"failed call", []llm.CallTelemetry{func() llm.CallTelemetry {
			c := ok
			c.Outcome = llm.CallError
			return c
		}()}, map[string]any{MetricTTFTUS: nil, MetricModelTimeUS: nil, MetricInputTokens: nil}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := telemetryMetrics(tc.calls)
			for name, want := range tc.want {
				m := got[name]
				if val(m) != want {
					t.Errorf("%s = %v (%s), want %v", name, val(m), m.Kind, want)
				}
				if why := checkMetric(name, m, true); why != "" {
					t.Errorf("%s: %s", name, why)
				}
			}
		})
	}
}

func TestLiveFromEnv(t *testing.T) {
	full := map[string]string{
		EnvLive: "1", EnvFormat: "openai", EnvBaseURL: "http://127.0.0.1:1/v1", EnvModel: "m",
		EnvAPIKey: "sk-secret-value", EnvSamples: "3", EnvWorkloads: "r10-c4k-cold, r10-c4k-warm", EnvOutDir: "/tmp/x",
	}
	env := func(over map[string]string) func(string) string {
		return func(k string) string {
			if v, ok := over[k]; ok {
				return v
			}
			return full[k]
		}
	}
	if _, err := LiveFromEnv(func(string) string { return "" }); !errors.Is(err, ErrLiveDisabled) {
		t.Fatalf("empty env: %v", err)
	}
	if _, err := LiveFromEnv(env(map[string]string{EnvLive: "true"})); !errors.Is(err, ErrLiveDisabled) {
		t.Fatalf("LIVE=true: %v", err)
	}
	s, err := LiveFromEnv(env(nil))
	if err != nil {
		t.Fatal(err)
	}
	if s.Samples != 3 || s.Sessions != 1 || len(s.Workloads) != 2 || s.Workloads[1].Case != CaseWarm || s.Format != llm.FormatOpenAI {
		t.Fatalf("settings = %+v", s)
	}
	m := s.Manifest()
	if b, _ := json.Marshal(m); strings.Contains(string(b), "sk-secret") || strings.Contains(string(b), "127.0.0.1") {
		t.Fatalf("manifest leaks the key or endpoint: %s", b)
	}
	if s, err := LiveFromEnv(env(map[string]string{EnvFormat: "llama-server", EnvRevision: "sha256:abc", EnvSlotCheckpoints: "1"})); err != nil || !s.SlotCheckpoints || s.Revision != "sha256:abc" {
		t.Fatalf("llama-server settings = %+v, %v", s, err)
	}
	if s.SlotCheckpoints {
		t.Fatal("slot checkpoints must default to off")
	}
	// The key is optional; every other variable is required, with no default.
	if _, err := LiveFromEnv(env(map[string]string{EnvAPIKey: ""})); err != nil {
		t.Fatalf("no key: %v", err)
	}
	for _, k := range []string{EnvFormat, EnvBaseURL, EnvModel, EnvSamples, EnvWorkloads, EnvOutDir} {
		_, err := LiveFromEnv(env(map[string]string{k: ""}))
		if err == nil || !strings.Contains(err.Error(), k) {
			t.Errorf("missing %s: %v", k, err)
		}
	}
	if s, err := LiveFromEnv(env(map[string]string{EnvSessions: " 4 "})); err != nil || s.Sessions != 4 {
		t.Fatalf("sessions = %+v, %v", s.Sessions, err)
	}
	for _, v := range []string{"0", "-1", "x", "65"} {
		if _, err := LiveFromEnv(env(map[string]string{EnvSessions: v})); err == nil || !strings.Contains(err.Error(), EnvSessions) {
			t.Errorf("%s=%s: %v", EnvSessions, v, err)
		}
	}
	if s.TailEvery != 0 || s.ShareStatic {
		t.Fatalf("checkpoint frequency defaults = %d, %v", s.TailEvery, s.ShareStatic)
	}
	if s, err := LiveFromEnv(env(map[string]string{EnvTailEvery: " 4 ", EnvShareStatic: "1"})); err != nil || s.TailEvery != 4 || !s.ShareStatic ||
		s.Candidate().Features.CacheTailEvery != 4 || !s.Candidate().Features.CacheShareStatic {
		t.Fatalf("checkpoint frequency = %+v, %v", s, err)
	}
	for k, v := range map[string]string{EnvTailEvery: "-2", EnvShareStatic: "yes"} {
		if _, err := LiveFromEnv(env(map[string]string{k: v})); err == nil || !strings.Contains(err.Error(), k) {
			t.Errorf("%s=%s: %v", k, v, err)
		}
	}
	if _, err := LiveFromEnv(env(map[string]string{EnvTailEvery: "x"})); err == nil {
		t.Error("tail every x accepted")
	}
	if s.SampleTimeout != DefaultSampleTimeout {
		t.Fatalf("sample timeout default = %s", s.SampleTimeout)
	}
	if s, err := LiveFromEnv(env(map[string]string{EnvTimeout: " 90s "})); err != nil || s.SampleTimeout != 90*time.Second {
		t.Fatalf("sample timeout = %s, %v", s.SampleTimeout, err)
	}
	for _, v := range []string{"0", "-1s", "x", "25h", "10"} {
		if _, err := LiveFromEnv(env(map[string]string{EnvTimeout: v})); err == nil || !strings.Contains(err.Error(), EnvTimeout) {
			t.Errorf("%s=%s: %v", EnvTimeout, v, err)
		}
	}
	for k, v := range map[string]string{EnvFormat: "gemini", EnvSamples: "0", EnvWorkloads: "r10-c4k-hot"} {
		_, err := LiveFromEnv(env(map[string]string{k: v}))
		if err == nil {
			t.Errorf("%s=%s: nil error", k, v)
		} else if strings.Contains(err.Error(), "sk-secret") {
			t.Errorf("error leaks the key: %v", err)
		}
	}
}

// fakeOpenAI is a local OpenAI-compatible server that follows the benchmark
// prompts: it calls Lookup for each requested key in turn, then answers DONE.
// It reports usage with a cached-token count, so live-mode plumbing for
// telemetry and provider counters is exercised without a real model.
// A SessionTag gives every sample, and every concurrent session, its own
// system-prompt prefix and is recorded in the report; without it all samples
// send the same prefix (the scripted goldens rely on that). Concurrent
// sessions against one server each pass the gates.
func TestLiveSessionTag(t *testing.T) {
	var mu sync.Mutex
	firstSystem := map[string]bool{}
	srv := fakeOpenAI(t, false)
	defer srv.Close()
	rec := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var req struct {
			Messages []struct {
				Role    string `json:"role"`
				Content any    `json:"content"`
			} `json:"messages"`
		}
		_ = json.Unmarshal(raw, &req)
		if len(req.Messages) > 0 && req.Messages[0].Role == "system" {
			if c, ok := req.Messages[0].Content.(string); ok {
				mu.Lock()
				firstSystem[strings.SplitN(c, ".", 2)[0]] = true
				mu.Unlock()
			}
		}
		pr, _ := http.NewRequest(r.Method, srv.URL+r.URL.Path, strings.NewReader(string(raw)))
		pr.Header = r.Header.Clone()
		resp, err := http.DefaultClient.Do(pr)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
		defer resp.Body.Close()
		w.Header().Set("content-type", resp.Header.Get("content-type"))
		_, _ = io.Copy(w, resp.Body)
	}))
	defer rec.Close()
	s := LiveSettings{Format: llm.FormatOpenAI, BaseURL: rec.URL, Model: "fake", Samples: 2,
		Workloads: Matrix([]int{2}, []int{256}, []Case{CaseCold})}
	run := func(cfg Config, tag string) *Report {
		r := &Runner{Samples: s.Samples, Manifest: s.Manifest(), Live: s.Live(), SessionTag: tag}
		rep, err := r.Run(context.Background(), cfg, s.Workloads)
		if err != nil {
			t.Error(err)
		}
		return rep
	}
	if rep := run(Baseline(), ""); rep.SessionTag != "" || len(firstSystem) != 1 || !firstSystem["You are a benchmark agent"] {
		t.Fatalf("untagged: tag %q, system prefixes %v", rep.SessionTag, firstSystem)
	}
	clear(firstSystem)
	var wg sync.WaitGroup
	reps := map[string][2]*Report{}
	for i := 1; i <= 2; i++ {
		tag := SessionTag(i)
		wg.Add(1)
		go func() {
			defer wg.Done()
			b, c := run(Baseline(), tag), run(Candidate(), tag)
			mu.Lock()
			reps[tag] = [2]*Report{b, c}
			mu.Unlock()
		}()
	}
	wg.Wait()
	for tag, rc := range reps {
		if rc[0] == nil || rc[1] == nil {
			t.Fatalf("session %s: missing report", tag)
		}
		if rc[0].SessionTag != tag {
			t.Errorf("report tag = %q, want %q", rc[0].SessionTag, tag)
		}
		mustPass(t, Compare(rc[0], rc[1]))
	}
	// 2 sessions x 2 samples, each with its own prefix.
	want := []string{"Benchmark session s1, sample 1", "Benchmark session s1, sample 2", "Benchmark session s2, sample 1", "Benchmark session s2, sample 2"}
	for _, p := range want {
		if !firstSystem[p] {
			t.Errorf("no request started with %q; saw %v", p, firstSystem)
		}
	}
	if len(firstSystem) != len(want) {
		t.Errorf("system prefixes = %v, want %v", firstSystem, want)
	}
}

// fakeOpenAI is a scripted OpenAI-compatible server. With timings set, its
// final frame also carries a llama-server style "timings" object (prefill
// 1.5 ms, decode 2.25 ms per call).
func fakeOpenAI(t *testing.T, timings bool) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var req struct {
			Messages []struct {
				Role    string `json:"role"`
				Content any    `json:"content"`
			} `json:"messages"`
		}
		if err := json.Unmarshal(raw, &req); err != nil {
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		last, done := "", 0
		for _, m := range req.Messages {
			switch m.Role {
			case "user":
				if s, ok := m.Content.(string); ok {
					last, done = s, 0
				}
			case "tool":
				done++
			}
		}
		var keys []string
		if i := strings.Index(last, "in this order: "); i >= 0 {
			list := last[i+len("in this order: "):]
			list = list[:strings.Index(list, ". ")]
			keys = strings.Split(list, ", ")
		} else if i := strings.Index(last, "once for key "); i >= 0 {
			keys = []string{strings.TrimSuffix(strings.Fields(last[i+len("once for key "):])[0], ",")}
		}
		chunk := func(delta map[string]any, finish any) string {
			b, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}}})
			return "data: " + string(b) + "\n\n"
		}
		w.Header().Set("content-type", "text/event-stream")
		var out strings.Builder
		finish := "stop"
		if done < len(keys) {
			out.WriteString(chunk(map[string]any{"tool_calls": []any{map[string]any{
				"index": 0, "id": fmt.Sprintf("call_%d", len(req.Messages)), "type": "function",
				"function": map[string]any{"name": "Lookup", "arguments": `{"key":"` + keys[done] + `"}`},
			}}}, nil))
			finish = "tool_calls"
		} else {
			out.WriteString(chunk(map[string]any{"role": "assistant", "content": "DONE"}, nil))
		}
		out.WriteString(chunk(map[string]any{}, finish))
		final := map[string]any{"choices": []any{}, "usage": map[string]any{
			"prompt_tokens": len(raw) / 4, "completion_tokens": 5,
			"prompt_tokens_details": map[string]int{"cached_tokens": len(raw) / 8},
		}}
		if timings {
			final["timings"] = map[string]any{"prompt_n": 10, "prompt_ms": 1.5, "predicted_n": 5, "predicted_ms": 2.25}
		}
		usage, _ := json.Marshal(final)
		out.WriteString("data: " + string(usage) + "\n\ndata: [DONE]\n\n")
		_, _ = io.WriteString(w, out.String())
	}))
}

// Live mode against a local fake server: telemetry and provider counters
// are recorded with their provenance, byte-identity gates are skipped, and
// the per-run pairing and authorization invariants still pass.
func TestLiveModeAgainstLocalServer(t *testing.T) {
	srv := fakeOpenAI(t, false)
	defer srv.Close()
	s := LiveSettings{Format: llm.FormatOpenAI, BaseURL: srv.URL, Model: "fake", Samples: 2,
		Workloads: Matrix([]int{3}, []int{512}, Cases)}
	run := func(cfg Config) *Report {
		r := &Runner{Samples: s.Samples, Manifest: s.Manifest(), Live: s.Live()}
		rep, err := r.Run(context.Background(), cfg, s.Workloads)
		if err != nil {
			t.Fatal(err)
		}
		return rep
	}
	base, cand := run(Baseline()), run(Candidate())
	c := Compare(base, cand)
	mustPass(t, c)
	for _, g := range []string{GateRequests, GateTerminal} {
		if gate(c, g).Status != GateSkip {
			t.Errorf("gate %s = %+v, want skip in live mode", g, gate(c, g))
		}
	}
	m := cand.Workloads[1].Samples[0].Metrics // warm
	for name, kind := range map[string]Kind{
		MetricModelTimeUS: KindMeasured, MetricInputTokens: KindProviderReported, MetricOutputTokens: KindProviderReported,
		MetricCacheReadTokens: KindProviderReported, MetricCacheWriteTokens: KindUnknown, MetricPrefillUS: KindUnknown, MetricDecodeUS: KindUnknown,
		MetricMemoryBytes: KindUnknown, MetricCostMicroUSD: KindUnknown,
		// Built-in adapters have no checkpoints: the driver runs, nothing is restored.
		MetricCheckpointHits: KindMeasured,
	} {
		if m[name].Kind != kind {
			t.Errorf("%s = %+v, want %s", name, m[name], kind)
		}
	}
	if v := m[MetricCheckpointHits].Value; v == nil || *v != 0 {
		t.Errorf("checkpoint hits = %v, want 0", v)
	}
	if st := cand.Workloads[1].Metrics[MetricInputTokens]; st.N != 2 || st.Median == nil || st.P95 == nil {
		t.Errorf("input token stats = %+v", st)
	}
}

// A server that reports llama-server timings yields provider_reported
// prefill_us and decode_us: the per-call server figures summed over the
// measured calls, and the release gates still pass.
func TestLiveModeServerTimings(t *testing.T) {
	srv := fakeOpenAI(t, true)
	defer srv.Close()
	s := LiveSettings{Format: llm.FormatOpenAI, BaseURL: srv.URL, Model: "fake", Samples: 1,
		Workloads: Matrix([]int{3}, []int{512}, []Case{CaseCold})}
	reps := map[string]*Report{}
	for _, cfg := range []Config{Baseline(), Candidate()} {
		r := &Runner{Samples: s.Samples, Manifest: s.Manifest(), Live: s.Live()}
		rep, err := r.Run(context.Background(), cfg, s.Workloads)
		if err != nil {
			t.Fatal(err)
		}
		reps[cfg.Name] = rep
	}
	mustPass(t, Compare(reps["baseline"], reps["candidate"]))
	for name, rep := range reps {
		m := rep.Workloads[0].Samples[0].Metrics
		calls := m[MetricModelCalls].Value
		if calls == nil || *calls < 1 {
			t.Fatalf("%s: model calls = %v", name, calls)
		}
		for metric, perCall := range map[string]int64{MetricPrefillUS: 1500, MetricDecodeUS: 2250} {
			got := m[metric]
			if got.Kind != KindProviderReported || got.Value == nil || *got.Value != perCall**calls {
				t.Errorf("%s: %s = %+v, want provider_reported %d", name, metric, got, perCall**calls)
			}
		}
	}
}

// TestLive runs the benchmark against a real provider. It is skipped unless
// NORMA_CTXBENCH_LIVE=1 and every required variable is set (see
// LiveFromEnv); it never runs in CI. See runLive for what it runs and writes.
func TestLive(t *testing.T) {
	s, err := LiveFromEnv(os.Getenv)
	if errors.Is(err, ErrLiveDisabled) {
		t.Skip("live mode disabled; set " + EnvLive + "=1 and the other NORMA_CTXBENCH_* variables")
	}
	if err != nil {
		t.Fatal(err)
	}
	cmps, err := runLive(s, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, c := range cmps {
		for _, g := range c.Gates {
			t.Logf("session %d gate %s: %s %s", i+1, g.Name, g.Status, g.Detail)
		}
		if !c.Passed {
			t.Errorf("session %d: release gates failed", i+1)
		}
	}
}

// runLive runs each configuration (baseline, then candidate) as s.Sessions
// concurrent sessions, each a Runner with its own SessionTag and
// s.SampleTimeout, all sharing one Live (and so one llama-server slot pool).
// Each configuration's reports are written to s.OutDir as soon as its
// sessions finish, so a failed later configuration keeps the earlier ones:
// <name>.json with one session, <name>-s<i>.json with more. Then it writes
// comparison[-s<i>].json and returns the comparisons. afterPhase, when set,
// runs after each configuration's reports are written.
func runLive(s LiveSettings, afterPhase func(config string)) ([]Comparison, error) {
	live := s.Live()
	suffix := func(i int) string {
		if s.Sessions > 1 {
			return "-" + SessionTag(i+1)
		}
		return ""
	}
	write := func(name string, v any) error {
		b, err := json.MarshalIndent(v, "", "  ")
		if err != nil {
			return err
		}
		return os.WriteFile(filepath.Join(s.OutDir, name+".json"), append(b, '\n'), 0o644)
	}
	reports := map[string][]*Report{}
	for _, cfg := range []Config{Baseline(), s.Candidate()} {
		reps := make([]*Report, s.Sessions)
		errs := make([]error, s.Sessions)
		var wg sync.WaitGroup
		for i := range s.Sessions {
			wg.Add(1)
			go func() {
				defer wg.Done()
				r := &Runner{Samples: s.Samples, Manifest: s.Manifest(), Live: live,
					SampleTimeout: s.SampleTimeout, SessionTag: SessionTag(i + 1)}
				reps[i], errs[i] = r.Run(context.Background(), cfg, s.Workloads)
			}()
		}
		wg.Wait()
		for i, rep := range reps {
			if rep == nil {
				continue
			}
			if err := write(cfg.Name+suffix(i), rep); err != nil {
				return nil, err
			}
		}
		for i, err := range errs {
			if err != nil {
				return nil, fmt.Errorf("%s session %d: %w", cfg.Name, i+1, err)
			}
		}
		reports[cfg.Name] = reps
		if afterPhase != nil {
			afterPhase(cfg.Name)
		}
	}
	cmps := make([]Comparison, s.Sessions)
	for i := range s.Sessions {
		cmps[i] = Compare(reports["baseline"][i], reports["candidate"][i])
		if err := write("comparison"+suffix(i), cmps[i]); err != nil {
			return nil, err
		}
	}
	return cmps, nil
}

// A server that stops answering after the baseline phase: every candidate
// sample ends at the sample timeout instead of hanging the run, and the
// baseline reports were written before the candidate phase started.
func TestRunLiveTimeoutKeepsEarlierPhase(t *testing.T) {
	srv := fakeOpenAI(t, false)
	defer srv.Close()
	var hang sync.Map
	stuck := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body) // the server sees a client hang-up only once the body is read
		if _, ok := hang.Load("on"); ok {
			<-r.Context().Done()
			return
		}
		pr, _ := http.NewRequestWithContext(r.Context(), r.Method, srv.URL+r.URL.Path, strings.NewReader(string(raw)))
		pr.Header = r.Header.Clone()
		resp, err := http.DefaultClient.Do(pr)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
		defer resp.Body.Close()
		w.Header().Set("content-type", resp.Header.Get("content-type"))
		_, _ = io.Copy(w, resp.Body)
	}))
	defer stuck.Close()
	dir := t.TempDir()
	s := LiveSettings{Format: llm.FormatOpenAI, BaseURL: stuck.URL, Model: "fake", Samples: 1, Sessions: 2,
		SampleTimeout: 300 * time.Millisecond, OutDir: dir, Workloads: Matrix([]int{2}, []int{256}, []Case{CaseCold})}
	start := time.Now()
	cmps, err := runLive(s, func(cfg string) {
		if cfg == "baseline" {
			hang.Store("on", true)
		}
	})
	if d := time.Since(start); d > 30*time.Second {
		t.Fatalf("run took %s with a stuck server", d)
	}
	for _, name := range []string{"baseline-s1.json", "baseline-s2.json"} {
		if _, serr := os.Stat(filepath.Join(dir, name)); serr != nil {
			t.Errorf("%s not written: %v", name, serr)
		}
	}
	if err == nil {
		for i, c := range cmps {
			if c.Passed {
				t.Errorf("session %d passed against a stuck server", i+1)
			}
		}
	}
}
