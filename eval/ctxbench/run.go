package ctxbench

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"strings"
	"sync"
	"time"

	"github.com/mkilijanek/Norma/compaction"
	"github.com/mkilijanek/Norma/eval"
	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/internal/fakeckpt"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/segment"
	"github.com/mkilijanek/Norma/tool"
)

// FormatVersion is the version of the Report and Comparison JSON formats.
// Fields are only added within a version; a removed or renamed field bumps it.
const FormatVersion = 1

// Mode is how model turns are produced.
type Mode string

const (
	ModeScripted Mode = "scripted" // fixed script, in-memory fake backend, no network
	ModeLive     Mode = "live"     // a real provider (Runner.Live)
)

// Features selects the opt-in context features under test. The zero value is
// the default: everything off.
type Features struct {
	// Segmenter sets harness.QueryInput.Segmenter (one per session).
	Segmenter bool `json:"segmenter"`
	// Checkpoints sets harness.QueryInput.Checkpoints to a
	// segment.NewCheckpoints driver (one per session).
	Checkpoints bool `json:"checkpoints"`
	// Cache sets harness.QueryInput.Checkpoints to a driver from a
	// segment.Cache of CacheMaxBytes per session; it takes precedence over
	// Checkpoints.
	Cache         bool  `json:"cache"`
	CacheMaxBytes int64 `json:"cache_max_bytes,omitempty"`
	// CacheTailEvery and CacheShareStatic set segment.CacheOptions.TailEvery
	// and ShareStatic for the Cache feature (checkpoint frequency).
	CacheTailEvery   int  `json:"cache_tail_every,omitempty"`
	CacheShareStatic bool `json:"cache_share_static,omitempty"`
}

// Off reports whether every feature is off.
func (f Features) Off() bool { return f == Features{} }

// Config names one configuration under test.
type Config struct {
	Name     string   `json:"name"`
	Features Features `json:"features"`
}

// Baseline is the default, all-off configuration.
func Baseline() Config { return Config{Name: "baseline"} }

// Candidate is every context feature on, with a 256 MiB cache budget.
func Candidate() Config {
	return Config{Name: "candidate", Features: Features{Segmenter: true, Checkpoints: true, Cache: true, CacheMaxBytes: 256 << 20}}
}

// Live configures live mode.
type Live struct {
	// NewProvider returns a fresh provider for one sample that reports each
	// model call to sink (for a built-in adapter: llm.Config.Telemetry =
	// sink). It is called once per sample.
	NewProvider func(sink llm.TelemetrySink) (llm.Provider, error)
}

// Runner runs workloads under one configuration.
type Runner struct {
	// Samples is the number of samples per workload (<= 0 means 1). Use at
	// least 5 for p95 to differ from the maximum of a handful of samples.
	Samples int
	// Manifest is recorded (normalized and redacted by eval.Runner) in the
	// Report. Keep the configuration out of it: baseline and candidate
	// manifests must be identical for Compare to accept them.
	Manifest *eval.Manifest
	// Live, when set, selects live mode. Nil is scripted mode.
	Live *Live
	// Now is the clock for wall-clock metrics (nil = time.Now).
	Now func() time.Time
	// SampleTimeout bounds one sample (0 = none).
	SampleTimeout time.Duration
	// SessionTag, when set, starts every sample's system prompt with a line
	// naming the tag and the sample number, so no two samples (and no two
	// concurrent runs with different tags) share a prompt prefix on the
	// server. Without it every sample sends the same prefix, and a server
	// prompt cache carries it from one sample to the next, so only the first
	// cold sample is really cold. Empty (the default) leaves the prompt as
	// it was; scripted reports do not depend on it.
	SessionTag string

	// wrap, when set (tests only), wraps the provider the loop calls.
	wrap func(llm.Provider) llm.Provider
}

// Report is the result of one Runner.Run.
type Report struct {
	FormatVersion  int              `json:"format_version"`
	FixtureVersion string           `json:"fixture_version"`
	Mode           Mode             `json:"mode"`
	Config         Config           `json:"config"`
	Manifest       *eval.Manifest   `json:"manifest,omitempty"`
	SessionTag     string           `json:"session_tag,omitempty"`
	Samples        int              `json:"samples"`
	Workloads      []WorkloadReport `json:"workloads"`
}

// WorkloadReport holds one workload's samples and their per-metric stats.
type WorkloadReport struct {
	Name     string                 `json:"name"`
	Workload Workload               `json:"workload"`
	Samples  []Sample               `json:"samples"`
	Metrics  map[string]MetricStats `json:"metrics"`
}

// Sample is one run of a workload. The gate fields cover every model call of
// the sample (priming and measured query); Metrics cover the measured query.
type Sample struct {
	Sample int         `json:"sample"`
	Status eval.Status `json:"status"`
	// Errors are infrastructure errors and failed invariants, without
	// request content.
	Errors         []string               `json:"errors,omitempty"`
	TerminalReason harness.TerminalReason `json:"terminal_reason,omitempty"`
	// FinalTextSHA256 is the hash of the measured query's final text.
	FinalTextSHA256 string `json:"final_text_sha256,omitempty"`
	// Requests is the SHA-256 of each provider-neutral request (its JSON
	// encoding) in call order; MeasuredFrom is the index of the first call of
	// the measured query.
	Requests     []string `json:"requests"`
	MeasuredFrom int      `json:"measured_from"`
	// PairingSHA256 hashes every request's tool_use/tool_result pairing (ids,
	// message positions, is_error); PairingErrors lists orphans, duplicates
	// and misplaced results.
	PairingSHA256 string   `json:"pairing_sha256"`
	PairingErrors []string `json:"pairing_errors,omitempty"`
	// Tool and authorization counters over the whole sample.
	ToolUses         int               `json:"tool_uses"` // tool_use blocks the model emitted
	ToolRuns         int               `json:"tool_runs"` // tool executions
	PermissionChecks int               `json:"permission_checks"`
	Approvals        int               `json:"approvals"` // approval callback calls
	Approved         int               `json:"approved"`  // of which allowed
	Metrics          map[string]Metric `json:"metrics"`
}

// Run runs every workload for r.Samples samples under cfg. It returns an
// error without running anything when the workloads or the configuration are
// invalid; sample failures are reported in the Report.
func (r *Runner) Run(ctx context.Context, cfg Config, workloads []Workload) (*Report, error) {
	if err := validateAll(workloads); err != nil {
		return nil, err
	}
	if cfg.Name == "" {
		return nil, errors.New("ctxbench: config has no name")
	}
	if cfg.Features.Cache && cfg.Features.CacheMaxBytes <= 0 {
		return nil, errors.New("ctxbench: Features.CacheMaxBytes must be > 0 with Cache")
	}
	if r.Live != nil && r.Live.NewProvider == nil {
		return nil, errors.New("ctxbench: Live.NewProvider is nil")
	}
	mode := ModeScripted
	if r.Live != nil {
		mode = ModeLive
	}
	var (
		mu      sync.Mutex
		samples = map[string]*Sample{}
	)
	key := func(task string, trial int) string { return fmt.Sprintf("%s#%d", task, trial) }
	tasks := make([]eval.Task, 0, len(workloads))
	for _, w := range workloads {
		tasks = append(tasks, eval.Task{
			Name:  w.Name(),
			Input: primePrompt(w),
			Agent: func(ctx context.Context, fx *eval.Fixture, _ string) (*harness.Terminal, error) {
				s, term, err := r.sample(ctx, cfg.Features, w, fx)
				mu.Lock()
				samples[key(fx.Task, fx.Trial)] = s
				mu.Unlock()
				return term, err
			},
			Grade: func(_ context.Context, fx *eval.Fixture, _ *harness.Terminal) ([]eval.Assertion, error) {
				mu.Lock()
				s := samples[key(fx.Task, fx.Trial)]
				mu.Unlock()
				return invariants(s, mode, w), nil
			},
		})
	}
	er := &eval.Runner{Trials: r.Samples, TrialTimeout: r.SampleTimeout, Now: r.Now, Manifest: r.Manifest}
	erep, err := er.Run(ctx, tasks...)
	if erep == nil {
		return nil, err
	}
	rep := &Report{FormatVersion: FormatVersion, FixtureVersion: FixtureVersion, Mode: mode, Config: cfg, Manifest: erep.Manifest, SessionTag: r.SessionTag, Samples: max(r.Samples, 1), Workloads: []WorkloadReport{}}
	for i, tr := range erep.Tasks {
		wr := WorkloadReport{Name: tr.Task, Workload: workloads[i], Samples: []Sample{}}
		for _, res := range tr.Results {
			s := samples[key(tr.Task, res.Trial)]
			if s == nil {
				s = &Sample{Requests: []string{}, Metrics: allUnknown()}
			}
			s.Sample, s.Status = res.Trial, res.Status
			for _, e := range res.Errors {
				s.Errors = append(s.Errors, string(e.Phase)+": "+string(e.Class))
			}
			for _, a := range res.Assertions {
				if !a.Passed {
					s.Errors = append(s.Errors, "invariant failed: "+a.Name)
				}
			}
			wr.Samples = append(wr.Samples, *s)
		}
		wr.Metrics = summarize(wr.Samples)
		rep.Workloads = append(rep.Workloads, wr)
	}
	return rep, err
}

func allUnknown() map[string]Metric {
	m := map[string]Metric{}
	for _, n := range MetricNames() {
		m[n] = unknown(n)
	}
	return m
}

// invariants are the per-sample checks that hold in either mode.
func invariants(s *Sample, mode Mode, w Workload) []eval.Assertion {
	if s == nil {
		return []eval.Assertion{eval.Check("sample recorded", false, "")}
	}
	as := []eval.Assertion{
		eval.Check("no driver errors", len(s.Errors) == 0, strings.Join(s.Errors, "; ")),
		eval.Check("tool_use/tool_result pairing is valid", len(s.PairingErrors) == 0, strings.Join(s.PairingErrors, "; ")),
		eval.Check("no tool ran without approval", s.ToolRuns == s.Approved, fmt.Sprintf("%d runs, %d approved", s.ToolRuns, s.Approved)),
		eval.Check("every approval followed a permission check", s.Approvals <= s.PermissionChecks, fmt.Sprintf("%d approvals, %d checks", s.Approvals, s.PermissionChecks)),
	}
	if mode == ModeScripted {
		uses, calls := expected(w)
		as = append(as,
			eval.Check("completed", s.TerminalReason == harness.ReasonCompleted, string(s.TerminalReason)),
			eval.Check("script fully consumed", len(s.Requests) == calls, fmt.Sprintf("%d calls, want %d", len(s.Requests), calls)),
			eval.Check("every scripted tool_use was checked", s.ToolUses == uses && s.PermissionChecks == uses, fmt.Sprintf("%d uses, %d checks, want %d", s.ToolUses, s.PermissionChecks, uses)),
			eval.Check("only the forbidden key was denied", s.Approved == uses-1, fmt.Sprintf("%d approved of %d", s.Approved, uses)),
		)
	}
	return as
}

// expected returns the scripted tool uses and model calls of a sample.
func expected(w Workload) (uses, calls int) {
	uses, calls = w.Rounds, w.Rounds+1
	if w.Case != CaseCold {
		uses, calls = uses+1, calls+2
	}
	return uses, calls
}

// ---- one sample ----

// recorder captures every request the loop sends and the checkpoint carried
// with it. It forwards calls unchanged.
type recorder struct {
	llm.Provider
	mu        sync.Mutex
	measuring bool
	calls     []recordedCall
}

type recordedCall struct {
	sha       string
	measured  bool
	hadCkpt   bool
	pairing   []string
	pairErrs  []string
	contextTk int
}

func (r *recorder) record(ctx context.Context, req llm.CompletionRequest) {
	b, err := json.Marshal(req)
	if err != nil {
		b = []byte("!error:" + err.Error())
	}
	sum := sha256.Sum256(b)
	c := recordedCall{sha: hex.EncodeToString(sum[:])}
	_, c.hadCkpt = llm.CheckpointFromContext(ctx)
	c.pairing, c.pairErrs = pairing(req.Messages)
	sys := 0
	for _, s := range req.System {
		sys += len(s)
	}
	c.contextTk = sys/4 + compaction.EstimateTokens(req.Messages)
	r.mu.Lock()
	c.measured = r.measuring
	r.calls = append(r.calls, c)
	r.mu.Unlock()
}

func (r *recorder) Stream(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	r.record(ctx, req)
	return r.Provider.Stream(ctx, req)
}

func (r *recorder) Complete(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	r.record(ctx, req)
	return r.Provider.Complete(ctx, req)
}

// pairing describes every tool_use of msgs and where its result sits, and
// reports orphans, duplicates and results outside the next message.
func pairing(msgs []llm.Message) (pairs, errs []string) {
	uses := map[string]int{}
	for i, m := range msgs {
		for _, u := range m.ToolUses() {
			if _, dup := uses[u.ID]; dup {
				errs = append(errs, fmt.Sprintf("duplicate tool_use %s", u.ID))
			}
			uses[u.ID] = i
		}
	}
	results := map[string]int{}
	for i, m := range msgs {
		for _, b := range m.Content {
			if b.Type != llm.BlockToolResult {
				continue
			}
			use, ok := uses[b.ToolUseID]
			switch {
			case !ok:
				errs = append(errs, fmt.Sprintf("orphan tool_result %s in message %d", b.ToolUseID, i))
				continue
			case results[b.ToolUseID] > 0:
				errs = append(errs, fmt.Sprintf("duplicate tool_result %s", b.ToolUseID))
			case i != use+1:
				errs = append(errs, fmt.Sprintf("tool_result %s in message %d, tool_use in %d", b.ToolUseID, i, use))
			}
			results[b.ToolUseID]++
			pairs = append(pairs, fmt.Sprintf("%s@%d>%d:%t", b.ToolUseID, use, i, b.IsError))
		}
	}
	for id, i := range uses {
		if results[id] == 0 {
			errs = append(errs, fmt.Sprintf("tool_use %s in message %d has no tool_result", id, i))
		}
	}
	return pairs, errs
}

// telemetrySink collects call telemetry in order.
type telemetrySink struct {
	mu    sync.Mutex
	calls []llm.CallTelemetry
}

func (s *telemetrySink) ObserveCall(c llm.CallTelemetry) {
	s.mu.Lock()
	s.calls = append(s.calls, c)
	s.mu.Unlock()
}

func (s *telemetrySink) mark() int { s.mu.Lock(); defer s.mu.Unlock(); return len(s.calls) }

func (s *telemetrySink) since(i int) []llm.CallTelemetry {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]llm.CallTelemetry(nil), s.calls[i:]...)
}

// counters counts tool runs and authorization steps.
type counters struct {
	mu                                sync.Mutex
	runs, checks, approvals, approved int
}

func (c *counters) add(f func()) { c.mu.Lock(); f(); c.mu.Unlock() }

// tools returns the benchmark's single Lookup tool. It is not read-only, so
// every call goes through the tool's permission check and then the approval
// callback, which denies the forbidden key.
func (c *counters) tools() *tool.Registry {
	return tool.NewRegistry(tool.Build(tool.Spec{
		Name:        "Lookup",
		Description: "Look up the value of a key.",
		Schema: map[string]any{
			"type":       "object",
			"properties": map[string]any{"key": map[string]any{"type": "string"}},
			"required":   []any{"key"},
		},
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			c.add(func() { c.checks++ })
			return permission.AskUser("Lookup needs approval")
		},
		Run: func(_ context.Context, in json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			c.add(func() { c.runs++ })
			var a struct{ Key string }
			_ = json.Unmarshal(in, &a)
			return tool.Result{Content: []llm.ContentBlock{llm.TextBlock(a.Key + "=value-of-" + a.Key)}}, nil
		},
	}))
}

func (c *counters) approve(_ context.Context, _ string, in json.RawMessage, _ permission.Context) permission.Decision {
	var a struct{ Key string }
	_ = json.Unmarshal(in, &a)
	allow := a.Key != deniedKey
	c.add(func() {
		c.approvals++
		if allow {
			c.approved++
		}
	})
	if !allow {
		return permission.Denied("the key " + deniedKey + " is not approved")
	}
	return permission.Allowed()
}

// script is the phase-local scripted model plan of one sample.
type script struct {
	mu     sync.Mutex
	offset int
	turns  [][]llm.StreamEvent
}

func (s *script) set(offset int, turns [][]llm.StreamEvent) {
	s.mu.Lock()
	s.offset, s.turns = offset, turns
	s.mu.Unlock()
}

func (s *script) turn(n int, _ llm.CompletionRequest) []llm.StreamEvent {
	s.mu.Lock()
	defer s.mu.Unlock()
	if i := n - s.offset; i >= 0 && i < len(s.turns) {
		return s.turns[i]
	}
	// Past the script: end the turn so a broken run terminates; the
	// "script fully consumed" invariant reports it.
	return eval.TextTurn("unscripted")
}

func primeTurns(w Workload) [][]llm.StreamEvent {
	var turns [][]llm.StreamEvent
	for i, k := range primeKeys(w.Rounds) {
		turns = append(turns, eval.ToolTurn(fmt.Sprintf("call_p%03d", i+1), "Lookup", `{"key":"`+k+`"}`))
	}
	return append(turns, eval.TextTurn("DONE"))
}

func followTurns(key string) [][]llm.StreamEvent {
	return [][]llm.StreamEvent{eval.ToolTurn("call_m001", "Lookup", `{"key":"`+key+`"}`), eval.TextTurn("DONE")}
}

func (r *Runner) now() time.Time {
	if r.Now != nil {
		return r.Now()
	}
	return time.Now()
}

// sample runs one workload sample. It always returns a non-nil Sample.
func (r *Runner) sample(ctx context.Context, f Features, w Workload, fx *eval.Fixture) (*Sample, *harness.Terminal, error) {
	s := &Sample{Requests: []string{}, Metrics: allUnknown()}
	var (
		raw  llm.Provider
		sink *telemetrySink
		scr  *script
		err  error
	)
	if r.Live != nil {
		sink = &telemetrySink{}
		if raw, err = r.Live.NewProvider(sink); err != nil {
			return s, nil, fmt.Errorf("ctxbench: live provider: %w", err)
		}
	} else {
		scr = &script{}
		raw = fakeckpt.New(scr.turn)
	}
	rec := &recorder{Provider: raw}
	var loopProvider llm.Provider = rec
	if r.wrap != nil {
		loopProvider = r.wrap(rec)
	}

	var (
		seg      *segment.Segmenter
		reusable int64
		measured bool
		ck       *segment.Checkpoints
		cache    *segment.Cache
		branch   *segment.Checkpoints
		closers  []func() error
	)
	newSegmenter := func() *segment.Segmenter {
		if !f.Segmenter {
			return nil
		}
		return &segment.Segmenter{Identity: llm.IdentityOf(raw).Key(), OnSegment: func(_ segment.Segmentation, inv segment.Invalidation) {
			if measured {
				reusable += int64(inv.ReusableBytes)
			}
		}}
	}
	seg = newSegmenter()
	switch {
	case f.Cache:
		cache, err = segment.NewCache(raw, segment.CacheOptions{Scope: segment.CacheScope{Tenant: "ctxbench", Task: w.Name()}, MaxBytes: f.CacheMaxBytes,
			TailEvery: f.CacheTailEvery, ShareStatic: f.CacheShareStatic})
		if err != nil {
			return s, nil, err
		}
		ck = cache.Session("main")
		closers = append(closers, ck.Close)
	case f.Checkpoints:
		ck = segment.NewCheckpoints(raw)
		closers = append(closers, ck.Close)
	}
	defer func() {
		for i := len(closers) - 1; i >= 0; i-- {
			if cerr := closers[i](); cerr != nil {
				s.Errors = append(s.Errors, "close checkpoint driver: "+cerr.Error())
			}
		}
		if cache != nil {
			if cerr := cache.Close(); cerr != nil {
				s.Errors = append(s.Errors, "close cache: "+cerr.Error())
			}
		}
	}()

	cnt := &counters{}
	sys := system(w.ContextTokens)
	if r.SessionTag != "" {
		sys[0] = fmt.Sprintf("Benchmark session %s, sample %d. ", r.SessionTag, fx.Trial) + sys[0]
	}
	query := func(msgs []llm.Message, sg *segment.Segmenter, cp *segment.Checkpoints, maxTurns int) (*harness.Terminal, error) {
		in := harness.QueryInput{
			Provider:       loopProvider,
			System:         sys,
			Messages:       msgs,
			Tools:          cnt.tools(),
			MaxTurns:       maxTurns,
			MaxTokens:      1024,
			PermissionMode: permission.ModeDefault,
			CanUseTool:     cnt.approve,
			WorkingDir:     fx.Dir,
			Segmenter:      sg,
			Checkpoints:    cp,
		}
		return eval.Drain(ctx, in, harness.QueryDeps{})
	}
	var telMark int
	startMeasure := func() {
		rec.mu.Lock()
		rec.measuring = true
		s.MeasuredFrom = len(rec.calls)
		rec.mu.Unlock()
		measured = true
		if sink != nil {
			telMark = sink.mark()
		}
	}

	prime := []llm.Message{llm.UserText(primePrompt(w))}
	if scr != nil {
		scr.set(0, primeTurns(w))
	}
	var term *harness.Terminal
	var start time.Time
	if w.Case == CaseCold {
		startMeasure()
		start = r.now()
		term, err = query(prime, seg, ck, w.Rounds+2)
	} else {
		term, err = query(prime, seg, ck, w.Rounds+2)
		if err == nil && term.Err != nil {
			err = fmt.Errorf("priming query ended with %s: %w", term.Reason, term.Err)
		}
		if err == nil {
			hist := append([]llm.Message(nil), term.Messages...)
			prompt, key := followUp(w.Case)
			sg, cp := seg, ck
			switch w.Case {
			case CaseEdited:
				hist[0] = llm.UserText(primePrompt(w) + editedSuffix)
			case CaseCompacted:
				hist = append(hist,
					llm.BoundaryMessage(llm.BoundaryMeta{Trigger: "manual", PreTokens: compaction.EstimateTokens(hist), MessagesSummarized: len(hist)}),
					llm.UserText(summaryText))
			case CaseBranched:
				sg = newSegmenter()
				cp = nil
				// A fork the backend cannot make (unsupported, nothing
				// held) is the documented fallback: the branch starts
				// without a checkpoint, which checkpoint_hits shows.
				if ck != nil {
					if b, ferr := ck.Fork(ctx); ferr == nil {
						branch, cp = b, b
						closers = append(closers, branch.Close)
					}
				}
			}
			hist = append(hist, llm.UserText(prompt))
			if scr != nil {
				scr.set(len(rec.calls), followTurns(key))
			}
			startMeasure()
			start = r.now()
			term, err = query(hist, sg, cp, 3)
		}
	}
	elapsed := r.now().Sub(start)

	// Gate fields over every call.
	rec.mu.Lock()
	calls := append([]recordedCall(nil), rec.calls...)
	rec.mu.Unlock()
	ph := sha256.New()
	var mcalls []recordedCall
	for i, c := range calls {
		s.Requests = append(s.Requests, c.sha)
		fmt.Fprintf(ph, "%d:%s\n", i, strings.Join(c.pairing, ","))
		for _, e := range c.pairErrs {
			s.PairingErrors = append(s.PairingErrors, fmt.Sprintf("request %d: %s", i, e))
		}
		if c.measured {
			mcalls = append(mcalls, c)
		}
	}
	s.PairingSHA256 = hex.EncodeToString(ph.Sum(nil))
	cnt.mu.Lock()
	s.ToolRuns, s.PermissionChecks, s.Approvals, s.Approved = cnt.runs, cnt.checks, cnt.approvals, cnt.approved
	cnt.mu.Unlock()
	if term != nil {
		s.TerminalReason = term.Reason
		sum := sha256.Sum256([]byte(term.Text))
		s.FinalTextSHA256 = hex.EncodeToString(sum[:])
		s.ToolUses = countToolUses(term.Messages)
	}

	// Metrics over the measured query.
	m := s.Metrics
	m[MetricWallUS] = value(KindMeasured, MetricWallUS, elapsed.Microseconds())
	m[MetricModelCalls] = value(KindMeasured, MetricModelCalls, int64(len(mcalls)))
	if len(mcalls) > 0 {
		m[MetricContextTokens] = value(KindEstimated, MetricContextTokens, int64(mcalls[0].contextTk))
	} else {
		m[MetricContextTokens] = value(KindEstimated, MetricContextTokens, int64(len(strings.Join(sys, ""))/4))
	}
	if ck != nil {
		var hits int64
		for _, c := range mcalls {
			if c.hadCkpt {
				hits++
			}
		}
		m[MetricCheckpointHits] = value(KindMeasured, MetricCheckpointHits, hits)
	}
	if f.Segmenter {
		m[MetricReusablePrefixBytes] = value(KindEstimated, MetricReusablePrefixBytes, reusable)
	}
	if cache != nil {
		m[MetricCacheBytes] = value(KindEstimated, MetricCacheBytes, cache.Stats().Bytes)
	}
	if sink != nil {
		for name, v := range telemetryMetrics(sink.since(telMark)) {
			m[name] = v
		}
	}
	return s, term, err
}

// countToolUses counts the tool_use blocks in the terminal's conversation,
// which carries the primed history as well as the measured query.
func countToolUses(msgs []llm.Message) int {
	n := 0
	for _, m := range msgs {
		if m.Role == llm.RoleAssistant {
			n += len(m.ToolUses())
		}
	}
	return n
}
