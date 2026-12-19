package ctxbench

import (
	"slices"

	"github.com/mkilijanek/Norma/eval"
	"github.com/mkilijanek/Norma/llm"
)

// Kind is the provenance of a metric value.
type Kind string

const (
	// KindMeasured: observed on the local clock or counted locally. Timing
	// is client-observed (network, queueing and server work together).
	KindMeasured Kind = "measured"
	// KindProviderReported: a counter the provider returned for the call,
	// used only when the response actually carried it.
	KindProviderReported Kind = "provider_reported"
	// KindEstimated: a local estimate, never a measurement.
	KindEstimated Kind = "estimated"
	// KindUnknown: no source; the value is null.
	KindUnknown Kind = "unknown"
)

// Metric is one per-sample value with its provenance. Value is nil exactly
// when Kind is KindUnknown: a missing figure is never reported as zero.
type Metric struct {
	Kind  Kind   `json:"kind"`
	Value *int64 `json:"value"`
	Unit  string `json:"unit"`
}

// Metric names. Timing is in microseconds; all figures cover the measured
// query of a sample only (see Case), never the priming query.
const (
	// MetricWallUS: client wall-clock time of the measured query, including
	// tool execution and permission checks (measured).
	MetricWallUS = "wall_us"
	// MetricModelCalls: model calls in the measured query (measured).
	MetricModelCalls = "model_calls"
	// MetricTTFTUS: client-observed time to the first content event of the
	// first measured call, llm.CallTelemetry.TimeToFirstEvent (measured; live
	// mode with a telemetry-capable provider only).
	MetricTTFTUS = "ttft_us"
	// MetricGenerationUS: summed client-observed generation time
	// (CallTelemetry.Generation), a lower bound on decode (measured, live).
	MetricGenerationUS = "generation_us"
	// MetricModelTimeUS: summed client-observed call duration (measured, live).
	MetricModelTimeUS = "model_time_us"
	// MetricPrefillUS and MetricDecodeUS: summed server-side prompt-evaluation
	// and generation time, llm.CallTelemetry.ServerTimings (provider_reported;
	// live mode against a server that reports them, today llama.cpp's
	// llama-server; unknown otherwise).
	MetricPrefillUS = "prefill_us"
	MetricDecodeUS  = "decode_us"
	// Token counters reported by the provider (provider_reported, live).
	MetricInputTokens      = "input_tokens"
	MetricOutputTokens     = "output_tokens"
	MetricCacheReadTokens  = "cache_read_tokens"
	MetricCacheWriteTokens = "cache_write_tokens"
	// MetricCheckpointHits: measured calls sent with a restored checkpoint
	// attached (measured; unknown when Checkpoints and Cache are off).
	MetricCheckpointHits = "checkpoint_hits"
	// MetricReusablePrefixBytes: summed segment.Invalidation.ReusableBytes of
	// the measured requests (estimated; unknown when Segmenter is off).
	MetricReusablePrefixBytes = "reusable_prefix_bytes"
	// MetricCacheBytes: segment.CacheStats.Bytes after the measured query, the
	// cache's own estimate of what it holds (estimated; Cache only).
	MetricCacheBytes = "cache_bytes"
	// MetricContextTokens: ~4 chars/token estimate of the first measured
	// request's system prompt and messages (tool schemas excluded).
	MetricContextTokens = "context_tokens_estimate"
	// MetricMemoryBytes and MetricCostMicroUSD have no source yet (no backend
	// memory report, no price table) and are always unknown.
	MetricMemoryBytes  = "memory_bytes"
	MetricCostMicroUSD = "cost_micro_usd"
)

// metricRule is the provenance a metric may carry and its unit.
type metricRule struct {
	unit  string
	kinds []Kind
	// live: only live mode can have a source for it; scripted mode must
	// report unknown.
	live bool
}

var metricRules = map[string]metricRule{
	MetricWallUS:              {unit: "us", kinds: []Kind{KindMeasured}},
	MetricModelCalls:          {unit: "count", kinds: []Kind{KindMeasured}},
	MetricTTFTUS:              {unit: "us", kinds: []Kind{KindMeasured, KindUnknown}, live: true},
	MetricGenerationUS:        {unit: "us", kinds: []Kind{KindMeasured, KindUnknown}, live: true},
	MetricModelTimeUS:         {unit: "us", kinds: []Kind{KindMeasured, KindUnknown}, live: true},
	MetricPrefillUS:           {unit: "us", kinds: []Kind{KindProviderReported, KindUnknown}, live: true},
	MetricDecodeUS:            {unit: "us", kinds: []Kind{KindProviderReported, KindUnknown}, live: true},
	MetricInputTokens:         {unit: "tokens", kinds: []Kind{KindProviderReported, KindUnknown}, live: true},
	MetricOutputTokens:        {unit: "tokens", kinds: []Kind{KindProviderReported, KindUnknown}, live: true},
	MetricCacheReadTokens:     {unit: "tokens", kinds: []Kind{KindProviderReported, KindUnknown}, live: true},
	MetricCacheWriteTokens:    {unit: "tokens", kinds: []Kind{KindProviderReported, KindUnknown}, live: true},
	MetricCheckpointHits:      {unit: "count", kinds: []Kind{KindMeasured, KindUnknown}},
	MetricReusablePrefixBytes: {unit: "bytes", kinds: []Kind{KindEstimated, KindUnknown}},
	MetricCacheBytes:          {unit: "bytes", kinds: []Kind{KindEstimated, KindUnknown}},
	MetricContextTokens:       {unit: "tokens", kinds: []Kind{KindEstimated}},
	MetricMemoryBytes:         {unit: "bytes", kinds: []Kind{KindUnknown}},
	MetricCostMicroUSD:        {unit: "micro_usd", kinds: []Kind{KindUnknown}},
}

// MetricNames returns every metric name, sorted.
func MetricNames() []string {
	names := make([]string, 0, len(metricRules))
	for n := range metricRules {
		names = append(names, n)
	}
	slices.Sort(names)
	return names
}

func value(kind Kind, name string, v int64) Metric {
	return Metric{Kind: kind, Value: &v, Unit: metricRules[name].unit}
}

func unknown(name string) Metric {
	return Metric{Kind: KindUnknown, Unit: metricRules[name].unit}
}

// checkMetric returns "" when m is a valid value for name in the given mode,
// else the reason it is not.
func checkMetric(name string, m Metric, live bool) string {
	rule, ok := metricRules[name]
	switch {
	case !ok:
		return "unknown metric name"
	case !slices.Contains(rule.kinds, m.Kind):
		return "kind " + string(m.Kind) + " is not allowed"
	case (m.Value == nil) != (m.Kind == KindUnknown):
		return "value must be null exactly when the kind is unknown"
	case m.Value != nil && *m.Value < 0:
		return "negative value"
	case rule.live && !live && m.Kind != KindUnknown:
		return "scripted mode has no source for it"
	case m.Unit != rule.unit:
		return "unit must be " + rule.unit
	}
	return ""
}

// telemetryMetrics maps the telemetry of the measured calls to metrics. A
// figure is reported only when every call has it: a zero duration means "not
// measured" (llm.CallTelemetry), an all-zero usage means "not reported", and a
// cache counter counts only when the response carried its key. With no calls
// (scripted mode, or a provider without telemetry) everything is unknown.
func telemetryMetrics(calls []llm.CallTelemetry) map[string]Metric {
	m := map[string]Metric{}
	sum := func(name string, kind Kind, get func(llm.CallTelemetry) (int64, bool)) {
		if len(calls) == 0 {
			m[name] = unknown(name)
			return
		}
		var total int64
		for _, c := range calls {
			v, ok := get(c)
			if !ok {
				m[name] = unknown(name)
				return
			}
			total += v
		}
		m[name] = value(kind, name, total)
	}
	ok := func(c llm.CallTelemetry) bool { return c.Outcome == llm.CallOK }
	usage := func(c llm.CallTelemetry) bool {
		return ok(c) && c.Usage.InputTokens+c.Usage.OutputTokens > 0
	}
	if len(calls) > 0 && calls[0].TimeToFirstEvent > 0 && ok(calls[0]) {
		m[MetricTTFTUS] = value(KindMeasured, MetricTTFTUS, calls[0].TimeToFirstEvent.Microseconds())
	} else {
		m[MetricTTFTUS] = unknown(MetricTTFTUS)
	}
	sum(MetricGenerationUS, KindMeasured, func(c llm.CallTelemetry) (int64, bool) {
		return c.Generation.Microseconds(), ok(c) && c.Generation > 0
	})
	sum(MetricModelTimeUS, KindMeasured, func(c llm.CallTelemetry) (int64, bool) {
		return c.Duration.Microseconds(), ok(c) && c.Duration > 0
	})
	sum(MetricPrefillUS, KindProviderReported, func(c llm.CallTelemetry) (int64, bool) {
		if !ok(c) || c.ServerTimings == nil {
			return 0, false
		}
		return c.ServerTimings.Prefill.Microseconds(), true
	})
	sum(MetricDecodeUS, KindProviderReported, func(c llm.CallTelemetry) (int64, bool) {
		if !ok(c) || c.ServerTimings == nil {
			return 0, false
		}
		return c.ServerTimings.Decode.Microseconds(), true
	})
	sum(MetricInputTokens, KindProviderReported, func(c llm.CallTelemetry) (int64, bool) {
		return int64(c.Usage.InputTokens), usage(c)
	})
	sum(MetricOutputTokens, KindProviderReported, func(c llm.CallTelemetry) (int64, bool) {
		return int64(c.Usage.OutputTokens), usage(c)
	})
	sum(MetricCacheReadTokens, KindProviderReported, func(c llm.CallTelemetry) (int64, bool) {
		return int64(c.Usage.CacheReadTokens), usage(c) && c.CacheReadReported == llm.CapabilityYes
	})
	sum(MetricCacheWriteTokens, KindProviderReported, func(c llm.CallTelemetry) (int64, bool) {
		return int64(c.Usage.CacheWriteTokens), usage(c) && c.CacheWriteReported == llm.CapabilityYes
	})
	return m
}

// MetricStats summarizes one metric over a workload's samples. Only known
// values enter Stats; Unknown counts the samples without one, so Stats.N +
// Unknown is the number of samples.
type MetricStats struct {
	Kind    Kind   `json:"kind"`
	Unit    string `json:"unit"`
	Unknown int    `json:"unknown"`
	eval.Stats
}

func summarize(samples []Sample) map[string]MetricStats {
	out := map[string]MetricStats{}
	for _, name := range MetricNames() {
		st := MetricStats{Kind: KindUnknown, Unit: metricRules[name].unit}
		var vals []int64
		for _, s := range samples {
			m, ok := s.Metrics[name]
			if !ok || m.Value == nil {
				st.Unknown++
				continue
			}
			if st.Kind == KindUnknown {
				st.Kind = m.Kind
			}
			vals = append(vals, *m.Value)
		}
		st.Stats = eval.NewStats(vals)
		out[name] = st
	}
	return out
}
