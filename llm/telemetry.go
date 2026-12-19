package llm

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
	"strings"
	"time"
)

// Per-call telemetry for the built-in adapters (NCE-005,
// docs/adr/0001-context-engine-contract.md section 3).
//
// Telemetry is opt-in: it is collected only when Config.Telemetry is set, and
// it never changes a request, a response, an event or a usage figure. It
// keeps three kinds of figures apart:
//
//   - provider-reported counters: CallTelemetry.Usage, exactly as the adapter
//     returned it, plus whether the response actually carried the cache-counter
//     keys (CacheReadReported / CacheWriteReported);
//   - client-observed timing: durations measured on the caller's clock. They
//     include network, queueing and server prefill and are never billed
//     figures; server-side prefill and decode times are not reported by these
//     wire formats and stay unknown;
//   - local estimates are never produced here (see compaction.EstimateTokens).
//
// A record is fixed-size and carries no secret and no content: no URL, header,
// API key, request or response body, prompt, tool argument or error text.

// TelemetrySink receives one CallTelemetry per logical model call (one Stream
// or Complete invocation, including its retries). ObserveCall is called
// synchronously on the caller's goroutine once the call has ended; it must be
// safe for concurrent use (a Provider is shared across sessions) and should
// return quickly.
type TelemetrySink interface {
	ObserveCall(CallTelemetry)
}

// CallOutcome classifies how a model call ended. It is a closed set; error
// text is never recorded because it may echo response bodies.
type CallOutcome string

const (
	// CallOK: the call returned a complete response.
	CallOK CallOutcome = "ok"
	// CallError: the call failed (transport, HTTP status, decode or stream error).
	CallError CallOutcome = "error"
	// CallCanceled: the caller's context was cancelled or timed out.
	CallCanceled CallOutcome = "canceled"
	// CallAbandoned: the consumer stopped iterating a stream early.
	CallAbandoned CallOutcome = "abandoned"
)

// maxTelemetryModelBytes bounds CallTelemetry.Model.
const maxTelemetryModelBytes = 128

// CallTelemetry describes one logical model call. Zero durations mean "not
// measured" (for example TimeToFirstEvent on Complete, or on a stream that
// produced no content).
type CallTelemetry struct {
	// Format is the adapter's wire format.
	Format Format `json:"format"`
	// Model is Config.Model, truncated to 128 bytes.
	Model string `json:"model,omitempty"`
	// Stream is true for Stream, false for Complete.
	Stream bool `json:"stream"`
	// Outcome is how the call ended.
	Outcome CallOutcome `json:"outcome"`
	// Attempts is the number of HTTP requests sent: 1 plus establishment
	// retries plus EmptyRetries. 0 when the call failed before sending.
	Attempts int `json:"attempts"`
	// EmptyRetries counts empty-response re-requests (FormatOpenAI only).
	// Each one re-sends the full prompt.
	EmptyRetries int `json:"empty_retries,omitempty"`
	// StatusCode is the HTTP status of the last response received, 0 if none.
	StatusCode int `json:"status_code,omitempty"`

	// TimeToHeaders is the client-observed time from sending the first
	// attempt (after any rate-limit wait) to the response headers of the
	// attempt that succeeded. It includes retries and backoff.
	TimeToHeaders time.Duration `json:"time_to_headers,omitempty"`
	// TimeToFirstEvent (client-observed TTFT) is the time from sending the
	// first attempt to the first content event (text, thinking or tool use)
	// handed to the consumer, minus ConsumerTime spent before it. Stream only.
	// It covers network, queueing and server prefill together; it is not a
	// server prefill figure.
	TimeToFirstEvent time.Duration `json:"time_to_first_event,omitempty"`
	// Generation is the client-observed time from the first content event to
	// the end of the stream, minus ConsumerTime spent after it. Stream only.
	// It is a lower bound on decode time as seen by the client: the server
	// may keep decoding into socket buffers while the consumer is busy.
	Generation time.Duration `json:"generation,omitempty"`
	// ConsumerTime is the time the consumer of a Stream spent handling
	// events (the stream is a pull iterator, so the adapter waits while the
	// consumer's loop body runs: rendering, tool dispatch, permission
	// prompts). Stream only. For a completed stream,
	// TimeToFirstEvent + Generation + ConsumerTime == Duration.
	ConsumerTime time.Duration `json:"consumer_time,omitempty"`
	// Duration is the client-observed wall-clock time from sending the first
	// attempt to the end of the call (excluding any rate-limit wait, including
	// ConsumerTime).
	Duration time.Duration `json:"duration"`

	// Usage is the provider-reported usage the call returned, unchanged.
	Usage Usage `json:"usage"`
	// CacheReadReported / CacheWriteReported say whether the response carried
	// the provider's cache-read / cache-write counter key: CapabilityYes when
	// it did (a 0 in Usage is then a real zero), CapabilityNo when the
	// response carried usage without that key (a 0 in Usage means "not
	// reported"), CapabilityUnknown when the response carried no usage.
	CacheReadReported  Capability `json:"cache_read_reported"`
	CacheWriteReported Capability `json:"cache_write_reported"`
}

// telemetryNow is the telemetry clock; tests replace it.
var telemetryNow = time.Now

// callTrace collects one call's telemetry. It is created per call and only
// touched on the call's own goroutine, so it needs no locking.
type callTrace struct {
	rec        CallTelemetry
	start      time.Time
	firstEvent time.Time
	// consumerBefore is rec.ConsumerTime when firstEvent was stamped.
	consumerBefore time.Duration
}

type callTraceKey struct{}

// traceFrom returns the call's trace, or nil when telemetry is off.
func traceFrom(ctx context.Context) *callTrace {
	tr, _ := ctx.Value(callTraceKey{}).(*callTrace)
	return tr
}

// sending is called by doStream before each HTTP attempt.
func (tr *callTrace) sending() {
	if tr == nil {
		return
	}
	if tr.start.IsZero() {
		tr.start = telemetryNow()
	}
	tr.rec.Attempts++
}

// received is called by doStream with each HTTP response.
func (tr *callTrace) received(status int) {
	if tr == nil {
		return
	}
	tr.rec.StatusCode = status
	if status == 200 {
		tr.rec.TimeToHeaders = telemetryNow().Sub(tr.start)
	}
}

// emptyRetry records an empty-response re-request; the discarded attempt's
// cache-key observations are dropped with its usage.
func (tr *callTrace) emptyRetry() {
	if tr == nil {
		return
	}
	tr.rec.EmptyRetries++
	tr.rec.CacheReadReported, tr.rec.CacheWriteReported = CapabilityUnknown, CapabilityUnknown
}

// sawUsage inspects one raw response body or SSE frame for the provider's
// cache-counter keys. It is called only when telemetry is on, and decodes a
// small fixed shape that covers all three wire formats.
func (tr *callTrace) sawUsage(data string) {
	if tr == nil || !strings.Contains(data, `"usage"`) {
		return
	}
	type details struct {
		CachedTokens *int `json:"cached_tokens"`
	}
	type usage struct {
		CacheRead     *int     `json:"cache_read_input_tokens"`     // anthropic
		CacheCreation *int     `json:"cache_creation_input_tokens"` // anthropic
		PromptDetails *details `json:"prompt_tokens_details"`       // openai
		InputDetails  *details `json:"input_tokens_details"`        // openai-responses
	}
	var f struct {
		Usage   *usage `json:"usage"`
		Message struct {
			Usage *usage `json:"usage"`
		} `json:"message"`
		Response struct {
			Usage *usage `json:"usage"`
		} `json:"response"`
	}
	if json.Unmarshal([]byte(data), &f) != nil {
		return
	}
	u := f.Usage
	if u == nil {
		u = f.Message.Usage
	}
	if u == nil {
		u = f.Response.Usage
	}
	if u == nil {
		return
	}
	read := u.CacheRead != nil ||
		(u.PromptDetails != nil && u.PromptDetails.CachedTokens != nil) ||
		(u.InputDetails != nil && u.InputDetails.CachedTokens != nil)
	write := u.CacheCreation != nil
	// A key seen in any frame of the call counts as reported.
	tr.rec.CacheReadReported = max(tr.rec.CacheReadReported, presence(read))
	tr.rec.CacheWriteReported = max(tr.rec.CacheWriteReported, presence(write))
}

// presence maps a key's presence in a usage object to No/Yes. CapabilityNo <
// CapabilityYes, so max keeps a Yes once seen.
func presence(ok bool) Capability {
	if ok {
		return CapabilityYes
	}
	return CapabilityNo
}

// finish completes the record and hands it to sink.
func (tr *callTrace) finish(ctx context.Context, sink TelemetrySink, err error, abandoned bool) {
	end := telemetryNow()
	if !tr.start.IsZero() {
		tr.rec.Duration = end.Sub(tr.start)
		if !tr.firstEvent.IsZero() {
			tr.rec.TimeToFirstEvent = tr.firstEvent.Sub(tr.start) - tr.consumerBefore
			tr.rec.Generation = end.Sub(tr.firstEvent) - (tr.rec.ConsumerTime - tr.consumerBefore)
		}
	}
	switch {
	case abandoned:
		tr.rec.Outcome = CallAbandoned
	case err == nil:
		tr.rec.Outcome = CallOK
	case ctx.Err() != nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded):
		tr.rec.Outcome = CallCanceled
	default:
		tr.rec.Outcome = CallError
	}
	sink.ObserveCall(tr.rec)
}

func newCallTrace(cfg Config, stream bool) *callTrace {
	model := cfg.Model
	if len(model) > maxTelemetryModelBytes {
		model = model[:maxTelemetryModelBytes]
	}
	return &callTrace{rec: CallTelemetry{Format: cfg.Format, Model: model, Stream: stream}}
}

// isContentEvent reports whether ev carries model output (for TTFT).
func isContentEvent(ev StreamEvent) bool {
	switch ev.Type {
	case SETextDelta, SEThinkingDelta, SEToolUseStart, SEToolInputJSON, SERedactedThinking:
		return true
	}
	return false
}

// observedProvider wraps a built-in adapter when Config.Telemetry is set. It
// forwards every call unchanged and reports one CallTelemetry per call.
type observedProvider struct {
	inner Provider
	cfg   Config
	sink  TelemetrySink
}

// Capabilities forwards the wrapped adapter's report.
func (p *observedProvider) Capabilities() Capabilities { return CapabilitiesOf(p.inner) }

func (p *observedProvider) Stream(ctx context.Context, req CompletionRequest) iter.Seq2[StreamEvent, error] {
	return func(yield func(StreamEvent, error) bool) {
		tr := newCallTrace(p.cfg, true)
		ctx := context.WithValue(ctx, callTraceKey{}, tr)
		var (
			usage     Usage
			lastErr   error
			abandoned = true // until the inner iterator ends on its own
		)
		defer func() {
			tr.rec.Usage = usage
			tr.finish(ctx, p.sink, lastErr, abandoned)
		}()
		for ev, err := range p.inner.Stream(ctx, req) {
			if err != nil {
				// A terminal error ends the stream whether or not the
				// consumer keeps iterating.
				lastErr, abandoned = err, false
			} else {
				if tr.firstEvent.IsZero() && isContentEvent(ev) {
					tr.firstEvent = telemetryNow()
					tr.consumerBefore = tr.rec.ConsumerTime
				}
				// Same folding as Accumulator.Add, so Usage matches what the
				// consumer accumulates.
				switch ev.Type {
				case SEMessageStart:
					usage.Add(ev.Usage)
				case SEMessageDelta:
					usage.MergeEcho(ev.Usage)
				}
			}
			// The consumer's loop body runs inside yield; its time is not the
			// provider's and is reported separately.
			t0 := telemetryNow()
			more := yield(ev, err)
			tr.rec.ConsumerTime += telemetryNow().Sub(t0)
			if !more {
				return
			}
		}
		abandoned = false
	}
}

func (p *observedProvider) Complete(ctx context.Context, req CompletionRequest) (Message, string, Usage, error) {
	tr := newCallTrace(p.cfg, false)
	ctx = context.WithValue(ctx, callTraceKey{}, tr)
	msg, stop, usage, err := p.inner.Complete(ctx, req)
	tr.rec.Usage = usage
	tr.finish(ctx, p.sink, err, false)
	return msg, stop, usage, err
}
