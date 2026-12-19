package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

// Secrets and content that must never reach a telemetry record.
const (
	telSecretKey    = "sk-TELEMETRY-SECRET-KEY"
	telSecretPrompt = "TELEMETRY-SECRET-PROMPT"
	telSecretArg    = "TELEMETRY-SECRET-ARG"
	telSecretBody   = "TELEMETRY-SECRET-BODY"
)

type recordingSink struct {
	mu   sync.Mutex
	recs []CallTelemetry
}

func (s *recordingSink) ObserveCall(c CallTelemetry) {
	s.mu.Lock()
	s.recs = append(s.recs, c)
	s.mu.Unlock()
}

func (s *recordingSink) all() []CallTelemetry {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]CallTelemetry(nil), s.recs...)
}

// fakeTelemetryClock makes every clock read advance by 1ms; the returned
// func moves the clock forward by d (a slow consumer).
func fakeTelemetryClock(t *testing.T) (advance func(d time.Duration)) {
	t.Helper()
	var mu sync.Mutex
	now := time.Unix(1_700_000_000, 0)
	prev := telemetryNow
	telemetryNow = func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		now = now.Add(time.Millisecond)
		return now
	}
	t.Cleanup(func() { telemetryNow = prev })
	return func(d time.Duration) {
		mu.Lock()
		now = now.Add(d)
		mu.Unlock()
	}
}

// assertNoSecrets fails when a record mentions a key, prompt, tool argument,
// response body or the server address.
func assertNoSecrets(t *testing.T, recs []CallTelemetry, extra ...string) {
	t.Helper()
	for _, r := range recs {
		js, _ := json.Marshal(r)
		for _, s := range []string{fmt.Sprintf("%+v", r), string(js)} {
			for _, bad := range append([]string{telSecretKey, telSecretPrompt, telSecretArg, telSecretBody, "127.0.0.1"}, extra...) {
				if strings.Contains(s, bad) {
					t.Fatalf("telemetry record leaks %q: %s", bad, s)
				}
			}
		}
	}
}

// TestBuiltinCapabilityMatrix pins what each built-in adapter reports, with
// and without the telemetry wrapper. It is the machine-checked form of the
// capability matrix in README and ADR 0001.
func TestBuiltinCapabilityMatrix(t *testing.T) {
	Y, N, U := CapabilityYes, CapabilityNo, CapabilityUnknown
	cases := []struct {
		format Format
		want   Capabilities
	}{
		{FormatAnthropic, Capabilities{Checkpoints: N, CheckpointFork: N, CacheBreakpoints: Y, CacheReadTokens: Y, CacheWriteTokens: Y, ContextTokens: N}},
		{FormatOpenAI, Capabilities{Checkpoints: N, CheckpointFork: N, CacheBreakpoints: N, CacheReadTokens: U, CacheWriteTokens: N, ContextTokens: N}},
		{FormatOpenAIResponses, Capabilities{Checkpoints: N, CheckpointFork: N, CacheBreakpoints: N, CacheReadTokens: Y, CacheWriteTokens: N, ContextTokens: N}},
	}
	for _, c := range cases {
		for _, sink := range []TelemetrySink{nil, &recordingSink{}} {
			p, err := NewProvider(Config{Format: c.format, APIKey: "k", BaseURL: "http://127.0.0.1:1", Telemetry: sink})
			if err != nil {
				t.Fatal(err)
			}
			if got := CapabilitiesOf(p); got != c.want {
				t.Errorf("%s (telemetry %v): capabilities = %+v, want %+v", c.format, sink != nil, got, c.want)
			}
			if _, ok := CheckpointerOf(p); ok {
				t.Errorf("%s: built-in adapter must not implement Checkpointer", c.format)
			}
		}
	}
}

// TestTelemetryOffByDefault: without a sink NewProvider returns the bare
// adapter, so nothing is wrapped or measured.
func TestTelemetryOffByDefault(t *testing.T) {
	for _, f := range []Format{FormatAnthropic, FormatOpenAI, FormatOpenAIResponses} {
		p := mustProvider(t, f)
		if _, wrapped := p.(*observedProvider); wrapped {
			t.Fatalf("%s: provider wrapped without Config.Telemetry", f)
		}
	}
}

type telFixture struct {
	format         Format
	path           string
	stream         string // SSE body
	complete       string // JSON body
	wantUsage      Usage
	read, write    Capability
	noCacheStream  string
	noCacheComplet string
}

func telFixtures() []telFixture {
	sse := func(frames ...string) string {
		var b strings.Builder
		for _, f := range frames {
			b.WriteString(f)
			b.WriteString("\n\n")
		}
		return b.String()
	}
	arg := `{\"p\":\"` + telSecretArg + `\"}`
	anthStream := func(usage string) string {
		return sse(
			`event: message_start`+"\n"+`data: {"type":"message_start","message":{"usage":`+usage+`}}`,
			`event: content_block_start`+"\n"+`data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t1","name":"Read"}}`,
			`event: content_block_delta`+"\n"+`data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"`+arg+`"}}`,
			`event: message_delta`+"\n"+`data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":7}}`,
			`event: message_stop`+"\n"+`data: {"type":"message_stop"}`,
		)
	}
	anthComplete := func(usage string) string {
		return `{"content":[{"type":"tool_use","id":"t1","name":"Read","input":{"p":"` + telSecretArg + `"}}],"stop_reason":"tool_use","usage":` + usage + `}`
	}
	oaStream := func(usage string) string {
		return sse(
			`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"t1","type":"function","function":{"name":"Read","arguments":"`+arg+`"}}]}}]}`,
			`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
			`data: {"choices":[],"usage":`+usage+`}`,
			`data: [DONE]`,
		)
	}
	oaComplete := func(usage string) string {
		return `{"choices":[{"message":{"tool_calls":[{"id":"t1","type":"function","function":{"name":"Read","arguments":"` + arg + `"}}]},"finish_reason":"tool_calls"}],"usage":` + usage + `}`
	}
	orStream := func(usage string) string {
		return sse(
			`event: response.output_item.added`+"\n"+`data: {"type":"response.output_item.added","item":{"type":"function_call","call_id":"t1","name":"Read"}}`,
			`event: response.function_call_arguments.delta`+"\n"+`data: {"type":"response.function_call_arguments.delta","delta":"`+arg+`"}`,
			`event: response.completed`+"\n"+`data: {"type":"response.completed","response":{"status":"completed","usage":`+usage+`}}`,
		)
	}
	orComplete := func(usage string) string {
		return `{"status":"completed","output":[{"type":"function_call","call_id":"t1","name":"Read","arguments":"` + arg + `"}],"usage":` + usage + `}`
	}
	anthU := `{"input_tokens":10,"cache_read_input_tokens":800,"cache_creation_input_tokens":5,"output_tokens":7}`
	anthStartU := `{"input_tokens":10,"cache_read_input_tokens":800,"cache_creation_input_tokens":5,"output_tokens":1}`
	anthPlain := `{"input_tokens":10,"output_tokens":7}`
	oaU := `{"prompt_tokens":815,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":800}}`
	oaPlain := `{"prompt_tokens":815,"completion_tokens":7}`
	orU := `{"input_tokens":815,"output_tokens":7,"input_tokens_details":{"cached_tokens":800}}`
	orPlain := `{"input_tokens":815,"output_tokens":7}`
	return []telFixture{
		{
			format: FormatAnthropic, path: "/v1/messages",
			stream: anthStream(anthStartU), complete: anthComplete(anthU),
			wantUsage: Usage{InputTokens: 815, OutputTokens: 7, CacheReadTokens: 800, CacheWriteTokens: 5},
			read:      CapabilityYes, write: CapabilityYes,
			noCacheStream: anthStream(anthPlain), noCacheComplet: anthComplete(anthPlain),
		},
		{
			format: FormatOpenAI, path: "/chat/completions",
			stream: oaStream(oaU), complete: oaComplete(oaU),
			wantUsage: Usage{InputTokens: 815, OutputTokens: 7, CacheReadTokens: 800},
			read:      CapabilityYes, write: CapabilityNo,
			noCacheStream: oaStream(oaPlain), noCacheComplet: oaComplete(oaPlain),
		},
		{
			format: FormatOpenAIResponses, path: "/responses",
			stream: orStream(orU), complete: orComplete(orU),
			wantUsage: Usage{InputTokens: 815, OutputTokens: 7, CacheReadTokens: 800},
			read:      CapabilityYes, write: CapabilityNo,
			noCacheStream: orStream(orPlain), noCacheComplet: orComplete(orPlain),
		},
	}
}

type telCall struct {
	bodies [][]byte
	events []StreamEvent
	msg    Message
	stop   string
	usage  Usage
	err    error
}

// runTelCall serves body for every request and performs one Stream (or
// Complete) call, with or without a telemetry sink.
func runTelCall(t *testing.T, f telFixture, stream bool, body string, sink TelemetrySink) telCall {
	t.Helper()
	var (
		mu  sync.Mutex
		out telCall
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		mu.Lock()
		out.bodies = append(out.bodies, raw)
		mu.Unlock()
		if r.URL.Path != f.path {
			t.Errorf("path = %s, want %s", r.URL.Path, f.path)
		}
		if stream {
			w.Header().Set("content-type", "text/event-stream")
		} else {
			w.Header().Set("content-type", "application/json")
		}
		_, _ = io.WriteString(w, body)
	}))
	defer srv.Close()
	p, err := NewProvider(Config{Format: f.format, BaseURL: srv.URL, APIKey: telSecretKey, Model: "tel-model", Telemetry: sink})
	if err != nil {
		t.Fatal(err)
	}
	req := CompletionRequest{
		System:          []string{"static", telSecretPrompt},
		DynamicBoundary: 1,
		Messages:        []Message{UserText(telSecretPrompt)},
		Tools:           []ToolSchema{{Name: "Read", Description: "read", InputSchema: map[string]any{"type": "object"}}},
		MaxTokens:       64,
	}
	if stream {
		acc := NewAccumulator()
		for ev, e := range p.Stream(context.Background(), req) {
			if e != nil {
				out.err = e
				break
			}
			out.events = append(out.events, ev)
			acc.Add(ev)
		}
		out.msg, out.stop, out.usage = acc.Message(), acc.StopReason, acc.Usage
	} else {
		out.msg, out.stop, out.usage, out.err = p.Complete(context.Background(), req)
	}
	return out
}

// TestTelemetryProtocolMock drives every built-in format over a mock server,
// streaming and atomic, with and without cache counters. Telemetry on must
// leave request bytes, events, the message (tool pairing) and usage identical
// to telemetry off, and the record must keep provider counters, their
// presence and client timing apart.
func TestTelemetryProtocolMock(t *testing.T) {
	fakeTelemetryClock(t)
	for _, f := range telFixtures() {
		for _, stream := range []bool{true, false} {
			for _, cached := range []bool{true, false} {
				name := fmt.Sprintf("%s/stream=%v/cache=%v", f.format, stream, cached)
				t.Run(name, func(t *testing.T) {
					body := map[[2]bool]string{
						{true, true}: f.stream, {false, true}: f.complete,
						{true, false}: f.noCacheStream, {false, false}: f.noCacheComplet,
					}[[2]bool{stream, cached}]
					off := runTelCall(t, f, stream, body, nil)
					sink := &recordingSink{}
					on := runTelCall(t, f, stream, body, sink)
					if off.err != nil || on.err != nil {
						t.Fatalf("errors: off=%v on=%v", off.err, on.err)
					}
					if len(on.bodies) != 1 || string(on.bodies[0]) != string(off.bodies[0]) {
						t.Fatalf("request bytes differ with telemetry on:\n on %s\noff %s", on.bodies, off.bodies)
					}
					if !reflect.DeepEqual(on.events, off.events) || !reflect.DeepEqual(on.msg, off.msg) || on.stop != off.stop || on.usage != off.usage {
						t.Fatalf("response differs with telemetry on:\n on %+v %q %+v\noff %+v %q %+v", on.msg, on.stop, on.usage, off.msg, off.stop, off.usage)
					}
					if u := on.msg.ToolUses(); len(u) != 1 || u[0].ID != "t1" || !strings.Contains(string(u[0].Input), telSecretArg) {
						t.Fatalf("tool_use not preserved: %+v", on.msg)
					}
					recs := sink.all()
					if len(recs) != 1 {
						t.Fatalf("records = %d, want 1", len(recs))
					}
					r := recs[0]
					if r.Format != f.format || r.Model != "tel-model" || r.Stream != stream || r.Outcome != CallOK || r.Attempts != 1 || r.EmptyRetries != 0 || r.StatusCode != 200 {
						t.Fatalf("record = %+v", r)
					}
					if r.Usage != on.usage {
						t.Fatalf("record usage %+v != returned usage %+v", r.Usage, on.usage)
					}
					wantRead, wantWrite := f.read, f.write
					if !cached {
						wantRead, wantWrite = CapabilityNo, CapabilityNo
						if r.Usage.CacheReadTokens != 0 || r.Usage.CacheWriteTokens != 0 {
							t.Fatalf("no cache keys but usage %+v", r.Usage)
						}
					} else if r.Usage != f.wantUsage {
						t.Fatalf("usage = %+v, want %+v", r.Usage, f.wantUsage)
					}
					if r.CacheReadReported != wantRead || r.CacheWriteReported != wantWrite {
						t.Fatalf("reported read=%s write=%s, want %s %s", r.CacheReadReported, r.CacheWriteReported, wantRead, wantWrite)
					}
					if r.TimeToHeaders <= 0 || r.Duration < r.TimeToHeaders {
						t.Fatalf("timing = %+v", r)
					}
					if stream {
						if r.TimeToFirstEvent < r.TimeToHeaders || r.Generation <= 0 || r.ConsumerTime <= 0 || r.TimeToFirstEvent+r.Generation+r.ConsumerTime != r.Duration {
							t.Fatalf("stream timing = %+v", r)
						}
					} else if r.TimeToFirstEvent != 0 || r.Generation != 0 || r.ConsumerTime != 0 {
						t.Fatalf("Complete must not report TTFT: %+v", r)
					}
					assertNoSecrets(t, recs)
				})
			}
		}
	}
}

// TestTelemetryRetries counts establishment retries and OpenAI empty-response
// retries; the empty attempt's usage and cache-key presence are discarded.
func TestTelemetryRetries(t *testing.T) {
	t.Run("establishment", func(t *testing.T) {
		calls := 0
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls++
			if calls == 1 {
				http.Error(w, telSecretBody, http.StatusServiceUnavailable)
				return
			}
			w.Header().Set("content-type", "application/json")
			_, _ = io.WriteString(w, `{"choices":[{"message":{"content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1}}`)
		}))
		defer srv.Close()
		sink := &recordingSink{}
		p, _ := NewProvider(Config{Format: FormatOpenAI, BaseURL: srv.URL, APIKey: telSecretKey, RetryInterval: time.Millisecond, Telemetry: sink})
		if _, _, _, err := p.Complete(context.Background(), CompletionRequest{Messages: []Message{UserText("x")}}); err != nil {
			t.Fatal(err)
		}
		r := sink.all()[0]
		if r.Attempts != 2 || r.EmptyRetries != 0 || r.StatusCode != 200 || r.Outcome != CallOK {
			t.Fatalf("record = %+v", r)
		}
		assertNoSecrets(t, sink.all())
	})
	t.Run("empty response", func(t *testing.T) {
		calls := 0
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls++
			w.Header().Set("content-type", "text/event-stream")
			if calls == 1 {
				_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":0,\"prompt_tokens_details\":{\"cached_tokens\":4}}}\n\ndata: [DONE]\n\n")
				return
			}
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n")
		}))
		defer srv.Close()
		sink := &recordingSink{}
		p, _ := NewProvider(Config{Format: FormatOpenAI, BaseURL: srv.URL, APIKey: "k", EmptyResponseInterval: time.Millisecond, Telemetry: sink})
		for _, err := range p.Stream(context.Background(), CompletionRequest{Messages: []Message{UserText("x")}}) {
			if err != nil {
				t.Fatal(err)
			}
		}
		r := sink.all()[0]
		if r.Attempts != 2 || r.EmptyRetries != 1 || r.Outcome != CallOK || r.Usage != (Usage{InputTokens: 9, OutputTokens: 1}) || r.CacheReadReported != CapabilityNo {
			t.Fatalf("record = %+v", r)
		}
	})
}

// TestTelemetryOutcomes: failures are classified without recording error
// text, an early break is "abandoned", and each call reports exactly once.
func TestTelemetryOutcomes(t *testing.T) {
	t.Run("http error", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, telSecretBody, http.StatusBadRequest)
		}))
		defer srv.Close()
		sink := &recordingSink{}
		p, _ := NewProvider(Config{Format: FormatAnthropic, BaseURL: srv.URL, APIKey: telSecretKey, Telemetry: sink})
		var gotErr error
		for _, err := range p.Stream(context.Background(), CompletionRequest{Messages: []Message{UserText(telSecretPrompt)}}) {
			if err != nil {
				gotErr = err
				break
			}
		}
		if gotErr == nil || !strings.Contains(gotErr.Error(), telSecretBody) {
			t.Fatalf("err = %v (the caller still gets the full error)", gotErr)
		}
		recs := sink.all()
		if len(recs) != 1 || recs[0].Outcome != CallError || recs[0].StatusCode != 400 || recs[0].Attempts != 1 || recs[0].TimeToHeaders != 0 {
			t.Fatalf("records = %+v", recs)
		}
		assertNoSecrets(t, recs)
	})
	t.Run("canceled", func(t *testing.T) {
		sink := &recordingSink{}
		p, _ := NewProvider(Config{Format: FormatOpenAIResponses, BaseURL: "http://127.0.0.1:1", APIKey: "k", Telemetry: sink})
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if _, _, _, err := p.Complete(ctx, CompletionRequest{}); err == nil {
			t.Fatal("want error")
		}
		if recs := sink.all(); len(recs) != 1 || recs[0].Outcome != CallCanceled {
			t.Fatalf("records = %+v", recs)
		}
	})
	t.Run("abandoned", func(t *testing.T) {
		f := telFixtures()[0]
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("content-type", "text/event-stream")
			_, _ = io.WriteString(w, f.stream)
		}))
		defer srv.Close()
		sink := &recordingSink{}
		p, _ := NewProvider(Config{Format: f.format, BaseURL: srv.URL, APIKey: "k", Telemetry: sink})
		for range p.Stream(context.Background(), CompletionRequest{}) {
			break
		}
		if recs := sink.all(); len(recs) != 1 || recs[0].Outcome != CallAbandoned {
			t.Fatalf("records = %+v", recs)
		}
	})
}

// TestTelemetryModelBounded: the only free-form string is truncated.
func TestTelemetryModelBounded(t *testing.T) {
	tr := newCallTrace(Config{Format: FormatOpenAI, Model: strings.Repeat("m", 10_000)}, true)
	if len(tr.rec.Model) != maxTelemetryModelBytes {
		t.Fatalf("model len = %d", len(tr.rec.Model))
	}
}

// TestTelemetryConsumerTime: time the consumer spends in its loop body (a slow
// renderer, a permission prompt) is reported as ConsumerTime and never counted
// as time to first event or generation.
func TestTelemetryConsumerTime(t *testing.T) {
	advance := fakeTelemetryClock(t)
	f := telFixtures()[1] // openai: one tool_use start event, then usage
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("content-type", "text/event-stream")
		_, _ = io.WriteString(w, f.stream)
	}))
	defer srv.Close()
	run := func(slow time.Duration) CallTelemetry {
		sink := &recordingSink{}
		p, _ := NewProvider(Config{Format: f.format, BaseURL: srv.URL, APIKey: "k", Telemetry: sink})
		for _, err := range p.Stream(context.Background(), CompletionRequest{}) {
			if err != nil {
				t.Fatal(err)
			}
			advance(slow)
		}
		return sink.all()[0]
	}
	fast, slow := run(0), run(time.Hour)
	if slow.ConsumerTime < time.Hour || slow.Duration < time.Hour {
		t.Fatalf("slow consumer not measured: %+v", slow)
	}
	if slow.TimeToFirstEvent != fast.TimeToFirstEvent || slow.Generation != fast.Generation {
		t.Fatalf("consumer time leaked into provider timing:\nfast %+v\nslow %+v", fast, slow)
	}
	if slow.TimeToFirstEvent+slow.Generation+slow.ConsumerTime != slow.Duration {
		t.Fatalf("timing does not add up: %+v", slow)
	}
}

// TestTelemetryServerTimings: an OpenAI-compatible response that carries a
// llama-server "timings" object fills ServerTimings, streaming and atomic; a
// response without it, or with a malformed one, leaves it nil; the discarded
// attempt of an empty-response retry does not leak its timings.
func TestTelemetryServerTimings(t *testing.T) {
	const timings = `"timings":{"cache_n":4,"prompt_n":12,"prompt_ms":30.5,"prompt_per_second":393.4,"predicted_n":3,"predicted_ms":61.25}`
	want := &ServerTimings{PrefillTokens: 12, Prefill: 30500 * time.Microsecond, DecodeTokens: 3, Decode: 61250 * time.Microsecond}
	call := func(t *testing.T, stream bool, handler http.HandlerFunc) CallTelemetry {
		t.Helper()
		srv := httptest.NewServer(handler)
		defer srv.Close()
		sink := &recordingSink{}
		p, _ := NewProvider(Config{Format: FormatOpenAI, BaseURL: srv.URL, APIKey: "k", EmptyResponseInterval: time.Millisecond, Telemetry: sink})
		req := CompletionRequest{Messages: []Message{UserText("x")}}
		if stream {
			for _, err := range p.Stream(context.Background(), req) {
				if err != nil {
					t.Fatal(err)
				}
			}
		} else if _, _, _, err := p.Complete(context.Background(), req); err != nil {
			t.Fatal(err)
		}
		recs := sink.all()
		if len(recs) != 1 {
			t.Fatalf("records = %d, want 1", len(recs))
		}
		return recs[0]
	}
	sse := func(final string) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("content-type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: "+final+"\n\ndata: [DONE]\n\n")
		}
	}
	t.Run("stream", func(t *testing.T) {
		r := call(t, true, sse(`{"choices":[],"usage":{"prompt_tokens":16,"completion_tokens":3},`+timings+`}`))
		if r.ServerTimings == nil || *r.ServerTimings != *want {
			t.Fatalf("server timings = %+v, want %+v", r.ServerTimings, want)
		}
	})
	t.Run("complete", func(t *testing.T) {
		r := call(t, false, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("content-type", "application/json")
			_, _ = io.WriteString(w, `{"choices":[{"message":{"content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":16,"completion_tokens":3},`+timings+`}`)
		})
		if r.ServerTimings == nil || *r.ServerTimings != *want {
			t.Fatalf("server timings = %+v, want %+v", r.ServerTimings, want)
		}
	})
	for name, final := range map[string]string{
		"absent":        `{"choices":[],"usage":{"prompt_tokens":16,"completion_tokens":3}}`,
		"missing field": `{"choices":[],"timings":{"prompt_n":12,"prompt_ms":30.5,"predicted_n":3}}`,
		"negative":      `{"choices":[],"timings":{"prompt_n":12,"prompt_ms":-1,"predicted_n":3,"predicted_ms":61.25}}`,
		"fractional n":  `{"choices":[],"timings":{"prompt_n":1.5,"prompt_ms":30.5,"predicted_n":3,"predicted_ms":61.25}}`,
		"too large":     `{"choices":[],"timings":{"prompt_n":12,"prompt_ms":1e300,"predicted_n":3,"predicted_ms":61.25}}`,
		"not an object": `{"choices":[],"timings":"fast"}`,
		"wrong type":    `{"choices":[],"timings":{"prompt_n":"12","prompt_ms":30.5,"predicted_n":3,"predicted_ms":61.25}}`,
	} {
		t.Run(name, func(t *testing.T) {
			if r := call(t, true, sse(final)); r.ServerTimings != nil {
				t.Fatalf("server timings = %+v, want nil", r.ServerTimings)
			}
		})
	}
	t.Run("empty retry drops discarded timings", func(t *testing.T) {
		calls := 0
		r := call(t, true, func(w http.ResponseWriter, r *http.Request) {
			calls++
			w.Header().Set("content-type", "text/event-stream")
			if calls == 1 {
				_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],"+timings+"}\n\ndata: [DONE]\n\n")
				return
			}
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
		})
		if r.EmptyRetries != 1 || r.ServerTimings != nil {
			t.Fatalf("record = %+v, want 1 empty retry and nil server timings", r)
		}
	})
}
