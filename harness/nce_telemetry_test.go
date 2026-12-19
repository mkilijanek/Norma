package harness

import (
	"bytes"
	"encoding/json"
	"reflect"
	"sync"
	"testing"

	"github.com/mkilijanek/Norma/llm"
)

type nceTelemetrySink struct {
	mu   sync.Mutex
	recs []llm.CallTelemetry
}

func (s *nceTelemetrySink) ObserveCall(c llm.CallTelemetry) {
	s.mu.Lock()
	s.recs = append(s.recs, c)
	s.mu.Unlock()
}

// TestNCEBaselineTelemetryOptIn runs the NCE baseline session over every
// built-in adapter with llm.Config.Telemetry set (NCE-005). Wire bytes, tool
// pairing, per-turn usage and the terminal must equal the run without
// telemetry, and each model call must report exactly one record carrying that
// turn's provider-reported usage.
func TestNCEBaselineTelemetryOptIn(t *testing.T) {
	for _, f := range []struct {
		format llm.Format
		render func(nceTurn) string
	}{
		{llm.FormatAnthropic, nceAnthropicSSE},
		{llm.FormatOpenAI, nceOpenAISSE},
		{llm.FormatOpenAIResponses, nceResponsesSSE},
	} {
		off, offReqs := nceRunWire(t, f.format, f.render)
		sink := &nceTelemetrySink{}
		on, onReqs := nceRunWire(t, f.format, f.render, sink)
		offJSON, _ := json.Marshal(off)
		onJSON, _ := json.Marshal(on)
		if !bytes.Equal(offJSON, onJSON) {
			t.Fatalf("%s: run differs with telemetry on:\n on %s\noff %s", f.format, onJSON, offJSON)
		}
		if len(onReqs) != len(offReqs) {
			t.Fatalf("%s: model calls %d vs %d", f.format, len(onReqs), len(offReqs))
		}
		for i := range onReqs {
			a, _ := json.Marshal(onReqs[i])
			b, _ := json.Marshal(offReqs[i])
			if !bytes.Equal(a, b) {
				t.Fatalf("%s: neutral request %d differs", f.format, i)
			}
			got := ncePairing(t, "telemetry", onReqs[i].Messages)
			want := ncePairing(t, "baseline", offReqs[i].Messages)
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("%s: pairing %d differs: %+v vs %+v", f.format, i, got, want)
			}
		}
		sink.mu.Lock()
		recs := append([]llm.CallTelemetry(nil), sink.recs...)
		sink.mu.Unlock()
		if len(recs) != len(nceScript) {
			t.Fatalf("%s: records = %d, want %d", f.format, len(recs), len(nceScript))
		}
		for i, r := range recs {
			if r.Format != f.format || !r.Stream || r.Outcome != llm.CallOK || r.Attempts != 1 || r.Usage != on.TurnUsage[i] {
				t.Errorf("%s: record %d = %+v, turn usage %+v", f.format, i, r, on.TurnUsage[i])
			}
		}
	}
}
