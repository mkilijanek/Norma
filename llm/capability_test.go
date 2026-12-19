package llm

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
	"testing"
)

type plainProvider struct{}

func (plainProvider) Stream(context.Context, CompletionRequest) iter.Seq2[StreamEvent, error] {
	return func(func(StreamEvent, error) bool) {}
}
func (plainProvider) Complete(context.Context, CompletionRequest) (Message, string, Usage, error) {
	return Message{}, "", Usage{}, nil
}

type reportingProvider struct {
	plainProvider
	caps Capabilities
	id   ModelIdentity
}

func (p reportingProvider) Capabilities() Capabilities   { return p.caps }
func (p reportingProvider) ModelIdentity() ModelIdentity { return p.id }

// A provider that reports nothing is unknown everywhere; nothing is guessed.
// The built-in adapters report their capabilities (NCE-005, see
// TestBuiltinCapabilityMatrix) but still report no identity and implement no
// Checkpointer.
func TestCapabilitiesUnknownByDefault(t *testing.T) {
	for _, p := range []Provider{nil, plainProvider{}} {
		if got := CapabilitiesOf(p); got != (Capabilities{}) {
			t.Fatalf("%T: capabilities = %+v, want all unknown", p, got)
		}
	}
	for _, p := range []Provider{nil, plainProvider{}, mustProvider(t, FormatAnthropic), mustProvider(t, FormatOpenAI), mustProvider(t, FormatOpenAIResponses)} {
		if got := IdentityOf(p); got != (ModelIdentity{}) || got.Complete() || got.Key() != "" {
			t.Fatalf("%T: identity = %+v, want unknown", p, got)
		}
		if _, ok := CheckpointerOf(p); ok {
			t.Fatalf("%T: built-in adapter unexpectedly implements Checkpointer", p)
		}
	}
	if CapabilityUnknown.String() != "unknown" || Capability(0) != CapabilityUnknown {
		t.Fatal("zero Capability must be unknown")
	}
}

func mustProvider(t *testing.T, f Format) Provider {
	t.Helper()
	p, err := NewProvider(Config{Format: f, APIKey: "k", BaseURL: "http://127.0.0.1:1"})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestCapabilitiesReportedVerbatim(t *testing.T) {
	want := Capabilities{Checkpoints: CapabilityYes, CacheBreakpoints: CapabilityNo, ContextTokens: CapabilityYes}
	id := ModelIdentity{Adapter: "fake", Model: "m", Tokenizer: "t", Template: "c"}
	p := reportingProvider{caps: want, id: id}
	if got := CapabilitiesOf(p); got != want {
		t.Fatalf("got %+v", got)
	}
	if got := IdentityOf(p); got != id || !got.Complete() {
		t.Fatalf("identity %+v", got)
	}
}

func TestCapabilityText(t *testing.T) {
	b, err := json.Marshal(Capabilities{Checkpoints: CapabilityYes, CheckpointFork: CapabilityNo})
	if err != nil {
		t.Fatal(err)
	}
	const want = `{"checkpoints":"yes","checkpoint_fork":"no","cache_breakpoints":"unknown","cache_read_tokens":"unknown","cache_write_tokens":"unknown","context_tokens":"unknown"}`
	if string(b) != want {
		t.Fatalf("got %s", b)
	}
	var back Capabilities
	if err := json.Unmarshal(b, &back); err != nil || back.Checkpoints != CapabilityYes || back.CheckpointFork != CapabilityNo {
		t.Fatalf("round trip %+v %v", back, err)
	}
	var c Capability
	if err := c.UnmarshalText([]byte("maybe")); err == nil {
		t.Fatal("invalid capability accepted")
	}
}

func TestModelIdentity(t *testing.T) {
	full := ModelIdentity{Adapter: "a", Model: "m", Revision: "r", Tokenizer: "t", Template: "c"}
	if !full.Complete() {
		t.Fatal("full identity incomplete")
	}
	for name, id := range map[string]ModelIdentity{
		"adapter":   {Model: "m", Tokenizer: "t", Template: "c"},
		"model":     {Adapter: "a", Tokenizer: "t", Template: "c"},
		"tokenizer": {Adapter: "a", Model: "m", Template: "c"},
		"template":  {Adapter: "a", Model: "m", Tokenizer: "t"},
	} {
		if id.Complete() {
			t.Fatalf("missing %s still complete", name)
		}
	}
	other := full
	other.Template = "c2"
	if full.Key() == other.Key() || full.Key() != (ModelIdentity{Adapter: "a", Model: "m", Revision: "r", Tokenizer: "t", Template: "c"}).Key() {
		t.Fatal("Key not exact")
	}
}

func TestCheckpointValidFor(t *testing.T) {
	id := ModelIdentity{Adapter: "a", Model: "m", Tokenizer: "t", Template: "c"}
	cp := Checkpoint{ID: "1", Identity: id, Prefix: "p", Messages: 2}
	if err := cp.ValidFor(id, "p"); err != nil {
		t.Fatal(err)
	}
	newModel := id
	newModel.Model = "m2"
	for name, tc := range map[string]struct {
		cp     Checkpoint
		id     ModelIdentity
		prefix string
	}{
		"empty id":        {Checkpoint{Identity: id, Prefix: "p"}, id, "p"},
		"unknown current": {cp, ModelIdentity{}, "p"},
		"unknown stored":  {Checkpoint{ID: "1", Prefix: "p"}, ModelIdentity{}, "p"},
		"model changed":   {cp, newModel, "p"},
		"prefix changed":  {cp, id, "q"},
		"empty prefix":    {Checkpoint{ID: "1", Identity: id}, id, ""},
	} {
		if err := tc.cp.ValidFor(tc.id, tc.prefix); !errors.Is(err, ErrCheckpointStale) {
			t.Fatalf("%s: err = %v, want stale", name, err)
		}
	}
}

func TestCheckpointContext(t *testing.T) {
	if _, ok := CheckpointFromContext(context.Background()); ok {
		t.Fatal("checkpoint in empty context")
	}
	cp := Checkpoint{ID: "x", Prefix: "p"}
	got, ok := CheckpointFromContext(WithCheckpoint(context.Background(), cp))
	if !ok || got != cp {
		t.Fatalf("got %+v %v", got, ok)
	}
}
