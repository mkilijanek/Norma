package llm

import (
	"encoding/json"
	"fmt"
)

// Capability is a tri-state answer to "does this provider instance do X?"
// (NCE-003, docs/adr/0001-context-engine-contract.md section 3). The zero
// value is CapabilityUnknown: a capability is never inferred from a base URL,
// a model name or the mere presence of a method. It is CapabilityYes only
// when the provider itself reports that its wire protocol exposes the feature
// and that it parses it.
type Capability uint8

const (
	// CapabilityUnknown means the provider did not say. Callers must treat it
	// like CapabilityNo for behaviour and keep it distinct in telemetry.
	CapabilityUnknown Capability = iota
	// CapabilityNo means the provider reports that it does not support it.
	CapabilityNo
	// CapabilityYes means the provider reports that it supports it.
	CapabilityYes
)

// String returns "unknown", "no" or "yes".
func (c Capability) String() string {
	switch c {
	case CapabilityNo:
		return "no"
	case CapabilityYes:
		return "yes"
	default:
		return "unknown"
	}
}

// MarshalText encodes the capability as its String form.
func (c Capability) MarshalText() ([]byte, error) { return []byte(c.String()), nil }

// UnmarshalText decodes "unknown", "no" or "yes" (and "" as unknown).
func (c *Capability) UnmarshalText(b []byte) error {
	switch string(b) {
	case "", "unknown":
		*c = CapabilityUnknown
	case "no":
		*c = CapabilityNo
	case "yes":
		*c = CapabilityYes
	default:
		return fmt.Errorf("llm: invalid capability %q (use yes, no or unknown)", b)
	}
	return nil
}

// Capabilities is what one provider instance reports about itself. Every
// field defaults to CapabilityUnknown. It describes the provider, never a
// single request, and never changes the request a caller builds.
type Capabilities struct {
	// Checkpoints: the provider implements Checkpointer and its create,
	// restore and release operations work for this instance.
	Checkpoints Capability `json:"checkpoints"`
	// CheckpointFork: ForkCheckpoint works (requires Checkpoints).
	CheckpointFork Capability `json:"checkpoint_fork"`
	// CacheBreakpoints: the provider acts on CompletionRequest.DynamicBoundary
	// and CacheBreakpoints (prompt-cache hints). A provider that ignores them
	// still receives them unchanged.
	CacheBreakpoints Capability `json:"cache_breakpoints"`
	// CacheReadTokens / CacheWriteTokens: Usage.CacheReadTokens and
	// Usage.CacheWriteTokens carry provider-reported counters (not estimates).
	CacheReadTokens  Capability `json:"cache_read_tokens"`
	CacheWriteTokens Capability `json:"cache_write_tokens"`
	// ContextTokens: Usage.ContextTokens is set with the physical footprint of
	// the latest response.
	ContextTokens Capability `json:"context_tokens"`
}

// CapabilityReporter is an optional interface a Provider may implement to
// report its Capabilities. llm.Provider itself is unchanged; callers discover
// this by type assertion (see CapabilitiesOf).
type CapabilityReporter interface {
	Capabilities() Capabilities
}

// CapabilitiesOf returns what p reports through CapabilityReporter, verbatim,
// or the zero Capabilities (everything unknown) when p does not implement it
// or is nil. Nothing is guessed: implementing Checkpointer without reporting
// it leaves Checkpoints unknown.
func CapabilitiesOf(p Provider) Capabilities {
	if r, ok := p.(CapabilityReporter); ok {
		return r.Capabilities()
	}
	return Capabilities{}
}

// ModelIdentity names everything that decides how a request becomes tokens
// and is not part of CompletionRequest: the adapter or wire format, the model
// and its revision, the tokenizer and the chat template. Physical reuse of a
// prefix (a checkpoint, a cached prefix) is valid only under an identical,
// complete identity. An empty field means unknown, never "any".
type ModelIdentity struct {
	// Adapter is the adapter or wire format, e.g. "anthropic" or a host's own
	// backend name.
	Adapter string `json:"adapter,omitempty"`
	// Model is the model name as served.
	Model string `json:"model,omitempty"`
	// Revision pins the model weights (digest, version or file hash). Optional:
	// leave it empty only when Model already pins the weights.
	Revision string `json:"revision,omitempty"`
	// Tokenizer identifies the tokenizer (name plus version or digest).
	Tokenizer string `json:"tokenizer,omitempty"`
	// Template identifies the chat template that renders messages.
	Template string `json:"template,omitempty"`
}

// Complete reports whether the identity is known enough for exact reuse:
// Adapter, Model, Tokenizer and Template are all set.
func (id ModelIdentity) Complete() bool {
	return id.Adapter != "" && id.Model != "" && id.Tokenizer != "" && id.Template != ""
}

// Key returns a stable string for the identity, "" for the zero identity.
// Hosts can pass it as segment.Segmenter.Identity so that a model, tokenizer
// or template change invalidates every segment.
func (id ModelIdentity) Key() string {
	if id == (ModelIdentity{}) {
		return ""
	}
	b, _ := json.Marshal(id) // fixed field order; strings cannot fail
	return string(b)
}

// IdentityReporter is an optional interface a Provider may implement to
// report the ModelIdentity it currently serves.
type IdentityReporter interface {
	ModelIdentity() ModelIdentity
}

// IdentityOf returns p's reported identity, or the zero (unknown) identity
// when p does not implement IdentityReporter or is nil.
func IdentityOf(p Provider) ModelIdentity {
	if r, ok := p.(IdentityReporter); ok {
		return r.ModelIdentity()
	}
	return ModelIdentity{}
}
