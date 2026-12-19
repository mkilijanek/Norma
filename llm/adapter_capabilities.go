package llm

// Capabilities of the built-in adapters (NCE-005). Each value follows from the
// adapter code and the wire format's published response schema, never from
// the base URL or the model name:
//
//   - Checkpoints / CheckpointFork: no. No built-in adapter implements
//     Checkpointer.
//   - ContextTokens: no. No built-in adapter sets Usage.ContextTokens.
//   - CacheBreakpoints: yes for anthropic (cache_control on system blocks
//     only); no for the OpenAI formats, which ignore the hints.
//   - CacheReadTokens: yes where the format's usage object defines the
//     counter as a field and the adapter parses it: anthropic
//     (cache_read_input_tokens) and openai-responses
//     (input_tokens_details.cached_tokens). unknown for openai Chat
//     Completions, whose usage object makes prompt_tokens_details optional,
//     so a 0 may mean "not reported".
//   - CacheWriteTokens: yes for anthropic (cache_creation_input_tokens); no
//     for the OpenAI formats, which define no cache-write counter (always 0).
//
// A compatible server or emulation may still omit a field its format
// defines; per call, CallTelemetry.CacheReadReported / CacheWriteReported
// tell a real zero from a missing key. A wrapper that changes this behaviour
// must report its own Capabilities.

// Capabilities implements CapabilityReporter.
func (p *anthropicProvider) Capabilities() Capabilities {
	return Capabilities{
		Checkpoints:      CapabilityNo,
		CheckpointFork:   CapabilityNo,
		CacheBreakpoints: CapabilityYes,
		CacheReadTokens:  CapabilityYes,
		CacheWriteTokens: CapabilityYes,
		ContextTokens:    CapabilityNo,
	}
}

// Capabilities implements CapabilityReporter.
func (p *openaiProvider) Capabilities() Capabilities {
	return Capabilities{
		Checkpoints:      CapabilityNo,
		CheckpointFork:   CapabilityNo,
		CacheBreakpoints: CapabilityNo,
		CacheReadTokens:  CapabilityUnknown,
		CacheWriteTokens: CapabilityNo,
		ContextTokens:    CapabilityNo,
	}
}

// Capabilities implements CapabilityReporter.
func (p *openaiResponsesProvider) Capabilities() Capabilities {
	return Capabilities{
		Checkpoints:      CapabilityNo,
		CheckpointFork:   CapabilityNo,
		CacheBreakpoints: CapabilityNo,
		CacheReadTokens:  CapabilityYes,
		CacheWriteTokens: CapabilityNo,
		ContextTokens:    CapabilityNo,
	}
}
