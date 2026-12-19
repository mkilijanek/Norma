package eval

import (
	"context"
	"errors"
	"iter"
	"sync"

	"github.com/mkilijanek/Norma/llm"
)

// ErrScriptExhausted is returned when a ScriptedProvider is asked for more
// turns than its script holds. Through the loop it ends the run with
// harness.ReasonModelError, which the Runner reports as an infrastructure error.
var ErrScriptExhausted = errors.New("eval: scripted provider has no more turns")

// ScriptedProvider is an llm.Provider that replays a fixed sequence of model
// turns, one per request, with no network access. Build a new one per trial:
// it counts the turns it has served. It is safe for concurrent use.
type ScriptedProvider struct {
	mu    sync.Mutex
	turns [][]llm.StreamEvent
	calls int
}

// NewScriptedProvider returns a provider that serves turns in order. Use
// TextTurn and ToolTurn to build them, and WithUsage to attach token usage.
func NewScriptedProvider(turns ...[]llm.StreamEvent) *ScriptedProvider {
	return &ScriptedProvider{turns: turns}
}

// Calls reports how many requests the provider has received, including any
// that failed with ErrScriptExhausted.
func (p *ScriptedProvider) Calls() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.calls
}

func (p *ScriptedProvider) next() ([]llm.StreamEvent, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	i := p.calls
	p.calls++
	if i >= len(p.turns) {
		return nil, ErrScriptExhausted
	}
	return p.turns[i], nil
}

// Stream implements llm.Provider.
func (p *ScriptedProvider) Stream(ctx context.Context, _ llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	evs, err := p.next()
	return func(yield func(llm.StreamEvent, error) bool) {
		if err == nil {
			err = ctx.Err()
		}
		if err != nil {
			yield(llm.StreamEvent{}, err)
			return
		}
		for _, ev := range evs {
			if !yield(ev, nil) {
				return
			}
		}
	}
}

// Complete implements llm.Provider by assembling the next scripted turn.
func (p *ScriptedProvider) Complete(ctx context.Context, _ llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	evs, err := p.next()
	if err == nil {
		err = ctx.Err()
	}
	if err != nil {
		return llm.Message{}, "", llm.Usage{}, err
	}
	acc := llm.NewAccumulator()
	for _, ev := range evs {
		acc.Add(ev)
	}
	return acc.Message(), acc.StopReason, acc.Usage, nil
}

// TextTurn is a model turn that answers with text and ends the turn.
func TextTurn(text string) []llm.StreamEvent {
	return []llm.StreamEvent{
		{Type: llm.SETextDelta, Text: text},
		{Type: llm.SEMessageDelta, StopReason: "end_turn"},
		{Type: llm.SEMessageStop},
	}
}

// ToolTurn is a model turn that calls one tool with the raw input JSON. input
// is passed through unchanged, so a malformed-input case can send invalid JSON.
func ToolTurn(id, name, input string) []llm.StreamEvent {
	return []llm.StreamEvent{
		{Type: llm.SEToolUseStart, ToolID: id, ToolName: name},
		{Type: llm.SEToolInputJSON, Text: input},
		{Type: llm.SEMessageDelta, StopReason: "tool_use"},
		{Type: llm.SEMessageStop},
	}
}

// WithUsage returns a copy of turn whose message_delta events carry u, so the
// loop's cumulative usage (and TrialResult.Usage) is deterministic.
func WithUsage(turn []llm.StreamEvent, u llm.Usage) []llm.StreamEvent {
	out := append([]llm.StreamEvent(nil), turn...)
	for i := range out {
		if out[i].Type == llm.SEMessageDelta {
			out[i].Usage = u
		}
	}
	return out
}
