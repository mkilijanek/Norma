package eval

import (
	"context"
	"errors"

	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/llm"
)

// QueryAgent adapts harness.Query to an AgentFunc. build returns the loop input
// for one trial; it is called once per trial, so a ScriptedProvider created
// inside it starts fresh. When the returned input has no Messages, the task
// input becomes the single user message; when WorkingDir is empty, it is set to
// the fixture directory.
func QueryAgent(build func(fx *Fixture) (harness.QueryInput, harness.QueryDeps, error)) AgentFunc {
	return func(ctx context.Context, fx *Fixture, input string) (*harness.Terminal, error) {
		in, deps, err := build(fx)
		if err != nil {
			return nil, err
		}
		if len(in.Messages) == 0 {
			in.Messages = []llm.Message{llm.UserText(input)}
		}
		if in.WorkingDir == "" {
			in.WorkingDir = fx.Dir
		}
		return Drain(ctx, in, deps)
	}
}

// Drain runs harness.Query to completion and returns its terminal state. An
// error from the event stream, or a stream that ends without a terminal event,
// is returned as an error rather than dropped.
func Drain(ctx context.Context, in harness.QueryInput, deps harness.QueryDeps) (*harness.Terminal, error) {
	var term *harness.Terminal
	for ev, err := range harness.Query(ctx, in, deps) {
		if err != nil {
			return term, err
		}
		if ev.Kind == harness.KindResult {
			term = ev.Terminal
		}
	}
	if term == nil {
		return nil, errors.New("eval: query ended without a terminal event")
	}
	return term, nil
}
