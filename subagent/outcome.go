package subagent

import (
	"context"
	"errors"
	"fmt"
	"time"
	"unicode/utf8"

	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/transcript"
)

// Status is the parent-facing classification of how a child run ended. It is
// derived from the child's harness.TerminalReason and error, folding the
// reasons a parent typically branches on into a small set. New values may be
// added in later releases (for example for work that was never started), so a
// caller should treat any Status other than StatusCompleted as not completed.
type Status string

const (
	// StatusCompleted: the child's model ended its turn with no error. It is
	// the only status that means the task finished normally.
	StatusCompleted Status = "completed"
	// StatusMaxTurns: the child hit its turn budget (Definition.MaxTurns).
	StatusMaxTurns Status = "max_turns"
	// StatusTimeout: the child hit a wall-clock limit, either a run budget
	// (harness.ReasonTimeout) or a deadline on the caller's context.
	StatusTimeout Status = "timeout"
	// StatusCanceled: the caller's context was canceled while the child ran.
	StatusCanceled Status = "canceled"
	// StatusStopped: a hook stopped the child before it completed.
	StatusStopped Status = "stopped"
	// StatusSkipped: the child was never started, because a shared Budget
	// refused it (Err wraps ErrBudgetExhausted) or because the context was
	// already done when it was due to start (Err wraps ctx.Err()).
	// It made no model call and used no tokens.
	StatusSkipped Status = "skipped"
	// StatusFailed: any other ending, such as a provider error, an exhausted
	// context window or an unknown agent type. Err carries the cause.
	StatusFailed Status = "failed"
)

// MaxOutcomeTextBytes bounds Outcome.Text. A longer final answer is cut on a
// UTF-8 boundary and Outcome.TextTruncated is set. The bound does not apply to
// Run or the Agent tool, which return the child's final text unchanged.
const MaxOutcomeTextBytes = 64 * 1024

// Outcome is the structured result of one child run. It carries what a parent
// needs to tell a completed task from a budget stop, a timeout, a cancellation
// or a failure, and to attribute the child's token usage, without exposing the
// child's transcript.
type Outcome struct {
	// ID uniquely identifies this run. When Config.Transcript is set it is also
	// the agent id of the run's sidechain transcript, so the two correlate.
	ID        string
	AgentType string
	Status    Status
	// Reason is the child loop's own terminal reason. It is empty when the run
	// never reached the loop (for example an unknown agent type).
	Reason harness.TerminalReason
	// Err is the run's error, if any. It is nil for a budget stop (max turns or
	// a run budget), so check Status, not Err, to know whether the task completed.
	Err error
	// Usage is the child's own token usage. The harness never adds it to the
	// parent loop's usage, so parent usage plus child usage is not double counted.
	Usage llm.Usage
	// Turns is the child loop's turn count (harness.Terminal.Turns).
	Turns int
	// Text is the child's final answer, at most MaxOutcomeTextBytes long; it is
	// empty when the run stopped before a final answer (for example at a budget).
	Text          string
	TextTruncated bool
	// Duration is the wall-clock time the run took.
	Duration time.Duration
}

// Completed reports whether the run finished normally.
func (o Outcome) Completed() bool { return o.Status == StatusCompleted }

// classify maps a child's terminal reason and error to a Status. A context
// error wins over the reason, since the loop can report a cancellation seen
// during a model call as a model error.
func classify(reason harness.TerminalReason, err error) Status {
	switch {
	case errors.Is(err, context.DeadlineExceeded):
		return StatusTimeout
	case errors.Is(err, context.Canceled):
		return StatusCanceled
	}
	switch reason {
	case harness.ReasonCompleted:
		if err == nil {
			return StatusCompleted
		}
	case harness.ReasonMaxTurns:
		return StatusMaxTurns
	case harness.ReasonTimeout:
		return StatusTimeout
	case harness.ReasonAbortedStreaming, harness.ReasonAbortedTools:
		return StatusCanceled
	case harness.ReasonHookStopped, harness.ReasonStopHookPrevented:
		return StatusStopped
	}
	return StatusFailed
}

// boundText cuts s to at most max bytes on a UTF-8 boundary.
func boundText(s string, max int) (string, bool) {
	if len(s) <= max {
		return s, false
	}
	cut := max
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut], true
}

// RunOutcome executes the named agent from cfg.Agents to completion and returns
// its structured Outcome: Run with the terminal reason, usage, turns and a
// unique run id kept. A failure is reported in Outcome.Err and Outcome.Status.
func RunOutcome(ctx context.Context, cfg Config, agentType, prompt, workDir string) Outcome {
	def, ok := cfg.Agents[agentType]
	if !ok {
		return Outcome{
			ID:        transcript.NewAgentID(),
			AgentType: agentType,
			Status:    StatusFailed,
			Err:       fmt.Errorf("subagent: unknown agent_type %q", agentType),
		}
	}
	o, _ := run(ctx, cfg, def, agentType, prompt, workDir)
	return o
}
