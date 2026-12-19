package repair

import (
	"context"
	"fmt"
	"strings"

	"github.com/mkilijanek/Norma/eval"
	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/taskledger"
)

// QueryGenerator adapts harness.Query to a Generator. build returns the loop
// input for one attempt; it is called once per attempt, so a provider or
// conversation created inside it starts fresh, and the host decides how the
// attempt's feedback enters the prompt (for example with FeedbackText). The
// query runs to completion through eval.Drain; nothing is retried.
func QueryGenerator(build func(a Attempt) (harness.QueryInput, harness.QueryDeps, error)) Generator {
	return func(ctx context.Context, a Attempt) (*harness.Terminal, error) {
		in, deps, err := build(a)
		if err != nil {
			return nil, err
		}
		return eval.Drain(ctx, in, deps)
	}
}

// FromAssertions builds a Verdict from eval assertions (eval.FileEquals,
// eval.ToolNotUsed, eval.Check, ...). It passes only when there is at least
// one assertion and all of them pass; the evidence is then one
// "assert:<name>" reference per assertion, the last replaced by
// "assert:+N more" beyond taskledger.MaxEvidence. On a rejection the feedback lists
// each failed assertion with its detail, one per line. Assertion names and
// details are written by the host, so keep hidden expected values out of them
// when the generator must not see them.
func FromAssertions(as []eval.Assertion) Verdict {
	if len(as) == 0 {
		return Verdict{Feedback: "no checks were made"}
	}
	var (
		evidence []string
		failed   strings.Builder
	)
	for _, a := range as {
		if a.Passed {
			evidence = append(evidence, clip(oneLine("assert:"+a.Name), taskledger.MaxEvidenceBytes))
			continue
		}
		failed.WriteString("- ")
		failed.WriteString(oneLine(a.Name))
		if a.Detail != "" {
			failed.WriteString(": ")
			failed.WriteString(oneLine(a.Detail))
		}
		failed.WriteByte('\n')
	}
	if failed.Len() > 0 {
		return Verdict{Feedback: "failed checks:\n" + strings.TrimSuffix(failed.String(), "\n")}
	}
	if n := len(evidence); n > taskledger.MaxEvidence {
		keep := taskledger.MaxEvidence - 1
		evidence = append(evidence[:keep], fmt.Sprintf("assert:+%d more", n-keep))
	}
	return Verdict{Passed: true, Evidence: evidence}
}

// oneLine replaces control characters with spaces so a name or detail fits a
// single line (and a single taskledger evidence reference).
func oneLine(s string) string {
	return strings.Map(func(r rune) rune {
		if r < 0x20 || r == 0x7f || (r >= 0x80 && r < 0xa0) {
			return ' '
		}
		return r
	}, s)
}
