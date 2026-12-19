// Package eval is a deterministic, offline evaluation harness for agents built
// on Norma. A Task names an input, a Setup that seeds a fixture, the agent run,
// and a Grader that checks the fixture's resulting state (not the agent's final
// prose). A Runner executes each task for a number of trials, each in a fresh
// fixture directory that is removed afterwards, and returns a versioned Report.
//
// Trial status separates three outcomes:
//
//   - pass: the grader made at least one assertion and every assertion passed.
//   - fail: the grader ran and at least one assertion failed. This is the
//     agent's failure.
//   - error: the trial could not be graded, or its environment broke: setup
//     failed, the agent returned an error, the loop ended with Terminal.Err set
//     (model error, cancellation, prompt too long), the grader returned an error
//     or made no assertions, a panic, or cleanup failed. This is an
//     infrastructure failure, reported with the phase it happened in.
//
// A grader that asserts nothing is an error, never a pass, so a model's claim of
// success cannot pass a task whose grader forgot to check the outcome.
//
// Extension points: Task.Setup seeds the fixture; Task.Agent or Runner.Agent
// runs the system under test (QueryAgent adapts harness.Query; any function that
// returns a *harness.Terminal works, including one wrapping agentcore); Task.Grade
// returns assertions (see FileEquals, FileAbsent, ToolUsed, ToolNotUsed, Check);
// Fixture.Cleanup registers extra teardown; Runner.OnTrial observes per-trial
// results as they finish. ScriptedProvider replays fixed model turns so the
// whole harness runs without network access or API keys.
//
// The JSON form of Report is versioned by FormatVersion. Fields are only added
// within a version; a removed or renamed field bumps it.
package eval

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/llm"
)

// FormatVersion is the version of the Report JSON format.
const FormatVersion = 1

// Status is the outcome of one trial.
type Status string

const (
	StatusPass  Status = "pass"  // every assertion passed
	StatusFail  Status = "fail"  // graded, at least one assertion failed
	StatusError Status = "error" // infrastructure error: the trial could not be graded cleanly
)

// Phase names the trial step an error came from.
type Phase string

const (
	PhaseFixture Phase = "fixture" // creating the fixture directory
	PhaseSetup   Phase = "setup"   // Task.Setup
	PhaseAgent   Phase = "agent"   // the agent run, including Terminal.Err
	PhaseGrade   Phase = "grade"   // Task.Grade
	PhaseCleanup Phase = "cleanup" // Fixture.Cleanup functions and fixture removal
)

// Fixture is the per-trial environment. Dir is a fresh, empty directory created
// for this trial only; it and everything in it are removed when the trial ends.
type Fixture struct {
	Dir   string // fresh per-trial working directory
	Task  string // task name
	Trial int    // 1-based trial number within the task

	cleanups []func() error
}

// Path joins rel onto the fixture directory.
func (f *Fixture) Path(rel string) string { return filepath.Join(f.Dir, rel) }

// Cleanup registers fn to run when the trial ends, after grading and before the
// fixture directory is removed. Functions run in reverse registration order; an
// error is recorded on the trial as a PhaseCleanup error.
func (f *Fixture) Cleanup(fn func() error) { f.cleanups = append(f.cleanups, fn) }

// AgentFunc runs the system under test once against a fixture. It returns the
// loop's terminal state; a non-nil error is an infrastructure error. Build any
// stateful dependency (such as a ScriptedProvider) inside the function so each
// trial starts fresh.
type AgentFunc func(ctx context.Context, fx *Fixture, input string) (*harness.Terminal, error)

// GradeFunc inspects the fixture (and, where the task is about tool choice, the
// terminal's messages) and returns assertions. A non-nil error is an
// infrastructure error; returning no assertions is also an error.
type GradeFunc func(ctx context.Context, fx *Fixture, term *harness.Terminal) ([]Assertion, error)

// Task is one evaluation case.
type Task struct {
	Name  string                                       // unique within a Run
	Input string                                       // user prompt passed to the agent
	Setup func(ctx context.Context, fx *Fixture) error // optional: seeds the fixture
	Agent AgentFunc                                    // optional: overrides Runner.Agent for this task
	Grade GradeFunc                                    // required
}

// Assertion is one graded check.
type Assertion struct {
	Name   string `json:"name"`
	Passed bool   `json:"passed"`
	Detail string `json:"detail,omitempty"`
}

// TrialError is an infrastructure error with the phase it happened in.
type TrialError struct {
	Phase   Phase      `json:"phase"`
	Class   ErrorClass `json:"class,omitempty"` // infrastructure cause (timeout, oom, setup, ...)
	Message string     `json:"message"`
}

// TrialResult is the outcome of one trial.
type TrialResult struct {
	Task             string                 `json:"task"`
	Trial            int                    `json:"trial"`
	Status           Status                 `json:"status"`
	TerminalReason   harness.TerminalReason `json:"terminal_reason,omitempty"`
	Turns            int                    `json:"turns"`
	Score            float64                `json:"score"` // AssertionsPassed / AssertionsTotal, 0 when none
	AssertionsPassed int                    `json:"assertions_passed"`
	AssertionsTotal  int                    `json:"assertions_total"`
	Assertions       []Assertion            `json:"assertions"`
	Usage            *llm.Usage             `json:"usage,omitempty"` // nil when the agent produced no terminal state
	ElapsedMS        int64                  `json:"elapsed_ms"`
	Errors           []TrialError           `json:"errors,omitempty"`
}

// TaskReport aggregates the trials of one task.
type TaskReport struct {
	Task    string        `json:"task"`
	Trials  int           `json:"trials"`
	Passed  int           `json:"passed"`
	Failed  int           `json:"failed"`
	Errored int           `json:"errored"`
	Results []TrialResult `json:"results"`
}

// Report is the result of a Runner.Run, in task order then trial order.
type Report struct {
	FormatVersion int          `json:"format_version"`
	Manifest      *Manifest    `json:"manifest,omitempty"` // set when Runner.Manifest is
	Trials        int          `json:"trials"`
	Passed        int          `json:"passed"`
	Failed        int          `json:"failed"`
	Errored       int          `json:"errored"`
	Tasks         []TaskReport `json:"tasks"`
}

// Runner executes tasks. Trials run sequentially, in order.
type Runner struct {
	// Agent runs tasks that do not set Task.Agent.
	Agent AgentFunc
	// Trials is the number of trials per task (<= 0 means 1).
	Trials int
	// TrialTimeout bounds setup, agent and grading of one trial (0 = none).
	TrialTimeout time.Duration
	// FixtureRoot is the parent of per-trial fixture directories ("" = os.TempDir()).
	FixtureRoot string
	// Now is the clock used for ElapsedMS (nil = time.Now).
	Now func() time.Time
	// OnTrial, when set, is called with each trial's result as it finishes.
	OnTrial func(TrialResult)
	// Manifest, when set, is copied (normalized and redacted, with Trials and
	// TrialTimeoutMS filled from this Runner) into Report.Manifest.
	Manifest *Manifest
}

// Run executes every task for r.Trials trials. It returns an error without
// running anything when the tasks are invalid (empty or duplicate name, no
// grader, no agent). If ctx is canceled, Run stops before the next trial and
// returns the partial report together with ctx.Err(). Trial failures and
// infrastructure errors are reported in the Report, not as Run's error.
func (r *Runner) Run(ctx context.Context, tasks ...Task) (*Report, error) {
	if len(tasks) == 0 {
		return nil, errors.New("eval: no tasks")
	}
	seen := make(map[string]bool, len(tasks))
	for i, t := range tasks {
		switch {
		case t.Name == "":
			return nil, fmt.Errorf("eval: task %d has no name", i)
		case seen[t.Name]:
			return nil, fmt.Errorf("eval: duplicate task name %q", t.Name)
		case t.Grade == nil:
			return nil, fmt.Errorf("eval: task %q has no grader", t.Name)
		case t.Agent == nil && r.Agent == nil:
			return nil, fmt.Errorf("eval: task %q has no agent and Runner.Agent is nil", t.Name)
		}
		seen[t.Name] = true
	}
	trials := r.Trials
	if trials <= 0 {
		trials = 1
	}
	rep := &Report{FormatVersion: FormatVersion}
	if r.Manifest != nil {
		rep.Manifest = r.Manifest.normalized()
		rep.Manifest.Trials = trials
		rep.Manifest.TrialTimeoutMS = r.TrialTimeout.Milliseconds()
	}
	for _, t := range tasks {
		tr := TaskReport{Task: t.Name, Results: []TrialResult{}}
		for n := 1; n <= trials; n++ {
			if err := ctx.Err(); err != nil {
				rep.add(tr)
				return rep, err
			}
			res := r.trial(ctx, t, n)
			tr.add(res)
			if r.OnTrial != nil {
				r.OnTrial(res)
			}
		}
		rep.add(tr)
	}
	return rep, nil
}

func (tr *TaskReport) add(res TrialResult) {
	tr.Results = append(tr.Results, res)
	tr.Trials++
	switch res.Status {
	case StatusPass:
		tr.Passed++
	case StatusFail:
		tr.Failed++
	default:
		tr.Errored++
	}
}

func (rep *Report) add(tr TaskReport) {
	if tr.Trials == 0 {
		return
	}
	rep.Tasks = append(rep.Tasks, tr)
	rep.Trials += tr.Trials
	rep.Passed += tr.Passed
	rep.Failed += tr.Failed
	rep.Errored += tr.Errored
}

func (r *Runner) now() time.Time {
	if r.Now != nil {
		return r.Now()
	}
	return time.Now()
}

// trial runs one trial of t in a fresh fixture and always removes the fixture.
func (r *Runner) trial(ctx context.Context, t Task, n int) TrialResult {
	start := r.now()
	res := TrialResult{Task: t.Name, Trial: n, Assertions: []Assertion{}}
	fail := func(p Phase, err error) {
		res.Errors = append(res.Errors, TrialError{Phase: p, Class: classify(p, err), Message: err.Error()})
	}

	if r.FixtureRoot != "" {
		if err := os.MkdirAll(r.FixtureRoot, 0o755); err != nil {
			fail(PhaseFixture, err)
		}
	}
	var fx *Fixture
	if res.Errors == nil {
		dir, err := os.MkdirTemp(r.FixtureRoot, "norma-eval-*")
		if err != nil {
			fail(PhaseFixture, err)
		} else {
			fx = &Fixture{Dir: dir, Task: t.Name, Trial: n}
		}
	}

	if fx != nil {
		tctx, cancel := ctx, context.CancelFunc(func() {})
		if r.TrialTimeout > 0 {
			tctx, cancel = context.WithTimeout(ctx, r.TrialTimeout)
		}
		r.runAndGrade(tctx, t, fx, &res, fail)
		cancel()
		for i := len(fx.cleanups) - 1; i >= 0; i-- {
			if err := protect("cleanup", fx.cleanups[i]); err != nil {
				fail(PhaseCleanup, err)
			}
		}
		if err := os.RemoveAll(fx.Dir); err != nil {
			fail(PhaseCleanup, err)
		}
	}

	for _, a := range res.Assertions {
		res.AssertionsTotal++
		if a.Passed {
			res.AssertionsPassed++
		}
	}
	if res.AssertionsTotal > 0 {
		res.Score = float64(res.AssertionsPassed) / float64(res.AssertionsTotal)
	}
	switch {
	case len(res.Errors) > 0:
		res.Status = StatusError
	case res.AssertionsPassed == res.AssertionsTotal:
		res.Status = StatusPass
	default:
		res.Status = StatusFail
	}
	res.ElapsedMS = r.now().Sub(start).Milliseconds()
	return res
}

// runAndGrade runs setup, the agent and the grader, stopping at the first
// phase that errors so a broken trial is never graded.
func (r *Runner) runAndGrade(ctx context.Context, t Task, fx *Fixture, res *TrialResult, fail func(Phase, error)) {
	if t.Setup != nil {
		if err := protect("setup", func() error { return t.Setup(ctx, fx) }); err != nil {
			fail(PhaseSetup, err)
			return
		}
	}
	agent := t.Agent
	if agent == nil {
		agent = r.Agent
	}
	var term *harness.Terminal
	err := protect("agent", func() error {
		var err error
		term, err = agent(ctx, fx, t.Input)
		return err
	})
	if err == nil && term == nil {
		err = errors.New("agent returned no terminal state")
	}
	if term != nil {
		res.TerminalReason = term.Reason
		res.Turns = term.Turns
		u := term.Usage
		res.Usage = &u
		if err == nil && term.Err != nil {
			err = fmt.Errorf("loop ended with %s: %w", term.Reason, term.Err)
		}
	}
	if err != nil {
		fail(PhaseAgent, err)
		return
	}
	err = protect("grader", func() error {
		as, err := t.Grade(ctx, fx, term)
		res.Assertions = append(res.Assertions, as...)
		return err
	})
	if err != nil {
		fail(PhaseGrade, err)
		return
	}
	if len(res.Assertions) == 0 {
		fail(PhaseGrade, errors.New("grader made no assertions"))
	}
}

// protect calls fn, converting a panic into an error.
func protect(what string, fn func() error) (err error) {
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("%s panicked: %v", what, p)
		}
	}()
	return fn()
}
