package eval

import (
	"slices"
	"strings"
)

// Stats summarizes the observed samples of one measurement. Median and P95 use
// the nearest-rank method on the sorted samples (the median of an even count is
// the lower middle sample), so every reported value is an observed one. With
// no samples, Median and P95 are null: a missing measurement is never reported
// as zero.
type Stats struct {
	N      int    `json:"n"`
	Median *int64 `json:"median"`
	P95    *int64 `json:"p95"`
}

// NewStats summarizes samples the way Summarize does (nearest-rank median and
// p95 of observed values, null with no samples), for harnesses that collect
// their own measurements. samples is not modified.
func NewStats(samples []int64) Stats { return newStats(samples) }

func newStats(samples []int64) Stats {
	s := Stats{N: len(samples)}
	if s.N == 0 {
		return s
	}
	sorted := slices.Clone(samples)
	slices.Sort(sorted)
	med, p95 := sorted[rank(50, s.N)], sorted[rank(95, s.N)]
	s.Median, s.P95 = &med, &p95
	return s
}

// rank is the 0-based nearest-rank index of percentile p among n samples.
func rank(p, n int) int {
	r := (p*n + 99) / 100 // ceil(p/100 * n)
	return max(r, 1) - 1
}

// Summary is a deterministic aggregation of a Report. Trial counts separate
// agent failures (Failed: graded, an assertion failed) from infrastructure
// failures (Errored, broken down by ErrorClass in InfraErrors).
type Summary struct {
	FormatVersion int           `json:"format_version"`
	Manifest      *Manifest     `json:"manifest,omitempty"`
	Counts        Counts        `json:"counts"`
	Tasks         []TaskSummary `json:"tasks"`
}

// Counts are trial outcome counts with their measurement statistics.
//
// ElapsedMS covers every trial. Tokens (input+output tokens) covers only
// trials that reported usage: trials without a terminal state, and trials whose
// usage is all zero (the provider reported none), are skipped rather than
// counted as zero. TerminalReasons counts trials by the loop's terminal reason
// (trials with none are not counted). InfraErrors counts errored trials by the
// class of their first error.
type Counts struct {
	Trials          int                `json:"trials"`
	Passed          int                `json:"passed"`
	Failed          int                `json:"failed"`
	Errored         int                `json:"errored"`
	ElapsedMS       Stats              `json:"elapsed_ms"`
	Tokens          Stats              `json:"tokens"`
	TerminalReasons map[string]int     `json:"terminal_reasons"`
	InfraErrors     map[ErrorClass]int `json:"infra_errors"`
}

// TaskSummary is the Counts of one task.
type TaskSummary struct {
	Task string `json:"task"`
	Counts
}

// Summarize aggregates rep. The result depends only on rep (map keys are
// emitted sorted by encoding/json), so equal reports marshal to equal JSON.
func Summarize(rep *Report) Summary {
	s := Summary{FormatVersion: FormatVersion, Manifest: rep.Manifest, Tasks: []TaskSummary{}}
	var all []TrialResult
	for _, tr := range rep.Tasks {
		s.Tasks = append(s.Tasks, TaskSummary{Task: tr.Task, Counts: count(tr.Results)})
		all = append(all, tr.Results...)
	}
	s.Counts = count(all)
	return s
}

func count(results []TrialResult) Counts {
	c := Counts{TerminalReasons: map[string]int{}, InfraErrors: map[ErrorClass]int{}}
	var elapsed, tokens []int64
	for _, r := range results {
		c.Trials++
		switch r.Status {
		case StatusPass:
			c.Passed++
		case StatusFail:
			c.Failed++
		default:
			c.Errored++
			class := ErrorClass("unknown")
			if len(r.Errors) > 0 && r.Errors[0].Class != "" {
				class = r.Errors[0].Class
			}
			c.InfraErrors[class]++
		}
		if r.TerminalReason != "" {
			c.TerminalReasons[string(r.TerminalReason)]++
		}
		elapsed = append(elapsed, r.ElapsedMS)
		if r.Usage != nil && r.Usage.InputTokens+r.Usage.OutputTokens > 0 {
			tokens = append(tokens, int64(r.Usage.InputTokens+r.Usage.OutputTokens))
		}
	}
	c.ElapsedMS, c.Tokens = newStats(elapsed), newStats(tokens)
	return c
}

// Comparison is the result of Compare. When the manifests are incompatible,
// Compatible is false, Differences names the differing manifest fields, and no
// per-task results are compared.
type Comparison struct {
	Compatible  bool        `json:"compatible"`
	Differences []string    `json:"differences,omitempty"`
	Tasks       []TaskDelta `json:"tasks,omitempty"`
}

// TaskDelta pairs one task's outcome counts in the base and candidate reports.
type TaskDelta struct {
	Task      string `json:"task"`
	Base      Counts `json:"base"`
	Candidate Counts `json:"candidate"`
}

// Compare compares two reports task by task, but only when their manifests are
// compatible (see Compatible); a report without a manifest is incompatible.
// Tasks present in only one report are skipped. Tasks are sorted by name.
func Compare(base, cand *Report) Comparison {
	if diff := Compatible(base.Manifest, cand.Manifest); len(diff) > 0 {
		return Comparison{Differences: diff}
	}
	byName := map[string][]TrialResult{}
	for _, tr := range cand.Tasks {
		byName[tr.Task] = tr.Results
	}
	cmp := Comparison{Compatible: true}
	for _, tr := range base.Tasks {
		if c, ok := byName[tr.Task]; ok {
			cmp.Tasks = append(cmp.Tasks, TaskDelta{Task: tr.Task, Base: count(tr.Results), Candidate: count(c)})
		}
	}
	slices.SortFunc(cmp.Tasks, func(a, b TaskDelta) int { return strings.Compare(a.Task, b.Task) })
	return cmp
}
