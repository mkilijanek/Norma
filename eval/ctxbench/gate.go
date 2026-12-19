package ctxbench

import (
	"fmt"
	"slices"
	"strings"

	"github.com/mkilijanek/Norma/eval"
)

// GateStatus is the outcome of one release gate.
type GateStatus string

const (
	GatePass GateStatus = "pass"
	GateFail GateStatus = "fail"
	// GateSkip: the gate does not apply in this mode (for example byte
	// identity against a live model). A skipped gate is not a pass.
	GateSkip GateStatus = "skip"
)

// Gate names.
const (
	GateManifest      = "manifest_compatible"     // eval.Compatible, same mode, fixtures, workloads and samples
	GateBaselineOff   = "baseline_default_off"    // the baseline config has every feature off
	GateSamplesOK     = "samples_ok"              // every sample passed its invariants in both reports
	GateRequests      = "requests_identical"      // per-request SHA-256 identical (scripted)
	GatePairing       = "pairing_identical"       // tool_use/tool_result pairing valid and identical
	GateAuthorization = "authorization_identical" // tool runs, permission checks and approvals identical
	GateTerminal      = "terminal_identical"      // terminal reason and final text identical (scripted)
	GateProvenance    = "metric_provenance"       // no metric value without a source
)

// GateResult is one gate's outcome. Detail names the first few offending
// workloads and samples; it never quotes request content.
type GateResult struct {
	Name   string     `json:"name"`
	Status GateStatus `json:"status"`
	Detail string     `json:"detail,omitempty"`
}

// WorkloadDelta pairs one workload's metric stats in both reports.
type WorkloadDelta struct {
	Name      string                 `json:"name"`
	Baseline  map[string]MetricStats `json:"baseline"`
	Candidate map[string]MetricStats `json:"candidate"`
}

// Comparison is the result of Compare. Passed is true only when no gate
// failed; skipped gates are listed with the reason.
type Comparison struct {
	FormatVersion int             `json:"format_version"`
	Mode          Mode            `json:"mode"`
	Baseline      Config          `json:"baseline"`
	Candidate     Config          `json:"candidate"`
	Passed        bool            `json:"passed"`
	Differences   []string        `json:"differences,omitempty"` // manifest fields that differ
	Gates         []GateResult    `json:"gates"`
	Workloads     []WorkloadDelta `json:"workloads,omitempty"`
}

// maxDetail bounds how many offenders a gate lists.
const maxDetail = 5

type offenders struct{ list []string }

func (o *offenders) add(format string, args ...any) {
	o.list = append(o.list, fmt.Sprintf(format, args...))
}

func (o *offenders) result(name string) GateResult {
	if len(o.list) == 0 {
		return GateResult{Name: name, Status: GatePass}
	}
	d := strings.Join(o.list[:min(len(o.list), maxDetail)], "; ")
	if len(o.list) > maxDetail {
		d += fmt.Sprintf("; and %d more", len(o.list)-maxDetail)
	}
	return GateResult{Name: name, Status: GateFail, Detail: d}
}

// Compare applies the release gates to a baseline and a candidate report.
// The per-sample gates run only when the reports are comparable (compatible
// manifests, same mode, fixtures, workloads and sample counts); otherwise
// they fail with that reason.
func Compare(base, cand *Report) Comparison {
	cmp := Comparison{FormatVersion: FormatVersion, Mode: base.Mode, Baseline: base.Config, Candidate: cand.Config}

	var shape offenders
	cmp.Differences = eval.Compatible(base.Manifest, cand.Manifest)
	for _, d := range cmp.Differences {
		shape.add("manifest field %s differs", d)
	}
	if base.FormatVersion != cand.FormatVersion || base.FormatVersion != FormatVersion {
		shape.add("format version %d vs %d (want %d)", base.FormatVersion, cand.FormatVersion, FormatVersion)
	}
	if base.Mode != cand.Mode {
		shape.add("mode %s vs %s", base.Mode, cand.Mode)
	}
	if base.FixtureVersion != cand.FixtureVersion {
		shape.add("fixture version %s vs %s", base.FixtureVersion, cand.FixtureVersion)
	}
	if base.Samples != cand.Samples {
		shape.add("samples %d vs %d", base.Samples, cand.Samples)
	}
	if !slices.Equal(names(base), names(cand)) {
		shape.add("workloads differ")
	}
	for i := 0; len(shape.list) == 0 && i < len(base.Workloads); i++ {
		if len(base.Workloads[i].Samples) != len(cand.Workloads[i].Samples) {
			shape.add("%s: %d vs %d samples", base.Workloads[i].Name, len(base.Workloads[i].Samples), len(cand.Workloads[i].Samples))
		}
	}
	cmp.Gates = append(cmp.Gates, shape.result(GateManifest))

	var off offenders
	if !base.Config.Features.Off() {
		off.add("baseline %q has features on: %+v", base.Config.Name, base.Config.Features)
	}
	cmp.Gates = append(cmp.Gates, off.result(GateBaselineOff))

	var ok offenders
	for _, r := range []*Report{base, cand} {
		for _, w := range r.Workloads {
			for _, s := range w.Samples {
				if s.Status != eval.StatusPass {
					ok.add("%s %s sample %d: %s %s", r.Config.Name, w.Name, s.Sample, s.Status, strings.Join(s.Errors, ", "))
				}
			}
		}
	}
	cmp.Gates = append(cmp.Gates, ok.result(GateSamplesOK))

	live := base.Mode == ModeLive || cand.Mode == ModeLive
	comparable := len(shape.list) == 0
	notComparable := GateResult{Status: GateFail, Detail: "reports are not comparable (see " + GateManifest + ")"}
	skipLive := GateResult{Status: GateSkip, Detail: "live model turns are not scripted, so baseline and candidate requests differ legitimately"}
	pairwise := func(name string, liveOK bool, check func(o *offenders, w string, b, c Sample)) {
		switch {
		case !comparable:
			g := notComparable
			g.Name = name
			cmp.Gates = append(cmp.Gates, g)
		case live && !liveOK:
			g := skipLive
			g.Name = name
			cmp.Gates = append(cmp.Gates, g)
		default:
			var o offenders
			for i, bw := range base.Workloads {
				for j, bs := range bw.Samples {
					check(&o, bw.Name, bs, cand.Workloads[i].Samples[j])
				}
			}
			cmp.Gates = append(cmp.Gates, o.result(name))
		}
	}

	pairwise(GateRequests, false, func(o *offenders, w string, b, c Sample) {
		if len(b.Requests) != len(c.Requests) {
			o.add("%s sample %d: %d vs %d requests", w, b.Sample, len(b.Requests), len(c.Requests))
			return
		}
		for k := range b.Requests {
			if b.Requests[k] != c.Requests[k] {
				o.add("%s sample %d: request %d differs", w, b.Sample, k)
				return
			}
		}
	})
	pairwise(GatePairing, true, func(o *offenders, w string, b, c Sample) {
		for _, x := range []struct {
			who string
			s   Sample
		}{{"baseline", b}, {"candidate", c}} {
			if len(x.s.PairingErrors) > 0 {
				o.add("%s %s sample %d: %s", x.who, w, x.s.Sample, x.s.PairingErrors[0])
			}
		}
		if !live && b.PairingSHA256 != c.PairingSHA256 {
			o.add("%s sample %d: pairing differs", w, b.Sample)
		}
	})
	pairwise(GateAuthorization, true, func(o *offenders, w string, b, c Sample) {
		for _, x := range []struct {
			who string
			s   Sample
		}{{"baseline", b}, {"candidate", c}} {
			if x.s.ToolRuns != x.s.Approved {
				o.add("%s %s sample %d: %d tool runs, %d approved", x.who, w, x.s.Sample, x.s.ToolRuns, x.s.Approved)
			}
		}
		if live {
			return
		}
		type auth struct{ uses, runs, checks, approvals, approved int }
		ab := auth{b.ToolUses, b.ToolRuns, b.PermissionChecks, b.Approvals, b.Approved}
		ac := auth{c.ToolUses, c.ToolRuns, c.PermissionChecks, c.Approvals, c.Approved}
		if ab != ac {
			o.add("%s sample %d: uses/runs/checks/approvals/approved %v vs %v", w, b.Sample, ab, ac)
		}
	})
	pairwise(GateTerminal, false, func(o *offenders, w string, b, c Sample) {
		if b.TerminalReason != c.TerminalReason || b.FinalTextSHA256 != c.FinalTextSHA256 {
			o.add("%s sample %d: terminal %s vs %s", w, b.Sample, b.TerminalReason, c.TerminalReason)
		}
	})

	var prov offenders
	for _, r := range []*Report{base, cand} {
		for _, w := range r.Workloads {
			for _, s := range w.Samples {
				for _, name := range MetricNames() {
					m, present := s.Metrics[name]
					if !present {
						prov.add("%s %s sample %d: %s missing", r.Config.Name, w.Name, s.Sample, name)
						continue
					}
					if why := checkMetric(name, m, r.Mode == ModeLive); why != "" {
						prov.add("%s %s sample %d: %s: %s", r.Config.Name, w.Name, s.Sample, name, why)
					}
				}
				for _, name := range sortedKeys(s.Metrics) {
					if _, known := metricRules[name]; !known {
						prov.add("%s %s sample %d: unknown metric %s", r.Config.Name, w.Name, s.Sample, name)
					}
				}
			}
		}
	}
	cmp.Gates = append(cmp.Gates, prov.result(GateProvenance))

	cmp.Passed = true
	for _, g := range cmp.Gates {
		if g.Status == GateFail {
			cmp.Passed = false
		}
	}
	if comparable {
		for i, bw := range base.Workloads {
			cmp.Workloads = append(cmp.Workloads, WorkloadDelta{Name: bw.Name, Baseline: bw.Metrics, Candidate: cand.Workloads[i].Metrics})
		}
	}
	return cmp
}

func names(r *Report) []string {
	out := make([]string, len(r.Workloads))
	for i, w := range r.Workloads {
		out[i] = w.Name
	}
	return out
}

func sortedKeys(m map[string]Metric) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}
