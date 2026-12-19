package eval

import (
	"context"
	"errors"
	"net/url"
	"runtime"
	"runtime/debug"
	"slices"
	"strings"
	"syscall"

	"github.com/mkilijanek/Norma/harness"
)

// ManifestVersion is the version of the Manifest JSON format. Fields are only
// added within a version; a removed or renamed field bumps it.
const ManifestVersion = 1

// Manifest records the environment and configuration a Report was produced
// under, so results from different runs are compared only when they were
// measured the same way. It holds identifiers and limits only: never prompts,
// task input, credentials, headers, endpoints with userinfo, or environment
// variable values. An empty string field means unknown (it is omitted from
// JSON), never a guessed value.
//
// Build one with CaptureEnvironment, fill in the configuration fields, and set
// it on Runner.Manifest; the Runner copies a redacted, normalized form into
// Report.Manifest and fills Trials and TrialTimeoutMS from its own settings.
type Manifest struct {
	ManifestVersion int    `json:"manifest_version"`
	Commit          string `json:"commit,omitempty"`     // source revision under test; excluded from Compatible
	GoVersion       string `json:"go_version,omitempty"` // runtime.Version()
	OS              string `json:"os,omitempty"`         // runtime.GOOS
	Arch            string `json:"arch,omitempty"`       // runtime.GOARCH

	// Provider and Model are opaque configuration identifiers chosen by the
	// caller (for example "anthropic" and a model ID). A URL's userinfo, query
	// and fragment are stripped; put no key, token or header in them.
	Provider string `json:"provider,omitempty"`
	Model    string `json:"model,omitempty"`

	// Limits are the configured loop limits; nil means not declared.
	Limits *Limits `json:"limits,omitempty"`

	// Resources are backend resource declarations (CPU, memory, network, ...)
	// as the caller configured them. They are recorded as declared, not
	// verified: a declaration is not evidence that the backend enforced it.
	// Values whose name looks like a credential are replaced by "[redacted]".
	Resources []Resource `json:"resources,omitempty"`

	// FixtureVersion identifies the task set and its fixtures.
	FixtureVersion string `json:"fixture_version,omitempty"`

	// Trials and TrialTimeoutMS are set by the Runner (0 timeout = none).
	Trials         int   `json:"trials"`
	TrialTimeoutMS int64 `json:"trial_timeout_ms"`
}

// Limits are the configured limits of the agent loop. As in
// harness.QueryInput, 0 means the limit is off (or, for ContextWindowTokens,
// not declared).
type Limits struct {
	MaxTurns            int      `json:"max_turns"`
	MaxDurationMS       int64    `json:"max_duration_ms"`
	MaxTokens           int      `json:"max_tokens"`
	MaxConcurrency      int      `json:"max_concurrency"`
	MaxToolOutputChars  int      `json:"max_tool_output_chars"`
	MaxToolResultBytes  int      `json:"max_tool_result_bytes"`
	ContextWindowTokens int      `json:"context_window_tokens"`
	Tools               []string `json:"tools,omitempty"` // available tool names, sorted
}

// Resource is one declared backend resource setting.
type Resource struct {
	Name  string `json:"name"`
	Value string `json:"value"`
}

// CaptureEnvironment returns a manifest with the Go version, OS and
// architecture of the running process, and the VCS revision embedded in the
// binary's build info when there is one (go test binaries usually carry none,
// in which case Commit stays unknown). The revision is the main module's: when
// Norma is a dependency it is the consumer's commit, and a modified working
// tree (vcs.modified) is not reflected. Set Commit explicitly when either
// matters. It reads no environment variables.
func CaptureEnvironment() *Manifest {
	m := &Manifest{
		ManifestVersion: ManifestVersion,
		GoVersion:       runtime.Version(),
		OS:              runtime.GOOS,
		Arch:            runtime.GOARCH,
	}
	if bi, ok := debug.ReadBuildInfo(); ok {
		for _, s := range bi.Settings {
			if s.Key == "vcs.revision" {
				m.Commit = s.Value
			}
		}
	}
	return m
}

// LimitsFromQuery returns the limits configured on a loop input, including the
// names of its tools. ContextWindowTokens is not part of QueryInput and is left
// for the caller to declare.
func LimitsFromQuery(in harness.QueryInput) *Limits {
	l := &Limits{
		MaxTurns:           in.MaxTurns,
		MaxDurationMS:      in.MaxDuration.Milliseconds(),
		MaxTokens:          in.MaxTokens,
		MaxConcurrency:     in.MaxConcurrency,
		MaxToolOutputChars: in.MaxToolOutputChars,
		MaxToolResultBytes: in.MaxToolResultBytes,
	}
	if in.Tools != nil {
		for _, t := range in.Tools.List() {
			l.Tools = append(l.Tools, t.Name())
		}
	}
	return l
}

// normalized returns a deep copy with the version set, resources and tools
// sorted, and identifiers and credential-like resource values redacted.
func (m *Manifest) normalized() *Manifest {
	c := *m
	c.ManifestVersion = ManifestVersion
	c.Provider = redactIdentifier(c.Provider)
	c.Model = redactIdentifier(c.Model)
	if m.Limits != nil {
		l := *m.Limits
		l.Tools = slices.Clone(l.Tools)
		slices.Sort(l.Tools)
		c.Limits = &l
	}
	c.Resources = nil
	for _, r := range m.Resources {
		if secretName(r.Name) {
			r.Value = "[redacted]"
		}
		c.Resources = append(c.Resources, r)
	}
	slices.SortStableFunc(c.Resources, func(a, b Resource) int { return strings.Compare(a.Name, b.Name) })
	return &c
}

// redactIdentifier strips userinfo, query and fragment from URL-shaped
// identifiers, which is where credentials hide in endpoint strings.
func redactIdentifier(s string) string {
	if !strings.Contains(s, "://") {
		return s
	}
	u, err := url.Parse(s)
	if err != nil {
		return "[redacted]"
	}
	u.User, u.RawQuery, u.Fragment, u.RawFragment = nil, "", "", ""
	return u.String()
}

func secretName(name string) bool {
	n := strings.ToLower(name)
	for _, w := range []string{"key", "token", "secret", "password", "passwd", "credential", "auth", "cookie"} {
		if strings.Contains(n, w) {
			return true
		}
	}
	return false
}

// Compatible reports the JSON names of the fields that differ between two
// manifests; an empty result means results measured under them may be
// compared. Commit is excluded, since comparing revisions is the point; every
// other field, including Go version, platform, limits, declared resources,
// fixture version and trial settings, must match. A nil manifest is never
// compatible: the result is ["manifest"].
func Compatible(a, b *Manifest) []string {
	if a == nil || b == nil {
		return []string{"manifest"}
	}
	a, b = a.normalized(), b.normalized()
	var diff []string
	add := func(name string, same bool) {
		if !same {
			diff = append(diff, name)
		}
	}
	add("manifest_version", a.ManifestVersion == b.ManifestVersion)
	add("go_version", a.GoVersion == b.GoVersion)
	add("os", a.OS == b.OS)
	add("arch", a.Arch == b.Arch)
	add("provider", a.Provider == b.Provider)
	add("model", a.Model == b.Model)
	switch {
	case a.Limits == nil || b.Limits == nil:
		add("limits", a.Limits == nil && b.Limits == nil)
	default:
		la, lb := *a.Limits, *b.Limits
		add("limits.max_turns", la.MaxTurns == lb.MaxTurns)
		add("limits.max_duration_ms", la.MaxDurationMS == lb.MaxDurationMS)
		add("limits.max_tokens", la.MaxTokens == lb.MaxTokens)
		add("limits.max_concurrency", la.MaxConcurrency == lb.MaxConcurrency)
		add("limits.max_tool_output_chars", la.MaxToolOutputChars == lb.MaxToolOutputChars)
		add("limits.max_tool_result_bytes", la.MaxToolResultBytes == lb.MaxToolResultBytes)
		add("limits.context_window_tokens", la.ContextWindowTokens == lb.ContextWindowTokens)
		add("limits.tools", slices.Equal(la.Tools, lb.Tools))
	}
	add("resources", slices.Equal(a.Resources, b.Resources))
	add("fixture_version", a.FixtureVersion == b.FixtureVersion)
	add("trials", a.Trials == b.Trials)
	add("trial_timeout_ms", a.TrialTimeoutMS == b.TrialTimeoutMS)
	return diff
}

// ErrOutOfMemory marks an infrastructure error caused by memory exhaustion.
// Backends wrap it (fmt.Errorf("...: %w", eval.ErrOutOfMemory)) when they
// observe an out-of-memory condition; the Runner classifies such errors as
// ClassOOM. The Runner never infers OOM from an error message.
var ErrOutOfMemory = errors.New("eval: out of memory")

// ErrorClass is the infrastructure error class of a TrialError.
type ErrorClass string

const (
	ClassFixture    ErrorClass = "fixture"     // fixture directory could not be created
	ClassSetup      ErrorClass = "setup"       // Task.Setup failed
	ClassTimeout    ErrorClass = "timeout"     // Runner.TrialTimeout (context deadline) expired
	ClassCanceled   ErrorClass = "canceled"    // the run's context was canceled
	ClassOOM        ErrorClass = "oom"         // error wraps ErrOutOfMemory or ENOMEM
	ClassAgentError ErrorClass = "agent_error" // the agent run errored: model/provider failure, agent error or panic (not a graded agent failure)
	ClassGrader     ErrorClass = "grader"      // the grader errored or made no assertions
	ClassCleanup    ErrorClass = "cleanup"     // teardown failed
)

// classify maps an error recorded in phase p to its class. Specific causes
// (out of memory, deadline, cancellation) found anywhere in the error chain
// win over the phase.
func classify(p Phase, err error) ErrorClass {
	switch {
	case errors.Is(err, ErrOutOfMemory), errors.Is(err, syscall.ENOMEM):
		return ClassOOM
	case errors.Is(err, context.DeadlineExceeded):
		return ClassTimeout
	case errors.Is(err, context.Canceled):
		return ClassCanceled
	}
	switch p {
	case PhaseFixture:
		return ClassFixture
	case PhaseSetup:
		return ClassSetup
	case PhaseGrade:
		return ClassGrader
	case PhaseCleanup:
		return ClassCleanup
	default:
		return ClassAgentError
	}
}
