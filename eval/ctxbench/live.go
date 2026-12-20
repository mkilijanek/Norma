package ctxbench

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/mkilijanek/Norma/eval"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/llm/llamaserver"
)

// Live-mode environment variables. Live mode runs only when EnvLive is "1"
// and every other required variable is set; none has a default.
const (
	EnvLive      = "NORMA_CTXBENCH_LIVE"           // must be "1"
	EnvFormat    = "NORMA_CTXBENCH_FORMAT"         // anthropic | openai | openai-responses | llama-server
	EnvBaseURL   = "NORMA_CTXBENCH_BASE_URL"       // provider endpoint
	EnvModel     = "NORMA_CTXBENCH_MODEL"          // model name as served
	EnvAPIKey    = "NORMA_CTXBENCH_API_KEY"        // optional (local servers need none)
	EnvSamples   = "NORMA_CTXBENCH_SAMPLES"        // samples per workload, >= 1
	EnvWorkloads = "NORMA_CTXBENCH_WORKLOADS"      // comma-separated names, e.g. r10-c4k-cold,r10-c4k-warm
	EnvOutDir    = "NORMA_CTXBENCH_OUT"            // existing directory for the JSON reports
	EnvSessions  = "NORMA_CTXBENCH_SESSIONS"       // optional: concurrent sessions per configuration, >= 1 (default 1)
	EnvTimeout   = "NORMA_CTXBENCH_SAMPLE_TIMEOUT" // optional: Go duration bounding one sample (default 15m)

	// llama-server only (llm/llamaserver), both optional.
	EnvRevision        = "NORMA_CTXBENCH_REVISION"         // GGUF file digest (llamaserver.Config.Revision)
	EnvSlotCheckpoints = "NORMA_CTXBENCH_SLOT_CHECKPOINTS" // "1" enables llamaserver.Config.SlotCheckpoints

	// Candidate checkpoint frequency, both optional (Features.CacheTailEvery
	// and CacheShareStatic of the candidate configuration).
	EnvTailEvery   = "NORMA_CTXBENCH_TAIL_EVERY"   // integer: segment.CacheOptions.TailEvery (default 0 = every turn)
	EnvShareStatic = "NORMA_CTXBENCH_SHARE_STATIC" // "1" sets segment.CacheOptions.ShareStatic
)

// FormatLlamaServer selects the llm/llamaserver adapter in live mode. Its
// BaseURL is the server root (the adapter appends /v1 for generation).
const FormatLlamaServer llm.Format = "llama-server"

// maxSessions bounds EnvSessions.
const maxSessions = 64

// DefaultSampleTimeout is the live-mode bound on one sample when
// EnvTimeout is not set; maxSampleTimeout bounds EnvTimeout.
const (
	DefaultSampleTimeout = 15 * time.Minute
	maxSampleTimeout     = 24 * time.Hour
)

// SessionTag names session i (1-based) of a live run, for Runner.SessionTag.
func SessionTag(i int) string { return "s" + strconv.Itoa(i) }

// ErrLiveDisabled is returned by LiveFromEnv when EnvLive is not "1".
var ErrLiveDisabled = errors.New("ctxbench: live mode disabled (" + EnvLive + " is not 1)")

// LiveSettings is a parsed live-mode configuration. APIKey is a credential:
// it is never written to a report, a manifest or an error.
type LiveSettings struct {
	Format    llm.Format
	BaseURL   string
	Model     string
	APIKey    string
	Samples   int
	Workloads []Workload
	OutDir    string
	// Sessions is the number of sessions run concurrently against the
	// server for each configuration (EnvSessions, default 1). Each session
	// is its own Runner with its own SessionTag, so concurrent sessions do
	// not share a prompt prefix.
	Sessions int
	// SampleTimeout bounds one sample (EnvTimeout, default
	// DefaultSampleTimeout), so a stuck server call fails that sample
	// instead of hanging the run (Runner.SampleTimeout).
	SampleTimeout time.Duration
	// TailEvery and ShareStatic configure the candidate's checkpoint cache
	// (EnvTailEvery, EnvShareStatic); see Candidate.
	TailEvery   int
	ShareStatic bool
	// Revision and SlotCheckpoints configure FormatLlamaServer only.
	Revision        string
	SlotCheckpoints bool
}

// LiveFromEnv reads the live-mode settings through getenv (os.Getenv in
// practice). It returns ErrLiveDisabled unless EnvLive is "1", and an error
// naming the first missing or invalid variable (never its value) otherwise.
func LiveFromEnv(getenv func(string) string) (LiveSettings, error) {
	if getenv(EnvLive) != "1" {
		return LiveSettings{}, ErrLiveDisabled
	}
	s := LiveSettings{
		Format:  llm.Format(getenv(EnvFormat)),
		BaseURL: getenv(EnvBaseURL),
		Model:   getenv(EnvModel),
		APIKey:  getenv(EnvAPIKey),
		OutDir:  getenv(EnvOutDir),

		Revision:        getenv(EnvRevision),
		SlotCheckpoints: getenv(EnvSlotCheckpoints) == "1",
	}
	for _, req := range []struct{ name, val string }{
		{EnvFormat, string(s.Format)}, {EnvBaseURL, s.BaseURL}, {EnvModel, s.Model},
		{EnvSamples, getenv(EnvSamples)}, {EnvWorkloads, getenv(EnvWorkloads)}, {EnvOutDir, s.OutDir},
	} {
		if strings.TrimSpace(req.val) == "" {
			return LiveSettings{}, fmt.Errorf("ctxbench: %s is required in live mode", req.name)
		}
	}
	switch s.Format {
	case llm.FormatAnthropic, llm.FormatOpenAI, llm.FormatOpenAIResponses, FormatLlamaServer:
	default:
		return LiveSettings{}, fmt.Errorf("ctxbench: %s must be anthropic, openai, openai-responses or llama-server", EnvFormat)
	}
	n, err := strconv.Atoi(getenv(EnvSamples))
	if err != nil || n < 1 {
		return LiveSettings{}, fmt.Errorf("ctxbench: %s must be an integer >= 1", EnvSamples)
	}
	s.Samples = n
	s.Sessions = 1
	if v := strings.TrimSpace(getenv(EnvSessions)); v != "" {
		k, err := strconv.Atoi(v)
		if err != nil || k < 1 || k > maxSessions {
			return LiveSettings{}, fmt.Errorf("ctxbench: %s must be an integer from 1 to %d", EnvSessions, maxSessions)
		}
		s.Sessions = k
	}
	if v := strings.TrimSpace(getenv(EnvTailEvery)); v != "" {
		k, err := strconv.Atoi(v)
		if err != nil || k < -1 || k > 1000 {
			return LiveSettings{}, fmt.Errorf("ctxbench: %s must be an integer from -1 to 1000", EnvTailEvery)
		}
		s.TailEvery = k
	}
	switch getenv(EnvShareStatic) {
	case "", "0":
	case "1":
		s.ShareStatic = true
	default:
		return LiveSettings{}, fmt.Errorf("ctxbench: %s must be 0 or 1", EnvShareStatic)
	}
	s.SampleTimeout = DefaultSampleTimeout
	if v := strings.TrimSpace(getenv(EnvTimeout)); v != "" {
		d, err := time.ParseDuration(v)
		if err != nil || d <= 0 || d > maxSampleTimeout {
			return LiveSettings{}, fmt.Errorf("ctxbench: %s must be a duration above 0 and at most %s", EnvTimeout, maxSampleTimeout)
		}
		s.SampleTimeout = d
	}
	for _, name := range strings.Split(getenv(EnvWorkloads), ",") {
		w, err := ParseWorkload(strings.TrimSpace(name))
		if err != nil {
			return LiveSettings{}, fmt.Errorf("ctxbench: %s: %w", EnvWorkloads, err)
		}
		s.Workloads = append(s.Workloads, w)
	}
	if err := validateAll(s.Workloads); err != nil {
		return LiveSettings{}, err
	}
	return s, nil
}

// Live returns the live-mode provider factory: a new provider per sample
// with its telemetry sink set (a built-in adapter, or llamaserver.New for
// FormatLlamaServer, whose metadata requests are bounded by one minute).
// Every llama-server provider one Live makes shares one llamaserver.SlotPool,
// so concurrent Runners against one server must share one Live: providers
// with separate pools would restore checkpoints into slots that other
// sessions' requests are using.
func (s LiveSettings) Live() *Live {
	pool := llamaserver.NewSlotPool()
	return &Live{NewProvider: func(sink llm.TelemetrySink) (llm.Provider, error) {
		if s.Format == FormatLlamaServer {
			ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
			defer cancel()
			return llamaserver.New(ctx, llamaserver.Config{BaseURL: s.BaseURL, APIKey: s.APIKey, Model: s.Model,
				Revision: s.Revision, SlotCheckpoints: s.SlotCheckpoints, SlotPool: pool, Telemetry: sink})
		}
		return llm.NewProvider(llm.Config{Format: s.Format, BaseURL: s.BaseURL, APIKey: s.APIKey, Model: s.Model, Telemetry: sink})
	}}
}

// Candidate returns the candidate configuration with this run's checkpoint
// frequency (TailEvery, ShareStatic) applied.
func (s LiveSettings) Candidate() Config {
	c := Candidate()
	c.Features.CacheTailEvery = s.TailEvery
	c.Features.CacheShareStatic = s.ShareStatic
	return c
}

// Manifest returns the environment manifest for a live run: the process
// environment (eval.CaptureEnvironment), the wire format as Provider, the
// model, and FixtureVersion. The endpoint and the key are not recorded.
func (s LiveSettings) Manifest() *eval.Manifest {
	m := eval.CaptureEnvironment()
	m.Provider = string(s.Format)
	m.Model = s.Model
	m.FixtureVersion = FixtureVersion
	return m
}
