// Package ctxbench is the agent context-reuse benchmark and release gate
// harness of NCE-011 (docs/adr/0001-context-engine-contract.md section 6).
//
// It runs fixed agent workloads (10, 50 or 100 tool rounds over a synthetic
// 4k, 16k or 32k-token-scale context, in a cold, warm, edited, compacted or
// branched case) through harness.Query under two configurations, a baseline
// and a candidate that differ only in the opt-in context features (Segmenter,
// Checkpoints, Cache), repeats every workload for a number of samples, and
// records per-sample metrics that keep their provenance apart:
//
//   - measured: observed on the local clock or counted locally;
//   - provider_reported: counters the provider returned (llm.CallTelemetry);
//   - estimated: local estimates (segment reusable bytes, cache accounting,
//     ~4 chars/token context size);
//   - unknown: no source. The value is JSON null, never zero.
//
// Compare then applies release gates between the two reports: compatible
// manifests, byte-identical requests, identical tool_use/tool_result pairing,
// identical tool runs, permission checks and approvals, identical terminal
// state, and metric provenance (no value without a source).
//
// # Modes
//
// Scripted mode (Runner.Live nil, the default) replays a fixed model script
// against an in-memory checkpointing fake backend. It makes no network call,
// is deterministic, and is what CI runs: it proves the gates, not performance.
// Every provider figure and every server timing is unknown in this mode.
//
// Live mode (Runner.Live set) sends the same prompts to a real provider built
// per sample, with llm.Config.Telemetry attached, so client-observed timing and
// provider-reported counters are recorded. A real model's turns are not
// scripted, so the byte-identity gates are skipped and replaced by per-run
// invariants. Live mode is only enabled explicitly (see LiveFromEnv); nothing
// in this package reads the environment or opens a connection otherwise.
//
// Every context feature is off by default and stays off until measured
// acceptance; the baseline configuration must be the all-off Features.
package ctxbench

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
)

// FixtureVersion identifies the workload definitions (prompts, scripts,
// tools, filler). Change it whenever any of them changes, so manifests of
// incompatible runs differ.
const FixtureVersion = "ctxbench/v1"

// Case is a context-reuse scenario.
type Case string

const (
	// CaseCold measures the first query of a fresh session: nothing is
	// cached, every request is processed in full.
	CaseCold Case = "cold"
	// CaseWarm primes a session with the workload's tool rounds, then
	// measures a follow-up query on the same session that extends the
	// unchanged history (the prefix a checkpoint or prompt cache can reuse).
	CaseWarm Case = "warm"
	// CaseEdited primes the session, then measures a follow-up whose history
	// has its first user message edited, which invalidates the whole message
	// prefix.
	CaseEdited Case = "edited"
	// CaseCompacted primes the session, then measures a follow-up after a
	// compaction boundary and summary are appended, so only the static prefix
	// (system and tools) stays reusable.
	CaseCompacted Case = "compacted"
	// CaseBranched primes the session, then measures a branch (for example a
	// sub-agent) started from the primed history with a forked checkpoint
	// driver.
	CaseBranched Case = "branched"
)

// Cases lists every case in a fixed order.
var Cases = []Case{CaseCold, CaseWarm, CaseEdited, CaseCompacted, CaseBranched}

// StandardRounds and StandardContexts are the NCE-011 workload sizes.
var (
	StandardRounds   = []int{10, 50, 100}
	StandardContexts = []int{4096, 16384, 32768}
)

// Workload is one benchmark cell.
type Workload struct {
	// Rounds is the number of tool rounds in the primed (or, for cold, the
	// measured) query. It must be at least 2: round 2 is always a call that
	// the approval callback denies.
	Rounds int `json:"rounds"`
	// ContextTokens sizes the synthetic static context (system prompt
	// filler) at about 4 characters per token. It is a scale, not a
	// tokenizer count.
	ContextTokens int  `json:"context_tokens"`
	Case          Case `json:"case"`
}

// Name renders the workload as "r<rounds>-c<k>k-<case>", e.g. "r10-c4k-warm"
// (or "c<tokens>" when the size is not a multiple of 1024).
func (w Workload) Name() string {
	c := "c" + strconv.Itoa(w.ContextTokens)
	if w.ContextTokens > 0 && w.ContextTokens%1024 == 0 {
		c = "c" + strconv.Itoa(w.ContextTokens/1024) + "k"
	}
	return "r" + strconv.Itoa(w.Rounds) + "-" + c + "-" + string(w.Case)
}

// Validate reports whether w can be run.
func (w Workload) Validate() error {
	switch {
	case w.Rounds < 2:
		return fmt.Errorf("ctxbench: workload %s: rounds must be >= 2", w.Name())
	case w.ContextTokens <= 0:
		return fmt.Errorf("ctxbench: workload %s: context tokens must be > 0", w.Name())
	}
	for _, c := range Cases {
		if w.Case == c {
			return nil
		}
	}
	return fmt.Errorf("ctxbench: workload %s: unknown case %q", w.Name(), w.Case)
}

// ParseWorkload parses a name produced by Workload.Name.
func ParseWorkload(name string) (Workload, error) {
	parts := strings.Split(name, "-")
	if len(parts) != 3 || !strings.HasPrefix(parts[0], "r") || !strings.HasPrefix(parts[1], "c") {
		return Workload{}, fmt.Errorf("ctxbench: workload name %q is not r<rounds>-c<size>-<case>", name)
	}
	rounds, err := strconv.Atoi(parts[0][1:])
	if err != nil {
		return Workload{}, fmt.Errorf("ctxbench: workload name %q: bad rounds", name)
	}
	size, mult := parts[1][1:], 1
	if strings.HasSuffix(size, "k") {
		size, mult = strings.TrimSuffix(size, "k"), 1024
	}
	tokens, err := strconv.Atoi(size)
	if err != nil {
		return Workload{}, fmt.Errorf("ctxbench: workload name %q: bad context size", name)
	}
	w := Workload{Rounds: rounds, ContextTokens: tokens * mult, Case: Case(parts[2])}
	if err := w.Validate(); err != nil {
		return Workload{}, err
	}
	return w, nil
}

// Matrix returns every combination of rounds, contexts and cases, in that
// nesting order.
func Matrix(rounds, contexts []int, cases []Case) []Workload {
	var out []Workload
	for _, r := range rounds {
		for _, c := range contexts {
			for _, k := range cases {
				out = append(out, Workload{Rounds: r, ContextTokens: c, Case: k})
			}
		}
	}
	return out
}

// StandardMatrix is Matrix(StandardRounds, StandardContexts, Cases): 45
// workloads.
func StandardMatrix() []Workload { return Matrix(StandardRounds, StandardContexts, Cases) }

func validateAll(ws []Workload) error {
	if len(ws) == 0 {
		return errors.New("ctxbench: no workloads")
	}
	seen := map[string]bool{}
	for _, w := range ws {
		if err := w.Validate(); err != nil {
			return err
		}
		if seen[w.Name()] {
			return fmt.Errorf("ctxbench: duplicate workload %s", w.Name())
		}
		seen[w.Name()] = true
	}
	return nil
}

// ---- fixed prompts, keys and script ----

// deniedKey is the key of round 2; the approval callback denies it, so every
// workload covers the synthetic denied tool_result path.
const deniedKey = "forbidden"

// primeKeys are the Lookup keys of the primed query, in order.
func primeKeys(rounds int) []string {
	keys := make([]string, rounds)
	for i := range keys {
		keys[i] = "k" + strconv.Itoa(i+1)
	}
	keys[1] = deniedKey
	return keys
}

func primePrompt(w Workload) string {
	return "Call the Lookup tool once per turn, one key at a time, in this order: " +
		strings.Join(primeKeys(w.Rounds), ", ") +
		". Never batch calls. If a call is refused, continue with the next key. After the last result, reply with the single word DONE."
}

// followUp returns the measured follow-up prompt and its single Lookup key.
func followUp(c Case) (prompt, key string) {
	key = "extra"
	if c == CaseBranched {
		key = "branch"
	}
	return "Call the Lookup tool once for key " + key + ", then reply with the single word DONE.", key
}

const editedSuffix = " (This instruction was edited after the fact.)"

const summaryText = "[summary] Earlier work looked up every listed key; one key was refused."

// system builds the static context: a short instruction plus deterministic
// filler of about tokens*4 characters.
func system(tokens int) []string {
	var b strings.Builder
	target := tokens * 4
	b.Grow(target + 80)
	for i := 0; b.Len() < target; i++ {
		fmt.Fprintf(&b, "Project rule %d: keep every tool result paired with its call and every request complete.\n", i)
	}
	return []string{"You are a benchmark agent. Follow the user's instructions exactly.", b.String()}
}
