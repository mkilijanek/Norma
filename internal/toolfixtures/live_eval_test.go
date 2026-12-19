package toolfixtures

import (
	"context"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/eval"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
)

// liveSelectionEnv is the explicit consent switch for TestLiveSelectionEval.
// It is separate from NORMA_LIVE_TEST so that running the gateway live tests
// never also runs this eval. No workflow sets it.
const liveSelectionEnv = "NORMA_LIVE_TOOL_EVAL"

// TestLiveSelectionEval runs the selection prompts against a real model,
// typically a small local one. Skipped unless the host opts in:
//
//	NORMA_LIVE_TOOL_EVAL=1     consent: enables the network calls
//	NORMA_LIVE_BASE_URL        required; OpenAI-compatible endpoint, e.g. http://localhost:11434/v1
//	NORMA_LIVE_MODEL           required; model name, e.g. a 2B model
//	NORMA_LIVE_API_KEY         optional; "none" is sent when unset, so no
//	                           ambient OPENAI_API_KEY reaches the endpoint
//	NORMA_LIVE_TOOL_EVAL_TRIALS optional; trials per prompt, default 3
//
// There are no defaults for the endpoint or model, so consent alone never
// sends a prompt anywhere. Each prompt is graded on its want_tool with
// SelectionTask; the scripted call in the fixture plays no part. The report is
// logged as a measurement: the test fails only when nothing could be measured
// (setup failed or every trial errored), never on the selection score, and
// makes no reliability claim.
func TestLiveSelectionEval(t *testing.T) {
	if os.Getenv(liveSelectionEnv) != "1" {
		t.Skip("live selection eval disabled (set " + liveSelectionEnv + "=1)")
	}
	base, model := os.Getenv("NORMA_LIVE_BASE_URL"), os.Getenv("NORMA_LIVE_MODEL")
	if base == "" || model == "" {
		t.Skip(liveSelectionEnv + "=1 but NORMA_LIVE_BASE_URL or NORMA_LIVE_MODEL is unset")
	}
	key := os.Getenv("NORMA_LIVE_API_KEY")
	if key == "" {
		key = "none"
	}
	p, err := llm.NewProvider(llm.Config{Format: llm.FormatOpenAI, BaseURL: base, APIKey: key, Model: model})
	if err != nil {
		t.Fatal(err)
	}
	trials := 3
	if v := os.Getenv("NORMA_LIVE_TOOL_EVAL_TRIALS"); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 {
			t.Fatalf("NORMA_LIVE_TOOL_EVAL_TRIALS=%q: want a positive integer", v)
		}
		trials = n
	}

	agent := ProviderAgent(func() llm.Provider { return p }, permission.ModeBypass, 3)
	seen := map[string]bool{}
	var tasks []eval.Task
	for _, c := range loadCases(t) {
		if k := c.Prompt + "\x00" + c.WantTool; !seen[k] {
			seen[k] = true
			tasks = append(tasks, SelectionTask(c, agent))
		}
	}
	r := &eval.Runner{Trials: trials, TrialTimeout: 2 * time.Minute, FixtureRoot: t.TempDir()}
	rep, err := r.Run(context.Background(), tasks...)
	if err != nil {
		t.Fatal(err)
	}
	for _, tr := range rep.Tasks {
		t.Logf("%-45s pass %d/%d (fail %d, error %d)", tr.Task, tr.Passed, tr.Trials, tr.Failed, tr.Errored)
		for _, res := range tr.Results {
			for _, a := range res.Assertions {
				if !a.Passed {
					t.Logf("    trial %d: %s: %s", res.Trial, a.Name, a.Detail)
				}
			}
			for _, e := range res.Errors {
				t.Logf("    trial %d: %s error: %s", res.Trial, e.Phase, e.Message)
			}
		}
	}
	t.Logf("%s: %d/%d trials passed, %d failed, %d errored", model, rep.Passed, rep.Trials, rep.Failed, rep.Errored)
	if rep.Errored == rep.Trials {
		t.Fatalf("every trial errored: nothing was measured (is %s reachable?)", base)
	}
}
