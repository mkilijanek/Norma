package ctxbench

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// TestScriptedGolden pins the scripted reports and their comparison. Any
// change to the prompts, script, tools, request shape or metric set shows up
// here; regenerate only deliberately (and bump FixtureVersion when the
// workload definitions change):
//
//	NORMA_UPDATE_GOLDEN=1 go test ./eval/ctxbench -run TestScriptedGolden
func TestScriptedGolden(t *testing.T) {
	const path = "testdata/scripted.golden.json"
	base, cand := runPair(t, Matrix([]int{10}, []int{4096}, Cases), 2, Candidate(), nil)
	cmp := Compare(base, cand)
	mustPass(t, cmp)
	got, err := json.MarshalIndent(struct {
		Baseline  *Report      `json:"baseline"`
		Candidate *Report      `json:"candidate"`
		Gates     []GateResult `json:"gates"`
	}{base, cand, cmp.Gates}, "", " ")
	if err != nil {
		t.Fatal(err)
	}
	got = append(got, '\n')
	if os.Getenv("NORMA_UPDATE_GOLDEN") == "1" {
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, got, 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read golden (regenerate with NORMA_UPDATE_GOLDEN=1): %v", err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("scripted report drifted from %s; regenerate only deliberately with NORMA_UPDATE_GOLDEN=1", path)
	}
}
