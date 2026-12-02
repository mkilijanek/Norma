package agentcore

import (
	"errors"
	"strings"
	"testing"

	"github.com/mkilijanek/Norma/tool"
)

// Required resource enforcement fails session creation when it cannot work on
// this host, also with background tasks disabled; best-effort is unaffected.
func TestSessionRequiredResourceControl(t *testing.T) {
	t.Setenv("NORMA_TASK_CGROUP", "off")
	for _, bgOff := range []bool{false, true} {
		_, err := NewSessionE(Options{SystemPrompt: []string{"x"}, RequireResourceControl: true, DisableBackgroundTasks: bgOff})
		if !errors.Is(err, tool.ErrResourceControl) {
			t.Fatalf("bgOff=%v: err = %v", bgOff, err)
		}
	}
	s, err := NewSessionE(Options{SystemPrompt: []string{"x"}})
	if err != nil {
		t.Fatalf("best-effort: %v", err)
	}
	s.Close()
	// The environment can require it too, and a typo is an error.
	t.Setenv(tool.ResourceEnforcementEnv, "required")
	if _, err := NewSessionE(Options{SystemPrompt: []string{"x"}}); !errors.Is(err, tool.ErrResourceControl) {
		t.Fatalf("env required: %v", err)
	}
	t.Setenv(tool.ResourceEnforcementEnv, "requird")
	if _, err := NewSessionE(Options{SystemPrompt: []string{"x"}}); err == nil || !strings.Contains(err.Error(), tool.ResourceEnforcementEnv) {
		t.Fatalf("typo: %v", err)
	}
}
