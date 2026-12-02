package agentcore

import (
	"strings"
	"testing"

	"github.com/mkilijanek/Norma/tool"
)

func TestSessionStrictWebFetchWithoutPolicyFails(t *testing.T) {
	_, err := NewSessionE(Options{SystemPrompt: []string{"x"}, EnableWebFetch: true, WebFetchStrict: true})
	if err == nil || !strings.Contains(err.Error(), "requires a host-supplied Proxy or DialContext") {
		t.Fatalf("err = %v", err)
	}
	s, err := NewSessionE(Options{SystemPrompt: []string{"x"}, EnableWebFetch: true, WebFetchStrict: true, WebFetchProxy: "http://127.0.0.1:3128"})
	if err != nil {
		t.Fatalf("with a proxy policy: %v", err)
	}
	s.Close()
	// Not strict: unchanged, no error.
	s, err = NewSessionE(Options{SystemPrompt: []string{"x"}, EnableWebFetch: true})
	if err != nil {
		t.Fatalf("default: %v", err)
	}
	s.Close()
	_ = tool.ErrWebFetchStrictPolicy
}
