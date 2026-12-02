package mcp

import (
	"context"
	"strings"
	"testing"
)

func TestValidateEnv(t *testing.T) {
	t.Setenv(AllowEnv, "")
	ok := []map[string]string{
		nil,
		{},
		{"GITHUB_TOKEN": "x", "API_URL": "https://a", "LANG": "C"},
		{"LDAP_URL": "ldap://h"}, // not the LD_ family
		{"ENVIRONMENT": "prod"},  // not exactly ENV
	}
	for _, e := range ok {
		if err := validateEnv("s", e); err != nil {
			t.Errorf("%v: unexpected error %v", e, err)
		}
	}
	bad := []string{"LD_PRELOAD", "ld_library_path", "DYLD_INSERT_LIBRARIES", "NODE_OPTIONS",
		"PYTHONSTARTUP", "PYTHONPATH", "BASH_ENV", "ENV", "PATH", "Path", "JAVA_TOOL_OPTIONS",
		"RUBYOPT", "PERL5OPT", "IFS"}
	for _, k := range bad {
		err := validateEnv("s", map[string]string{k: "v", "OK": "1"})
		if err == nil || !strings.Contains(err.Error(), k) {
			t.Errorf("%s: want refusal naming it, got %v", k, err)
		}
	}
	for _, k := range []string{"", "A=B", "A B", "A\x00", "A\n"} {
		if err := validateEnv("s", map[string]string{k: "v"}); err == nil {
			t.Errorf("malformed name %q accepted", k)
		}
	}
}

func TestValidateEnvAllowList(t *testing.T) {
	t.Setenv(AllowEnv, " node_options , PATH")
	if err := validateEnv("s", map[string]string{"NODE_OPTIONS": "--max-old-space-size=512", "PATH": "/x"}); err != nil {
		t.Fatalf("allowed names refused: %v", err)
	}
	if err := validateEnv("s", map[string]string{"LD_PRELOAD": "/x.so"}); err == nil {
		t.Fatal("LD_PRELOAD must stay refused")
	}
}

func TestNewStdioClientRefusesDangerousEnvBeforeSpawn(t *testing.T) {
	t.Setenv(AllowEnv, "")
	// The command does not exist: a spawn attempt would give a different error.
	_, err := NewStdioClient(context.Background(), "srv", "/nonexistent/binary", map[string]string{"LD_PRELOAD": "/x.so"})
	if err == nil || !strings.Contains(err.Error(), "refused") {
		t.Fatalf("want env refusal before spawn, got %v", err)
	}
}
