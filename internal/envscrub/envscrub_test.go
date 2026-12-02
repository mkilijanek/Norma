package envscrub

import (
	"strings"
	"testing"
)

func has(env []string, k string) bool {
	for _, kv := range env {
		if strings.HasPrefix(kv, k+"=") {
			return true
		}
	}
	return false
}

func TestDefaultKeepsEverything(t *testing.T) {
	t.Setenv(ModeEnv, "")
	t.Setenv("ANTHROPIC_API_KEY", "x")
	if !has(Environ(), "ANTHROPIC_API_KEY") {
		t.Fatal("default must not scrub")
	}
}

func TestScrubDropsSecretsKeepsRest(t *testing.T) {
	t.Setenv(ModeEnv, "secrets")
	t.Setenv(AllowEnv, "GITHUB_TOKEN")
	t.Setenv("ANTHROPIC_API_KEY", "x")
	t.Setenv("OLLAMA_API_KEY", "x")
	t.Setenv("AWS_SESSION_TOKEN", "x")
	t.Setenv("GITHUB_TOKEN", "x")
	t.Setenv("NORMA_FOO", "ok")
	env := Environ()
	for _, k := range []string{"ANTHROPIC_API_KEY", "OLLAMA_API_KEY", "AWS_SESSION_TOKEN"} {
		if has(env, k) {
			t.Fatalf("%s leaked", k)
		}
	}
	for _, k := range []string{"GITHUB_TOKEN", "NORMA_FOO", "PATH"} {
		if !has(env, k) {
			t.Fatalf("%s wrongly dropped", k)
		}
	}
}

func TestIsSecret(t *testing.T) {
	for n, want := range map[string]bool{"openai_api_key": true, "PATH": false, "HOME": false, "DB_PASSWORD": true, "TOKENIZERS_PARALLELISM": false} {
		if IsSecret(n) != want {
			t.Errorf("IsSecret(%q) != %v", n, want)
		}
	}
}

func TestScrubDropsURLCredentialsAndDBPasswords(t *testing.T) {
	t.Setenv(ModeEnv, "secrets")
	t.Setenv(AllowEnv, "KEEP_URL")
	drop := map[string]string{
		"DATABASE_URL":       "postgres://app:s3cret@db:5432/app",
		"HTTP_PROXY":         "http://user:pw@proxy.example:3128",
		"https_proxy":        "http://user:pw@proxy.example:3128",
		"APP_DSN":            "mysql://root:pw@tcp(db)/x",
		"PGPASSWORD":         "pw",
		"MYSQL_PWD":          "pw",
		"SIGNING_PASSPHRASE": "pw",
	}
	keep := map[string]string{
		"PLAIN_URL":  "https://example.com/path",
		"USER_ONLY":  "https://user@example.com/x",
		"EMAIL":      "someone@example.com",
		"NORMA_NOTE": "see http://a/b@c",
		"KEEP_URL":   "http://u:p@h/ allowed explicitly",
	}
	for k, v := range drop {
		t.Setenv(k, v)
	}
	for k, v := range keep {
		t.Setenv(k, v)
	}
	env := Environ()
	for k := range drop {
		if has(env, k) {
			t.Errorf("%s leaked", k)
		}
	}
	for k := range keep {
		if !has(env, k) {
			t.Errorf("%s wrongly dropped", k)
		}
	}
}

func TestHasURLCredentials(t *testing.T) {
	for v, want := range map[string]bool{
		"postgres://u:p@h/db":   true,
		"http://u:p@h:1":        true,
		"redis://:pw@h:6379":    true,
		"https://example.com":   false,
		"https://u@example.com": false,
		"u:p@h":                 false,
		"":                      false,
	} {
		if got := HasURLCredentials(v); got != want {
			t.Errorf("%q: got %v want %v", v, got, want)
		}
	}
}
