package mcp

import (
	"fmt"
	"os"
	"sort"
	"strings"
)

// AllowEnv is a comma-separated list of variable names that may be set in an MCP
// server's env even though they are on the dangerous list (see validateEnv).
const AllowEnv = "NORMA_MCP_ENV_ALLOW"

// dangerousEnvExact are variables that make a child process load or run code
// chosen by whoever sets them. An MCP server's env map is configuration; if a
// model can edit that configuration, these names turn the edit into code
// execution in the next server that starts.
var dangerousEnvExact = map[string]bool{
	"PATH": true, "IFS": true, "BASH_ENV": true, "ENV": true,
	"NODE_OPTIONS": true, "NODE_PATH": true,
	"PYTHONSTARTUP": true, "PYTHONPATH": true, "PYTHONHOME": true,
	"PERL5OPT": true, "PERL5LIB": true, "RUBYOPT": true, "RUBYLIB": true,
	"JAVA_TOOL_OPTIONS": true, "_JAVA_OPTIONS": true, "JDK_JAVA_OPTIONS": true,
	"GCONV_PATH": true,
}

// dangerousEnvPrefixes cover the dynamic-linker families (LD_PRELOAD,
// LD_LIBRARY_PATH, DYLD_INSERT_LIBRARIES, ...).
var dangerousEnvPrefixes = []string{"LD_", "DYLD_"}

// validateEnv rejects env names that are malformed (empty, containing "=",
// NUL or whitespace) or on the dangerous list, unless named in NORMA_MCP_ENV_ALLOW.
// Names are compared case-insensitively. Values are not inspected.
func validateEnv(server string, env map[string]string) error {
	allow := map[string]bool{}
	for _, a := range strings.Split(os.Getenv(AllowEnv), ",") {
		if a = strings.ToUpper(strings.TrimSpace(a)); a != "" {
			allow[a] = true
		}
	}
	var bad []string
	names := make([]string, 0, len(env))
	for k := range env {
		names = append(names, k)
	}
	sort.Strings(names)
	for _, k := range names {
		if k == "" || strings.ContainsAny(k, "=\x00 \t\r\n") {
			return fmt.Errorf("mcp server %q: invalid env variable name %q", server, k)
		}
		u := strings.ToUpper(k)
		if allow[u] {
			continue
		}
		if dangerousEnvExact[u] {
			bad = append(bad, k)
			continue
		}
		for _, p := range dangerousEnvPrefixes {
			if strings.HasPrefix(u, p) {
				bad = append(bad, k)
				break
			}
		}
	}
	if len(bad) > 0 {
		return fmt.Errorf("mcp server %q: env variable(s) %s can change what code the server runs and are refused; list a name in %s to allow it",
			server, strings.Join(bad, ", "), AllowEnv)
	}
	return nil
}
