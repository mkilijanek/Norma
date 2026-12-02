package tool

import (
	"errors"
	"fmt"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"strings"
)

// WebFetchStrictEnv enables the strict WebFetch network mode (see
// WebFetchConfig.Strict) when set to 1/true/yes.
const WebFetchStrictEnv = "NORMA_WEBFETCH_STRICT"

// ErrWebFetchStrictPolicy is returned for a strict WebFetch configuration that
// supplies no Proxy and no DialContext: strict mode never invents a policy.
var ErrWebFetchStrictPolicy = errors.New("webfetch strict network mode requires a host-supplied Proxy or DialContext (environment proxy variables are ignored)")

func (cfg WebFetchConfig) strict() bool {
	if cfg.Strict {
		return true
	}
	switch strings.ToLower(strings.TrimSpace(os.Getenv(WebFetchStrictEnv))) {
	case "1", "true", "yes", "on":
		return true
	}
	return false
}

// ValidateWebFetchConfig reports whether cfg can be applied. agentcore calls it
// so that a strict configuration without a policy fails session creation instead
// of surfacing as a tool error on first use.
func ValidateWebFetchConfig(cfg WebFetchConfig) error { return validateFetchConfig(cfg) }

// newStrictClient builds the strict-mode client: only the configured proxy (never
// the environment's), only the host's dialer, no guard inferred from the
// environment, and a redirect policy that every hop passes.
func newStrictClient(cfg WebFetchConfig) *http.Client {
	var tr *http.Transport
	if d, ok := http.DefaultTransport.(*http.Transport); ok {
		tr = d.Clone() // keeps the stock timeouts and HTTP/2
	} else {
		tr = &http.Transport{}
	}
	tr.Proxy = nil // HTTP_PROXY and friends are deliberately ignored
	if cfg.Proxy != "" {
		if pu, err := url.Parse(cfg.Proxy); err == nil {
			tr.Proxy = http.ProxyURL(pu)
		}
	}
	if cfg.DialContext != nil {
		tr.DialContext = cfg.DialContext
		tr.DisableKeepAlives = true // every request goes through the host's dialer
	}
	applyTLS(tr, cfg)
	return &http.Client{Transport: tr, CheckRedirect: strictRedirect(cfg)}
}

// strictRedirect is the strict-mode redirect policy. Setting CheckRedirect turns
// off net/http's own hop limit, so it is re-imposed here.
func strictRedirect(cfg WebFetchConfig) func(*http.Request, []*http.Request) error {
	allow := cfg.AllowPrivate
	return func(req *http.Request, via []*http.Request) error {
		if len(via) >= 10 {
			return errors.New("webfetch: stopped after 10 redirects")
		}
		if why := strictDestinationDenied(req.URL.Hostname(), allow || allowPrivateEnv()); why != "" {
			return fmt.Errorf("webfetch strict network mode: redirect to %s refused: %s", req.URL.Redacted(), why)
		}
		if cfg.CheckRedirect != nil {
			return cfg.CheckRedirect(req, via)
		}
		return nil
	}
}

// strictDestinationDenied returns why a literal destination is refused, or "".
// It only looks at what is written in the URL (a literal IP, or "localhost");
// names are resolved by the proxy or the dialer, which is where enforcement has
// to happen. It is defence in depth, not a substitute for egress policy.
func strictDestinationDenied(host string, allowPrivate bool) string {
	if allowPrivate {
		return ""
	}
	h := strings.ToLower(strings.TrimSuffix(host, "."))
	if h == "localhost" || strings.HasSuffix(h, ".localhost") {
		return "loopback host name"
	}
	if i := strings.IndexByte(h, '%'); i >= 0 {
		h = h[:i] // IPv6 zone
	}
	if ip, err := netip.ParseAddr(h); err == nil && blockedAddr(ip) {
		return "non-public address " + ip.String() + " (set AllowPrivate or " + WebFetchAllowPrivateEnv + "=1 to allow)"
	}
	return ""
}
