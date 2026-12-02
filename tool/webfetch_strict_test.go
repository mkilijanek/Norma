package tool

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func strictFetch(t *testing.T, cfg WebFetchConfig, url string) Result {
	t.Helper()
	run := webFetchRunner(cfg)
	in, _ := json.Marshal(map[string]any{"url": url})
	r, err := run(context.Background(), in, &ToolContext{})
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// target counts requests that reach it directly.
func strictTarget(t *testing.T) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	var n atomic.Int32
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n.Add(1)
		w.Header().Set("Content-Type", "text/plain")
		w.Write([]byte("direct-content"))
	}))
	t.Cleanup(s.Close)
	return s, &n
}

// strictDeadProxy returns a proxy URL nothing listens on (connection refused).
func strictDeadProxy(t *testing.T) string {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := l.Addr().String()
	l.Close()
	return "http://" + addr
}

// Strict mode needs a host-supplied policy; the environment is not one.
func TestStrictRequiresPolicy(t *testing.T) {
	t.Setenv("HTTP_PROXY", "http://127.0.0.1:9")
	cfg := WebFetchConfig{Strict: true}
	if err := ValidateWebFetchConfig(cfg); err != ErrWebFetchStrictPolicy {
		t.Fatalf("validate = %v", err)
	}
	r := strictFetch(t, cfg, "http://example.invalid/")
	if !r.IsError || !strings.Contains(r.Flatten(), "requires a host-supplied Proxy or DialContext") {
		t.Fatalf("tool must refuse: %q", r.Flatten())
	}
	// Either policy satisfies it.
	if err := ValidateWebFetchConfig(WebFetchConfig{Strict: true, Proxy: "http://127.0.0.1:3128"}); err != nil {
		t.Errorf("proxy policy: %v", err)
	}
	dial := func(context.Context, string, string) (net.Conn, error) { return nil, net.ErrClosed }
	if err := ValidateWebFetchConfig(WebFetchConfig{Strict: true, DialContext: dial}); err != nil {
		t.Errorf("dialer policy: %v", err)
	}
	// The env switch enables strict too.
	t.Setenv(WebFetchStrictEnv, "1")
	if err := ValidateWebFetchConfig(WebFetchConfig{}); err != ErrWebFetchStrictPolicy {
		t.Errorf("env strict without policy: %v", err)
	}
}

// A failing proxy never degrades to a direct request in strict mode, while the
// default mode still retries directly (so the test would notice a regression).
func TestStrictNoDirectFallback(t *testing.T) {
	srv, hits := strictTarget(t)
	proxy := strictDeadProxy(t)

	base := WebFetchConfig{Proxy: proxy, AllowPrivate: true}
	if r := strictFetch(t, base, srv.URL); r.IsError || !strings.Contains(r.Flatten(), "direct-content") || hits.Load() != 1 {
		t.Fatalf("control: default mode should retry directly, got %q (hits=%d)", r.Flatten(), hits.Load())
	}
	hits.Store(0)

	strict := WebFetchConfig{Proxy: proxy, AllowPrivate: true, Strict: true}
	r := strictFetch(t, strict, srv.URL)
	if !r.IsError || strings.Contains(r.Flatten(), "direct-content") {
		t.Fatalf("strict must fail: %q", r.Flatten())
	}
	if !strings.Contains(r.Flatten(), "not retried without the proxy") {
		t.Errorf("error should say why: %q", r.Flatten())
	}
	if hits.Load() != 0 {
		t.Fatalf("the target received %d direct request(s) in strict mode", hits.Load())
	}
	// DisableDirectRetry=false (the default) does not re-enable it.
	if d := newDirectClient(strict); d != nil {
		t.Error("strict mode must not have a direct client")
	}
}

// Environment proxy variables are ignored; only the configured policy applies.
// (net/http never proxies loopback targets, so the fixture uses a made-up host
// name that the test's dialer maps to the real server.)
func TestStrictIgnoresEnvironmentProxy(t *testing.T) {
	srv, hits := strictTarget(t)
	var envProxyHits atomic.Int32
	envProxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		envProxyHits.Add(1)
		w.Header().Set("Content-Type", "text/plain")
		w.Write([]byte("via-env-proxy"))
	}))
	defer envProxy.Close()
	t.Setenv("HTTP_PROXY", envProxy.URL)
	t.Setenv("http_proxy", envProxy.URL)
	t.Setenv("NO_PROXY", "")
	t.Setenv("no_proxy", "")

	var dials atomic.Int32
	dialer := &net.Dialer{}
	dial := func(ctx context.Context, n, a string) (net.Conn, error) {
		dials.Add(1)
		if strings.HasPrefix(a, "envtest.example") {
			a = srv.Listener.Addr().String() // the "real" origin
		}
		return dialer.DialContext(ctx, n, a)
	}

	// Structural check (net/http reads the proxy environment once per process, so
	// a behavioural control is not repeatable): the strict transport has no proxy
	// function at all unless one is configured, while the default client keeps the
	// environment one.
	if tr, ok := newStrictClient(WebFetchConfig{Strict: true, DialContext: dial}).Transport.(*http.Transport); !ok || tr.Proxy != nil {
		t.Fatal("the strict transport must not consult the proxy environment")
	}
	if tr, ok := newFetchClient(WebFetchConfig{AllowPrivate: true, DialContext: dial}).Transport.(*http.Transport); !ok || tr.Proxy == nil {
		t.Fatal("control: the default transport keeps ProxyFromEnvironment")
	}
	hits.Store(0)

	r := strictFetch(t, WebFetchConfig{Strict: true, AllowPrivate: true, DialContext: dial}, "http://envtest.example/")
	if r.IsError || !strings.Contains(r.Flatten(), "direct-content") {
		t.Fatalf("got %q", r.Flatten())
	}
	if envProxyHits.Load() != 0 {
		t.Fatalf("the environment proxy was used %d time(s) in strict mode", envProxyHits.Load())
	}
	if hits.Load() != 1 || dials.Load() == 0 {
		t.Errorf("the origin should be reached through the host's dialer (hits=%d dials=%d)", hits.Load(), dials.Load())
	}
}

// A redirect toward a metadata/private address is refused before it is sent to
// the proxy; the host's own CheckRedirect still runs for allowed hops.
func TestStrictRedirectPolicy(t *testing.T) {
	t.Setenv(WebFetchAllowPrivateEnv, "") // the test binary sets it process-wide
	var seen []string
	var proxyHits atomic.Int32
	proxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		proxyHits.Add(1)
		seen = append(seen, r.URL.String())
		switch {
		case strings.Contains(r.URL.String(), "/to-metadata"):
			http.Redirect(w, r, "http://169.254.169.254/latest/meta-data/", http.StatusFound)
		case strings.Contains(r.URL.String(), "/to-localhost"):
			http.Redirect(w, r, "http://localhost:8080/admin", http.StatusFound)
		case strings.Contains(r.URL.String(), "/hop"):
			http.Redirect(w, r, "http://public.example/final", http.StatusFound)
		default:
			w.Header().Set("Content-Type", "text/plain")
			w.Write([]byte("final-content"))
		}
	}))
	defer proxy.Close()
	cfg := WebFetchConfig{Strict: true, Proxy: proxy.URL}

	for _, path := range []string{"/to-metadata", "/to-localhost"} {
		proxyHits.Store(0)
		r := strictFetch(t, cfg, "http://public.example"+path)
		if !r.IsError || !strings.Contains(r.Flatten(), "redirect to") || !strings.Contains(r.Flatten(), "refused") {
			t.Errorf("%s: %q", path, r.Flatten())
		}
		if proxyHits.Load() != 1 {
			t.Errorf("%s: the proxy saw %d requests; the redirect target must never be requested", path, proxyHits.Load())
		}
	}

	// A normal redirect works and the host policy sees the hop.
	var hops atomic.Int32
	cfg.CheckRedirect = func(*http.Request, []*http.Request) error { hops.Add(1); return nil }
	if r := strictFetch(t, cfg, "http://public.example/hop"); r.IsError || !strings.Contains(r.Flatten(), "final-content") {
		t.Fatalf("allowed redirect: %q", r.Flatten())
	}
	if hops.Load() != 1 {
		t.Errorf("host CheckRedirect ran %d times", hops.Load())
	}
	// ...and can veto.
	cfg.CheckRedirect = func(*http.Request, []*http.Request) error { return errors.New("host says no") }
	if r := strictFetch(t, cfg, "http://public.example/hop"); !r.IsError || !strings.Contains(r.Flatten(), "host says no") {
		t.Errorf("host veto: %q", r.Flatten())
	}
}

// Redirect loops are bounded (setting CheckRedirect removes net/http's limit).
func TestStrictRedirectHopLimit(t *testing.T) {
	t.Setenv(WebFetchAllowPrivateEnv, "") // the test binary sets it process-wide
	proxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "http://public.example/again", http.StatusFound)
	}))
	defer proxy.Close()
	r := strictFetch(t, WebFetchConfig{Strict: true, Proxy: proxy.URL}, "http://public.example/start")
	if !r.IsError || !strings.Contains(r.Flatten(), "stopped after 10 redirects") {
		t.Fatalf("got %q", r.Flatten())
	}
}

// A denied literal destination is refused before any request leaves; AllowPrivate
// opts out explicitly.
func TestStrictDeniedDestinations(t *testing.T) {
	t.Setenv(WebFetchAllowPrivateEnv, "") // the test binary sets it process-wide
	var proxyHits atomic.Int32
	proxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		proxyHits.Add(1)
		w.Header().Set("Content-Type", "text/plain")
		w.Write([]byte("proxied"))
	}))
	defer proxy.Close()
	cfg := WebFetchConfig{Strict: true, Proxy: proxy.URL}
	for _, u := range []string{
		"http://169.254.169.254/latest/meta-data/",
		"http://127.0.0.1:8080/",
		"http://[::1]:8080/",
		"http://10.1.2.3/",
		"http://100.64.0.1/",
		"http://localhost/",
		"http://svc.localhost/",
	} {
		r := strictFetch(t, cfg, u)
		if !r.IsError || !strings.Contains(r.Flatten(), "strict network mode refuses") {
			t.Errorf("%s: %q", u, r.Flatten())
		}
	}
	if proxyHits.Load() != 0 {
		t.Fatalf("the proxy saw %d request(s) for denied destinations", proxyHits.Load())
	}
	cfg.AllowPrivate = true
	if r := strictFetch(t, cfg, "http://10.1.2.3/"); r.IsError || !strings.Contains(r.Flatten(), "proxied") {
		t.Errorf("AllowPrivate: %q", r.Flatten())
	}
}

// Default behaviour is unchanged: no strict mode without the option or env.
func TestNonStrictBehaviourUnchanged(t *testing.T) {
	if (WebFetchConfig{}).strict() {
		t.Fatal("strict must be opt-in")
	}
	if err := ValidateWebFetchConfig(WebFetchConfig{}); err != nil {
		t.Fatal(err)
	}
	if newDirectClient(WebFetchConfig{Proxy: "http://127.0.0.1:3128"}) == nil {
		t.Error("the default mode keeps its direct retry")
	}
}
