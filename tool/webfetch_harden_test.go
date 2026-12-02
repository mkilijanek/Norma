package tool

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"unicode/utf8"
)

func fetchHTML(t *testing.T, page string, extract bool) string {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("content-type", "text/html")
		w.Write([]byte(page))
	}))
	defer srv.Close()
	raw, _ := json.Marshal(map[string]any{"url": srv.URL, "extract": extract})
	res, err := NewWebFetch(WebFetchConfig{}).Call(context.Background(), raw, &ToolContext{})
	if err != nil {
		t.Fatal(err)
	}
	return res.Flatten()
}

func TestWebFetchSkipsHiddenElements(t *testing.T) {
	page := `<html><body>
<p>VISIBLE-ONE</p>
<p hidden>HIDDEN-ATTR</p>
<div aria-hidden="TRUE">HIDDEN-ARIA</div>
<div aria-hidden=" true ">HIDDEN-ARIA-SPACED</div>
<span style="color:red;  DISPLAY :  NONE ;">HIDDEN-DISPLAY</span>
<span style="visibility:hidden">HIDDEN-VIS</span>
<span style="Visibility : Hidden !important">HIDDEN-VIS-ODD</span>
<p style="color:red;font-weight:bold">VISIBLE-STYLED</p>
<p aria-hidden="false">VISIBLE-ARIA-FALSE</p>
<div hidden><p>HIDDEN-NESTED <b>DEEP</b></p></div>
</body></html>`
	out := fetchHTML(t, page, false)
	for _, want := range []string{"VISIBLE-ONE", "VISIBLE-STYLED", "VISIBLE-ARIA-FALSE"} {
		if !strings.Contains(out, want) {
			t.Errorf("visible text %q missing: %q", want, out)
		}
	}
	for _, bad := range []string{"HIDDEN-ATTR", "HIDDEN-ARIA", "HIDDEN-DISPLAY", "HIDDEN-VIS", "HIDDEN-NESTED", "DEEP"} {
		if strings.Contains(out, bad) {
			t.Errorf("hidden text %q rendered: %q", bad, out)
		}
	}
}

func TestWebFetchReconLabelledAndBounded(t *testing.T) {
	var sb strings.Builder
	sb.WriteString("<html><body><p>x</p>")
	for i := 0; i < 70; i++ {
		fmt.Fprintf(&sb, "<!-- comment-%02d -->", i)
	}
	sb.WriteString("</body></html>")
	out := fetchHTML(t, sb.String(), true)
	i := strings.Index(out, reconHeader)
	if i < 0 {
		t.Fatalf("no RECON section: %q", out)
	}
	recon := out[i:]
	lines := strings.SplitN(recon, "\n", 3)
	if lines[0] != reconHeader || lines[1] != reconNotice {
		t.Errorf("RECON header lines wrong: %q / %q", lines[0], lines[1])
	}
	if n := strings.Count(recon, "\n- comment-"); n != maxReconComments {
		t.Errorf("listed %d comments, want %d", n, maxReconComments)
	}
	if !strings.Contains(recon, "(20 more comments not shown)") {
		t.Errorf("missing overflow note: %q", recon)
	}
	if strings.Contains(recon, "comment-50") {
		t.Error("comment past the cap was listed")
	}
}

func TestWebFetchNoReconWhenNothingFound(t *testing.T) {
	out := fetchHTML(t, `<html><body><p>plain</p></body></html>`, true)
	if strings.Contains(out, "RECON") {
		t.Errorf("empty RECON section emitted: %q", out)
	}
}

func TestOneLineIsRuneSafe(t *testing.T) {
	// "€" is 3 bytes; cutting at 4 bytes lands inside the second one.
	got := oneLine("€€€€", 4)
	if !utf8.ValidString(got) {
		t.Fatalf("invalid UTF-8: %q", got)
	}
	if got != "€…" {
		t.Errorf("got %q", got)
	}
	if oneLine("short", 10) != "short" || oneLine("abcdef", 3) != "abc…" {
		t.Error("ASCII behaviour changed")
	}
}

func TestWebFetchReportsFailedBodyRead(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("content-type", "text/html")
		w.Header().Set("content-length", "5000")
		w.Write([]byte("<html><body><p>PARTIAL-PAGE</p>"))
		w.(http.Flusher).Flush()
		panic(http.ErrAbortHandler) // close the connection mid-body
	}))
	defer srv.Close()
	raw, _ := json.Marshal(map[string]any{"url": srv.URL})
	res, err := NewWebFetch(WebFetchConfig{}).Call(context.Background(), raw, &ToolContext{})
	if err != nil {
		t.Fatal(err)
	}
	out := res.Flatten()
	if !strings.Contains(out, "PARTIAL-PAGE") || !strings.Contains(out, "reading the response body failed") {
		t.Errorf("want partial content plus failure marker, got %q", out)
	}
	// A complete response carries no marker.
	if strings.Contains(fetchHTML(t, `<html><body>ok</body></html>`, false), "incomplete") {
		t.Error("marker on a complete response")
	}
}
