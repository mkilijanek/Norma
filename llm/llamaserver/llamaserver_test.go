package llamaserver

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mkilijanek/Norma/llm"
)

// fake is an httptest llama-server. Handlers can be overridden per test.
type fake struct {
	t *testing.T

	mu         sync.Mutex
	models     string // GET /v1/models body
	props      string // GET /props body ("" = 404)
	slotStatus map[string]int
	slotBody   map[string]string
	chats      []map[string]any // decoded chat bodies
	slotCalls  []slotCall
	auth       []string
	chat       http.HandlerFunc // optional override
	// slotHook, when set, runs for every slot action before the answer is
	// written (e.g. to block until the client gives up).
	slotHook func(r *http.Request, action string)
}

type slotCall struct {
	slot     int
	action   string
	filename string
}

const tmpl = "{% for m in messages %}{{ m.content }}{% endfor %}"

func newFake(t *testing.T) (*fake, *httptest.Server) {
	f := &fake{
		t:          t,
		models:     `{"object":"list","data":[{"id":"tiny.gguf","object":"model"}]}`,
		props:      `{"chat_template":` + strconv.Quote(tmpl) + `,"total_slots":2,"build_info":"b1-abc"}`,
		slotStatus: map[string]int{},
		slotBody:   map[string]string{},
	}
	srv := httptest.NewServer(f)
	t.Cleanup(srv.Close)
	return f, srv
}

func (f *fake) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	f.auth = append(f.auth, r.Header.Get("Authorization"))
	f.mu.Unlock()
	switch {
	case r.Method == http.MethodGet && r.URL.Path == "/v1/models":
		f.mu.Lock()
		body := f.models
		f.mu.Unlock()
		io.WriteString(w, body)
	case r.Method == http.MethodGet && r.URL.Path == "/props":
		f.mu.Lock()
		body := f.props
		f.mu.Unlock()
		if body == "" {
			http.NotFound(w, r)
			return
		}
		io.WriteString(w, body)
	case r.Method == http.MethodPost && strings.HasPrefix(r.URL.Path, "/slots/"):
		id, err := strconv.Atoi(strings.TrimPrefix(r.URL.Path, "/slots/"))
		if err != nil {
			http.Error(w, "bad slot", http.StatusBadRequest)
			return
		}
		var in struct{ Filename string }
		_ = json.NewDecoder(r.Body).Decode(&in)
		action := r.URL.Query().Get("action")
		f.mu.Lock()
		f.slotCalls = append(f.slotCalls, slotCall{id, action, in.Filename})
		status, body, hook := f.slotStatus[action], f.slotBody[action], f.slotHook
		f.mu.Unlock()
		if hook != nil {
			hook(r, action)
		}
		if status == 0 {
			status = 200
		}
		if body == "" {
			body = `{"id_slot":` + strconv.Itoa(id) + `,"filename":` + strconv.Quote(in.Filename) + `}`
		}
		w.WriteHeader(status)
		io.WriteString(w, body)
	case r.Method == http.MethodPost && r.URL.Path == "/v1/chat/completions":
		raw, _ := io.ReadAll(r.Body)
		var m map[string]any
		if err := json.Unmarshal(raw, &m); err != nil {
			f.t.Errorf("chat body not JSON: %v", err)
		}
		f.mu.Lock()
		f.chats = append(f.chats, m)
		h := f.chat
		f.mu.Unlock()
		if h != nil {
			h(w, r)
			return
		}
		if m["stream"] == true {
			io.WriteString(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n")
			io.WriteString(w, "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
			io.WriteString(w, "data: [DONE]\n\n")
			return
		}
		io.WriteString(w, `{"choices":[{"index":0,"message":{"role":"assistant","content":"x"},"finish_reason":"length"}],"usage":{"prompt_tokens":3,"completion_tokens":1}}`)
	default:
		http.NotFound(w, r)
	}
}

func (f *fake) lastChat() map[string]any {
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.chats) == 0 {
		f.t.Fatal("no chat request")
	}
	return f.chats[len(f.chats)-1]
}

func (f *fake) calls(action string) []slotCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []slotCall
	for _, c := range f.slotCalls {
		if c.action == action {
			out = append(out, c)
		}
	}
	return out
}

func mustNew(t *testing.T, cfg Config) *Provider {
	t.Helper()
	p, err := New(context.Background(), cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return p
}

func text(t *testing.T, p llm.Provider, ctx context.Context, req llm.CompletionRequest) string {
	t.Helper()
	var acc llm.Accumulator
	for ev, err := range p.Stream(ctx, req) {
		if err != nil {
			t.Fatalf("stream: %v", err)
		}
		acc.Add(ev)
	}
	return acc.Message().Text()
}

var req2 = llm.CompletionRequest{
	System:   []string{"sys"},
	Messages: []llm.Message{llm.UserText("a"), llm.UserText("b")},
}

func TestNewRejectsBadConfig(t *testing.T) {
	for _, u := range []string{"", "ftp://h", "127.0.0.1:8080", "http://", "http://h/?x=1", "://bad"} {
		if _, err := New(context.Background(), Config{BaseURL: u}); err == nil {
			t.Errorf("BaseURL %q: want error", u)
		}
	}
}

func TestNewMetadataErrors(t *testing.T) {
	cases := []struct {
		name, models, model, want string
	}{
		{"malformed", `{"data":[`, "", "malformed"},
		{"wrong type", `{"data":"x"}`, "", "malformed"},
		{"empty list", `{"data":[]}`, "", "no model"},
		{"blank ids", `{"data":[{"id":""}]}`, "", "no model"},
		{"ambiguous", `{"data":[{"id":"a"},{"id":"b"}]}`, "", "set Config.Model"},
		{"unlisted", `{"data":[{"id":"a"}]}`, "other", "not listed"},
		{"oversized", `{"data":[{"id":"a","pad":"` + strings.Repeat("x", maxMetaBytes) + `"}]}`, "", "exceeds"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			f, srv := newFake(t)
			f.models = c.models
			_, err := New(context.Background(), Config{BaseURL: srv.URL, Model: c.model})
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("err=%v, want %q", err, c.want)
			}
		})
	}
	t.Run("status", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { http.Error(w, "loading", http.StatusServiceUnavailable) }))
		defer srv.Close()
		if _, err := New(context.Background(), Config{BaseURL: srv.URL}); err == nil || !strings.Contains(err.Error(), "503") {
			t.Fatalf("err=%v", err)
		}
	})
	t.Run("picks listed model", func(t *testing.T) {
		f, srv := newFake(t)
		f.models = `{"data":[{"id":"a"},{"id":"b"}]}`
		p := mustNew(t, Config{BaseURL: srv.URL + "/", Model: "b"})
		if p.ModelIdentity().Model != "b" {
			t.Fatalf("model=%q", p.ModelIdentity().Model)
		}
		text(t, p, context.Background(), req2)
		if f.lastChat()["model"] != "b" {
			t.Fatalf("model sent=%v", f.lastChat()["model"])
		}
	})
}

func TestIdentity(t *testing.T) {
	f, srv := newFake(t)
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "sha256:aa"})
	id := p.ModelIdentity()
	if !id.Complete() || id.Adapter != AdapterName || id.Model != "tiny.gguf" || id.Revision != "sha256:aa" {
		t.Fatalf("identity=%+v", id)
	}
	if id.Tokenizer != "gguf:sha256:aa@llama.cpp:b1-abc" || !strings.HasPrefix(id.Template, "sha256:") || len(id.Template) != 7+64 {
		t.Fatalf("identity=%+v", id)
	}
	if llm.IdentityOf(p) != id {
		t.Fatal("IdentityOf differs")
	}

	// No pinned revision: the tokenizer stays unknown.
	if id := mustNew(t, Config{BaseURL: srv.URL}).ModelIdentity(); id.Tokenizer != "" || id.Complete() {
		t.Fatalf("unpinned identity=%+v", id)
	}
	// Malformed, partial or missing /props: construction succeeds, fields unknown.
	for _, props := range []string{"", "{", `{"chat_template":7,"build_info":["x"],"total_slots":"2"}`, `[1,2]`} {
		f.props = props
		id := mustNew(t, Config{BaseURL: srv.URL, Revision: "r"}).ModelIdentity()
		if id.Template != "" || id.Tokenizer != "" || id.Model != "tiny.gguf" {
			t.Fatalf("props %q: identity=%+v", props, id)
		}
	}
}

func TestNoEnvironmentKey(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "sk-secret")
	t.Setenv("OPENAI_BASE_URL", "http://example.invalid")
	f, srv := newFake(t)
	p := mustNew(t, Config{BaseURL: srv.URL})
	if got := text(t, p, context.Background(), req2); got != "hi" {
		t.Fatalf("text=%q", got)
	}
	if _, _, _, err := p.Complete(context.Background(), req2); err != nil {
		t.Fatal(err)
	}
	for _, a := range f.auth {
		if a != "" {
			t.Fatalf("Authorization sent without a configured key: %q", a)
		}
	}

	f.auth = nil
	p = mustNew(t, Config{BaseURL: srv.URL, APIKey: "host-key"})
	text(t, p, context.Background(), req2)
	for _, a := range f.auth {
		if a != "Bearer host-key" {
			t.Fatalf("Authorization=%q", a)
		}
	}
}

func TestStreamUnpinnedByDefault(t *testing.T) {
	f, srv := newFake(t)
	p := mustNew(t, Config{BaseURL: srv.URL})
	text(t, p, context.Background(), req2)
	m := f.lastChat()
	if _, ok := m["id_slot"]; ok {
		t.Fatalf("id_slot sent without checkpoint: %v", m)
	}
	if _, ok := m["cache_prompt"]; ok {
		t.Fatalf("cache_prompt sent without checkpoint: %v", m)
	}
}

type telemetrySink struct {
	mu   sync.Mutex
	recs []llm.CallTelemetry
}

func (s *telemetrySink) ObserveCall(c llm.CallTelemetry) {
	s.mu.Lock()
	s.recs = append(s.recs, c)
	s.mu.Unlock()
}

// Telemetry is passed to the generation adapter only; the provider's own
// capability report is unchanged by it.
func TestTelemetryPassthrough(t *testing.T) {
	_, srv := newFake(t)
	sink := &telemetrySink{}
	p := mustNew(t, Config{BaseURL: srv.URL, Telemetry: sink})
	text(t, p, context.Background(), req2)
	sink.mu.Lock()
	defer sink.mu.Unlock()
	if len(sink.recs) != 1 || sink.recs[0].Format != llm.FormatOpenAI || sink.recs[0].Outcome != llm.CallOK || !sink.recs[0].Stream {
		t.Fatalf("records = %+v", sink.recs)
	}
	if c := llm.CapabilitiesOf(p); c.CacheReadTokens != llm.CapabilityUnknown || c.CacheBreakpoints != llm.CapabilityNo {
		t.Fatalf("capabilities = %+v", c)
	}
}

func TestStreamToolCall(t *testing.T) {
	f, srv := newFake(t)
	f.chat = func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"Read","arguments":"{\"p\":1}"}}]}}]}`+"\n\n")
		io.WriteString(w, `data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`+"\n\ndata: [DONE]\n\n")
	}
	p := mustNew(t, Config{BaseURL: srv.URL})
	var acc llm.Accumulator
	for ev, err := range p.Stream(context.Background(), req2) {
		if err != nil {
			t.Fatal(err)
		}
		acc.Add(ev)
	}
	tu := acc.Message().ToolUses()
	if len(tu) != 1 || tu[0].Name != "Read" || string(tu[0].Input) != `{"p":1}` {
		t.Fatalf("tool uses=%+v", tu)
	}
}

func TestStreamMalformedAndOversized(t *testing.T) {
	f, srv := newFake(t)
	f.chat = func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "data: "+strings.Repeat("x", 4096)+"\n\n")
	}
	p := mustNew(t, Config{BaseURL: srv.URL, MaxStreamLineBytes: 1024, MaxStreamEventBytes: 2048})
	var got error
	for _, err := range p.Stream(context.Background(), req2) {
		if err != nil {
			got = err
		}
	}
	if !errors.Is(got, llm.ErrSSETooLarge) {
		t.Fatalf("err=%v, want ErrSSETooLarge", got)
	}

	f.chat = func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":"bad template"}`, http.StatusBadRequest)
	}
	got = nil
	for _, err := range p.Stream(context.Background(), req2) {
		if err != nil {
			got = err
		}
	}
	if got == nil || !strings.Contains(got.Error(), "400") {
		t.Fatalf("err=%v", got)
	}
}

func TestStreamCancel(t *testing.T) {
	f, srv := newFake(t)
	released := make(chan struct{})
	f.chat = func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n")
		w.(http.Flusher).Flush()
		<-r.Context().Done() // never finishes on its own
		close(released)
	}
	p := mustNew(t, Config{BaseURL: srv.URL, MaxRetries: -1})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var gotErr error
	n := 0
	for ev, err := range p.Stream(ctx, req2) {
		if err != nil {
			gotErr = err
			break
		}
		if ev.Type == llm.SETextDelta {
			n++
			cancel()
		}
	}
	if n != 1 || gotErr == nil {
		t.Fatalf("deltas=%d err=%v", n, gotErr)
	}
	select {
	case <-released:
	case <-time.After(5 * time.Second):
		t.Fatal("server request not cancelled")
	}
}

func TestCheckpointsDisabled(t *testing.T) {
	_, srv := newFake(t)
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r"})
	if c := llm.CapabilitiesOf(p); c.Checkpoints != llm.CapabilityNo || c.CheckpointFork != llm.CapabilityNo || c.CacheBreakpoints != llm.CapabilityNo || c.CacheReadTokens != llm.CapabilityUnknown {
		t.Fatalf("caps=%+v", c)
	}
	ctx := context.Background()
	if _, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"}); !errors.Is(err, llm.ErrCheckpointUnsupported) {
		t.Fatalf("create err=%v", err)
	}
	cp := llm.Checkpoint{ID: "x"}
	if err := p.RestoreCheckpoint(ctx, cp); !errors.Is(err, llm.ErrCheckpointUnsupported) {
		t.Fatal(err)
	}
	if _, err := p.ForkCheckpoint(ctx, cp); !errors.Is(err, llm.ErrCheckpointUnsupported) {
		t.Fatal(err)
	}
	if err := p.ReleaseCheckpoint(ctx, cp); !errors.Is(err, llm.ErrCheckpointUnsupported) {
		t.Fatal(err)
	}
}

func TestCheckpointIncompleteIdentity(t *testing.T) {
	f, srv := newFake(t)
	p := mustNew(t, Config{BaseURL: srv.URL, SlotCheckpoints: true}) // no Revision
	if c := p.Capabilities(); c.Checkpoints != llm.CapabilityUnknown {
		t.Fatalf("caps=%+v", c)
	}
	_, err := p.CreateCheckpoint(context.Background(), llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"})
	if !errors.Is(err, llm.ErrCheckpointUnsupported) {
		t.Fatalf("err=%v", err)
	}
	if len(f.chats) != 0 || len(f.slotCalls) != 0 {
		t.Fatal("server touched for an unusable checkpoint")
	}
}

var fileRE = regexp.MustCompile(`^norma-[0-9a-f]{16}-[0-9]+\.bin$`)

func TestCheckpointLifecycle(t *testing.T) {
	f, srv := newFake(t)
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true})
	ctx := context.Background()

	cp, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k1"})
	if err != nil {
		t.Fatal(err)
	}
	if cp.ID == "" || cp.Prefix != "k1" || cp.Messages != 1 || cp.Identity != p.ModelIdentity() {
		t.Fatalf("cp=%+v", cp)
	}
	if c := p.Capabilities(); c.Checkpoints != llm.CapabilityYes || c.CheckpointFork != llm.CapabilityYes {
		t.Fatalf("caps=%+v", c)
	}
	// Prefill: only the covered prefix, one token, pinned and cached.
	pre := f.lastChat()
	if msgs := pre["messages"].([]any); len(msgs) != 2 { // system + first user message
		t.Fatalf("prefill messages=%v", msgs)
	}
	if pre["max_tokens"] != float64(1) || pre["cache_prompt"] != true || pre["stream"] != false {
		t.Fatalf("prefill body=%v", pre)
	}
	saves := f.calls("save")
	if len(saves) != 1 || !fileRE.MatchString(saves[0].filename) || pre["id_slot"] != float64(saves[0].slot) {
		t.Fatalf("saves=%+v id_slot=%v", saves, pre["id_slot"])
	}

	if err := p.RestoreCheckpoint(ctx, cp); err != nil {
		t.Fatal(err)
	}
	if len(f.calls("restore")) != 0 {
		t.Fatal("RestoreCheckpoint changed server state")
	}

	// A stream carrying the checkpoint restores its file and is pinned.
	if got := text(t, p, llm.WithCheckpoint(ctx, cp), req2); got != "hi" {
		t.Fatalf("text=%q", got)
	}
	rs := f.calls("restore")
	if len(rs) != 1 || rs[0].filename != saves[0].filename {
		t.Fatalf("restores=%+v", rs)
	}
	m := f.lastChat()
	if m["id_slot"] != float64(rs[0].slot) || m["cache_prompt"] != true || len(m["messages"].([]any)) != 3 {
		t.Fatalf("pinned body=%v", m)
	}
	// Complete takes the same path.
	if _, _, _, err := p.Complete(llm.WithCheckpoint(ctx, cp), req2); err != nil {
		t.Fatal(err)
	}
	if _, ok := f.lastChat()["id_slot"]; !ok {
		t.Fatal("Complete not pinned")
	}

	// Fork shares the file; each handle releases independently.
	fk, err := p.ForkCheckpoint(ctx, cp)
	if err != nil || fk.ID == cp.ID || fk.Prefix != cp.Prefix {
		t.Fatalf("fork=%+v err=%v", fk, err)
	}
	if err := p.ReleaseCheckpoint(ctx, cp); err != nil {
		t.Fatal(err)
	}
	if err := p.ReleaseCheckpoint(ctx, cp); !errors.Is(err, llm.ErrCheckpointStale) {
		t.Fatalf("double release err=%v", err)
	}
	if err := p.RestoreCheckpoint(ctx, cp); !errors.Is(err, llm.ErrCheckpointStale) {
		t.Fatalf("restore released err=%v", err)
	}
	if _, err := p.ForkCheckpoint(ctx, cp); !errors.Is(err, llm.ErrCheckpointStale) {
		t.Fatalf("fork released err=%v", err)
	}
	if err := p.RestoreCheckpoint(ctx, fk); err != nil {
		t.Fatalf("fork restore: %v", err)
	}
	// A released handle in ctx is ignored: nothing is restored, and the
	// complete request is still pinned to a pool slot.
	restores := len(f.calls("restore"))
	text(t, p, llm.WithCheckpoint(ctx, cp), req2)
	if n := len(f.calls("restore")); n != restores {
		t.Fatalf("released checkpoint restored (%d restores, want %d)", n, restores)
	}
	if m := f.lastChat(); m["id_slot"] == nil || len(m["messages"].([]any)) != 3 {
		t.Fatalf("request not pinned or incomplete: %v", m)
	}
	if err := p.ReleaseCheckpoint(ctx, fk); err != nil {
		t.Fatal(err)
	}
}

func TestCheckpointForgedHandle(t *testing.T) {
	_, srv := newFake(t)
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true})
	ctx := context.Background()
	cp, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 2, Prefix: "k"})
	if err != nil {
		t.Fatal(err)
	}
	bad := []llm.Checkpoint{
		{},
		{ID: cp.ID, Identity: cp.Identity, Prefix: "other", Messages: cp.Messages},
		{ID: cp.ID, Identity: llm.ModelIdentity{Adapter: "x", Model: "y", Tokenizer: "t", Template: "z"}, Prefix: cp.Prefix, Messages: cp.Messages},
		{ID: cp.ID, Identity: cp.Identity, Prefix: cp.Prefix, Messages: 1},
		{ID: "norma-0000000000000000-0.bin#1", Identity: cp.Identity, Prefix: cp.Prefix},
	}
	for i, b := range bad {
		if err := p.RestoreCheckpoint(ctx, b); !errors.Is(err, llm.ErrCheckpointStale) {
			t.Errorf("%d restore err=%v", i, err)
		}
		if err := p.ReleaseCheckpoint(ctx, b); !errors.Is(err, llm.ErrCheckpointStale) {
			t.Errorf("%d release err=%v", i, err)
		}
	}
	if err := p.ReleaseCheckpoint(ctx, cp); err != nil {
		t.Fatal(err)
	}
}

func TestCheckpointRequestValidation(t *testing.T) {
	_, srv := newFake(t)
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true})
	for _, r := range []llm.CheckpointRequest{
		{Request: req2, Messages: -1, Prefix: "k"},
		{Request: req2, Messages: 3, Prefix: "k"},
		{Request: req2, Messages: 1},
	} {
		if _, err := p.CreateCheckpoint(context.Background(), r); err == nil {
			t.Errorf("%+v: want error", r)
		}
	}
}

func TestSlotSaveNotImplemented(t *testing.T) {
	f, srv := newFake(t)
	f.slotStatus["save"] = 501
	f.slotBody["save"] = `{"error":{"code":501,"message":"This server does not support slots action.","type":"not_supported_error"}}`
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true})
	ctx := context.Background()
	_, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"})
	if !errors.Is(err, llm.ErrCheckpointUnsupported) {
		t.Fatalf("err=%v", err)
	}
	if c := p.Capabilities(); c.Checkpoints != llm.CapabilityNo || c.CheckpointFork != llm.CapabilityNo {
		t.Fatalf("caps=%+v", c)
	}
	n := len(f.chats)
	if _, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"}); !errors.Is(err, llm.ErrCheckpointUnsupported) {
		t.Fatalf("second err=%v", err)
	}
	if len(f.chats) != n {
		t.Fatal("prefill repeated after the server refused slots")
	}
}

func TestSlotSaveErrors(t *testing.T) {
	for _, c := range []struct {
		name   string
		status int
		body   string
	}{
		{"400", 400, `{"error":{"message":"Invalid filename"}}`},
		{"404", 404, "not found"},
		{"500", 500, "boom"},
		{"malformed", 200, "{"},
		{"error object", 200, `{"error":"x"}`},
	} {
		t.Run(c.name, func(t *testing.T) {
			f, srv := newFake(t)
			f.slotStatus["save"], f.slotBody["save"] = c.status, c.body
			p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true, MaxCheckpoints: 1})
			ctx := context.Background()
			_, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"})
			if err == nil || errors.Is(err, llm.ErrCheckpointUnsupported) {
				t.Fatalf("err=%v", err)
			}
			if st := p.Capabilities().Checkpoints; st != llm.CapabilityUnknown {
				t.Fatalf("state=%v", st)
			}
			// The failed create freed its file and slot.
			f.mu.Lock()
			f.slotStatus["save"], f.slotBody["save"] = 0, ""
			f.mu.Unlock()
			if _, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"}); err != nil {
				t.Fatalf("retry: %v", err)
			}
		})
	}
}

func TestPrefillError(t *testing.T) {
	f, srv := newFake(t)
	f.chat = func(w http.ResponseWriter, r *http.Request) { http.Error(w, "nope", http.StatusBadRequest) }
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true})
	if _, err := p.CreateCheckpoint(context.Background(), llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"}); err == nil {
		t.Fatal("want error")
	}
	if len(f.calls("save")) != 0 {
		t.Fatal("saved after failed prefill")
	}
}

// A failed slot restore never fails the request: it is sent complete, still
// pinned to the slot taken for it (the server only reuses cached tokens that
// match), and the slot goes back to the pool.
func TestSlotRestoreFallback(t *testing.T) {
	for _, status := range []int{400, 404, 500, 501} {
		t.Run(strconv.Itoa(status), func(t *testing.T) {
			f, srv := newFake(t)
			p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true})
			ctx := context.Background()
			cp, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"})
			if err != nil {
				t.Fatal(err)
			}
			f.mu.Lock()
			f.slotStatus["restore"], f.slotBody["restore"] = status, `{"error":{"message":"failed to restore"}}`
			f.mu.Unlock()
			if got := text(t, p, llm.WithCheckpoint(ctx, cp), req2); got != "hi" {
				t.Fatalf("text=%q", got)
			}
			m := f.lastChat()
			if _, ok := m["id_slot"]; !ok {
				t.Fatalf("not pinned after failed restore: %v", m)
			}
			if len(p.slots) != cap(p.slots) {
				t.Fatalf("slot leaked: %d of %d free", len(p.slots), cap(p.slots))
			}
			if len(m["messages"].([]any)) != 3 {
				t.Fatalf("request not complete: %v", m)
			}
			// The slot went back to the pool: a later create still works.
			if _, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 2, Prefix: "k2"}); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestCheckpointFileBudget(t *testing.T) {
	f, srv := newFake(t)
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true, MaxCheckpoints: 1})
	ctx := context.Background()
	r := llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"}
	cp, err := p.CreateCheckpoint(ctx, r)
	if err != nil {
		t.Fatal(err)
	}
	fk, _ := p.ForkCheckpoint(ctx, cp)
	if _, err := p.CreateCheckpoint(ctx, r); err == nil || !strings.Contains(err.Error(), "in use") {
		t.Fatalf("over budget err=%v", err)
	}
	p.ReleaseCheckpoint(ctx, cp)
	if _, err := p.CreateCheckpoint(ctx, r); err == nil {
		t.Fatal("file reused while a fork still refers to it")
	}
	p.ReleaseCheckpoint(ctx, fk)
	cp2, err := p.CreateCheckpoint(ctx, r)
	if err != nil {
		t.Fatal(err)
	}
	if cp2.ID == cp.ID {
		t.Fatal("handle id reused")
	}
	saves := f.calls("save")
	if len(saves) != 2 || saves[0].filename != saves[1].filename {
		t.Fatalf("file not reused: %+v", saves)
	}
	if err := p.RestoreCheckpoint(ctx, cp); !errors.Is(err, llm.ErrCheckpointStale) {
		t.Fatalf("old handle to reused file err=%v", err)
	}
}

func TestCheckpointCreateCancelled(t *testing.T) {
	f, srv := newFake(t)
	f.props = `{"chat_template":"t","build_info":"b","total_slots":1}`
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true})
	// Hold the only slot so create has to wait for it.
	slot := <-p.slots
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if _, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"}); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err=%v", err)
	}
	p.slots <- slot
	if _, err := p.CreateCheckpoint(context.Background(), llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"}); err != nil {
		t.Fatalf("after cancel: %v", err)
	}
}

func TestConcurrentSessions(t *testing.T) {
	_, srv := newFake(t)
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true, MaxCheckpoints: 4})
	var wg sync.WaitGroup
	errs := make(chan error, 16)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			ctx := context.Background()
			for i := 0; i < 5; i++ {
				cp, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: fmt.Sprint(g, i)})
				if err != nil {
					if strings.Contains(err.Error(), "in use") {
						continue // budget shared by all sessions
					}
					errs <- err
					return
				}
				for ev, err := range p.Stream(llm.WithCheckpoint(ctx, cp), req2) {
					_ = ev
					if err != nil {
						errs <- err
						return
					}
				}
				if err := p.ReleaseCheckpoint(ctx, cp); err != nil {
					errs <- err
					return
				}
			}
		}(g)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	if len(p.slots) != cap(p.slots) {
		t.Fatalf("slots leaked: %d of %d free", len(p.slots), cap(p.slots))
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, fl := range p.files {
		if fl.refs != 0 {
			t.Fatalf("file refs leaked: %+v", p.files)
		}
	}
	if len(p.live) != 0 {
		t.Fatalf("live handles leaked: %d", len(p.live))
	}
}
