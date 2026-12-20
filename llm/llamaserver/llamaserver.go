// Package llamaserver is an opt-in llm.Provider for an external, host-managed
// llama.cpp `llama-server` process (NCE-006, docs/adr/0002-native-ggml-backend-isolation.md).
//
// The package is pure Go and adds no dependency. It never downloads, launches
// or names a model file: the host starts a pinned llama-server with the GGUF
// file it chose and passes the server's base URL. Generation goes through the
// built-in OpenAI-compatible adapter (same SSE parser and size limits), with
// llama.cpp's slot extensions added only when slot checkpoints are on.
//
// The endpoint shapes used here (GET /props, GET /v1/models,
// POST /slots/{id}?action=save|restore, the id_slot and cache_prompt request
// fields) follow the llama.cpp server documentation and have not yet been
// verified against a pinned release; anything missing or malformed is treated
// as unknown.
package llamaserver

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"

	"github.com/mkilijanek/Norma/llm"
)

// AdapterName is the ModelIdentity.Adapter value this provider reports.
const AdapterName = "llama-server"

// DefaultMaxCheckpoints is the slot-file budget used when
// Config.MaxCheckpoints is 0.
const DefaultMaxCheckpoints = 8

// maxMetaBytes bounds every non-streaming response this package reads itself
// (metadata and slot actions). Generation responses use the llm limits.
const maxMetaBytes = 1 << 20

// maxErrText bounds the server text kept in an error message.
const maxErrText = 512

// Config configures a Provider. Only BaseURL is required.
type Config struct {
	// BaseURL is the llama-server root, e.g. "http://127.0.0.1:8080" (no /v1).
	// It must be an absolute http or https URL. There is no default and no
	// environment fallback.
	BaseURL string
	// APIKey is sent as a bearer token only when set (llama-server --api-key).
	// It is never read from the environment.
	APIKey string
	// Model selects the served model id. It must be one the server lists in
	// GET /v1/models; empty selects the only listed model and fails when the
	// server lists more than one.
	Model string
	// Revision pins the model weights, e.g. "sha256:<hex>" of the GGUF file
	// the host started the server with. The server does not report a digest,
	// so without it the tokenizer identity stays unknown and checkpoints can
	// never be valid (llm.Checkpoint.ValidFor needs a complete identity).
	Revision string
	// HTTPClient is used for every request. Nil uses a client cloned from
	// http.DefaultTransport.
	HTTPClient *http.Client
	// MaxRetries, MaxStreamLineBytes and MaxStreamEventBytes are passed to the
	// built-in OpenAI-compatible adapter (see llm.Config).
	MaxRetries          int
	MaxStreamLineBytes  int
	MaxStreamEventBytes int
	// Telemetry, when non-nil, is passed to the generation adapter as
	// llm.Config.Telemetry: one llm.CallTelemetry (Format "openai") per Stream
	// or Complete call. Checkpoint prefill calls are not reported. Nil = off.
	Telemetry llm.TelemetrySink
	// SlotCheckpoints enables llm.Checkpointer through llama-server slot
	// save/restore. The server must run with --slot-save-path; otherwise the
	// first create fails with llm.ErrCheckpointUnsupported and the capability
	// turns to "no". Off by default.
	//
	// With it on, the provider owns the server's slots: every Stream and
	// Complete call, and every checkpoint prefill, first takes a free slot
	// from the provider's slot pool (waiting until one is free or ctx ends)
	// and is pinned to it, so a slot restore or save never targets a slot
	// that one of the pool's own requests is using. Nothing else may send
	// requests to that server while checkpoints are on; providers that share
	// one server must share one SlotPool.
	SlotCheckpoints bool
	// SlotPool, when non-nil, is the pool of slot ids this provider shares
	// with every other provider built with the same pool. It must be used
	// for one server only. Nil gives the provider a pool of its own, which
	// is only safe when it is the server's only client. Ignored unless
	// SlotCheckpoints is on.
	SlotPool *SlotPool
	// MaxCheckpoints bounds the slot files this provider writes (and so the
	// live checkpoints). File names are reused once no handle refers to them.
	// 0 selects DefaultMaxCheckpoints.
	MaxCheckpoints int
}

// Provider talks to one llama-server. It implements llm.Provider,
// llm.CapabilityReporter, llm.IdentityReporter and llm.Checkpointer, and is
// safe for concurrent use.
type Provider struct {
	base     string
	client   *http.Client
	gen      llm.Provider // generation
	prefill  llm.Provider // checkpoint prefill (no empty-response retries)
	identity llm.ModelIdentity
	enabled  bool
	slots    chan int // free slot ids, used only for checkpoint work
	files    []slotFile
	nameBase string

	mu    sync.Mutex
	state llm.Capability
	live  map[string]handle
	seq   uint64
}

type slotFile struct {
	name string
	refs int // live handles plus in-flight restores
	// saved is what the server reported for the last save to this file
	// (n_saved tokens, n_written bytes); zero fields mean not reported.
	saved slotAck
}

type handle struct {
	file int
	cp   llm.Checkpoint
}

// New validates cfg, reads the server's metadata once and returns a Provider.
// It fails when the URL is invalid or the server lists no usable model.
func New(ctx context.Context, cfg Config) (*Provider, error) {
	base, err := parseBase(cfg.BaseURL)
	if err != nil {
		return nil, err
	}
	inner := cfg.HTTPClient
	if inner == nil {
		inner = &http.Client{Transport: http.DefaultTransport.(*http.Transport).Clone()}
	}
	rt := inner.Transport
	if rt == nil {
		rt = http.DefaultTransport
	}
	client := *inner
	client.Transport = &transport{next: rt, apiKey: cfg.APIKey}

	p := &Provider{base: base, client: &client, live: map[string]handle{}}

	models, err := p.models(ctx)
	if err != nil {
		return nil, err
	}
	model, err := pickModel(models, cfg.Model)
	if err != nil {
		return nil, err
	}
	props := p.props(ctx) // optional; missing fields stay unknown

	p.identity = llm.ModelIdentity{Adapter: AdapterName, Model: model, Revision: cfg.Revision}
	if props.chatTemplate != "" {
		sum := sha256.Sum256([]byte(props.chatTemplate))
		p.identity.Template = "sha256:" + hex.EncodeToString(sum[:])
	}
	if cfg.Revision != "" && props.buildInfo != "" {
		// The tokenizer is embedded in the GGUF file and run by the server
		// build, so both must be pinned for the identity to be exact.
		p.identity.Tokenizer = "gguf:" + cfg.Revision + "@llama.cpp:" + props.buildInfo
	}

	lc := llm.Config{
		Format:              llm.FormatOpenAI,
		BaseURL:             base + "/v1",
		APIKey:              cfg.APIKey, // empty is stripped by transport, never the environment's key
		Model:               model,
		HTTPClient:          p.client,
		MaxRetries:          cfg.MaxRetries,
		MaxStreamLineBytes:  cfg.MaxStreamLineBytes,
		MaxStreamEventBytes: cfg.MaxStreamEventBytes,
	}
	lc.Telemetry = cfg.Telemetry
	if p.gen, err = llm.NewProvider(lc); err != nil {
		return nil, err
	}
	lc.Telemetry = nil
	lc.EmptyResponseRetries = -1
	if p.prefill, err = llm.NewProvider(lc); err != nil {
		return nil, err
	}

	p.state = llm.CapabilityNo
	if cfg.SlotCheckpoints {
		p.enabled = true
		p.state = llm.CapabilityUnknown
		n := props.totalSlots
		if n < 1 {
			n = 1 // every server has slot 0
		}
		pool := cfg.SlotPool
		if pool == nil {
			pool = NewSlotPool()
		}
		if p.slots, err = pool.attach(base, n); err != nil {
			return nil, err
		}
		maxCk := cfg.MaxCheckpoints
		if maxCk <= 0 {
			maxCk = DefaultMaxCheckpoints
		}
		var rnd [8]byte
		if _, err := rand.Read(rnd[:]); err != nil {
			return nil, fmt.Errorf("llamaserver: %w", err)
		}
		p.nameBase = "norma-" + hex.EncodeToString(rnd[:])
		p.files = make([]slotFile, maxCk)
		for i := range p.files {
			p.files[i].name = p.nameBase + "-" + strconv.Itoa(i) + ".bin"
		}
	}
	return p, nil
}

// SlotPool is a set of free llama-server slot ids shared by the providers
// built with it (Config.SlotPool), so that concurrent clients of one server
// never pin two requests, or a request and a slot restore, to the same slot.
// The zero value is not usable; call NewSlotPool.
type SlotPool struct {
	mu   sync.Mutex
	base string
	ch   chan int
}

// NewSlotPool returns an empty pool. The first provider built with it sizes
// it from the server's total_slots (GET /props, 1 when not reported); every
// later provider must talk to the same server URL and see the same slot count.
func NewSlotPool() *SlotPool { return &SlotPool{} }

// attach sizes the pool on first use and returns its channel of free slots.
func (sp *SlotPool) attach(base string, n int) (chan int, error) {
	sp.mu.Lock()
	defer sp.mu.Unlock()
	if sp.ch == nil {
		sp.base = base
		sp.ch = make(chan int, n)
		for i := 0; i < n; i++ {
			sp.ch <- i
		}
		return sp.ch, nil
	}
	if sp.base != base {
		return nil, fmt.Errorf("llamaserver: slot pool belongs to %s, not %s", sp.base, base)
	}
	if cap(sp.ch) != n {
		return nil, fmt.Errorf("llamaserver: slot pool has %d slots, server reports %d", cap(sp.ch), n)
	}
	return sp.ch, nil
}

func parseBase(raw string) (string, error) {
	if raw == "" {
		return "", errors.New("llamaserver: BaseURL is required")
	}
	u, err := url.Parse(raw)
	if err != nil {
		return "", fmt.Errorf("llamaserver: invalid BaseURL: %w", err)
	}
	if (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return "", fmt.Errorf("llamaserver: BaseURL must be an absolute http or https URL, got %q", raw)
	}
	if u.RawQuery != "" || u.Fragment != "" {
		return "", errors.New("llamaserver: BaseURL must not carry a query or fragment")
	}
	return strings.TrimRight(u.String(), "/"), nil
}

// ModelIdentity implements llm.IdentityReporter. Fields the server did not
// report, or the host did not pin, are empty (unknown).
func (p *Provider) ModelIdentity() llm.ModelIdentity { return p.identity }

// Capabilities implements llm.CapabilityReporter.
func (p *Provider) Capabilities() llm.Capabilities {
	p.mu.Lock()
	st := p.state
	p.mu.Unlock()
	return llm.Capabilities{
		Checkpoints:      st,
		CheckpointFork:   st,
		CacheBreakpoints: llm.CapabilityNo,
	}
}

// Stream implements llm.Provider. With checkpoints off the request is sent
// unpinned. With them on it waits for a free slot of the pool and is pinned
// to it; when ctx carries a live checkpoint of this provider
// (llm.WithCheckpoint), its slot file is first restored into that slot. A
// failed restore only costs a full prefill: the request itself is always
// complete, and the server compares tokens before reusing any cached state.
// If ctx ends while waiting for a slot, the request is sent with that ctx and
// fails with its error.
//
// A stream that ends without a finish reason fails with ErrIncompleteStream
// instead of completing: llama-server ends every finished generation with
// one, so its absence means the server stopped early (for example after a
// device failure it reported as an SSE error frame). The built-in
// OpenAI-compatible parser would otherwise report such a stream as complete.
func (p *Provider) Stream(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		ctx, done := p.pin(ctx)
		defer done()
		for ev, err := range p.gen.Stream(ctx, req) {
			if err == nil && ev.Type == llm.SEMessageDelta && ev.StopReason == "" {
				yield(llm.StreamEvent{}, ErrIncompleteStream)
				return
			}
			if !yield(ev, err) {
				return
			}
		}
	}
}

// ErrIncompleteStream reports a generation stream that ended without a finish
// reason. Content already streamed is partial.
var ErrIncompleteStream = errors.New("llamaserver: stream ended without a finish reason (server error or dropped stream)")

// Complete implements llm.Provider, with the same checkpoint handling as
// Stream.
func (p *Provider) Complete(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	ctx, done := p.pin(ctx)
	defer done()
	return p.gen.Complete(ctx, req)
}

// pin takes a free slot of the pool (when checkpoints are on), restores the
// checkpoint carried by ctx into it if there is a usable one, and returns a
// context that pins the generation request to that slot plus the function
// that gives the slot back. It never fails: with checkpoints off, or when ctx
// ends before a slot is free, it returns ctx unchanged.
func (p *Provider) pin(ctx context.Context) (context.Context, func()) {
	nop := func() {}
	if !p.enabled {
		return ctx, nop
	}
	var slot int
	select {
	case slot = <-p.slots:
	case <-ctx.Done():
		return ctx, nop
	}
	pinned, release := context.WithValue(ctx, slotKey{}, slot), func() { p.slots <- slot }
	cp, ok := llm.CheckpointFromContext(ctx)
	if !ok {
		return pinned, release
	}
	p.mu.Lock()
	h, err := p.lookup(cp)
	if err != nil {
		p.mu.Unlock()
		return pinned, release
	}
	p.files[h.file].refs++ // keep the file from being reused during restore
	name, saved := p.files[h.file].name, p.files[h.file].saved
	p.mu.Unlock()
	ack, err := p.slotAction(ctx, slot, "restore", name)
	if err == nil {
		_ = checkRestored(saved, ack) // a mismatch only costs a full prefill
	}
	p.mu.Lock()
	p.files[h.file].refs--
	p.mu.Unlock()
	return pinned, release
}

// lookup returns the live handle for cp, checking that cp is exactly what this
// provider issued and still valid for its identity. p.mu must be held.
func (p *Provider) lookup(cp llm.Checkpoint) (handle, error) {
	h, ok := p.live[cp.ID]
	if !ok {
		return handle{}, fmt.Errorf("%w: unknown or released handle", llm.ErrCheckpointStale)
	}
	if h.cp != cp {
		return handle{}, fmt.Errorf("%w: handle does not match the issued checkpoint", llm.ErrCheckpointStale)
	}
	if err := cp.ValidFor(p.identity, h.cp.Prefix); err != nil {
		return handle{}, err
	}
	return h, nil
}

func (p *Provider) checkEnabled() error {
	if !p.enabled {
		return fmt.Errorf("%w: slot checkpoints are disabled (Config.SlotCheckpoints)", llm.ErrCheckpointUnsupported)
	}
	p.mu.Lock()
	st := p.state
	p.mu.Unlock()
	if st == llm.CapabilityNo {
		return fmt.Errorf("%w: server refused slot save (start it with --slot-save-path)", llm.ErrCheckpointUnsupported)
	}
	return nil
}

// CreateCheckpoint implements llm.Checkpointer. It prefills the covered
// prefix of r.Request into a slot (one output token, prompt caching on) and
// saves that slot to a file named by this provider. Another request that the
// server schedules into the same slot before the save only makes the saved
// state less useful (a full prefill later), never wrong: the server compares
// tokens before reusing any cached prefix.
func (p *Provider) CreateCheckpoint(ctx context.Context, r llm.CheckpointRequest) (llm.Checkpoint, error) {
	if err := p.checkEnabled(); err != nil {
		return llm.Checkpoint{}, err
	}
	if r.Messages < 0 || r.Messages > len(r.Request.Messages) {
		return llm.Checkpoint{}, fmt.Errorf("llamaserver: checkpoint covers %d messages, request has %d", r.Messages, len(r.Request.Messages))
	}
	if r.Prefix == "" {
		return llm.Checkpoint{}, errors.New("llamaserver: checkpoint prefix key is empty")
	}
	if !p.identity.Complete() {
		return llm.Checkpoint{}, fmt.Errorf("%w: model identity is incomplete (set Config.Revision; the server must report chat_template and build_info)", llm.ErrCheckpointUnsupported)
	}

	p.mu.Lock()
	file := -1
	for i := range p.files {
		if p.files[i].refs == 0 {
			file = i
			break
		}
	}
	if file < 0 {
		p.mu.Unlock()
		return llm.Checkpoint{}, fmt.Errorf("llamaserver: all %d checkpoint files are in use; release one first", len(p.files))
	}
	p.files[file].refs++ // reserved
	name := p.files[file].name
	p.mu.Unlock()
	ok := false
	defer func() {
		if !ok {
			p.mu.Lock()
			p.files[file].refs--
			p.mu.Unlock()
		}
	}()

	var slot int
	select {
	case slot = <-p.slots:
	case <-ctx.Done():
		return llm.Checkpoint{}, ctx.Err()
	}
	defer func() { p.slots <- slot }()

	req := r.Request
	req.Messages = req.Messages[:r.Messages:r.Messages]
	req.MaxTokens = 1
	if _, _, _, err := p.prefill.Complete(context.WithValue(ctx, slotKey{}, slot), req); err != nil {
		return llm.Checkpoint{}, fmt.Errorf("llamaserver: checkpoint prefill: %w", err)
	}
	ack, err := p.slotAction(ctx, slot, "save", name)
	if err != nil {
		if errors.Is(err, errNotImplemented) {
			p.setState(llm.CapabilityNo)
			return llm.Checkpoint{}, fmt.Errorf("%w: %v", llm.ErrCheckpointUnsupported, err)
		}
		return llm.Checkpoint{}, err
	}
	if ack.hasTokens && ack.tokens == 0 {
		// The slot held no prompt state: nothing to restore later.
		return llm.Checkpoint{}, errors.New("llamaserver: slot save: server saved 0 tokens")
	}
	p.setState(llm.CapabilityYes)

	p.mu.Lock()
	defer p.mu.Unlock()
	p.files[file].saved = ack
	cp := p.newHandle(file, r.Prefix, r.Messages)
	ok = true // the reservation becomes the handle's reference
	return cp, nil
}

// newHandle registers a new handle to file. p.mu must be held.
func (p *Provider) newHandle(file int, prefix string, messages int) llm.Checkpoint {
	p.seq++
	cp := llm.Checkpoint{
		ID:       p.files[file].name + "#" + strconv.FormatUint(p.seq, 10),
		Identity: p.identity,
		Prefix:   prefix,
		Messages: messages,
	}
	p.live[cp.ID] = handle{file: file, cp: cp}
	return cp
}

func (p *Provider) setState(c llm.Capability) {
	p.mu.Lock()
	p.state = c
	p.mu.Unlock()
}

// RestoreCheckpoint implements llm.Checkpointer. It only checks that cp is a
// live handle of this provider valid for its current identity; it changes no
// server state. The slot is restored by the Stream or Complete call whose ctx
// carries cp.
func (p *Provider) RestoreCheckpoint(ctx context.Context, cp llm.Checkpoint) error {
	if err := p.checkEnabled(); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	_, err := p.lookup(cp)
	return err
}

// ForkCheckpoint implements llm.Checkpointer. Slot files are immutable while
// referenced, so a fork is a second, independently releasable handle to the
// same file.
func (p *Provider) ForkCheckpoint(ctx context.Context, cp llm.Checkpoint) (llm.Checkpoint, error) {
	if err := p.checkEnabled(); err != nil {
		return llm.Checkpoint{}, err
	}
	if err := ctx.Err(); err != nil {
		return llm.Checkpoint{}, err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	h, err := p.lookup(cp)
	if err != nil {
		return llm.Checkpoint{}, err
	}
	p.files[h.file].refs++
	return p.newHandle(h.file, h.cp.Prefix, h.cp.Messages), nil
}

// ReleaseCheckpoint implements llm.Checkpointer. It drops the handle; its file
// name is reused by a later create once no handle refers to it. The file
// itself stays under the server's --slot-save-path (there is no HTTP call to
// delete it); the host owns that directory.
func (p *Provider) ReleaseCheckpoint(ctx context.Context, cp llm.Checkpoint) error {
	if !p.enabled {
		return fmt.Errorf("%w: slot checkpoints are disabled (Config.SlotCheckpoints)", llm.ErrCheckpointUnsupported)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	h, ok := p.live[cp.ID]
	if !ok || h.cp != cp {
		return fmt.Errorf("%w: unknown or released handle", llm.ErrCheckpointStale)
	}
	delete(p.live, cp.ID)
	p.files[h.file].refs--
	return nil
}

// errNotImplemented marks a 501 answer to a slot action.
var errNotImplemented = errors.New("not implemented by server")

// slotAck is the state size a slot save or restore response reported:
// n_saved / n_restored tokens and n_written / n_read bytes. A count the
// server did not report (or reported malformed) has its has* flag false.
type slotAck struct {
	tokens, bytes       int64
	hasTokens, hasBytes bool
}

// checkRestored fails when the server reported restoring a different number
// of tokens than it reported saving to the same file.
func checkRestored(saved, restored slotAck) error {
	if saved.hasTokens && restored.hasTokens && saved.tokens != restored.tokens {
		return fmt.Errorf("llamaserver: slot restore: %d tokens restored, %d saved", restored.tokens, saved.tokens)
	}
	return nil
}

// slotAction runs POST /slots/{slot}?action={action} with the given file name
// and returns the state size the server reported, if any.
func (p *Provider) slotAction(ctx context.Context, slot int, action, filename string) (slotAck, error) {
	var out slotAck
	body, _ := json.Marshal(map[string]string{"filename": filename})
	u := p.base + "/slots/" + strconv.Itoa(slot) + "?action=" + action
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, u, bytes.NewReader(body))
	if err != nil {
		return out, err
	}
	req.Header.Set("content-type", "application/json")
	raw, status, err := p.do(req)
	if err != nil {
		return out, fmt.Errorf("llamaserver: slot %s: %w", action, err)
	}
	switch {
	case status == http.StatusNotImplemented:
		return out, fmt.Errorf("llamaserver: slot %s: %w: %s", action, errNotImplemented, errText(raw))
	case status != http.StatusOK:
		return out, fmt.Errorf("llamaserver: slot %s: status %d: %s", action, status, errText(raw))
	}
	var ack map[string]json.RawMessage
	if json.Unmarshal(raw, &ack) != nil {
		return out, fmt.Errorf("llamaserver: slot %s: malformed response", action)
	}
	if _, bad := ack["error"]; bad {
		return out, fmt.Errorf("llamaserver: slot %s: %s", action, errText(raw))
	}
	tokKey, byteKey := "n_saved", "n_written"
	if action == "restore" {
		tokKey, byteKey = "n_restored", "n_read"
	}
	out.tokens, out.hasTokens = count(ack[tokKey])
	out.bytes, out.hasBytes = count(ack[byteKey])
	return out, nil
}

// count parses a non-negative integer count; anything else is unreported.
func count(raw json.RawMessage) (int64, bool) {
	var n int64
	if raw == nil || json.Unmarshal(raw, &n) != nil || n < 0 {
		return 0, false
	}
	return n, true
}

// CheckpointUsage reports the slot files a Provider currently refers to, with
// the state size llama-server reported when it saved them. The sizes are the
// server's own numbers (n_saved, n_written), read leniently and not verified
// against a pinned build; Norma does not measure them.
type CheckpointUsage struct {
	// Handles is the number of live checkpoint handles (forks included).
	Handles int
	// Files is the number of slot files referred to by a handle or an
	// in-flight restore.
	Files int
	// Tokens and Bytes add up the server-reported n_saved and n_written of
	// those files. Files whose save response lacked either count are left
	// out of both sums and counted in Unreported.
	Tokens, Bytes int64
	Unreported    int
}

// CheckpointUsage returns a snapshot of the slot files in use. It is zero when
// Config.SlotCheckpoints is off.
func (p *Provider) CheckpointUsage() CheckpointUsage {
	p.mu.Lock()
	defer p.mu.Unlock()
	u := CheckpointUsage{Handles: len(p.live)}
	for _, f := range p.files {
		if f.refs == 0 {
			continue
		}
		u.Files++
		if !f.saved.hasTokens || !f.saved.hasBytes {
			u.Unreported++
			continue
		}
		u.Tokens += f.saved.tokens
		u.Bytes += f.saved.bytes
	}
	return u
}

// do sends req and reads at most maxMetaBytes of the response.
func (p *Provider) do(req *http.Request) ([]byte, int, error) {
	resp, err := p.client.Do(req)
	if err != nil {
		return nil, 0, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxMetaBytes+1))
	if err != nil {
		return nil, resp.StatusCode, err
	}
	if len(raw) > maxMetaBytes {
		return nil, resp.StatusCode, fmt.Errorf("response body exceeds %d bytes", maxMetaBytes)
	}
	return raw, resp.StatusCode, nil
}

func (p *Provider) get(ctx context.Context, path string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, p.base+path, nil)
	if err != nil {
		return nil, err
	}
	raw, status, err := p.do(req)
	if err != nil {
		return nil, err
	}
	if status != http.StatusOK {
		return nil, fmt.Errorf("status %d: %s", status, errText(raw))
	}
	return raw, nil
}

func (p *Provider) models(ctx context.Context) ([]string, error) {
	raw, err := p.get(ctx, "/v1/models")
	if err != nil {
		return nil, fmt.Errorf("llamaserver: GET /v1/models: %w", err)
	}
	var list struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &list); err != nil {
		return nil, fmt.Errorf("llamaserver: GET /v1/models: malformed response: %w", err)
	}
	var ids []string
	for _, m := range list.Data {
		if m.ID != "" {
			ids = append(ids, m.ID)
		}
	}
	if len(ids) == 0 {
		return nil, errors.New("llamaserver: GET /v1/models: server lists no model")
	}
	return ids, nil
}

func pickModel(ids []string, want string) (string, error) {
	if want == "" {
		if len(ids) == 1 {
			return ids[0], nil
		}
		return "", fmt.Errorf("llamaserver: server lists %d models; set Config.Model", len(ids))
	}
	for _, id := range ids {
		if id == want {
			return id, nil
		}
	}
	return "", fmt.Errorf("llamaserver: model %q is not listed by the server", want)
}

type serverProps struct {
	chatTemplate string
	buildInfo    string
	totalSlots   int
}

// props reads GET /props leniently: any failure or malformed field leaves the
// corresponding value unknown (zero).
func (p *Provider) props(ctx context.Context) serverProps {
	var out serverProps
	raw, err := p.get(ctx, "/props")
	if err != nil {
		return out
	}
	var m map[string]json.RawMessage
	if json.Unmarshal(raw, &m) != nil {
		return out
	}
	_ = json.Unmarshal(m["chat_template"], &out.chatTemplate)
	_ = json.Unmarshal(m["build_info"], &out.buildInfo)
	var n int
	if json.Unmarshal(m["total_slots"], &n) == nil && n > 0 && n <= 1024 {
		out.totalSlots = n
	}
	return out
}

func errText(raw []byte) string {
	s := strings.TrimSpace(string(raw))
	if len(s) > maxErrText {
		s = s[:maxErrText] + "..."
	}
	return s
}

// slotKey carries the slot a generation request is pinned to.
type slotKey struct{}

// transport sends exactly the host-configured bearer key on every request, or
// none (the built-in OpenAI adapter would otherwise fall back to
// OPENAI_API_KEY), and pins chat completion requests to a slot when the
// context says so.
type transport struct {
	next   http.RoundTripper
	apiKey string
}

func (t *transport) RoundTrip(req *http.Request) (*http.Response, error) {
	slot, pinned := req.Context().Value(slotKey{}).(int)
	pinned = pinned && req.Method == http.MethodPost && strings.HasSuffix(req.URL.Path, "/chat/completions")
	want := ""
	if t.apiKey != "" {
		want = "Bearer " + t.apiKey
	}
	if req.Header.Get("Authorization") != want || pinned {
		req = req.Clone(req.Context())
		if want == "" {
			req.Header.Del("Authorization")
		} else {
			req.Header.Set("Authorization", want)
		}
		if pinned {
			if err := pinBody(req, slot); err != nil {
				return nil, err
			}
		}
	}
	return t.next.RoundTrip(req)
}

// pinBody adds id_slot and cache_prompt to a JSON request body.
func pinBody(req *http.Request, slot int) error {
	if req.Body == nil {
		return nil
	}
	raw, err := io.ReadAll(req.Body)
	req.Body.Close()
	if err != nil {
		return err
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil {
		return fmt.Errorf("llamaserver: pin request to slot: %w", err)
	}
	m["id_slot"] = json.RawMessage(strconv.Itoa(slot))
	m["cache_prompt"] = json.RawMessage("true")
	if raw, err = json.Marshal(m); err != nil {
		return err
	}
	req.Body = io.NopCloser(bytes.NewReader(raw))
	req.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(raw)), nil }
	req.ContentLength = int64(len(raw))
	return nil
}

var (
	_ llm.Provider           = (*Provider)(nil)
	_ llm.CapabilityReporter = (*Provider)(nil)
	_ llm.IdentityReporter   = (*Provider)(nil)
	_ llm.Checkpointer       = (*Provider)(nil)
)
