package llamaserver

import (
	"context"
	"errors"
	"io"
	"net/http"
	"testing"

	"github.com/mkilijanek/Norma/llm"
)

// NCE-009 device-failure cleanup, modelled with fake server errors: a GPU
// failure surfaces in llama-server as an error answer or a dropped stream.
// The request fails with an error (it is never silently retried on another
// device or reported as a complete answer), and the slot and checkpoint file
// are returned so later requests work. The error texts are illustrative, not captured from a real server.

func streamErr(p llm.Provider, ctx context.Context, req llm.CompletionRequest) error {
	var last error
	for _, err := range p.Stream(ctx, req) {
		if err != nil {
			last = err
		}
	}
	return last
}

func TestDeviceFailureCleanup(t *testing.T) {
	failures := map[string]http.HandlerFunc{
		"500 out of memory": func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("content-type", "application/json")
			w.WriteHeader(http.StatusInternalServerError)
			io.WriteString(w, `{"error":{"code":500,"message":"CUDA error: out of memory","type":"server_error"}}`)
		},
		"dropped mid-stream": func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"h\"}}]}\n\n")
			w.(http.Flusher).Flush()
			conn, _, err := w.(http.Hijacker).Hijack()
			if err == nil {
				conn.Close()
			}
		},
		"error event mid-stream": func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"h\"}}]}\n\n")
			io.WriteString(w, "data: {\"error\":{\"code\":500,\"message\":\"device lost\"}}\n\n")
		},
	}
	for name, h := range failures {
		t.Run(name, func(t *testing.T) {
			f, srv := newFake(t)
			p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true, MaxRetries: -1})
			ctx := context.Background()
			cp, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"})
			if err != nil {
				t.Fatal(err)
			}
			f.mu.Lock()
			f.chat = h
			f.mu.Unlock()
			err = streamErr(p, llm.WithCheckpoint(ctx, cp), req2)
			if err == nil {
				t.Fatal("device failure not reported")
			}
			if name == "error event mid-stream" && !errors.Is(err, ErrIncompleteStream) {
				t.Fatalf("err=%v, want ErrIncompleteStream", err)
			}
			if _, _, _, err := p.Complete(llm.WithCheckpoint(ctx, cp), req2); err == nil {
				t.Fatal("Complete: device failure not reported")
			}
			if len(p.slots) != cap(p.slots) {
				t.Fatalf("slot leaked: %d of %d free", len(p.slots), cap(p.slots))
			}
			if u := p.CheckpointUsage(); u.Handles != 1 || u.Files != 1 {
				t.Fatalf("usage %+v", u)
			}
			p.mu.Lock()
			refs := p.files[0].refs
			p.mu.Unlock()
			if refs != 1 {
				t.Fatalf("file refs %d, want 1", refs)
			}

			// After the server recovers, the same checkpoint works again.
			f.mu.Lock()
			f.chat = nil
			f.mu.Unlock()
			if got := text(t, p, llm.WithCheckpoint(ctx, cp), req2); got != "hi" {
				t.Fatalf("text=%q", got)
			}
			if _, ok := f.lastChat()["id_slot"]; !ok {
				t.Fatal("not pinned after recovery")
			}
			if err := p.ReleaseCheckpoint(ctx, cp); err != nil {
				t.Fatal(err)
			}
		})
	}
}

// A device failure during checkpoint creation (the prefill) issues no handle
// and frees the file and slot.
func TestDeviceFailureDuringCreate(t *testing.T) {
	f, srv := newFake(t)
	f.chat = func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":{"message":"CUDA error: an illegal memory access was encountered"}}`, http.StatusInternalServerError)
	}
	p := mustNew(t, Config{BaseURL: srv.URL, Revision: "r", SlotCheckpoints: true, MaxCheckpoints: 1, MaxRetries: -1})
	ctx := context.Background()
	if _, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"}); err == nil {
		t.Fatal("want error")
	}
	if len(f.calls("save")) != 0 || len(p.slots) != cap(p.slots) || p.CheckpointUsage() != (CheckpointUsage{}) {
		t.Fatalf("not cleaned up: saves=%d slots=%d usage=%+v", len(f.calls("save")), len(p.slots), p.CheckpointUsage())
	}
	f.mu.Lock()
	f.chat = nil
	f.mu.Unlock()
	if _, err := p.CreateCheckpoint(ctx, llm.CheckpointRequest{Request: req2, Messages: 1, Prefix: "k"}); err != nil {
		t.Fatalf("after recovery: %v", err)
	}
}
