package llm

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

type sseFrame struct{ event, data string }

// scanAll drains s, returning every frame and the first non-EOF error.
func scanAll(s *sseScanner) ([]sseFrame, error) {
	var out []sseFrame
	for {
		ev, data, err := s.next()
		if err == io.EOF {
			return out, nil
		}
		if err != nil {
			return out, err
		}
		out = append(out, sseFrame{ev, data})
	}
}

func TestSSEScannerBounds(t *testing.T) {
	const lineMax, eventMax = 16, 24
	tests := []struct {
		name    string
		body    string
		want    []sseFrame
		tooBig  bool
		wantErr string
	}{
		{
			name: "ordinary multiline event",
			body: "event: e\ndata: ab\ndata: cd\n\ndata: x\n\n",
			want: []sseFrame{{"e", "ab\ncd"}, {"", "x"}},
		},
		{
			name: "CRLF terminators",
			body: "data: ab\r\n\r\n",
			want: []sseFrame{{"", "ab"}},
		},
		{
			name: "line exactly at limit",
			body: "data: " + strings.Repeat("a", lineMax-len("data: ")) + "\n\n",
			want: []sseFrame{{"", strings.Repeat("a", lineMax-len("data: "))}},
		},
		{
			name: "line at limit with CRLF",
			body: "data: " + strings.Repeat("a", lineMax-len("data: ")) + "\r\n\r\n",
			want: []sseFrame{{"", strings.Repeat("a", lineMax-len("data: "))}},
		},
		{
			name:    "line one byte over limit",
			body:    "data: " + strings.Repeat("a", lineMax-len("data: ")+1) + "\n\n",
			tooBig:  true,
			wantErr: "line exceeds 16 bytes",
		},
		{
			name:    "oversized unterminated line",
			body:    "data: " + strings.Repeat("a", 4*lineMax),
			tooBig:  true,
			wantErr: "line exceeds",
		},
		{
			name:    "oversized comment line",
			body:    ":" + strings.Repeat("a", 4*lineMax) + "\ndata: x\n\n",
			tooBig:  true,
			wantErr: "line exceeds",
		},
		{
			// 4 lines of 5 bytes joined by 3 newlines = 23 bytes.
			name: "event just under limit",
			body: strings.Repeat("data: aaaaa\n", 4) + "\n",
			want: []sseFrame{{"", "aaaaa\naaaaa\naaaaa\naaaaa"}},
		},
		{
			// 3 lines of 5 + 1 line of 6, joined by 3 newlines = 24 bytes.
			name: "event exactly at limit",
			body: strings.Repeat("data: aaaaa\n", 3) + "data: bbbbbb\n\n",
			want: []sseFrame{{"", "aaaaa\naaaaa\naaaaa\nbbbbbb"}},
		},
		{
			// One more byte: 3 lines of 5 + 1 line of 7 = 25 bytes.
			name:    "event one byte over limit",
			body:    strings.Repeat("data: aaaaa\n", 3) + "data: bbbbbbb\n\n",
			tooBig:  true,
			wantErr: "event data exceeds 24 bytes",
		},
		{
			name:    "many small data lines never terminated",
			body:    strings.Repeat("data: a\n", 1000),
			tooBig:  true,
			wantErr: "event data exceeds",
		},
		{
			name: "event budget resets per event",
			body: strings.Repeat("data: aaaaaaaaaa\n\n", 50),
			want: func() []sseFrame {
				var f []sseFrame
				for range 50 {
					f = append(f, sseFrame{"", "aaaaaaaaaa"})
				}
				return f
			}(),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := scanAll(newSSEScanner(strings.NewReader(tc.body), lineMax, eventMax))
			if tc.tooBig {
				if !errors.Is(err, ErrSSETooLarge) {
					t.Fatalf("err = %v, want ErrSSETooLarge", err)
				}
				if !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("err = %q, want it to mention %q", err, tc.wantErr)
				}
				if strings.Contains(err.Error(), "aaaa") {
					t.Fatalf("error leaks stream content: %q", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected err: %v", err)
			}
			if len(got) != len(tc.want) {
				t.Fatalf("frames = %q, want %q", got, tc.want)
			}
			for i := range got {
				if got[i] != tc.want[i] {
					t.Fatalf("frame %d = %q, want %q", i, got[i], tc.want[i])
				}
			}
		})
	}
}

// A line longer than the bufio buffer (64 KiB) but within the limit must be
// reassembled intact, and the default limits apply when none is configured.
func TestSSEScannerLongLineAcrossBuffer(t *testing.T) {
	payload := strings.Repeat("x", 200*1024)
	got, err := scanAll(newSSEScanner(strings.NewReader("data: "+payload+"\n\n"), 0, 0))
	if err != nil || len(got) != 1 || got[0].data != payload {
		t.Fatalf("got %d frames, err %v", len(got), err)
	}
	s := newSSEScanner(strings.NewReader(""), -1, 0)
	if s.maxLine != defaultMaxSSELineBytes || s.maxEvent != defaultMaxSSEEventBytes {
		t.Fatalf("defaults not applied: %d %d", s.maxLine, s.maxEvent)
	}
}

// Each streaming adapter must surface ErrSSETooLarge (rather than EOF or a
// truncated success) and must not emit the stop events that would let a caller
// treat the partial turn as complete.
func TestStreamAdaptersPropagateSSETooLarge(t *testing.T) {
	huge := `{"pad":"` + strings.Repeat("z", 2048) + `"}`
	cases := []struct {
		format Format
		body   string
	}{
		{FormatAnthropic, sse(
			`data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tu1","name":"Read"}}`, ``,
			`data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"file_"}}`, ``,
			`data: `+huge, ``,
			`data: {"type":"message_delta","delta":{"stop_reason":"tool_use"}}`, ``,
			`data: {"type":"message_stop"}`, ``)},
		{FormatOpenAI, sse(
			`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"Read","arguments":"{\"file_"}}]}}]}`, ``,
			`data: `+huge, ``,
			`data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`, ``,
			`data: [DONE]`, ``)},
		{FormatOpenAIResponses, sse(
			`event: response.output_item.added`,
			`data: {"type":"response.output_item.added","item":{"type":"function_call","call_id":"c1","name":"Read"}}`, ``,
			`event: response.output_text.delta`,
			`data: `+huge, ``,
			`event: response.completed`,
			`data: {"type":"response.completed","response":{"status":"completed"}}`, ``)},
	}
	for _, tc := range cases {
		t.Run(string(tc.format), func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Write([]byte(tc.body))
			}))
			defer srv.Close()
			p, err := NewProvider(Config{Format: tc.format, BaseURL: srv.URL, APIKey: "k", Model: "m",
				MaxStreamLineBytes: 1024, EmptyResponseRetries: -1})
			if err != nil {
				t.Fatal(err)
			}
			var gotErr error
			for ev, err := range p.Stream(context.Background(), CompletionRequest{Messages: []Message{UserText("go")}}) {
				if err != nil {
					gotErr = err
					break
				}
				if ev.Type == SEMessageDelta || ev.Type == SEMessageStop {
					t.Fatalf("stop event %q emitted before the oversize error", ev.Type)
				}
			}
			if !errors.Is(gotErr, ErrSSETooLarge) {
				t.Fatalf("err = %v, want ErrSSETooLarge", gotErr)
			}
		})
	}
}

// Cancelling the context while the stream is idle must end the stream with an
// error promptly; the bounded reader must not swallow it or block.
func TestStreamCancellationWhileReading(t *testing.T) {
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Write([]byte(sse(`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}`, ``)))
		w.(http.Flusher).Flush()
		<-release
	}))
	defer srv.Close()
	defer close(release)
	p, _ := NewProvider(Config{Format: FormatAnthropic, BaseURL: srv.URL, APIKey: "k", Model: "m"})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		var last error
		for ev, err := range p.Stream(ctx, CompletionRequest{Messages: []Message{UserText("go")}}) {
			if err != nil {
				last = err
				break
			}
			if ev.Type == SETextDelta {
				cancel()
			}
		}
		done <- last
	}()
	select {
	case err := <-done:
		if err == nil || errors.Is(err, ErrSSETooLarge) {
			t.Fatalf("err = %v, want a cancellation error", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("stream did not end after cancellation")
	}
}
