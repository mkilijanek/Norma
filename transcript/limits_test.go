package transcript

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/mkilijanek/Norma/llm"
)

const testLimit = 512

// sizedRecord returns a message record whose JSON encoding is exactly n bytes.
// The padding is plain ASCII so no character is escaped.
func sizedRecord(t *testing.T, n int) Record {
	t.Helper()
	// Measure with one padding byte: an empty text may be omitted entirely.
	base, err := json.Marshal(Record{Type: "message", Message: ptrMsg(llm.UserText("a"))})
	if err != nil {
		t.Fatal(err)
	}
	r := Record{Type: "message", Message: ptrMsg(llm.UserText(strings.Repeat("a", n-len(base)+1)))}
	if b, _ := json.Marshal(r); len(b) != n {
		t.Fatalf("sizedRecord: got %d bytes, want %d", len(b), n)
	}
	return r
}

func ptrMsg(m llm.Message) *llm.Message { return &m }

func mustLine(t *testing.T, r Record) string {
	t.Helper()
	b, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	return string(b) + "\n"
}

func readFile(t *testing.T, path string) []byte {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// A record of exactly the limit is written and read back; one byte more is
// rejected by Append before anything is written, including the rest of a batch.
func TestAppendRecordLimit(t *testing.T) {
	s := NewStore(t.TempDir())
	s.recordLimit = testLimit
	path := s.MainPath("sess")

	exact := sizedRecord(t, testLimit)
	if err := s.Append(path, exact); err != nil {
		t.Fatalf("append at exact limit: %v", err)
	}
	before := readFile(t, path)

	for name, batch := range map[string][]Record{
		"single oversized":   {sizedRecord(t, testLimit+1)},
		"oversized in batch": {sizedRecord(t, testLimit/2), sizedRecord(t, testLimit+1)},
	} {
		if err := s.Append(path, batch...); !errors.Is(err, ErrRecordTooLarge) {
			t.Fatalf("%s: err = %v, want ErrRecordTooLarge", name, err)
		}
		if after := readFile(t, path); !bytes.Equal(before, after) {
			t.Fatalf("%s: rejected append modified the file", name)
		}
	}

	recs, rep, err := s.LoadWithReport(path)
	if err != nil || len(recs) != 1 || rep.TruncatedTail {
		t.Fatalf("load after rejects: recs=%d rep=%+v err=%v", len(recs), rep, err)
	}
	if recs[0].Message.Text() != exact.Message.Text() {
		t.Fatal("exact-limit record did not round-trip")
	}
}

// Writer records an oversized message as an error, keeps prior data intact, and
// chains the next record to the last one actually written.
func TestWriterOversizedRecordKeepsChain(t *testing.T) {
	s := NewStore(t.TempDir())
	s.recordLimit = testLimit
	w := s.NewWriter("sess", "")
	w.RecordMessage(llm.UserText("first"), llm.Usage{})
	w.RecordMessage(llm.UserText(strings.Repeat("x", 2*testLimit)), llm.Usage{})
	if err := w.Err(); !errors.Is(err, ErrRecordTooLarge) {
		t.Fatalf("Err = %v, want ErrRecordTooLarge", err)
	}
	w.RecordMessage(llm.UserText("third"), llm.Usage{})
	recs, err := s.Load(s.MainPath("sess"))
	if err != nil || len(recs) != 2 {
		t.Fatalf("load: recs=%d err=%v", len(recs), err)
	}
	if recs[1].Message.Text() != "third" || recs[1].ParentUUID != recs[0].UUID {
		t.Fatalf("chain broken after rejected record: %+v", recs[1])
	}
}

func TestLoadRecoveryPolicy(t *testing.T) {
	ok1 := mustLine(t, Record{UUID: "a", Type: "message", Message: ptrMsg(llm.UserText("one"))})
	ok2 := mustLine(t, Record{UUID: "b", Type: "message", Message: ptrMsg(llm.UserText("two"))})
	torn := ok2[:len(ok2)/2] // an append cut off mid-record
	tests := []struct {
		name      string
		data      string
		wantUUIDs []string
		wantErr   error
		wantTail  bool
		wantDrop  int64
		wantValid int64
	}{
		{name: "clean", data: ok1 + ok2, wantUUIDs: []string{"a", "b"}, wantValid: int64(len(ok1 + ok2))},
		{name: "truncated tail", data: ok1 + torn, wantUUIDs: []string{"a"},
			wantTail: true, wantDrop: int64(len(torn)), wantValid: int64(len(ok1))},
		{name: "oversized unterminated tail", data: ok1 + "{" + strings.Repeat("z", 2*testLimit), wantUUIDs: []string{"a"},
			wantTail: true, wantDrop: int64(2*testLimit + 1), wantValid: int64(len(ok1))},
		{name: "complete final record without newline", data: ok1 + strings.TrimSuffix(ok2, "\n"),
			wantUUIDs: []string{"a", "b"}, wantValid: int64(len(ok1+ok2) - 1)},
		{name: "blank and CRLF lines", data: ok1 + "\n" + strings.TrimSuffix(ok2, "\n") + "\r\n",
			wantUUIDs: []string{"a", "b"}, wantValid: int64(len(ok1+ok2) + 2)},
		{name: "malformed interior record", data: ok1 + "{not json\n" + ok2, wantErr: ErrCorruptRecord},
		{name: "malformed terminated final record", data: ok1 + "{not json\n", wantErr: ErrCorruptRecord},
		{name: "torn record followed by later append", data: ok1 + torn + ok2, wantErr: ErrCorruptRecord},
		{name: "oversized complete line", data: ok1 + strings.Repeat("z", testLimit+1) + "\n", wantErr: ErrRecordTooLarge},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s := NewStore(t.TempDir())
			s.recordLimit = testLimit
			path := s.MainPath("sess")
			if err := appendRaw(path, tc.data); err != nil {
				t.Fatal(err)
			}
			recs, rep, err := s.LoadWithReport(path)
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) || recs != nil {
					t.Fatalf("err = %v recs=%d, want %v and no records", err, len(recs), tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			var uuids []string
			for _, r := range recs {
				uuids = append(uuids, r.UUID)
			}
			if strings.Join(uuids, ",") != strings.Join(tc.wantUUIDs, ",") {
				t.Fatalf("records = %v, want %v", uuids, tc.wantUUIDs)
			}
			want := LoadReport{TruncatedTail: tc.wantTail, DroppedBytes: tc.wantDrop, ValidSize: tc.wantValid}
			if rep != want {
				t.Fatalf("report = %+v, want %+v", rep, want)
			}
			// Load agrees with LoadWithReport and leaves the file untouched.
			if plain, err := s.Load(path); err != nil || len(plain) != len(recs) {
				t.Fatalf("Load = %d, %v", len(plain), err)
			}
			if got := readFile(t, path); string(got) != tc.data {
				t.Fatal("Load modified the file")
			}
		})
	}
}

// The plain Load -> ResumeWriter -> append path (no Recover) must not glue the
// new record onto an interrupted tail: Append repairs the tail itself.
func TestAppendAfterTornTailWithoutRecover(t *testing.T) {
	for name, tail := range map[string]string{
		"short torn record": `{"uuid":"dead","type":"mess`,
		// Longer than repairTail's read chunk, so the newline search spans chunks.
		"long torn record": `{"uuid":"dead","message":"` + strings.Repeat("z", 200*1024),
	} {
		t.Run(name, func(t *testing.T) { appendAfterTornTail(t, tail) })
	}
}

func appendAfterTornTail(t *testing.T, tail string) {
	s := NewStore(t.TempDir())
	w := s.NewWriter("sess", "")
	w.RecordMessage(llm.UserText("before crash"), llm.Usage{})
	path := s.MainPath("sess")
	if err := appendRaw(path, tail); err != nil {
		t.Fatal(err)
	}
	recs, err := s.Load(path)
	if err != nil || len(recs) != 1 {
		t.Fatalf("load torn: recs=%d err=%v", len(recs), err)
	}
	rw := s.ResumeWriter("sess", LastUUID(recs))
	rw.RecordMessage(llm.UserText("after"), llm.Usage{})
	rw.RecordMessage(llm.UserText("again"), llm.Usage{})
	if err := rw.Err(); err != nil {
		t.Fatal(err)
	}
	again, rep, err := s.LoadWithReport(path)
	if err != nil || rep.TruncatedTail || len(again) != 3 {
		t.Fatalf("reload: recs=%d rep=%+v err=%v", len(again), rep, err)
	}
	if again[1].ParentUUID != again[0].UUID || again[2].ParentUUID != again[1].UUID {
		t.Fatal("chain broken after repaired append")
	}
	if strings.Contains(string(readFile(t, path)), "dead") {
		t.Fatal("torn tail was not removed")
	}
}

// Recover removes an interrupted final record from disk (or terminates a
// complete unterminated one) so the next append starts on a clean line and the
// transcript stays loadable.
func TestRecoverThenAppend(t *testing.T) {
	tests := []struct {
		name string
		tail string
		torn bool
	}{
		{name: "torn record", tail: `{"uuid":"dead","type":"mess`, torn: true},
		{name: "unterminated record", tail: strings.TrimSuffix(mustLine(t, Record{UUID: "kept", Type: "message", Message: ptrMsg(llm.UserText("k"))}), "\n")},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s := NewStore(t.TempDir())
			w := s.NewWriter("sess", "")
			w.RecordMessage(llm.UserText("before crash"), llm.Usage{})
			path := s.MainPath("sess")
			if err := appendRaw(path, tc.tail); err != nil {
				t.Fatal(err)
			}
			recs, rep, err := s.Recover(path)
			if err != nil {
				t.Fatalf("recover: %v", err)
			}
			if rep.TruncatedTail != tc.torn {
				t.Fatalf("report = %+v, want TruncatedTail=%v", rep, tc.torn)
			}
			if fi, err := os.Stat(path); err != nil || fi.Size() != rep.ValidSize {
				t.Fatalf("file size %v (%v), want ValidSize %d", fi.Size(), err, rep.ValidSize)
			}
			rw := s.ResumeWriter("sess", LastUUID(recs))
			rw.RecordMessage(llm.UserText("after resume"), llm.Usage{})
			if err := rw.Err(); err != nil {
				t.Fatal(err)
			}
			again, rep2, err := s.LoadWithReport(path)
			if err != nil || rep2.TruncatedTail {
				t.Fatalf("reload: rep=%+v err=%v", rep2, err)
			}
			if len(again) != len(recs)+1 || again[len(again)-1].ParentUUID != LastUUID(recs) {
				t.Fatalf("reloaded %d records (want %d) or chain broken", len(again), len(recs)+1)
			}
		})
	}
}

func TestRecoverMissingFile(t *testing.T) {
	s := NewStore(t.TempDir())
	path := s.MainPath("nope")
	recs, rep, err := s.Recover(path)
	if err != nil || recs != nil || rep != (LoadReport{}) {
		t.Fatalf("Recover(missing) = %v, %+v, %v", recs, rep, err)
	}
	if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("Recover must not create a missing file")
	}
}
