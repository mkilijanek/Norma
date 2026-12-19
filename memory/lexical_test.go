package memory

import (
	"encoding/json"
	"flag"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

var updateGolden = flag.Bool("update", false, "rewrite testdata golden files")

func hitNames(hits []Hit) []string {
	var out []string
	for _, h := range hits {
		out = append(out, h.Name)
	}
	return out
}

func TestLexicalSearchEmpty(t *testing.T) {
	corpus := []Memory{{Name: "Deploy", Content: "Deploy via make release."}}
	cases := []struct {
		name  string
		mems  []Memory
		query string
	}{
		{"no memories", nil, "deploy"},
		{"empty query", corpus, ""},
		{"stop words only", corpus, "what is the"},
		{"no match", corpus, "kubernetes"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if hits := LexicalSearch(c.mems, c.query, 5); hits != nil {
				t.Fatalf("hits = %+v, want nil", hits)
			}
		})
	}
	if hits := NewStore(t.TempDir()).LexicalSearch("deploy", 5); hits != nil {
		t.Fatalf("empty store: %+v", hits)
	}
}

func TestLexicalSearchExactIdentifier(t *testing.T) {
	mems := []Memory{
		{Name: "parts", Content: "The err counter showed 1042 retries; err logs were noisy."},
		{Name: "other code", Content: "ERR-2042 is a proxy timeout."},
		{Name: "exact", Content: "ERR-1042 means the linker ran out of memory."},
	}
	for _, q := range []string{"ERR-1042", "err-1042", "what is ERR-1042?"} {
		hits := LexicalSearch(mems, q, 5)
		if len(hits) == 0 || hits[0].Name != "exact" {
			t.Fatalf("%q: %v", q, hitNames(hits))
		}
	}
	// Identifiers with dots, colons and slashes are kept whole as well.
	mems = []Memory{
		{Name: "a", Content: "Pinned v1.2.3 in go.mod."},
		{Name: "b", Content: "v1 and v2 differ; see the 3 notes."},
	}
	if hits := LexicalSearch(mems, "v1.2.3", 5); len(hits) == 0 || hits[0].Name != "a" {
		t.Fatalf("v1.2.3: %v", hitNames(hits))
	}
}

func TestLexicalSearchDuplicates(t *testing.T) {
	mems := []Memory{
		{Name: "copy b", Path: "/m/copy-b.md", Content: "Rotate the API token every 30 days."},
		{Name: "copy a", Path: "/m/copy-a.md", Content: "Rotate the API token every 30 days."},
		{Name: "unrelated", Path: "/m/unrelated.md", Content: "Espresso before ten."},
	}
	hits := LexicalSearch(mems, "rotate token", 5)
	if got := hitNames(hits); !reflect.DeepEqual(got, []string{"copy a", "copy b"}) {
		t.Fatalf("duplicate records: %v", got)
	}
	if hits[0].Score != hits[1].Score {
		t.Fatalf("identical records scored differently: %v vs %v", hits[0].Score, hits[1].Score)
	}
	// Repeating a query term changes nothing.
	if again := LexicalSearch(mems, "rotate rotate token token token", 5); !reflect.DeepEqual(again, hits) {
		t.Fatalf("repeated query terms: %+v vs %+v", again, hits)
	}
	// A record yields one hit even when several of its chunks match.
	long := Memory{Name: "long", Content: strings.Repeat("token rotation note. ", 60) + "\n\n" + strings.Repeat("token again. ", 100)}
	hits = LexicalSearch([]Memory{long}, "token", 5)
	if len(hits) != 1 {
		t.Fatalf("one hit per record: %+v", hits)
	}
}

func TestLexicalSearchTiesAreDeterministic(t *testing.T) {
	base := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	var mems []Memory
	for i := 0; i < 12; i++ {
		mems = append(mems, Memory{
			Name:    fmt.Sprintf("note %02d", (i*7)%12),
			Path:    fmt.Sprintf("/m/%02d.md", i),
			Content: "The gateway listens on 8443.",
			ModTime: base.Add(time.Duration(i) * time.Hour), // recency must not matter
		})
	}
	want := LexicalSearch(mems, "gateway 8443", 5)
	if got := hitNames(want); !reflect.DeepEqual(got, []string{"note 00", "note 01", "note 02", "note 03", "note 04"}) {
		t.Fatalf("tie order: %v", got)
	}
	rng := rand.New(rand.NewSource(1))
	for i := 0; i < 20; i++ {
		shuffled := append([]Memory(nil), mems...)
		rng.Shuffle(len(shuffled), func(a, b int) { shuffled[a], shuffled[b] = shuffled[b], shuffled[a] })
		if got := LexicalSearch(shuffled, "gateway 8443", 5); !reflect.DeepEqual(got, want) {
			t.Fatalf("shuffle %d: %v, want %v", i, hitNames(got), hitNames(want))
		}
	}
}

func TestLexicalSearchHighFrequencyTerms(t *testing.T) {
	var mems []Memory
	for i := 0; i < 8; i++ {
		mems = append(mems, Memory{Name: fmt.Sprintf("service %d", i), Content: "This service runs in staging."})
	}
	mems = append(mems,
		Memory{Name: "spam", Content: strings.Repeat("service ", 40)},
		Memory{Name: "rare", Content: "The quokka service is the canary."},
	)
	hits := LexicalSearch(mems, "service quokka", 5)
	if len(hits) == 0 || hits[0].Name != "rare" {
		t.Fatalf("a rare term must outweigh a ubiquitous one: %v", hitNames(hits))
	}
	// Term frequency saturates: forty repeats of a word in every record do not
	// score anywhere near forty times one occurrence.
	one := LexicalSearch(mems, "service", MaxLexicalResults)
	var spam, plain float64
	for _, h := range one {
		switch h.Name {
		case "spam":
			spam = h.Score
		case "service 0":
			plain = h.Score
		}
	}
	if spam == 0 || plain == 0 || spam > 3*plain {
		t.Fatalf("saturation: spam %v, plain %v", spam, plain)
	}
}

func TestLexicalSearchCapsResults(t *testing.T) {
	var mems []Memory
	for i := 0; i < 80; i++ {
		mems = append(mems, Memory{Name: fmt.Sprintf("m%02d", i), Content: "shared term"})
	}
	for _, c := range []struct{ k, want int }{{3, 3}, {0, MaxLexicalResults}, {-1, MaxLexicalResults}, {1000, MaxLexicalResults}} {
		if got := len(LexicalSearch(mems, "shared", c.k)); got != c.want {
			t.Fatalf("k=%d: %d hits, want %d", c.k, got, c.want)
		}
	}
}

func TestLexicalSearchContextAndChunks(t *testing.T) {
	// The record's description is searched with its chunk, but the hit's
	// text is the stored content only.
	mems := []Memory{{Name: "Postgres pool", Description: "SQLSTATE 53300 too many connections", Type: TypeProject, Path: "/m/postgres-pool.md",
		Content: "Lower MaxOpenConns to 20."}}
	hits := LexicalSearch(mems, "53300", 5)
	if len(hits) != 1 {
		t.Fatalf("metadata match: %+v", hits)
	}
	h := hits[0]
	if h.Text != "Lower MaxOpenConns to 20." || h.Name != "Postgres pool" || h.Path != "/m/postgres-pool.md" || h.Type != TypeProject || h.Score <= 0 {
		t.Fatalf("hit: %+v", h)
	}

	// Long content is chunked; the hit names the matching chunk and carries
	// only that chunk's text.
	filler := strings.Repeat("lorem ipsum dolor sit amet. ", 40)
	content := filler + "\n\n" + filler + "\n\nThe canary flag is ZETA-7.\n\n" + filler
	hits = LexicalSearch([]Memory{{Name: "long", Content: content}}, "ZETA-7", 5)
	if len(hits) != 1 || !strings.Contains(hits[0].Text, "ZETA-7") || len(hits[0].Text) > LexicalChunkBytes || hits[0].Chunk == 0 {
		t.Fatalf("chunk hit: %+v", hits)
	}

	// Indexing is bounded: content past LexicalMaxChunks chunks is not searched.
	para := strings.Repeat("x", LexicalChunkBytes-1) // too long to share a chunk
	huge := strings.Repeat(para+"\n\n", LexicalMaxChunks) + "needle"
	if chunks := chunkContent(huge); len(chunks) != LexicalMaxChunks {
		t.Fatalf("chunks = %d, want %d", len(chunks), LexicalMaxChunks)
	}
	if hits := LexicalSearch([]Memory{{Name: "huge", Content: huge}}, "needle", 5); hits != nil {
		t.Fatalf("past the chunk cap: %+v", hits)
	}
	// An unbroken run is cut on a rune boundary.
	for _, c := range chunkContent(strings.Repeat("é", LexicalChunkBytes)) {
		if !utf8Valid(c) || len(c) > LexicalChunkBytes {
			t.Fatalf("bad chunk of %d bytes", len(c))
		}
	}
}

func utf8Valid(s string) bool { return strings.ToValidUTF8(s, "�") == s }

func TestRelevantLexicalOptIn(t *testing.T) {
	s := NewStore(t.TempDir())
	for _, m := range []Memory{
		{Name: "Build error ERR-1042", Description: "linker failure", Content: "ERR-1042 means the linker ran out of memory."},
		{Name: "Error log", Description: "error notes", Content: "err err err 1042 1042 lines of error output"},
	} {
		if err := s.Save(m); err != nil {
			t.Fatal(err)
		}
	}
	if s.Retrieval != RetrievalKeyword {
		t.Fatalf("default retrieval = %q", s.Retrieval)
	}
	s.Retrieval = RetrievalLexical
	rel := s.Relevant("ERR-1042", 5)
	hits := s.LexicalSearch("ERR-1042", 5)
	if len(rel) != len(hits) || len(rel) == 0 || rel[0].Name != "Build error ERR-1042" {
		t.Fatalf("lexical relevant: %+v / %+v", rel, hits)
	}
	for i := range rel {
		if rel[i].Path != hits[i].Path || !strings.Contains(rel[i].Content, strings.TrimSpace(hits[i].Text)) {
			t.Fatalf("relevant[%d] = %+v, hit %+v", i, rel[i], hits[i])
		}
	}
	if got := s.Relevant("what is the", 5); got != nil {
		t.Fatalf("no terms: %+v", got)
	}
}

type retrievalFixture struct {
	Version  int   `json:"version"`
	K        []int `json:"k"`
	Memories []struct {
		Name        string `json:"name"`
		Description string `json:"description"`
		Type        Type   `json:"type"`
		Content     string `json:"content"`
	} `json:"memories"`
	Queries []struct {
		Query    string   `json:"query"`
		Relevant []string `json:"relevant"`
	} `json:"queries"`
}

// TestRetrievalFixture measures recall@K of the default keyword scorer and of
// RetrievalLexical on a hand-labeled corpus and compares the report with
// testdata/retrieval_v1.golden. It records what each scorer does; it does not
// require either to win. Run with -update to rewrite the golden file.
func TestRetrievalFixture(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "retrieval_v1.json"))
	if err != nil {
		t.Fatal(err)
	}
	var fx retrievalFixture
	if err := json.Unmarshal(data, &fx); err != nil {
		t.Fatal(err)
	}
	s := NewStore(t.TempDir())
	names := map[string]bool{}
	for _, m := range fx.Memories {
		if err := s.Save(Memory{Name: m.Name, Description: m.Description, Type: m.Type, Content: m.Content}); err != nil {
			t.Fatal(err)
		}
		names[m.Name] = true
	}
	// One modification time for all, so the keyword scorer's recency
	// tie-break cannot depend on how fast the files were written.
	pinned := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	entries, _ := os.ReadDir(s.Dir)
	for _, e := range entries {
		if err := os.Chtimes(filepath.Join(s.Dir, e.Name()), pinned, pinned); err != nil {
			t.Fatal(err)
		}
	}
	maxK := 0
	for _, k := range fx.K {
		maxK = max(maxK, k)
	}

	scorers := []Retrieval{RetrievalKeyword, RetrievalLexical}
	label := map[Retrieval]string{RetrievalKeyword: "keyword (default)", RetrievalLexical: "lexical (BM25)"}
	sums := map[Retrieval][]float64{}
	var perQuery strings.Builder
	for qi, q := range fx.Queries {
		for _, r := range q.Relevant {
			if !names[r] {
				t.Fatalf("query %q labels unknown memory %q", q.Query, r)
			}
		}
		fmt.Fprintf(&perQuery, "q%02d %q\n", qi+1, q.Query)
		for _, sc := range scorers {
			s.Retrieval = sc
			got := s.Relevant(q.Query, maxK)
			rank := map[string]int{}
			for i, m := range got {
				rank[m.Name] = i + 1
			}
			if sums[sc] == nil {
				sums[sc] = make([]float64, len(fx.K))
			}
			for ki, k := range fx.K {
				found := 0
				for _, r := range q.Relevant {
					if rk := rank[r]; rk > 0 && rk <= k {
						found++
					}
				}
				sums[sc][ki] += float64(found) / float64(len(q.Relevant))
			}
			var ranks []string
			for _, r := range q.Relevant {
				if rk := rank[r]; rk > 0 {
					ranks = append(ranks, fmt.Sprint(rk))
				} else {
					ranks = append(ranks, "-")
				}
			}
			fmt.Fprintf(&perQuery, "    %-18s rank %s\n", label[sc], strings.Join(ranks, ","))
		}
	}

	var b strings.Builder
	fmt.Fprintf(&b, "retrieval fixture v%d: %d memories, %d queries; recall@K averaged over queries\n\n", fx.Version, len(fx.Memories), len(fx.Queries))
	fmt.Fprintf(&b, "%-18s", "scorer")
	for _, k := range fx.K {
		fmt.Fprintf(&b, " recall@%d", k)
	}
	b.WriteString("\n")
	for _, sc := range scorers {
		fmt.Fprintf(&b, "%-18s", label[sc])
		for ki := range fx.K {
			fmt.Fprintf(&b, " %8.3f", sums[sc][ki]/float64(len(fx.Queries)))
		}
		b.WriteString("\n")
	}
	fmt.Fprintf(&b, "\nrank of each labeled memory in the top %d (- = not returned)\n", maxK)
	b.WriteString(perQuery.String())
	report := b.String()

	golden := filepath.Join("testdata", "retrieval_v1.golden")
	if *updateGolden {
		if err := os.WriteFile(golden, []byte(report), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(golden)
	if err != nil {
		t.Fatalf("%v (run with -update to create it)", err)
	}
	if string(want) != report {
		t.Fatalf("recall report changed; if intended, rerun with -update.\n--- got ---\n%s\n--- want ---\n%s", report, want)
	}
	t.Logf("\n%s", report)
}
