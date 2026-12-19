package memory

import (
	"math"
	"regexp"
	"sort"
	"strings"
	"unicode/utf8"
)

// Retrieval selects how Store.Relevant ranks memories.
type Retrieval string

const (
	// RetrievalKeyword is the default scorer: substring matches of the query
	// words in a memory's name and type (3 points), description (2) and
	// content (1), recency breaking ties. The zero value selects it, and so
	// does any value Store does not know.
	RetrievalKeyword Retrieval = ""
	// RetrievalLexical ranks memories with LexicalSearch: BM25 over bounded
	// content chunks, each scored together with its record's name, description
	// and type, keeping whole identifiers such as "ERR-1042" as terms. Opt-in.
	RetrievalLexical Retrieval = "lexical"
)

// BM25 parameters and bounds used by LexicalSearch.
const (
	// LexicalK1 controls term-frequency saturation: repeating a word in a
	// chunk adds less and less to its score.
	LexicalK1 = 1.2
	// LexicalB controls length normalisation: a match in a short chunk counts
	// for more than the same match in a long one.
	LexicalB = 0.75
	// LexicalChunkBytes is the most content bytes one chunk holds. Content is
	// split at blank lines first, then at whitespace, then on rune boundaries.
	LexicalChunkBytes = 1024
	// LexicalMaxChunks is the most chunks indexed per memory; content past
	// LexicalMaxChunks*LexicalChunkBytes bytes is not searched.
	LexicalMaxChunks = 32
	// MaxLexicalResults caps the hits LexicalSearch returns; it is also the
	// count returned for a k of 0 or less.
	MaxLexicalResults = 50
)

// Hit is one LexicalSearch result: the best-scoring chunk of a memory, with
// the identity of the record it came from.
type Hit struct {
	Name  string  // the memory's name (its identity)
	Path  string  // the memory's file
	Type  Type    // the memory's type
	Chunk int     // index of the chunk in the memory's content, from 0
	Text  string  // the chunk's content as stored, without the record's metadata
	Score float64 // BM25 score of the chunk with its record's context; > 0
}

// LexicalSearch ranks mems against query with BM25 (Okapi; parameters
// LexicalK1 and LexicalB) and returns at most k hits, one per memory, best
// first. k <= 0 or above MaxLexicalResults means MaxLexicalResults.
//
// Every memory's content is cut into chunks of at most LexicalChunkBytes (at
// most LexicalMaxChunks of them). A chunk is indexed together with its
// record's name, description and type, so a chunk that never repeats the
// record's subject still matches it; the returned Text is the chunk alone. A
// memory with no content is indexed as one empty chunk with its context.
//
// Terms are lower-cased runs of letters, digits and "_" of two or more
// characters, without a few English stop words. Runs joined by "-", ".",
// ":" or "/" (such as "ERR-1042", "cve-2024-3094", "v1.2.3" or
// "cmd/norma") are also indexed whole, so an exact identifier outweighs a
// partial one. Repeating a query term does not change the result.
//
// Results are deterministic: equal scores are ordered by memory name, then
// file, then chunk index, never by map order or modification time. A query
// without terms, or no memory matching any of them, returns nil. Only the
// given memories are read; there is no network access, embedding or model
// call.
func LexicalSearch(mems []Memory, query string, k int) []Hit {
	if k <= 0 || k > MaxLexicalResults {
		k = MaxLexicalResults
	}
	q := uniqueTerms(lexTerms(query))
	if len(q) == 0 || len(mems) == 0 {
		return nil
	}

	type doc struct {
		mem   int
		chunk int
		text  string
		tf    map[string]int
		size  int
	}
	var docs []doc
	df := map[string]int{}
	total := 0
	for i, m := range mems {
		ctx := lexTerms(m.Name + "\n" + m.Description + "\n" + string(m.Type))
		for c, text := range chunkContent(m.Content) {
			terms := append(lexTerms(text), ctx...)
			tf := make(map[string]int, len(terms))
			for _, t := range terms {
				tf[t]++
			}
			for t := range tf {
				df[t]++
			}
			docs = append(docs, doc{mem: i, chunk: c, text: text, tf: tf, size: len(terms)})
			total += len(terms)
		}
	}
	n := float64(len(docs))
	avg := float64(total) / n
	if avg == 0 {
		avg = 1
	}
	idf := make([]float64, len(q))
	for j, t := range q {
		d := float64(df[t])
		idf[j] = math.Log(1 + (n-d+0.5)/(d+0.5))
	}

	best := map[int]Hit{}
	for _, d := range docs {
		s := 0.0
		for j, t := range q { // fixed term order: the sum is the same every run
			f := float64(d.tf[t])
			if f == 0 {
				continue
			}
			s += idf[j] * f * (LexicalK1 + 1) / (f + LexicalK1*(1-LexicalB+LexicalB*float64(d.size)/avg))
		}
		if s <= 0 {
			continue
		}
		if h, ok := best[d.mem]; ok && h.Score >= s {
			continue // keep the earlier chunk on a tie
		}
		m := mems[d.mem]
		best[d.mem] = Hit{Name: m.Name, Path: m.Path, Type: m.Type, Chunk: d.chunk, Text: d.text, Score: s}
	}
	hits := make([]Hit, 0, len(best))
	for _, h := range best {
		hits = append(hits, h)
	}
	sort.Slice(hits, func(i, j int) bool { return hitLess(hits[i], hits[j]) })
	if len(hits) > k {
		hits = hits[:k]
	}
	if len(hits) == 0 {
		return nil
	}
	return hits
}

func hitLess(a, b Hit) bool {
	if a.Score != b.Score {
		return a.Score > b.Score
	}
	if a.Name != b.Name {
		return a.Name < b.Name
	}
	if a.Path != b.Path {
		return a.Path < b.Path
	}
	return a.Chunk < b.Chunk
}

// LexicalSearch runs LexicalSearch over every memory in the store.
func (s *Store) LexicalSearch(query string, k int) []Hit {
	mems, _ := s.Scan()
	return LexicalSearch(mems, query, k)
}

// relevantLexical is Relevant under RetrievalLexical: the memories of the
// LexicalSearch hits, in hit order.
func (s *Store) relevantLexical(query string, max int) []Memory {
	mems, _ := s.Scan()
	hits := LexicalSearch(mems, query, max)
	if len(hits) == 0 {
		return nil
	}
	byPath := make(map[string]Memory, len(mems))
	for _, m := range mems {
		byPath[m.Path] = m
	}
	out := make([]Memory, 0, len(hits))
	for _, h := range hits {
		out = append(out, byPath[h.Path])
	}
	return out
}

// identRe matches a word or several joined by identifier punctuation.
var identRe = regexp.MustCompile(`[a-z0-9_]+(?:[-.:/][a-z0-9_]+)*`)

// lexTerms tokenizes like tokenize and also keeps joined identifiers whole.
func lexTerms(s string) []string {
	var out []string
	for _, w := range identRe.FindAllString(strings.ToLower(s), -1) {
		if strings.ContainsAny(w, "-.:/") {
			out = append(out, w)
		}
		out = append(out, tokenize(w)...)
	}
	return out
}

func uniqueTerms(terms []string) []string {
	seen := make(map[string]bool, len(terms))
	out := terms[:0:0]
	for _, t := range terms {
		if !seen[t] {
			seen[t] = true
			out = append(out, t)
		}
	}
	return out
}

// chunkContent splits content into at most LexicalMaxChunks chunks of at most
// LexicalChunkBytes, preferring blank lines, then whitespace, then any rune
// boundary. Empty content is one empty chunk.
func chunkContent(content string) []string {
	content = strings.TrimSpace(normalizeNewlines(content))
	var chunks []string
	cur := ""
	flush := func() {
		if cur != "" {
			chunks = append(chunks, cur)
			cur = ""
		}
	}
	for _, para := range strings.Split(content, "\n\n") {
		if len(chunks) >= LexicalMaxChunks {
			break
		}
		para = strings.TrimSpace(para)
		if para == "" {
			continue
		}
		if cur != "" && len(cur)+2+len(para) <= LexicalChunkBytes {
			cur += "\n\n" + para
			continue
		}
		flush()
		for len(para) > LexicalChunkBytes && len(chunks) < LexicalMaxChunks {
			cut := LexicalChunkBytes
			if i := strings.LastIndexAny(para[:cut], " \t\n"); i > 0 {
				cut = i
			} else {
				for cut > 0 && !utf8.RuneStart(para[cut]) {
					cut--
				}
				if cut == 0 { // no rune start at all: cut the bytes as they are
					cut = LexicalChunkBytes
				}
			}
			chunks = append(chunks, strings.TrimSpace(para[:cut]))
			para = strings.TrimSpace(para[cut:])
		}
		cur = para
	}
	flush()
	if len(chunks) == 0 {
		return []string{""}
	}
	if len(chunks) > LexicalMaxChunks {
		chunks = chunks[:LexicalMaxChunks]
	}
	return chunks
}
