// Package memory gives the agent persistent, file-backed long-term memory.
// Each memory is a markdown file with YAML frontmatter
// (name / description / type) in a memory directory; a MEMORY.md index lists
// them. The agent recalls memories relevant to a query and records new ones via
// tools, and relevant memories can be auto-injected into the conversation.
package memory

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"
	"unicode"
)

// Type classifies a memory.
type Type string

const (
	TypeUser      Type = "user"      // facts about the user (role, preferences)
	TypeFeedback  Type = "feedback"  // guidance on how the agent should work
	TypeProject   Type = "project"   // ongoing work, goals, constraints
	TypeReference Type = "reference" // pointers to external resources
)

// Memory is a single stored fact.
type Memory struct {
	Name        string
	Description string
	Type        Type
	Content     string
	Path        string
	ModTime     time.Time
}

// Store is a memory directory.
type Store struct {
	Dir string
	// Retrieval selects how Relevant (and so RecallMemory and auto-injection)
	// ranks memories. The zero value, RetrievalKeyword, is the original
	// keyword scorer; RetrievalLexical opts into LexicalSearch (BM25).
	Retrieval Retrieval
}

// NewStore roots a store at dir (created on first write).
func NewStore(dir string) *Store { return &Store{Dir: dir} }

const indexFile = "MEMORY.md"

func (s *Store) ensure() error { return os.MkdirAll(s.Dir, 0o700) }

var slugRe = regexp.MustCompile(`[^a-z0-9]+`)

func slug(name string) string {
	s := slugRe.ReplaceAllString(strings.ToLower(name), "-")
	return strings.Trim(s, "-")
}

// ErrInvalidName is returned (wrapped) for a memory name that cannot identify
// a record: empty, containing control characters such as a newline, without
// any ASCII letter or digit, or one that would map onto the MEMORY.md index.
var ErrInvalidName = errors.New("memory: invalid name")

// ErrNameCollision is returned (wrapped) when a name maps to the file of a
// memory stored under a different name. Save refuses to overwrite that record
// and Read refuses to return it.
var ErrNameCollision = errors.New("memory: name collides with an existing memory")

// identify validates a memory name and returns its canonical form (surrounding
// whitespace trimmed, as the frontmatter stores it) and its file slug.
//
// The file of a memory is the ASCII slug of its name: lower-cased, every run of
// characters outside [a-z0-9] replaced by "-". This is unchanged, so existing
// memories keep resolving to the same files. Because the slug is lossy
// ("C++" and "C#" are both "c"), the name stored in the file's frontmatter is
// the record's identity, and Save/Read compare against it.
func identify(name string) (canonical, id string, err error) {
	canonical = strings.TrimSpace(name)
	if canonical == "" {
		return "", "", fmt.Errorf("%w: name is required", ErrInvalidName)
	}
	for _, r := range canonical {
		if unicode.IsControl(r) {
			return "", "", fmt.Errorf("%w: name %q contains a control character", ErrInvalidName, canonical)
		}
	}
	id = slug(canonical)
	if id == "" {
		return "", "", fmt.Errorf("%w: name %q needs at least one ASCII letter or digit", ErrInvalidName, canonical)
	}
	if id == strings.ToLower(strings.TrimSuffix(indexFile, ".md")) {
		return "", "", fmt.Errorf("%w: name %q is reserved for the %s index", ErrInvalidName, canonical, indexFile)
	}
	return canonical, id, nil
}

// Scan reads every memory file (excluding the index), newest first.
func (s *Store) Scan() ([]Memory, error) {
	entries, err := os.ReadDir(s.Dir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var out []Memory
	for _, e := range entries {
		if e.IsDir() || e.Name() == indexFile || !strings.HasSuffix(e.Name(), ".md") {
			continue
		}
		m, err := s.readFile(filepath.Join(s.Dir, e.Name()))
		if err == nil {
			out = append(out, m)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if !out[i].ModTime.Equal(out[j].ModTime) {
			return out[i].ModTime.After(out[j].ModTime)
		}
		return out[i].Path < out[j].Path // equal times: stable order by file
	})
	return out, nil
}

// Read returns the memory with the given name (or its slug). A name whose
// slug points at a memory stored under a different name is not that memory:
// Read returns an error wrapping both ErrNameCollision and fs.ErrNotExist.
func (s *Store) Read(name string) (Memory, error) {
	canonical, id, err := identify(name)
	if err != nil {
		return Memory{}, err
	}
	m, err := s.readFile(filepath.Join(s.Dir, id+".md"))
	if err != nil {
		return Memory{}, err
	}
	if canonical != id && m.Name != canonical {
		return Memory{}, fmt.Errorf("%w: %q maps to %s.md, which holds memory %q: %w",
			ErrNameCollision, canonical, id, m.Name, fs.ErrNotExist)
	}
	return m, nil
}

func (s *Store) readFile(path string) (Memory, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Memory{}, err
	}
	m := parseFrontmatter(string(data))
	m.Path = path
	if m.Name == "" {
		m.Name = strings.TrimSuffix(filepath.Base(path), ".md")
	}
	if info, e := os.Stat(path); e == nil {
		m.ModTime = info.ModTime()
	}
	return m, nil
}

// Save writes a memory file and rebuilds the MEMORY.md index.
//
// Saving under the name of an existing memory updates it. The name is trimmed
// of surrounding whitespace; an invalid name fails with ErrInvalidName (see
// identify for the rules), and a name whose file already holds a memory with a
// different name (for example "C#" when "C++" is stored, or "foo-bar" when
// "Foo Bar" is) fails with ErrNameCollision and leaves that memory untouched.
// A file without a frontmatter name is identified by its base name.
//
// Persistence guarantees:
//   - Within one process, Saves to the same directory (through any Store value
//     for it) are serialized: the collision check, the record write and the
//     index rebuild run as one step, so concurrent Saves cannot interleave.
//   - The record and the index are each replaced atomically (temporary file in
//     the same directory, fsync, rename, then a best-effort directory fsync). A
//     failed or interrupted write leaves the previous file intact; readers
//     (Read, Scan, Index) never see a truncated file and take no lock.
//   - The record is written before the index, as two separate replacements.
//     If the index write fails, Save returns the error with the record already
//     saved; the record files are the source of truth and the index is derived
//     from them. The next successful Save, or RebuildIndex, repairs it. A
//     crash mid-write can leave a ".memory-*.tmp" file in the directory; it
//     is never read as a memory and is safe to delete.
//   - Files are written with mode 0600 as new inodes: a symbolic link or hard
//     link at a record's or the index's path is replaced, not written through.
//   - Between processes there is no lock. A new record is published with a
//     hard link that fails if the file appeared meanwhile, and the collision
//     check is then repeated, so another process cannot make Save overwrite a
//     memory stored under a different name (where the file system lacks hard
//     links this falls back to rename and that protection is lost). Concurrent
//     updates of the same memory are last-writer-wins, and two processes
//     rebuilding the index at the same time can leave an index that misses the
//     other's newest record until the next rebuild.
func (s *Store) Save(m Memory) error {
	canonical, id, err := identify(m.Name)
	if err != nil {
		return err
	}
	m.Name = canonical
	data := []byte(renderFrontmatter(m))
	unlock := s.lock()
	defer unlock()
	if err := s.ensure(); err != nil {
		return err
	}
	path := filepath.Join(s.Dir, id+".md")
	for attempt := 0; ; attempt++ {
		existing, err := s.readFile(path)
		exists := err == nil
		switch {
		case exists:
			if existing.Name != canonical {
				return fmt.Errorf("%w: %q maps to %s.md, which holds memory %q; save under that exact name to update it, or choose a distinct name",
					ErrNameCollision, canonical, id, existing.Name)
			}
		case !errors.Is(err, fs.ErrNotExist):
			return err
		}
		err = writeAtomic(path, data, !exists)
		if err == nil {
			break
		}
		if !errors.Is(err, fs.ErrExist) || attempt > 0 {
			return err
		}
		// Another process created the file after the check: check again.
	}
	return s.rebuildIndex()
}

// RebuildIndex rewrites MEMORY.md from the memory files on disk. Save already
// does this; call it to repair an index left stale by a failed Save or by
// another process writing to the same directory.
func (s *Store) RebuildIndex() error {
	unlock := s.lock()
	defer unlock()
	if err := s.ensure(); err != nil {
		return err
	}
	return s.rebuildIndex()
}

// Index returns the MEMORY.md content (an index of memories), building it from a
// scan if the file is absent.
func (s *Store) Index() string {
	if data, err := os.ReadFile(filepath.Join(s.Dir, indexFile)); err == nil {
		return string(data)
	}
	return s.buildIndex()
}

// rebuildIndex replaces the index; the caller holds the directory lock.
func (s *Store) rebuildIndex() error {
	mems, err := s.Scan()
	if err != nil {
		return err
	}
	return writeAtomic(filepath.Join(s.Dir, indexFile), []byte(renderIndex(mems)), false)
}

func (s *Store) buildIndex() string {
	mems, _ := s.Scan()
	return renderIndex(mems)
}

func renderIndex(mems []Memory) string {
	var b strings.Builder
	b.WriteString("# Memory\n\n")
	if len(mems) == 0 {
		b.WriteString("(no memories yet)\n")
		return b.String()
	}
	for _, m := range mems {
		fmt.Fprintf(&b, "- [%s](%s) — %s\n", m.Name, filepath.Base(m.Path), m.Description)
	}
	return b.String()
}

// parseFrontmatter extracts name/description/type and the body from a markdown
// file with optional YAML frontmatter.
func parseFrontmatter(s string) Memory {
	var m Memory
	if strings.HasPrefix(s, "---") {
		rest := strings.TrimPrefix(s, "---")
		rest = strings.TrimLeft(rest, "\r\n")
		if i := strings.Index(rest, "\n---"); i >= 0 {
			head := rest[:i]
			body := rest[i+len("\n---"):]
			body = strings.TrimLeft(body, "-")
			m.Content = strings.TrimLeft(body, "\r\n")
			for _, line := range strings.Split(head, "\n") {
				k, v, ok := strings.Cut(line, ":")
				if !ok {
					continue
				}
				k = strings.TrimSpace(k)
				v = strings.TrimSpace(v)
				switch k {
				case "name":
					m.Name = v
				case "description":
					m.Description = v
				case "type":
					m.Type = Type(v)
				}
			}
			return m
		}
	}
	m.Content = s
	return m
}

// oneLine keeps a frontmatter value on its line: line breaks become spaces,
// so a description or type cannot add fields (such as a second name).
func oneLine(v string) string {
	return strings.TrimSpace(strings.NewReplacer("\r\n", " ", "\r", " ", "\n", " ").Replace(v))
}

func renderFrontmatter(m Memory) string {
	var b strings.Builder
	b.WriteString("---\n")
	fmt.Fprintf(&b, "name: %s\n", m.Name)
	fmt.Fprintf(&b, "description: %s\n", oneLine(m.Description))
	if t := oneLine(string(m.Type)); t != "" {
		fmt.Fprintf(&b, "type: %s\n", t)
	}
	b.WriteString("---\n\n")
	b.WriteString(strings.TrimRight(m.Content, "\n"))
	b.WriteString("\n")
	return b.String()
}
