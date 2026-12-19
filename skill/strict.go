package skill

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"gopkg.in/yaml.v3"
)

// Default limits applied by LoadDirStrict when the matching LoadOptions field is
// zero or negative.
const (
	DefaultMaxSkillFileBytes   = 128 << 10 // one SKILL.md manifest
	DefaultMaxSkills           = 256       // skills in one catalog
	DefaultMaxCatalogBytes     = 4 << 20   // all manifests of one catalog together
	DefaultMaxDirEntries       = 4096      // directory entries scanned in the root
	DefaultMaxDescriptionBytes = 1024      // agentskills.io description limit
	maxSkillNameLen            = 64        // agentskills.io name limit
)

// Errors returned (wrapped, with the offending path and a hint) by
// LoadDirStrict. Test with errors.Is.
var (
	// ErrInvalidSkill: the manifest is not valid UTF-8, has no or malformed YAML
	// frontmatter, or lacks a valid name or description.
	ErrInvalidSkill = errors.New("invalid skill manifest")
	// ErrDuplicateSkill: two manifests declare the same skill name.
	ErrDuplicateSkill = errors.New("duplicate skill name")
	// ErrSkillTooLarge: one manifest exceeds LoadOptions.MaxFileBytes.
	ErrSkillTooLarge = errors.New("skill manifest too large")
	// ErrCatalogTooLarge: the catalog exceeds LoadOptions.MaxSkills,
	// MaxTotalBytes or MaxDirEntries.
	ErrCatalogTooLarge = errors.New("skill catalog too large")
	// ErrUnsafeSkillPath: a manifest or skill directory is a symlink, is not a
	// regular file, resolves outside the trusted root, or changed while loading.
	ErrUnsafeSkillPath = errors.New("unsafe skill path")
)

// LoadOptions bounds LoadDirStrict. Zero (or negative) fields use the Default*
// constants.
type LoadOptions struct {
	// MaxFileBytes caps the size of one manifest (SKILL.md or bare .md file).
	MaxFileBytes int64
	// MaxSkills caps the number of skills in the catalog.
	MaxSkills int
	// MaxTotalBytes caps the combined size of all manifests.
	MaxTotalBytes int64
	// MaxDirEntries caps how many entries of the root directory are scanned,
	// skill or not, so a huge directory cannot exhaust memory.
	MaxDirEntries int
	// MaxDescriptionBytes caps a skill's description.
	MaxDescriptionBytes int
}

func (o LoadOptions) withDefaults() LoadOptions {
	if o.MaxFileBytes <= 0 {
		o.MaxFileBytes = DefaultMaxSkillFileBytes
	}
	if o.MaxSkills <= 0 {
		o.MaxSkills = DefaultMaxSkills
	}
	if o.MaxTotalBytes <= 0 {
		o.MaxTotalBytes = DefaultMaxCatalogBytes
	}
	if o.MaxDirEntries <= 0 {
		o.MaxDirEntries = DefaultMaxDirEntries
	}
	if o.MaxDescriptionBytes <= 0 {
		o.MaxDescriptionBytes = DefaultMaxDescriptionBytes
	}
	return o
}

// LoadDirStrict is the opt-in strict counterpart of LoadDir. It discovers skills
// with the same layout (root/<skill>/SKILL.md or root/<name>.md) but fails the
// whole load, with an error naming the file and the fix, instead of skipping or
// guessing:
//
//   - every manifest must be valid UTF-8 and start with well-formed YAML
//     frontmatter declaring a name (1-64 chars: letters, digits, '.', '_', '-';
//     first char a letter or digit) and a nonempty description (whitespace is
//     collapsed to single spaces; control characters are rejected). There is no
//     filename fallback for the name;
//   - two manifests declaring the same name are rejected (LoadDir lets the later
//     one win);
//   - manifest size, skill count, total catalog size and root entries scanned are
//     bounded by opts, and reads are bounded too, so an oversized file is never
//     read whole;
//   - dir is the explicitly trusted root. It is resolved once (it may itself be a
//     symlink); below it, symlinked skill directories or manifests, non-regular
//     manifests, and paths resolving outside the root are rejected. Read errors
//     are returned rather than skipped. Non-.md files and directories without a
//     SKILL.md are ignored, as in LoadDir.
//
// Only manifests are read. Bundled scripts and resources in a skill directory are
// never read, loaded or executed; a skill's instructions may reference them via
// ${SKILL_DIR}, and running them is up to the agent's other, permission-checked
// tools.
//
// Files that LoadDir accepts may be rejected here (for example a bare README.md
// without frontmatter in the root, a manifest without a description, or a name
// that LoadDir would take from the filename), which is why strict loading is
// opt-in and LoadDir is unchanged.
//
// TOCTOU: checks are made with Lstat and re-verified on the opened file
// (os.SameFile), which narrows but cannot close the window in which a writer to
// the root swaps a path component. The root must not be writable by anyone less
// trusted than the host; isolating it (ownership, permissions, read-only mounts or
// a sandbox) is the host's responsibility.
func LoadDirStrict(dir string, opts LoadOptions) (*Registry, error) {
	opts = opts.withDefaults()
	abs, err := filepath.Abs(dir)
	if err != nil {
		return nil, fmt.Errorf("skill: resolve root %q: %w", dir, err)
	}
	root, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return nil, fmt.Errorf("skill: resolve root %q: %w", dir, err)
	}
	if fi, err := os.Stat(root); err != nil {
		return nil, fmt.Errorf("skill: root %q: %w", dir, err)
	} else if !fi.IsDir() {
		return nil, fmt.Errorf("skill: root %q is not a directory", dir)
	}

	names, err := readDirNamesBounded(root, opts.MaxDirEntries)
	if err != nil {
		return nil, err
	}

	r := NewRegistry()
	seen := map[string]string{} // skill name -> manifest path
	var total int64
	for _, name := range names {
		entry := filepath.Join(root, name)
		manifest, skillDir, err := strictManifestPath(root, entry, name)
		if err != nil {
			return nil, err
		}
		if manifest == "" {
			continue
		}
		data, err := readManifestBounded(root, manifest, opts.MaxFileBytes)
		if err != nil {
			return nil, err
		}
		total += int64(len(data))
		if total > opts.MaxTotalBytes {
			return nil, fmt.Errorf("skill: %s: %w: manifests total more than %d bytes; raise LoadOptions.MaxTotalBytes or split the catalog", manifest, ErrCatalogTooLarge, opts.MaxTotalBytes)
		}
		s, err := parseStrict(data, opts.MaxDescriptionBytes)
		if err != nil {
			return nil, fmt.Errorf("skill: %s: %w", manifest, err)
		}
		if prev, dup := seen[s.Name]; dup {
			return nil, fmt.Errorf("skill: %s: %w: %q is already declared by %s; rename one of them", manifest, ErrDuplicateSkill, s.Name, prev)
		}
		if len(seen) >= opts.MaxSkills {
			return nil, fmt.Errorf("skill: %s: %w: more than %d skills; raise LoadOptions.MaxSkills or split the catalog", manifest, ErrCatalogTooLarge, opts.MaxSkills)
		}
		seen[s.Name] = manifest
		s.Dir = skillDir
		r.Add(s)
	}
	return r, nil
}

// readDirNamesBounded returns the sorted entry names of root, failing once more
// than max entries are found instead of listing an unbounded directory.
func readDirNamesBounded(root string, max int) ([]string, error) {
	f, err := os.Open(root)
	if err != nil {
		return nil, fmt.Errorf("skill: open root: %w", err)
	}
	defer f.Close()
	var names []string
	for {
		batch, err := f.Readdirnames(256)
		names = append(names, batch...)
		if len(names) > max {
			return nil, fmt.Errorf("skill: %s: %w: more than %d directory entries; raise LoadOptions.MaxDirEntries or move unrelated files out of the skills root", root, ErrCatalogTooLarge, max)
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("skill: read root: %w", err)
		}
		if len(batch) == 0 {
			break
		}
	}
	sort.Strings(names)
	return names, nil
}

// strictManifestPath decides whether the root entry is a skill. It returns the
// manifest to read and the skill's directory, or "" to ignore the entry.
func strictManifestPath(root, entry, name string) (manifest, skillDir string, err error) {
	fi, err := os.Lstat(entry)
	if err != nil {
		return "", "", fmt.Errorf("skill: %s: %w", entry, err)
	}
	isMD := strings.HasSuffix(name, ".md")
	switch mode := fi.Mode(); {
	case mode&os.ModeSymlink != 0:
		if isMD {
			return "", "", fmt.Errorf("skill: %s: %w: symlinked manifests are not loaded; copy the file into the skills root", entry, ErrUnsafeSkillPath)
		}
		if target, statErr := os.Stat(entry); statErr == nil && target.IsDir() {
			return "", "", fmt.Errorf("skill: %s: %w: symlinked skill directories are not loaded; copy the skill into the skills root", entry, ErrUnsafeSkillPath)
		}
		return "", "", nil // e.g. a symlinked non-skill file, which LoadDir ignores too
	case mode.IsDir():
		p := filepath.Join(entry, "SKILL.md")
		if _, err := os.Lstat(p); errors.Is(err, os.ErrNotExist) {
			return "", "", nil // not a skill directory
		} else if err != nil {
			return "", "", fmt.Errorf("skill: %s: %w", p, err)
		}
		return p, entry, nil
	case isMD:
		return entry, root, nil
	default:
		return "", "", nil
	}
}

// readManifestBounded reads at most max bytes of a regular, non-symlinked file
// inside root, failing on anything larger.
func readManifestBounded(root, path string, max int64) ([]byte, error) {
	lfi, err := os.Lstat(path)
	if err != nil {
		return nil, fmt.Errorf("skill: %s: %w", path, err)
	}
	if lfi.Mode()&os.ModeSymlink != 0 {
		return nil, fmt.Errorf("skill: %s: %w: symlinked manifests are not loaded; replace the link with the file", path, ErrUnsafeSkillPath)
	}
	if !lfi.Mode().IsRegular() {
		return nil, fmt.Errorf("skill: %s: %w: manifest is not a regular file", path, ErrUnsafeSkillPath)
	}
	if lfi.Size() > max {
		return nil, fmt.Errorf("skill: %s: %w: %d bytes exceeds the %d-byte limit (LoadOptions.MaxFileBytes); move reference material into separate files", path, ErrSkillTooLarge, lfi.Size(), max)
	}
	// Defence in depth: the resolved manifest must still be inside the root.
	if real, err := filepath.EvalSymlinks(path); err != nil {
		return nil, fmt.Errorf("skill: %s: %w", path, err)
	} else if !within(root, real) {
		return nil, fmt.Errorf("skill: %s: %w: resolves outside the trusted root %s", path, ErrUnsafeSkillPath, root)
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("skill: %s: %w", path, err)
	}
	defer f.Close()
	ofi, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("skill: %s: %w", path, err)
	}
	if !os.SameFile(lfi, ofi) {
		return nil, fmt.Errorf("skill: %s: %w: file changed while loading", path, ErrUnsafeSkillPath)
	}
	data, err := io.ReadAll(io.LimitReader(f, max+1))
	if err != nil {
		return nil, fmt.Errorf("skill: %s: %w", path, err)
	}
	if int64(len(data)) > max {
		return nil, fmt.Errorf("skill: %s: %w: exceeds the %d-byte limit (LoadOptions.MaxFileBytes)", path, ErrSkillTooLarge, max)
	}
	return data, nil
}

// within reports whether path is root or below it (both already resolved).
func within(root, path string) bool {
	rel, err := filepath.Rel(root, path)
	return err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) && !filepath.IsAbs(rel)
}

// parseStrict parses a manifest, rejecting what parse would silently tolerate.
// Returned errors wrap ErrInvalidSkill.
func parseStrict(data []byte, maxDesc int) (Skill, error) {
	if !utf8.Valid(data) {
		return Skill{}, fmt.Errorf("%w: not valid UTF-8", ErrInvalidSkill)
	}
	src := strings.TrimPrefix(string(data), "\uFEFF")
	head, body, ok := splitFrontmatter(src)
	if !ok {
		return Skill{}, fmt.Errorf("%w: missing YAML frontmatter; start the file with a \"---\" line, then name: and description:, then a closing \"---\" line", ErrInvalidSkill)
	}
	var fm frontmatter
	if err := yaml.Unmarshal([]byte(head), &fm); err != nil {
		return Skill{}, fmt.Errorf("%w: malformed YAML frontmatter: %v", ErrInvalidSkill, err)
	}
	s := fm.skill()
	if err := validName(s.Name); err != nil {
		return Skill{}, err
	}
	desc := strings.Join(strings.Fields(s.Description), " ")
	switch {
	case desc == "":
		return Skill{}, fmt.Errorf("%w: skill %q has no description; add a description: saying what it does and when to use it", ErrInvalidSkill, s.Name)
	case len(desc) > maxDesc:
		return Skill{}, fmt.Errorf("%w: skill %q description is %d bytes, over the %d-byte limit (LoadOptions.MaxDescriptionBytes)", ErrInvalidSkill, s.Name, len(desc), maxDesc)
	case strings.IndexFunc(desc, unicode.IsControl) >= 0:
		return Skill{}, fmt.Errorf("%w: skill %q description contains control characters", ErrInvalidSkill, s.Name)
	}
	s.Description = desc
	s.Instructions = strings.TrimSpace(body)
	return s, nil
}

// validName enforces a conservative skill name: it is rendered into the listing
// and into the <invoked-skill name="..."> envelope compaction keys on, so it must
// not carry quotes, whitespace or markup.
func validName(name string) error {
	if name == "" {
		return fmt.Errorf("%w: missing name; add name: to the frontmatter", ErrInvalidSkill)
	}
	if len(name) > maxSkillNameLen {
		return fmt.Errorf("%w: name %q is longer than %d characters", ErrInvalidSkill, name, maxSkillNameLen)
	}
	for i, c := range name {
		alnum := c < utf8.RuneSelf && (unicode.IsLetter(c) || unicode.IsDigit(c))
		if alnum || (i > 0 && (c == '-' || c == '_' || c == '.')) {
			continue
		}
		return fmt.Errorf("%w: name %q may only contain ASCII letters, digits, '.', '_' and '-', and must start with a letter or digit", ErrInvalidSkill, name)
	}
	return nil
}
