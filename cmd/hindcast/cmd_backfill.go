package main

import (
	"bufio"
	"crypto/md5"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	iofs "io/fs"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/justinstimatze/hindcast/internal/bm25"
	"github.com/justinstimatze/hindcast/internal/sizes"
	"github.com/justinstimatze/hindcast/internal/store"
	"github.com/justinstimatze/hindcast/internal/tags"
	"github.com/justinstimatze/hindcast/internal/transcript"
)

// cmdBackfill walks ~/.claude/projects/*/*.jsonl, converts historical
// turns into Records, and merges them into the per-project logs, BM25
// indexes and global sketch. A turn that is already recorded is not added
// again. Uses a done-file per transcript so a re-run only reads new ones.
//
// With --rebuild every transcript is read again and recorded turns take
// the freshly parsed values. Claude Code deletes old transcripts, so
// records whose transcript is gone are kept as they are.
//
// Plaintext prompts are processed in-memory only (classification +
// token hashing). They never land on disk — same privacy guarantees
// as the live hook path.
func cmdBackfill(args []string) {
	fl := flag.NewFlagSet("backfill", flag.ExitOnError)
	verbose := fl.Bool("v", false, "verbose per-transcript output")
	rebuild := fl.Bool("rebuild", false, "re-read every transcript and refresh the recorded turns (turns whose transcript is gone are kept)")
	_ = fl.Parse(args)

	if err := runBackfill(*rebuild, *verbose); err != nil {
		fmt.Fprintf(os.Stderr, "hindcast backfill: %s\n", err)
		os.Exit(1)
	}
}

func runBackfill(rebuild, verbose bool) error {
	start := time.Now()
	projectsRoot, err := findCCProjectsRoot()
	if err != nil {
		return fmt.Errorf("cannot find CC projects dir: %w", err)
	}
	transcripts := collectTranscripts(projectsRoot)
	fmt.Fprintf(os.Stderr, "hindcast backfill: scanning %d transcript files from %s\n",
		len(transcripts), projectsRoot)

	salt, err := store.GetSalt()
	if err != nil {
		return fmt.Errorf("salt init: %w", err)
	}
	doneDir, err := backfillDoneDir()
	if err != nil {
		return fmt.Errorf("done dir: %w", err)
	}

	var (
		parsed    []parsedTurn
		doneFiles []string
		skipped   int
		read      int
		running   = map[int64]bool{}    // prompt times of turns left to the Stop hook
		names     = map[string]string{} // project hash → name, for the summary
	)
	for _, path := range transcripts {
		doneFile := filepath.Join(doneDir, transcriptKey(path))
		if !rebuild {
			if _, err := os.Stat(doneFile); err == nil {
				skipped++
				continue
			}
		}
		cwd, sessionID := sniffMeta(path)
		if cwd == "" {
			if verbose {
				fmt.Fprintf(os.Stderr, "  skip (no cwd): %s\n", path)
			}
			continue
		}
		turns, err := transcript.ParseFile(path, time.Time{})
		if err != nil {
			if verbose {
				fmt.Fprintf(os.Stderr, "  parse error %s: %s\n", path, err)
			}
			continue
		}
		project := store.ResolveProject(cwd)
		hash := store.ProjectHash(project)
		names[hash] = project
		// The last turn may still be running. The Stop hook records it when
		// it ends, so storing it now would store it twice.
		open := false
		for i, t := range turns {
			r := recordFromTurn(t, sessionID, hash, salt)
			if i == len(turns)-1 && time.Since(t.PromptTS) < stopHookWindow {
				open = true
				running[r.PromptTS.UnixMilli()] = true
			}
			parsed = append(parsed, parsedTurn{r, t.PromptUUID})
		}
		if !open {
			doneFiles = append(doneFiles, doneFile)
		}
		read++
		if verbose {
			fmt.Fprintf(os.Stderr, "  %-50s  %3d turns -> %s\n", filepath.Base(path), len(turns), project)
		}
	}

	res, err := mergeIntoStore(parsed, running, rebuild)
	if err != nil {
		return err
	}
	for _, d := range doneFiles {
		_ = markDone(d)
	}

	fmt.Fprintf(os.Stderr, "\nbackfilled %d new turns from %d transcripts (%d already recorded, %d records total; skipped %d already-done) in %s\n",
		len(res.added), read, res.matched, len(res.records), skipped,
		time.Since(start).Round(time.Millisecond))
	printTopProjects(res.added, names)
	return nil
}

func recordFromTurn(t transcript.Turn, sessionID, hash string, salt []byte) store.Record {
	toolCount := 0
	for _, c := range t.ToolCalls {
		toolCount += c
	}
	r := store.Record{
		TS:          t.StopTS.UTC(),
		PromptTS:    t.PromptTS.UTC(),
		SessionID:   sessionID,
		ProjectHash: hash,
		Model:       t.Model,
		// Classification runs on first-line only to match runtime
		// cmdPending behavior. Full prompt feeds BM25 since BM25
		// benefits from more tokens.
		TaskType:            string(tags.Classify(firstLine(t.PromptText))),
		SizeBucket:          string(sizes.Classify(t.FilesTouched, toolCount)),
		WallSeconds:         t.WallSeconds(),
		ClaudeActiveSeconds: t.ActiveSeconds,
		PromptChars:         len(t.PromptText),
		ResponseChars:       t.ResponseChars,
		ToolCalls:           t.ToolCalls,
		FilesTouched:        t.FilesTouched,
		OutputTokens:        t.OutputTokens,
		SubagentTokens:      t.SubagentTokens,
		AgentCount:          t.AgentCount,
	}
	if t.PromptText != "" {
		r.PromptTokens = bm25.HashTokens(t.PromptText, salt)
	}
	return r
}

// usable reports whether a turn belongs in the corpus. Zero wall usually
// means an incomplete turn (interrupted or malformed) and pollutes medians;
// abandoned/sleep-resumed turns (wall huge, active tiny) break the
// lognormal assumption the predictor relies on.
func usable(r store.Record) bool {
	return r.WallSeconds > 0 && !store.IsAbandonedTurn(r.WallSeconds, r.ClaudeActiveSeconds)
}

// startTolerance bounds how far a record's estimated start may be from a
// transcript turn's prompt time. Only records written before PromptTS
// existed need the estimate: their TS is when the Stop hook ran.
const startTolerance = 2 * time.Minute

// parsedTurn is a turn read from a transcript. The id tells a copy of a
// turn from another session's turn that started in the same millisecond, as
// happens when a script starts several sessions with one prompt.
type parsedTurn struct {
	store.Record
	uuid string
}

type mergeResult struct {
	records []store.Record // everything to store, oldest first
	added   []store.Record // the part that was not recorded before
	matched int            // transcript turns that were already recorded
}

// fromHook reports whether the live hook wrote a record. Only the hook knows
// the arm, permission mode and estimate; a transcript has none of them.
func fromHook(r store.Record) bool {
	return r.Arm != "" || r.PermissionMode != "" || r.ClaudeEstimateWall > 0 || r.ClaudeEstimateActive > 0
}

// mergeRecords combines recorded turns with turns parsed from transcripts.
// Each turn appears once, even when several transcript files hold it
// (Remote Control keeps a second copy, a fork copies earlier turns). With
// refresh set, a recorded turn takes the parsed values but keeps what only
// the live hook knows. A recorded turn is kept as it is when its transcript
// is gone or no longer holds a usable copy. A turn in running is not added.
func mergeRecords(existing []store.Record, parsed []parsedTurn, running map[int64]bool, refresh bool) mergeResult {
	type turnKey struct {
		start int64
		chars int
		uuid  string // empty for stored records, which don't have it
	}
	key := func(r store.Record) turnKey { return turnKey{r.PromptTS.UnixMilli(), r.PromptChars, ""} }

	byKey := map[turnKey][]int{}
	bySession := map[string][]int{}
	for i, r := range existing {
		if r.PromptTS.IsZero() {
			bySession[r.SessionID] = append(bySession[r.SessionID], i)
		} else {
			byKey[key(r)] = append(byKey[key(r)], i)
		}
	}

	// Copies of one turn can differ: a fork taken mid-turn stops short.
	// The longest usable copy is the complete one.
	var order []turnKey
	copies := map[turnKey][]store.Record{}
	sessions := map[turnKey]map[string]bool{} // by stored key: sessions with a transcript
	for _, p := range parsed {
		k := key(p.Record)
		if sessions[k] == nil {
			sessions[k] = map[string]bool{}
		}
		sessions[k][p.SessionID] = true
		k.uuid = p.uuid
		if len(copies[k]) == 0 {
			order = append(order, k)
		}
		copies[k] = append(copies[k], p.Record)
	}

	var res mergeResult
	gone := make([]bool, len(existing)) // replaced by a refreshed copy
	used := make([]bool, len(existing))
	for _, k := range order {
		p := longest(copies[k], "")
		refreshing := refresh && usable(p)

		// The record is from a session that has a copy, or else from one
		// whose own transcript is gone.
		stored := turnKey{k.start, k.chars, ""}
		var own, orphan []int
		for _, i := range byKey[stored] {
			session := existing[i].SessionID
			if slices.ContainsFunc(copies[k], func(c store.Record) bool { return c.SessionID == session }) {
				own = append(own, i)
			} else if !sessions[stored][session] {
				orphan = append(orphan, i)
			}
		}
		if len(own) == 0 {
			own = orphan
		}
		if len(own) > 0 {
			res.matched++
			if !refreshing {
				continue
			}
			// Two sessions that recorded the same start are two turns.
			live := map[string]int{}
			for _, i := range own {
				gone[i] = true
				best, ok := live[existing[i].SessionID]
				if !ok || fromHook(existing[i]) && !fromHook(existing[best]) {
					live[existing[i].SessionID] = i
				}
			}
			for session, i := range live {
				src := longest(copies[k], session)
				if !usable(src) {
					src = p
				}
				res.records = append(res.records, refreshed(existing[i], src))
			}
			continue
		}

		best := -1
		var bestGap time.Duration
		searched := map[string]bool{}
		for _, c := range copies[k] {
			if searched[c.SessionID] {
				continue
			}
			searched[c.SessionID] = true
			for _, i := range bySession[c.SessionID] {
				e := existing[i]
				if e.PromptChars != k.chars {
					continue
				}
				gap := e.TS.Add(-time.Duration(e.WallSeconds) * time.Second).Sub(time.UnixMilli(k.start)).Abs()
				if gap > startTolerance {
					continue
				}
				// The transcript holds every turn of this session, so a
				// refresh replaces all copies an older backfill left.
				gone[i] = gone[i] || refreshing
				if used[i] {
					continue
				}
				// Prefer the hook's copy: it may carry an estimate.
				better := best < 0 || gap < bestGap
				if best >= 0 && fromHook(e) != fromHook(existing[best]) {
					better = fromHook(e)
				}
				if better {
					best, bestGap = i, gap
				}
			}
		}
		if best >= 0 {
			used[best] = true
		}
		if best < 0 {
			if usable(p) && !running[k.start] {
				res.added = append(res.added, p)
			}
			continue
		}
		res.matched++
		if refreshing {
			res.records = append(res.records, refreshed(existing[best], p))
		}
	}
	for i, r := range existing {
		if !gone[i] {
			res.records = append(res.records, r)
		}
	}
	res.records = append(res.records, res.added...)
	sort.SliceStable(res.records, func(i, j int) bool { return res.records[i].TS.Before(res.records[j].TS) })
	return res
}

// longest returns the usable copy of a turn with the longest wall time,
// looking only at one session's copies when session is set.
func longest(copies []store.Record, session string) store.Record {
	var best store.Record
	for _, c := range copies {
		if session != "" && c.SessionID != session {
			continue
		}
		if usable(c) && c.WallSeconds > best.WallSeconds {
			best = c
		}
	}
	return best
}

// refreshed returns the parsed turn with what the transcript can't supply
// taken from the record of it.
func refreshed(live, p store.Record) store.Record {
	p.SessionID = live.SessionID
	p.ProjectHash = live.ProjectHash
	p.PermissionMode = live.PermissionMode
	p.Arm = live.Arm
	p.ClaudeEstimateWall = live.ClaudeEstimateWall
	p.ClaudeEstimateActive = live.ClaudeEstimateActive
	// The hook hashes the conversation around the prompt too. Its tokens
	// include the prompt's own unless the salt has changed.
	if containsAll(live.PromptTokens, p.PromptTokens) {
		p.PromptTokens = live.PromptTokens
	}
	return p
}

func containsAll(have, want []uint64) bool {
	set := make(map[uint64]bool, len(have))
	for _, h := range have {
		set[h] = true
	}
	for _, w := range want {
		if !set[w] {
			return false
		}
	}
	return true
}

// mergeIntoStore merges parsed turns into the stored records and rewrites
// the logs, indexes and sketch from the result. The new files are written
// to a staging directory first, so a failure leaves the old ones in place.
func mergeIntoStore(parsed []parsedTurn, running map[int64]bool, refresh bool) (mergeResult, error) {
	projects, err := store.ProjectsDir()
	if err != nil {
		return mergeResult{}, err
	}
	hashes := map[string]bool{}
	for _, r := range parsed {
		hashes[r.ProjectHash] = true
	}
	logs, err := filepath.Glob(filepath.Join(projects, "*.jsonl"))
	if err != nil {
		return mergeResult{}, err
	}
	for _, l := range logs {
		hashes[strings.TrimSuffix(filepath.Base(l), ".jsonl")] = true
	}

	order := make([]string, 0, len(hashes))
	for h := range hashes {
		order = append(order, h)
	}
	sort.Strings(order)

	// Hold every project's lock from read to rename, so a Stop hook can't
	// append to a log that is about to be replaced.
	for _, h := range order {
		path, err := store.LockPath(h)
		if err != nil {
			return mergeResult{}, err
		}
		lock, err := acquireLockWait(path, 5*time.Second)
		if err != nil {
			return mergeResult{}, fmt.Errorf("lock project %s: %w", h, err)
		}
		defer func() { _ = lock.Release() }()
	}

	// A killed run leaves its staging directory behind. With the locks held
	// no other backfill is using one.
	if old, err := filepath.Glob(filepath.Join(filepath.Dir(projects), ".backfill-*")); err == nil {
		for _, dir := range old {
			_ = os.RemoveAll(dir)
		}
	}

	var existing []store.Record
	unreadable := map[string][][]byte{}
	for _, h := range order {
		rs, bad, err := store.ReadLog(filepath.Join(projects, h+".jsonl"))
		if err != nil {
			return mergeResult{}, fmt.Errorf("read project %s: %w", h, err)
		}
		for i := range rs {
			// The file a record is in decides its project, as for every
			// other reader: a log may have been renamed by hand.
			rs[i].ProjectHash = h
		}
		existing = append(existing, rs...)
		unreadable[h] = bad
	}
	res := mergeRecords(existing, parsed, running, refresh)

	stage, err := os.MkdirTemp(filepath.Dir(projects), ".backfill-*")
	if err != nil {
		return mergeResult{}, err
	}
	defer func() { _ = os.RemoveAll(stage) }()

	byProject := map[string][]store.Record{}
	for _, r := range res.records {
		byProject[r.ProjectHash] = append(byProject[r.ProjectHash], r)
	}
	for _, h := range order {
		if err := store.WriteLog(filepath.Join(stage, h+".jsonl"), byProject[h], unreadable[h]); err != nil {
			return mergeResult{}, fmt.Errorf("write project %s: %w", h, err)
		}
		idx := bm25.New()
		for _, r := range byProject[h] {
			addToIndex(idx, r)
		}
		if err := idx.Save(filepath.Join(stage, h+".bm25.gob")); err != nil {
			return mergeResult{}, fmt.Errorf("index project %s: %w", h, err)
		}
	}

	// The new log is one file that holds everything, so its rename is the
	// only step that matters: stopping before it leaves the old records,
	// stopping after it at worst leaves old segments, which repeat them.
	for _, h := range order {
		log := filepath.Join(projects, h+".jsonl")
		if err := os.Rename(filepath.Join(stage, h+".jsonl"), log); err != nil {
			return mergeResult{}, err
		}
		if err := store.RemoveSegments(log); err != nil {
			return mergeResult{}, err
		}
		if err := os.Rename(filepath.Join(stage, h+".bm25.gob"), filepath.Join(projects, h+".bm25.gob")); err != nil {
			return mergeResult{}, err
		}
	}

	if path, err := store.GlobalSketchLockPath(); err == nil {
		if lock, err := acquireLockWait(path, 5*time.Second); err == nil {
			defer func() { _ = lock.Release() }()
		}
	}
	// Without refresh the sketch keeps what it has, which on a first
	// install is the seed.
	sketch, err := store.LoadSketch()
	if err != nil || refresh {
		sketch = &store.Sketch{MaxSize: store.SketchMaxWindow}
	}
	newest := res.added
	if refresh {
		newest = res.records
	}
	for _, r := range newest {
		sketch.Add(r.WallSeconds, r.ClaudeActiveSeconds)
	}
	return res, sketch.Save()
}

func acquireLockWait(path string, wait time.Duration) (*store.Lock, error) {
	deadline := time.Now().Add(wait)
	for {
		lock, err := store.AcquireLock(path)
		if err == nil || time.Now().After(deadline) {
			return lock, err
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func printTopProjects(added []store.Record, names map[string]string) {
	counts := map[string]int{}
	for _, r := range added {
		counts[names[r.ProjectHash]]++
	}
	list := make([]string, 0, len(counts))
	for n := range counts {
		list = append(list, n)
	}
	sort.Slice(list, func(i, j int) bool { return counts[list[i]] > counts[list[j]] })
	if len(list) > 10 {
		list = list[:10]
	}
	if len(list) > 0 {
		fmt.Fprintf(os.Stderr, "\nTop projects by new turns:\n")
	}
	for _, n := range list {
		fmt.Fprintf(os.Stderr, "  %4d  %s\n", counts[n], n)
	}
}

func findCCProjectsRoot() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	path := filepath.Join(home, ".claude", "projects")
	if _, err := os.Stat(path); err != nil {
		return "", err
	}
	return path, nil
}

func collectTranscripts(root string) []string {
	var paths []string
	_ = filepath.WalkDir(root, func(p string, d iofs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			// Skip subagent transcripts — hindcast only tracks main sessions.
			if d.Name() == "subagents" {
				return iofs.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(p, ".jsonl") {
			return nil
		}
		paths = append(paths, p)
		return nil
	})
	sort.Strings(paths)
	return paths
}

// sniffMeta reads the first few entries of a transcript to discover its
// cwd and sessionId. Both are stable across a transcript; we only need
// one hit each.
func sniffMeta(path string) (cwd, sessionID string) {
	f, err := os.Open(path)
	if err != nil {
		return "", ""
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for sc.Scan() {
		var e struct {
			CWD       string `json:"cwd"`
			SessionID string `json:"sessionId"`
		}
		if err := json.Unmarshal(sc.Bytes(), &e); err != nil {
			continue
		}
		if cwd == "" {
			cwd = e.CWD
		}
		if sessionID == "" {
			sessionID = e.SessionID
		}
		if cwd != "" && sessionID != "" {
			return
		}
	}
	return
}

func transcriptKey(path string) string {
	sum := md5.Sum([]byte(path))
	return hex.EncodeToString(sum[:])[:16]
}

func backfillDoneDir() (string, error) {
	root, err := store.HindcastDir()
	if err != nil {
		return "", err
	}
	dir := filepath.Join(root, "backfill-done")
	if err := os.MkdirAll(dir, 0700); err != nil {
		return "", err
	}
	return dir, nil
}

func markDone(path string) error {
	return os.WriteFile(path, []byte(time.Now().UTC().Format(time.RFC3339)), 0600)
}
