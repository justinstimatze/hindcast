package main

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/justinstimatze/hindcast/internal/store"
)

// backfillHome gives a test its own HOME, lock directory and transcript
// folder.
func backfillHome(t *testing.T) (transcripts string) {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("TMPDIR", t.TempDir())
	transcripts = filepath.Join(home, ".claude", "projects", "-work-proj")
	if err := os.MkdirAll(transcripts, 0700); err != nil {
		t.Fatal(err)
	}
	return transcripts
}

func writeTranscript(t *testing.T, path, session string, start time.Time, walls ...int) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		t.Fatal(err)
	}
	var out string
	for i, w := range walls {
		at := start.Add(time.Duration(i) * time.Hour)
		out += fmt.Sprintf(`{"type":"user","message":{"role":"user","content":"task %d"},"timestamp":%q,"sessionId":%q,"cwd":"/work/proj"}
{"type":"assistant","message":{"role":"assistant","model":"m","content":[{"type":"text","text":"ok"}]},"timestamp":%q,"sessionId":%q}
`, i, at.Format(time.RFC3339Nano), session, at.Add(time.Duration(w)*time.Second).Format(time.RFC3339Nano), session)
	}
	if err := os.WriteFile(path, []byte(out), 0600); err != nil {
		t.Fatal(err)
	}
}

func storedWalls(t *testing.T) []int {
	t.Helper()
	rs, err := loadAllRecords()
	if err != nil {
		t.Fatal(err)
	}
	walls := make([]int, len(rs))
	for i, r := range rs { // newest first
		walls[len(rs)-1-i] = r.WallSeconds
	}
	return walls
}

func wantWalls(t *testing.T, when string, want ...int) {
	t.Helper()
	if got := storedWalls(t); fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("%s: stored walls %v, want %v", when, got, want)
	}
}

func backfill(t *testing.T, rebuild bool) {
	t.Helper()
	if err := runBackfill(rebuild, false); err != nil {
		t.Fatal(err)
	}
}

func TestRebuildKeepsTurnsWhoseTranscriptIsGone(t *testing.T) {
	dir := backfillHome(t)
	start := time.Now().UTC().Add(-72 * time.Hour).Truncate(time.Second)
	old, recent := filepath.Join(dir, "old.jsonl"), filepath.Join(dir, "recent.jsonl")
	writeTranscript(t, old, "old", start, 10, 20)
	writeTranscript(t, recent, "recent", start.Add(24*time.Hour), 30)
	backfill(t, false)
	wantWalls(t, "after backfill", 10, 20, 30)

	accuracy, err := store.AccuracyLogPath(store.ProjectHash("proj"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(accuracy, []byte("{}\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(old); err != nil {
		t.Fatal(err)
	}
	backfill(t, true)
	wantWalls(t, "after rebuild", 10, 20, 30)
	if _, err := os.Stat(accuracy); err != nil {
		t.Fatalf("rebuild removed the accuracy log: %v", err)
	}
}

func TestBackfillDoesNotRepeatLiveTurns(t *testing.T) {
	dir := backfillHome(t)
	start := time.Now().UTC().Add(-48 * time.Hour).Truncate(time.Second)
	writeTranscript(t, filepath.Join(dir, "s.jsonl"), "s", start, 10, 20, 30)

	// The Stop hook recorded two of the three: one as older versions did,
	// without PromptTS and a few seconds late, one with it. Both carry an
	// estimate, which no transcript has.
	hash := store.ProjectHash("elsewhere")
	log, err := store.ProjectLogPath(hash)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range []store.Record{
		{TS: start.Add(14 * time.Second), WallSeconds: 8, ClaudeEstimateWall: 99},
		{TS: start.Add(time.Hour + 22*time.Second), PromptTS: start.Add(time.Hour), WallSeconds: 18, ClaudeEstimateWall: 98},
	} {
		r.SessionID, r.ProjectHash, r.PromptChars = "s", hash, len("task 0")
		if err := store.AppendRecord(log, r); err != nil {
			t.Fatal(err)
		}
	}

	backfill(t, false)
	rs, err := loadAllRecords()
	if err != nil {
		t.Fatal(err)
	}
	if len(rs) != 3 {
		t.Fatalf("backfill stored %d records, want 3", len(rs))
	}

	backfill(t, true)
	rs, err = loadAllRecords()
	if err != nil {
		t.Fatal(err)
	}
	estimates := map[int]int{}
	for _, r := range rs {
		estimates[r.WallSeconds] = r.ClaudeEstimateWall
		if r.ClaudeEstimateWall > 0 && r.ProjectHash != hash {
			t.Errorf("rebuild moved a live record to another project")
		}
	}
	if fmt.Sprint(estimates) != fmt.Sprint(map[int]int{10: 99, 20: 98, 30: 0}) || len(rs) != 3 {
		t.Fatalf("after rebuild: %d records, wall→estimate %v", len(rs), estimates)
	}
}

func TestBackfillCountsMirroredTranscriptOnce(t *testing.T) {
	dir := backfillHome(t)
	start := time.Now().UTC().Add(-48 * time.Hour).Truncate(time.Second)
	writeTranscript(t, filepath.Join(dir, "s.jsonl"), "s", start, 10, 20)
	writeTranscript(t, filepath.Join(dir, "s", "remote-control", "s.jsonl"), "s", start, 10, 20)
	backfill(t, false)
	wantWalls(t, "with a mirror", 10, 20)
}

func TestRebuildRemovesDuplicatesFromOlderBackfill(t *testing.T) {
	dir := backfillHome(t)
	start := time.Now().UTC().Add(-48 * time.Hour).Truncate(time.Second)
	writeTranscript(t, filepath.Join(dir, "s.jsonl"), "s", start, 10)
	hash := store.ProjectHash("proj")
	log, err := store.ProjectLogPath(hash)
	if err != nil {
		t.Fatal(err)
	}
	for _, late := range []int{0, 3} {
		r := store.Record{TS: start.Add(time.Duration(10+late) * time.Second), SessionID: "s",
			ProjectHash: hash, PromptChars: len("task 0"), WallSeconds: 10}
		if err := store.AppendRecord(log, r); err != nil {
			t.Fatal(err)
		}
	}
	backfill(t, true)
	wantWalls(t, "after rebuild", 10)
}

func TestBackfillKeepsSeededSketch(t *testing.T) {
	dir := backfillHome(t)
	seeded := &store.Sketch{}
	seeded.Add(500, 400)
	if err := seeded.Save(); err != nil {
		t.Fatal(err)
	}
	writeTranscript(t, filepath.Join(dir, "s.jsonl"), "s", time.Now().UTC().Add(-time.Hour), 10)
	backfill(t, false)
	sk, err := store.LoadSketch()
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(sk.Wall) != "[500 10]" {
		t.Fatalf("sketch walls %v, want the seed and the new turn", sk.Wall)
	}
}
