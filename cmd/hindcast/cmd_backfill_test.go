package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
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
	writeTranscript(t, filepath.Join(dir, "s.jsonl"), "s", time.Now().UTC().Add(-24*time.Hour), 10)
	backfill(t, false)
	sk, err := store.LoadSketch()
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(sk.Wall) != "[500 10]" {
		t.Fatalf("sketch walls %v, want the seed and the new turn", sk.Wall)
	}
}

// aged is a time outside the Stop hook's window.
func aged() time.Time { return time.Now().UTC().Add(-48 * time.Hour).Truncate(time.Second) }

func recorded(session string, start time.Time, wall int) store.Record {
	return store.Record{TS: start.Add(time.Duration(wall) * time.Second), PromptTS: start, SessionID: session,
		ProjectHash: store.ProjectHash("proj"), PromptChars: len("task 0"), WallSeconds: wall}
}

// storeRecords appends records to the log of project proj.
func storeRecords(t *testing.T, rs ...store.Record) (log string) {
	t.Helper()
	log, err := store.ProjectLogPath(store.ProjectHash("proj"))
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range rs {
		if err := store.AppendRecord(log, r); err != nil {
			t.Fatal(err)
		}
	}
	return log
}

func TestBackfillKeepsRecordsNamingAnotherProject(t *testing.T) {
	backfillHome(t)
	r := recorded("s", aged(), 10)
	r.ProjectHash = "deadbeef" // the log was renamed by hand
	storeRecords(t, r)
	backfill(t, false)
	wantWalls(t, "after backfill", 10)
}

func TestBackfillKeepsUnreadableLines(t *testing.T) {
	backfillHome(t)
	log := storeRecords(t, recorded("s", aged(), 10))
	f, err := os.OpenFile(log, os.O_APPEND|os.O_WRONLY, 0600)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.WriteString(`{"torn":` + "\n"); err != nil {
		t.Fatal(err)
	}
	f.Close()
	storeRecords(t, recorded("s", aged().Add(time.Hour), 20))
	backfill(t, true)
	backfill(t, true)
	wantWalls(t, "after rebuild", 10, 20)
	data, err := os.ReadFile(log)
	if err != nil {
		t.Fatal(err)
	}
	if n := strings.Count(string(data), `{"torn":`); n != 1 {
		t.Fatalf("unreadable line is there %d times, want 1", n)
	}
}

func TestRebuildKeepsTurnItsTranscriptCutsShort(t *testing.T) {
	dir := backfillHome(t)
	storeRecords(t, recorded("s", aged(), 10))
	writeTranscript(t, filepath.Join(dir, "s.jsonl"), "s", aged(), 0)
	backfill(t, true)
	wantWalls(t, "after rebuild", 10)
}

func TestBackfillTakesTheCompleteCopy(t *testing.T) {
	dir := backfillHome(t)
	writeTranscript(t, filepath.Join(dir, "a.jsonl"), "a", aged(), 0)
	writeTranscript(t, filepath.Join(dir, "b.jsonl"), "b", aged(), 10)
	backfill(t, false)
	wantWalls(t, "with a fork cut short", 10)
}

func TestRebuildKeepsTheEstimateOfADuplicate(t *testing.T) {
	for _, withPromptTS := range []bool{true, false} {
		dir := backfillHome(t)
		writeTranscript(t, filepath.Join(dir, "s.jsonl"), "s", aged(), 10)
		copied, live := recorded("s", aged(), 10), recorded("s", aged(), 10)
		live.TS = live.TS.Add(3 * time.Second)
		live.Arm, live.ClaudeEstimateWall = "control", 99
		if !withPromptTS {
			copied.PromptTS, live.PromptTS = time.Time{}, time.Time{}
		}
		storeRecords(t, live, copied)
		backfill(t, true)
		rs, err := loadAllRecords()
		if err != nil {
			t.Fatal(err)
		}
		if len(rs) != 1 || rs[0].ClaudeEstimateWall != 99 || rs[0].Arm != "control" {
			t.Errorf("prompt_ts=%v: got %+v, want one record with the estimate", withPromptTS, rs)
		}
	}
}

func TestBackfillLeavesARunningTurnToTheHook(t *testing.T) {
	dir := backfillHome(t)
	path := filepath.Join(dir, "s.jsonl")
	start := time.Now().UTC().Add(-time.Minute).Truncate(time.Second)
	writeTranscript(t, path, "s", start, 4)
	backfill(t, false)
	wantWalls(t, "while the turn runs")
	writeTranscript(t, path, "s", start, 10)
	doRecord(recordInput{SessionID: "s", TranscriptPath: path, CWD: "/work/proj"})
	backfill(t, false)
	wantWalls(t, "after the hook", 10)
}

func TestBackfillMatchesOlderRecordThroughAFork(t *testing.T) {
	dir := backfillHome(t)
	r := recorded("z", aged(), 10)
	r.PromptTS = time.Time{}
	storeRecords(t, r)
	writeTranscript(t, filepath.Join(dir, "a.jsonl"), "a", aged(), 10)
	writeTranscript(t, filepath.Join(dir, "z.jsonl"), "z", aged(), 10)
	backfill(t, false)
	wantWalls(t, "with a fork", 10)
}

func TestRebuildKeepsTwoSessionsWithTheSameStart(t *testing.T) {
	dir := backfillHome(t)
	storeRecords(t, recorded("a", aged(), 10), recorded("b", aged(), 20))
	writeTranscript(t, filepath.Join(dir, "a.jsonl"), "a", aged(), 10)
	writeTranscript(t, filepath.Join(dir, "b.jsonl"), "b", aged(), 20)
	backfill(t, true)
	wantWalls(t, "after rebuild", 10, 20)
}

func TestRebuildKeepsContextTokens(t *testing.T) {
	dir := backfillHome(t)
	writeTranscript(t, filepath.Join(dir, "s.jsonl"), "s", aged(), 10)
	backfill(t, false)
	rs, err := loadAllRecords()
	if err != nil || len(rs) != 1 {
		t.Fatal(rs, err)
	}
	r := rs[0]
	r.PromptTokens = append(r.PromptTokens, 1, 2, 3) // as the hook hashes the conversation
	log, err := store.ProjectLogPath(r.ProjectHash)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(log); err != nil {
		t.Fatal(err)
	}
	storeRecords(t, r)
	backfill(t, true)
	if rs, err = loadAllRecords(); err != nil || len(rs) != 1 || len(rs[0].PromptTokens) != len(r.PromptTokens) {
		t.Fatalf("tokens after rebuild: %+v %v", rs, err)
	}
}

func TestHookWaitsForBackfill(t *testing.T) {
	dir := backfillHome(t)
	path := filepath.Join(dir, "s.jsonl")
	writeTranscript(t, path, "s", time.Now().UTC().Add(-time.Minute), 10)
	lockPath, err := store.LockPath(store.ProjectHash("proj"))
	if err != nil {
		t.Fatal(err)
	}
	lock, err := store.AcquireLock(lockPath)
	if err != nil {
		t.Fatal(err)
	}
	time.AfterFunc(200*time.Millisecond, func() { _ = lock.Release() })
	doRecord(recordInput{SessionID: "s", TranscriptPath: path, CWD: "/work/proj"})
	wantWalls(t, "hook while the log is locked", 10)
}

func TestBackfillTwiceChangesNothing(t *testing.T) {
	dir := backfillHome(t)
	writeTranscript(t, filepath.Join(dir, "s.jsonl"), "s", aged(), 10, 20)
	log := storeRecords(t, recorded("gone", aged(), 30))
	for _, rebuild := range []bool{false, true} {
		backfill(t, rebuild)
		first, err := os.ReadFile(log)
		if err != nil {
			t.Fatal(err)
		}
		backfill(t, rebuild)
		if second, err := os.ReadFile(log); err != nil || string(second) != string(first) {
			t.Errorf("rebuild=%v: second run changed the log (%v)", rebuild, err)
		}
	}
}

func TestBackfillPutsARotatedLogInOneFile(t *testing.T) {
	backfillHome(t)
	log := storeRecords(t, recorded("s", aged().Add(time.Hour), 20))
	if err := os.Rename(log, log+".1"); err != nil {
		t.Fatal(err)
	}
	storeRecords(t, recorded("s", aged().Add(2*time.Hour), 30))
	backfill(t, false)
	wantWalls(t, "after backfill", 20, 30)
	if _, err := os.Stat(log + ".1"); !os.IsNotExist(err) {
		t.Fatalf("old segment is still there: %v", err)
	}
}

func TestBackfillStoresTwoSessionsStartedTogether(t *testing.T) {
	dir := backfillHome(t)
	write := func(file, session, uuid string, wall int) {
		path := filepath.Join(dir, file)
		writeTranscript(t, path, session, aged(), wall)
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		out := strings.Replace(string(data), `{"type":"user"`, `{"uuid":"`+uuid+`","type":"user"`, 1)
		if err := os.WriteFile(path, []byte(out), 0600); err != nil {
			t.Fatal(err)
		}
	}
	write("a.jsonl", "a", "1", 10)
	write("b.jsonl", "b", "2", 20)
	write("fork.jsonl", "c", "2", 20) // a copy of b's turn
	for _, rebuild := range []bool{false, true, true} {
		backfill(t, rebuild)
		wantWalls(t, fmt.Sprintf("rebuild=%v", rebuild), 10, 20)
	}
}
