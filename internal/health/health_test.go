package health

import (
	"encoding/json"
	"math"
	"testing"
	"time"

	"github.com/justinstimatze/hindcast/internal/store"
)

// Empty input should produce a no-data verdict with TunedSimThreshold
// at +Inf — the gate stays closed and the predict path falls through.
// Catches a regression where Compute returns the zero Health value
// (TunedSimThreshold=0) which would silently open the gate.
func TestComputeEmpty(t *testing.T) {
	h := Compute(map[string][]store.Record{}, nil, 5)
	if h == nil {
		t.Fatal("Compute returned nil on empty input")
	}
	if !math.IsInf(h.TunedSimThreshold, 1) {
		t.Errorf("expected +Inf threshold on empty data, got %v", h.TunedSimThreshold)
	}
	if h.Verdict == "" {
		t.Error("Verdict must be non-empty even on empty input")
	}
}

// On synthetic data where every project's durations are flat (no learnable
// signal beyond the bucket median), the regressor cannot beat the ladder.
// RegressorWinner must be "none". Catches a regression where the lift
// gate flips inequality direction or drops the floor.
func TestComputeFlatDataKeepsRegressorDormant(t *testing.T) {
	// Need to clear regressor.MinTrainRecords (100) on the train half:
	// 7 projects × 40 records = 280; first-half = 140; minus 7×warmup = 105.
	by := map[string][]store.Record{}
	for proj := 0; proj < 7; proj++ {
		var recs []store.Record
		for i := 0; i < 40; i++ {
			recs = append(recs, store.Record{
				TS:                  time.Date(2026, 1, 1, 0, 0, i, 0, time.UTC),
				TaskType:            "refactor",
				PromptChars:         100,
				PromptTokens:        []uint64{uint64(proj*1000 + i)},
				WallSeconds:         100, // flat: nothing to learn
				ClaudeActiveSeconds: 50,
				ToolCalls:           map[string]int{"Edit": 1},
			})
		}
		by["p"+string(rune('A'+proj))] = recs
	}
	h := Compute(by, nil, 5)
	if h.RegressorWinner != "none" {
		t.Errorf("expected RegressorWinner=none on flat data, got %q (lift=%.2f)", h.RegressorWinner, h.RegressorLiftVsLadder)
	}
	if h.NHeldOut == 0 {
		t.Error("expected NHeldOut > 0 with 120 records across 3 projects")
	}
}

// TestSaveLoadRoundTrip: a +Inf threshold ("never inject") must survive
// Save and Load; encoding/json alone fails with "unsupported value: +Inf".
// A finite threshold, and the cold-start Health's explicit 0, must come
// back unchanged, and an absent field must read as +Inf.
func TestSaveLoadRoundTrip(t *testing.T) {
	cases := []struct {
		name string
		in   float64
	}{
		{"inf", math.Inf(1)},
		{"finite", 0.35},
		{"zero", 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("HOME", t.TempDir())
			in := &Health{TunedSimThreshold: tc.in, Verdict: "v", NPredictions: 7}
			if err := in.Save(); err != nil {
				t.Fatalf("Save: %v", err)
			}
			got, err := Load()
			if err != nil {
				t.Fatalf("Load: %v", err)
			}
			if got.TunedSimThreshold != tc.in {
				t.Errorf("threshold = %v, want %v", got.TunedSimThreshold, tc.in)
			}
			if got.Verdict != "v" || got.NPredictions != 7 {
				t.Errorf("other fields lost: %+v", got)
			}
		})
	}

	t.Run("absent", func(t *testing.T) {
		var h Health
		if err := json.Unmarshal([]byte(`{"verdict":"x"}`), &h); err != nil {
			t.Fatal(err)
		}
		if !math.IsInf(h.TunedSimThreshold, 1) {
			t.Errorf("absent threshold = %v, want +Inf", h.TunedSimThreshold)
		}
	})
}
