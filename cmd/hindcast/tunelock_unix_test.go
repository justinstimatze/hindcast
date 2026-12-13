//go:build unix

package main

import (
	"path/filepath"
	"testing"
)

func TestOnlyOneAutotuneWorkerHoldsTheLockAtATime(t *testing.T) {
	health := filepath.Join(t.TempDir(), "health.json")
	release, ok := tryTuneLock(health)
	if !ok {
		t.Fatal("first worker could not take a free lock")
	}
	if _, ok := tryTuneLock(health); ok {
		t.Fatal("a second worker took the lock while the first held it")
	}
	release()
	again, ok := tryTuneLock(health)
	if !ok {
		t.Fatal("a worker could not take the lock after the first released it")
	}
	again()
}
