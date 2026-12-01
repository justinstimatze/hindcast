//go:build unix

package main

import (
	"os"
	"path/filepath"
	"syscall"
)

// tryTuneLock takes an exclusive, non-blocking lock on a file beside
// health.json. Every session's Stop hook spawns a worker while
// health.json is stale, and health.json is only rewritten when a tune
// finishes, so without this one worker per ending turn runs at once.
// ok is false when another worker holds the lock; release unlocks it.
// The kernel drops the lock if the worker dies, so a crash can't wedge it.
func tryTuneLock(healthPath string) (release func(), ok bool) {
	if err := os.MkdirAll(filepath.Dir(healthPath), 0700); err != nil {
		return func() {}, true // can't lock: tune anyway, as before
	}
	f, err := os.OpenFile(healthPath+".lock", os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return func() {}, true
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		f.Close()
		return nil, false
	}
	return func() {
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		f.Close()
	}, true
}
