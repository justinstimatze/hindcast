//go:build !unix

package store

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
)

type Lock struct {
	path     string
	released bool
}

func AcquireLock(path string) (*Lock, error) {
	if l, err := tryLock(path); err == nil {
		return l, nil
	}
	if !isStaleLock(path) {
		return nil, ErrLocked
	}
	_ = os.Remove(path)
	return tryLock(path)
}

func tryLock(path string) (*Lock, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return nil, err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return nil, err
	}
	// Format: "<pid>:<start_time>". start_time is 0 if unavailable
	// (e.g., non-Linux platforms). When the same PID later runs a new
	// process, its start_time will differ and we can tell it's not us.
	fmt.Fprintf(f, "%d:%d", os.Getpid(), processStartTime(os.Getpid()))
	if err := f.Close(); err != nil {
		_ = os.Remove(path)
		return nil, err
	}
	return &Lock{path: path}, nil
}

func isStaleLock(path string) bool {
	data, err := os.ReadFile(path)
	if err != nil {
		return true
	}
	raw := strings.TrimSpace(string(data))
	pidStr, stStr, hasST := strings.Cut(raw, ":")
	pid, err := strconv.Atoi(pidStr)
	if err != nil {
		return true
	}
	process, err := os.FindProcess(pid)
	if err != nil {
		return true
	}
	if process.Signal(syscall.Signal(0)) != nil {
		return true
	}
	// Defend against PID recycling: if our recorded start_time differs
	// from the current process's start_time, the PID now names a
	// different process than the one that took the lock.
	if hasST {
		recorded, err := strconv.ParseInt(stStr, 10, 64)
		if err == nil && recorded > 0 {
			current := processStartTime(pid)
			if current > 0 && current != recorded {
				return true
			}
		}
	}
	return false
}

// processStartTime returns the target process's start time in platform
// units, or 0 if unavailable. On Linux, parses field 22 of /proc/PID/stat
// (starttime in clock ticks since boot). On macOS / other platforms,
// returns 0 and the caller falls back to PID-only liveness — see
// SECURITY.md "Known limitations" for the bounded risk of PID-recycle
// stealing a still-live lock on darwin.
func processStartTime(pid int) int64 {
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return 0
	}
	s := string(data)
	// /proc/PID/stat field 2 is comm in parens. comm can contain spaces
	// and parens, but the last ")" in the file is always the end of comm.
	rparen := strings.LastIndex(s, ")")
	if rparen < 0 {
		return 0
	}
	fields := strings.Fields(s[rparen+1:])
	// After comm: state, ppid, pgrp, session, tty, tpgid, flags, minflt,
	// cminflt, majflt, cmajflt, utime, stime, cutime, cstime, priority,
	// nice, num_threads, itrealvalue, starttime ... → starttime is index 19
	if len(fields) < 20 {
		return 0
	}
	v, err := strconv.ParseInt(fields[19], 10, 64)
	if err != nil {
		return 0
	}
	return v
}

// Release removes the lock file. Idempotent: a second call is a no-op.
// This matters because callers legitimately release early on the success
// path and ALSO defer a Release for the error paths — without the guard,
// the deferred second os.Remove could delete a *different* worker's lock
// file if it acquired the same path in the interim, silently breaking
// mutual exclusion.
func (l *Lock) Release() error {
	if l == nil || l.released {
		return nil
	}
	l.released = true
	return os.Remove(l.path)
}
