//go:build !unix

package main

// tryTuneLock has no lock off unix; a worker always runs, as before.
func tryTuneLock(string) (release func(), ok bool) { return func() {}, true }
