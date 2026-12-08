//go:build unix

package fspub

import (
	"os"
	"testing"
)

// Syncer stands in for fspub's fsync in tests.
type Syncer interface{ Sync(f *os.File) error }

type exportedSyncer struct{ s Syncer }

func (e exportedSyncer) fsync(f *os.File) error { return e.s.Sync(f) }

// Fsync is the real fsync, for a Syncer to call through to.
func Fsync(f *os.File) error { return osSyncer{}.fsync(f) }

// SetSyncer routes every file and dir fsync to s until the test ends.
func SetSyncer(t testing.TB, s Syncer) {
	prev := syncer
	syncer = exportedSyncer{s: s}
	t.Cleanup(func() { syncer = prev })
}

// Flocker stands in for fspub's flock in tests.
type Flocker interface {
	Flock(f *os.File, how int) error
}

type exportedFlocker struct{ l Flocker }

func (e exportedFlocker) flock(f *os.File, how int) error { return e.l.Flock(f, how) }

// Flock is the real flock, for a Flocker to call through to.
func Flock(f *os.File, how int) error { return osFlocker{}.flock(f, how) }

// SetFlocker routes every flock to l until the test ends.
func SetFlocker(t testing.TB, l Flocker) {
	prev := locker
	locker = exportedFlocker{l: l}
	t.Cleanup(func() { locker = prev })
}

// SetDrainBatch caps how many buffer files Drain holds open at once, until
// the test ends.
func SetDrainBatch(t testing.TB, n int) {
	prev := drainBatch
	drainBatch = n
	t.Cleanup(func() { drainBatch = prev })
}
