package llmcapture

import (
	"testing"
	"time"
)

// Clock stands in for the wall clock in tests.
type Clock interface{ Now() time.Time }

type exportedClock struct{ c Clock }

func (e exportedClock) now() time.Time { return e.c.Now() }

// SetClock routes every read of the time to c until the test ends.
func SetClock(t testing.TB, c Clock) {
	prev := wall
	wall = exportedClock{c: c}
	t.Cleanup(func() { wall = prev })
}
