package sqlitepub_test

import (
	"context"
	"database/sql"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/pierluc-codes/llmcapture-go"
	"github.com/pierluc-codes/llmcapture-go/sqlitepub"
)

var _ llmcapture.Publisher = (*sqlitepub.Publisher)(nil)

const (
	reqPayload  = `{"call_id":"c1","started_at":"2026-12-12T10:00:00.123456789Z","provider":"gemini","model":"gemini-pro","attrs":{"job_id":"j1"},"contents":[{"text":"hi"}]}`
	respPayload = `{"call_id":"c1","provider":"gemini","model":"gemini-pro","attrs":{"job_id":"j1"},"duration_ns":1500,"finished_at":"2026-12-12T10:00:01.5Z","response":{"text":"hello"},"error":"rate limited"}`
)

// open returns a Publisher on a new file that is closed when the test ends.
func open(t *testing.T) (*sqlitepub.Publisher, string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "capture.db")
	pub, err := sqlitepub.Open(path)
	require.NoError(t, err)
	t.Cleanup(func() { _ = pub.Close() })
	return pub, path
}

// reader opens path apart from any Publisher, as a user querying it would.
func reader(t *testing.T, path string) *sql.DB {
	t.Helper()
	db, err := sql.Open("sqlite", path)
	require.NoError(t, err)
	t.Cleanup(func() { _ = db.Close() })
	return db
}

func count(t *testing.T, db *sql.DB, table string) int {
	t.Helper()
	var n int
	require.NoError(t, db.QueryRowContext(t.Context(), "SELECT COUNT(*) FROM "+table).Scan(&n))
	return n
}

func TestPublishStoresRequestRow(t *testing.T) {
	pub, path := open(t)

	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "c1.req", []byte(reqPayload)))

	var msgID, subject, callID, provider, model, attrs, startedAt, payload string
	require.NoError(t, reader(t, path).QueryRowContext(t.Context(), `
SELECT
  r.msg_id, r.subject, r.call_id, r.provider, r.model, r.attrs, r.started_at, r.payload
FROM llm_req AS r`).Scan(&msgID, &subject, &callID, &provider, &model, &attrs, &startedAt, &payload))
	assert.Equal(t, "c1.req", msgID)
	assert.Equal(t, "llm.req", subject)
	assert.Equal(t, "c1", callID)
	assert.Equal(t, "gemini", provider)
	assert.Equal(t, "gemini-pro", model)
	assert.JSONEq(t, `{"job_id":"j1"}`, attrs)
	assert.Equal(t, "2026-12-12T10:00:00.123456789Z", startedAt)
	assert.Equal(t, reqPayload, payload)
}

func TestPublishStoresResponseRow(t *testing.T) {
	pub, path := open(t)

	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindResponse, "llm.resp", "c1.resp", []byte(respPayload)))

	var msgID, subject, callID, provider, model, attrs, finishedAt, errText, payload string
	var durationNS int64
	require.NoError(t, reader(t, path).QueryRowContext(t.Context(), `
SELECT
  r.msg_id, r.subject, r.call_id, r.provider, r.model, r.attrs, r.finished_at, r.duration_ns, r.error, r.payload
FROM llm_resp AS r`).Scan(&msgID, &subject, &callID, &provider, &model, &attrs, &finishedAt, &durationNS, &errText, &payload))
	assert.Equal(t, "c1.resp", msgID)
	assert.Equal(t, "llm.resp", subject)
	assert.Equal(t, "c1", callID)
	assert.Equal(t, "gemini", provider)
	assert.Equal(t, "gemini-pro", model)
	assert.JSONEq(t, `{"job_id":"j1"}`, attrs)
	assert.Equal(t, "2026-12-12T10:00:01.500000000Z", finishedAt)
	assert.Equal(t, int64(1500), durationNS)
	assert.Equal(t, "rate limited", errText)
	assert.Equal(t, respPayload, payload)
}

func TestKindPicksTheTable(t *testing.T) {
	pub, path := open(t)

	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "c1.req", []byte(reqPayload)))
	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindResponse, "llm.resp", "c1.resp", []byte(respPayload)))

	db := reader(t, path)
	assert.Equal(t, 1, count(t, db, "llm_req"))
	assert.Equal(t, 1, count(t, db, "llm_resp"))
}

func TestMissingAttrsAndErrorAreNull(t *testing.T) {
	pub, path := open(t)

	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindResponse, "llm.resp", "c1.resp",
		[]byte(`{"call_id":"c1","provider":"p","model":"m","duration_ns":1,"finished_at":"2026-12-12T10:00:00Z"}`)))

	var attrs, errText sql.NullString
	require.NoError(t, reader(t, path).QueryRowContext(t.Context(), `
SELECT
  r.attrs, r.error
FROM llm_resp AS r`).Scan(&attrs, &errText))
	assert.False(t, attrs.Valid, "attrs")
	assert.False(t, errText.Valid, "error")
}

func TestTimesAreStoredInUTC(t *testing.T) {
	pub, path := open(t)

	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "c1.req",
		[]byte(`{"call_id":"c1","started_at":"2026-12-12T05:00:00-05:00","provider":"p","model":"m"}`)))

	var startedAt string
	require.NoError(t, reader(t, path).QueryRowContext(t.Context(), `
SELECT
  r.started_at
FROM llm_req AS r`).Scan(&startedAt))
	assert.Equal(t, "2026-12-12T10:00:00.000000000Z", startedAt)
}

func TestTimesSortAsText(t *testing.T) {
	pub, path := open(t)

	// RFC3339Nano would store 10:00:05Z after 10:00:05.1Z: 'Z' sorts after '.'.
	for _, ts := range []string{"10:00:05.12Z", "10:00:05Z", "10:00:05.1Z"} {
		require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", ts,
			[]byte(`{"call_id":"c1","started_at":"2026-12-12T`+ts+`","provider":"p","model":"m"}`)))
	}

	rows, err := reader(t, path).QueryContext(t.Context(), `
SELECT
  r.msg_id
FROM llm_req AS r
ORDER BY r.started_at`)
	require.NoError(t, err)
	defer rows.Close()
	var got []string
	for rows.Next() {
		var msgID string
		require.NoError(t, rows.Scan(&msgID))
		got = append(got, msgID)
	}
	require.NoError(t, rows.Err())
	assert.Equal(t, []string{"10:00:05Z", "10:00:05.1Z", "10:00:05.12Z"}, got)
}

func TestRetriedPublishStoresOneRow(t *testing.T) {
	pub, path := open(t)

	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "c1.req", []byte(reqPayload)))
	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "c1.req", []byte(reqPayload)))

	assert.Equal(t, 1, count(t, reader(t, path), "llm_req"))
}

func TestPublishRejectsInvalidJSON(t *testing.T) {
	pub, path := open(t)

	assert.Error(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "c1.req", []byte(`{nope`)))
	assert.Equal(t, 0, count(t, reader(t, path), "llm_req"))
}

func TestPublishRejectsUnknownKind(t *testing.T) {
	pub, _ := open(t)

	assert.Error(t, pub.Publish(t.Context(), llmcapture.Kind(0), "llm.req", "c1.req", []byte(reqPayload)))
}

func TestPublishFailsWhenContextDone(t *testing.T) {
	pub, path := open(t)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	assert.ErrorIs(t, pub.Publish(ctx, llmcapture.KindRequest, "llm.req", "c1.req", []byte(reqPayload)), context.Canceled)
	assert.Equal(t, 0, count(t, reader(t, path), "llm_req"))
}

func TestPublishAfterCloseFails(t *testing.T) {
	pub, _ := open(t)
	require.NoError(t, pub.Close())

	assert.Error(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "c1.req", []byte(reqPayload)))
}

func TestEveryConnectionGetsThePragmas(t *testing.T) {
	pub, _ := open(t)
	db := sqlitepub.DB(pub)

	// Two connections held at once, so the pool cannot hand back the same one.
	for i := range 2 {
		conn, err := db.Conn(t.Context())
		require.NoError(t, err)
		defer conn.Close()

		var journalMode string
		var synchronous, busyTimeout int
		require.NoError(t, conn.QueryRowContext(t.Context(), "PRAGMA journal_mode").Scan(&journalMode))
		require.NoError(t, conn.QueryRowContext(t.Context(), "PRAGMA synchronous").Scan(&synchronous))
		require.NoError(t, conn.QueryRowContext(t.Context(), "PRAGMA busy_timeout").Scan(&busyTimeout))
		assert.Equal(t, "wal", journalMode, "conn %d", i)
		assert.Equal(t, 2 /* FULL */, synchronous, "conn %d", i)
		assert.Equal(t, 5000, busyTimeout, "conn %d", i)
	}
}

func TestFilesAreOwnerOnly(t *testing.T) {
	pub, path := open(t)
	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "c1.req", []byte(reqPayload)))

	for _, p := range []string{path, path + "-wal"} {
		fi, err := os.Stat(p)
		require.NoError(t, err)
		assert.Equal(t, os.FileMode(0o600), fi.Mode().Perm(), p)
	}
}

func TestOpenHandlesQueryCharsInPath(t *testing.T) {
	dir := t.TempDir()
	pub, err := sqlitepub.Open(filepath.Join(dir, "a?b#c.db"))
	require.NoError(t, err)

	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "c1.req", []byte(reqPayload)))
	require.NoError(t, pub.Close())

	// A path cut at '?' would have put the rows in "a".
	entries, err := os.ReadDir(dir)
	require.NoError(t, err)
	var names []string
	for _, e := range entries {
		names = append(names, e.Name())
	}
	assert.Equal(t, []string{"a?b#c.db"}, names)
}

func TestReopenKeepsRows(t *testing.T) {
	pub, path := open(t)
	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "c1.req", []byte(reqPayload)))
	require.NoError(t, pub.Close())

	again, err := sqlitepub.Open(path)
	require.NoError(t, err)
	defer again.Close()
	require.NoError(t, again.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "c2.req", []byte(reqPayload)))

	assert.Equal(t, 2, count(t, reader(t, path), "llm_req"))
}

func TestConcurrentPublishersOnOneFileStoreEveryRow(t *testing.T) {
	const publishers, goroutines, perGoroutine = 2, 8, 25
	path := filepath.Join(t.TempDir(), "capture.db")

	// Opened at once, as two processes starting together would.
	pubs := make([]*sqlitepub.Publisher, publishers)
	var wg sync.WaitGroup
	for i := range pubs {
		wg.Go(func() {
			pub, err := sqlitepub.Open(path)
			if !assert.NoError(t, err, "Open %d", i) {
				return
			}
			pubs[i] = pub
			t.Cleanup(func() { _ = pub.Close() })
		})
	}
	wg.Wait()
	require.NotContains(t, pubs, (*sqlitepub.Publisher)(nil))

	for i, pub := range pubs {
		for g := range goroutines {
			wg.Go(func() {
				for n := range perGoroutine {
					id := fmt.Sprintf("p%d-g%d-n%d", i, g, n)
					assert.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", id+".req", []byte(reqPayload)))
					assert.NoError(t, pub.Publish(t.Context(), llmcapture.KindResponse, "llm.resp", id+".resp", []byte(respPayload)))
				}
			})
		}
	}
	wg.Wait()

	db := reader(t, path)
	assert.Equal(t, publishers*goroutines*perGoroutine, count(t, db, "llm_req"))
	assert.Equal(t, publishers*goroutines*perGoroutine, count(t, db, "llm_resp"))
}

func TestOpenKeepsTheJournalModeOfAnExistingFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "theirs.db")
	db := reader(t, path)
	_, err := db.ExecContext(t.Context(), "CREATE TABLE t (x INTEGER)")
	require.NoError(t, err)

	pub, err := sqlitepub.Open(path)
	require.NoError(t, err)
	defer pub.Close()
	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "c1.req", []byte(reqPayload)))

	var journalMode string
	require.NoError(t, db.QueryRowContext(t.Context(), "PRAGMA journal_mode").Scan(&journalMode))
	assert.Equal(t, "delete", journalMode)
	assert.Equal(t, 1, count(t, db, "llm_req"))
}
