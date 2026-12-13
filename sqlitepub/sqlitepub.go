// Package sqlitepub is an llmcapture.Publisher on a local SQLite file: each
// message is one row, in llm_req or llm_resp by its kind, queryable in place.
package sqlitepub

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net/url"
	"os"
	"path/filepath"
	"time"

	_ "modernc.org/sqlite"

	"github.com/pierluc-codes/llmcapture-go"
)

// fileMode keeps prompts private; SQLite gives -wal and -shm the db's mode.
const fileMode = 0o600

// pragmas are in the DSN so that every pooled connection gets them.
// synchronous=FULL: a commit survives power loss, which llmcapture.Required needs.
// busy_timeout: several processes may write the same file.
// journal_mode is not here: it is stored in the file, set once by create.
const pragmas = "_busy_timeout=5000&_synchronous=FULL"

const schema = `
CREATE TABLE IF NOT EXISTS llm_req (
  msg_id TEXT PRIMARY KEY,
  subject TEXT NOT NULL,
  call_id TEXT NOT NULL,
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  attrs TEXT CHECK (attrs IS NULL OR json_valid(attrs)),
  started_at TEXT NOT NULL,
  payload TEXT NOT NULL CHECK (json_valid(payload))
) STRICT;
CREATE INDEX IF NOT EXISTS llm_req_call_id ON llm_req (call_id);

CREATE TABLE IF NOT EXISTS llm_resp (
  msg_id TEXT PRIMARY KEY,
  subject TEXT NOT NULL,
  call_id TEXT NOT NULL,
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  attrs TEXT CHECK (attrs IS NULL OR json_valid(attrs)),
  finished_at TEXT NOT NULL,
  duration_ns INTEGER NOT NULL,
  error TEXT,
  payload TEXT NOT NULL CHECK (json_valid(payload))
) STRICT;
CREATE INDEX IF NOT EXISTS llm_resp_call_id ON llm_resp (call_id);
`

const insertRequest = `
INSERT INTO llm_req (msg_id, subject, call_id, provider, model, attrs, started_at, payload)
VALUES (?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (msg_id) DO NOTHING`

const insertResponse = `
INSERT INTO llm_resp (msg_id, subject, call_id, provider, model, attrs, finished_at, duration_ns, error, payload)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (msg_id) DO NOTHING`

// Publisher returns from Publish once the row is committed and synced, so it
// is fit for llmcapture.Required. A retried msgID is a no-op.
type Publisher struct{ db *sql.DB }

// Open creates path, owner-only and in WAL mode, unless it exists, and the
// tables in it. An existing file keeps its mode and journal mode.
func Open(path string) (*Publisher, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, fmt.Errorf("filepath.Abs(%s): %w", path, err)
	}
	if err := create(abs); err != nil && !errors.Is(err, fs.ErrExist) {
		return nil, err
	}
	db, err := openDB(abs)
	if err != nil {
		return nil, err
	}
	if _, err := db.Exec(schema); err != nil {
		return nil, errors.Join(fmt.Errorf("sql.DB.Exec(schema, %s): %w", abs, err), db.Close())
	}
	return &Publisher{db: db}, nil
}

// openDB opens path through a file: URI, which escapes '?' and '#' that a
// plain path would hand to the driver as the start of its query.
func openDB(path string) (*sql.DB, error) {
	dsn := (&url.URL{Scheme: "file", Path: path, RawQuery: pragmas}).String()
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("sql.Open(%s): %w", dsn, err)
	}
	return db, nil
}

// create builds the database under a temporary name and links it to path,
// so that no Open ever sees it before it is in WAL mode: two connections
// converting one file at once fail with SQLITE_BUSY without waiting. It
// returns an error wrapping fs.ErrExist when path exists.
func create(path string) error {
	dir := filepath.Dir(path)
	// CreateTemp makes it owner-only; SQLite gives -wal and -shm the db's mode.
	f, err := os.CreateTemp(dir, filepath.Base(path)+".*.tmp")
	if err != nil {
		return fmt.Errorf("os.CreateTemp(%s): %w", dir, err)
	}
	tmp := f.Name()
	defer os.Remove(tmp)
	if err := f.Close(); err != nil {
		return fmt.Errorf("os.File.Close(%s): %w", tmp, err)
	}
	db, err := openDB(tmp)
	if err != nil {
		return err
	}
	if _, err := db.Exec("PRAGMA journal_mode = WAL;" + schema); err != nil {
		return errors.Join(fmt.Errorf("sql.DB.Exec(PRAGMA journal_mode = WAL, schema, %s): %w", tmp, err), db.Close())
	}
	// Close checkpoints and removes tmp's -wal, so tmp alone holds the schema.
	if err := db.Close(); err != nil {
		return fmt.Errorf("sql.DB.Close(%s): %w", tmp, err)
	}
	if err := os.Link(tmp, path); err != nil {
		return fmt.Errorf("os.Link(%s, %s): %w", tmp, path, err)
	}
	// Without it a power loss could drop path, and the rows committed to it.
	return syncDir(dir)
}

func syncDir(dir string) error {
	d, err := os.Open(dir)
	if err != nil {
		return fmt.Errorf("os.Open(%s): %w", dir, err)
	}
	defer d.Close()
	if err := d.Sync(); err != nil {
		return fmt.Errorf("os.File.Sync(%s): %w", dir, err)
	}
	return nil
}

// header is what Publish copies from a message into columns.
type header struct {
	CallID     string          `json:"call_id"`
	Provider   string          `json:"provider"`
	Model      string          `json:"model"`
	Attrs      json.RawMessage `json:"attrs"`
	StartedAt  time.Time       `json:"started_at"`
	FinishedAt time.Time       `json:"finished_at"`
	DurationNS int64           `json:"duration_ns"`
	Error      string          `json:"error"`
}

func (p *Publisher) Publish(ctx context.Context, kind llmcapture.Kind, subject, msgID string, payload []byte) error {
	var h header
	if err := json.Unmarshal(payload, &h); err != nil {
		return fmt.Errorf("json.Unmarshal(%s): %w", msgID, err)
	}
	attrs := sql.NullString{String: string(h.Attrs), Valid: h.Attrs != nil}
	var err error
	switch kind {
	case llmcapture.KindRequest:
		_, err = p.db.ExecContext(ctx, insertRequest,
			msgID, subject, h.CallID, h.Provider, h.Model, attrs, rfc3339(h.StartedAt), string(payload))
	case llmcapture.KindResponse:
		errText := sql.NullString{String: h.Error, Valid: h.Error != ""}
		_, err = p.db.ExecContext(ctx, insertResponse,
			msgID, subject, h.CallID, h.Provider, h.Model, attrs, rfc3339(h.FinishedAt), h.DurationNS, errText, string(payload))
	default:
		return fmt.Errorf("sqlitepub: unknown kind %d for %s", kind, msgID)
	}
	if err != nil {
		return fmt.Errorf("sql.DB.ExecContext(insert %s): %w", msgID, err)
	}
	return nil
}

// timeLayout is fixed-width, unlike time.RFC3339Nano, so stored times sort as text.
const timeLayout = "2006-01-02T15:04:05.000000000Z07:00"

func rfc3339(t time.Time) string { return t.UTC().Format(timeLayout) }

// Close closes the database; Publish after Close returns an error.
func (p *Publisher) Close() error {
	if err := p.db.Close(); err != nil {
		return fmt.Errorf("sql.DB.Close: %w", err)
	}
	return nil
}
