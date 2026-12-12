//go:build unix

package fspub_test

import (
	"bufio"
	"context"
	"errors"
	"log/slog"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/pierluc-codes/llmcapture-go"
	"github.com/pierluc-codes/llmcapture-go/fspub"
)

var _ llmcapture.Publisher = (*fspub.Publisher)(nil)

// newPub returns a Publisher on dir that is closed when the test ends, before
// dir is removed.
func newPub(t *testing.T, dir string, opts ...fspub.Option) *fspub.Publisher {
	t.Helper()
	pub := fspub.New(dir, opts...)
	t.Cleanup(func() { _ = pub.Close() })
	return pub
}

func lines(t *testing.T, path string) []string {
	t.Helper()
	f, err := os.Open(path)
	require.NoError(t, err)
	defer f.Close()
	var out []string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		out = append(out, sc.Text())
	}
	require.NoError(t, sc.Err())
	return out
}

// buffers returns the buffer files of subject.
func buffers(t *testing.T, dir, subject string) []string {
	t.Helper()
	got, err := filepath.Glob(filepath.Join(dir, subject, "buffer", "*.jsonl"))
	require.NoError(t, err)
	return got
}

// onlyBuffer returns the single buffer file of subject.
func onlyBuffer(t *testing.T, dir, subject string) string {
	t.Helper()
	got := buffers(t, dir, subject)
	require.Len(t, got, 1)
	return got[0]
}

// segments returns the segments of subject.
func segments(t *testing.T, dir, subject string) []string {
	t.Helper()
	got, err := filepath.Glob(filepath.Join(dir, subject, "*.jsonl"))
	require.NoError(t, err)
	return got
}

// segmentLines returns the lines of every segment of subject.
func segmentLines(t *testing.T, dir, subject string) []string {
	t.Helper()
	var out []string
	for _, s := range segments(t, dir, subject) {
		out = append(out, lines(t, s)...)
	}
	return out
}

// writeBuffer creates a buffer file of subject holding data, as a Publisher
// that crashed would leave it.
func writeBuffer(t *testing.T, dir, subject, name, data string) string {
	t.Helper()
	d := filepath.Join(dir, subject, "buffer")
	require.NoError(t, os.MkdirAll(d, 0o700))
	path := filepath.Join(d, name)
	require.NoError(t, os.WriteFile(path, []byte(data), 0o600))
	return path
}

// held reports whether another open file holds an flock on path.
func held(t *testing.T, path string) bool {
	t.Helper()
	f, err := os.Open(path)
	require.NoError(t, err)
	defer f.Close()
	err = syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
	if errors.Is(err, syscall.EWOULDBLOCK) {
		return true
	}
	require.NoError(t, err)
	return false
}

func TestPublishAppendsOneCompactLinePerMessage(t *testing.T) {
	dir := t.TempDir()
	pub := newPub(t, dir)

	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte("{\n  \"call_id\": \"a\"\n}")))
	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "b.req", []byte(`{"call_id":"b"}`)))

	assert.Equal(t, []string{`{"call_id":"a"}`, `{"call_id":"b"}`}, lines(t, onlyBuffer(t, dir, "llm.req")))
}

func TestPublishKeepsSubjectsApart(t *testing.T) {
	dir := t.TempDir()
	pub := newPub(t, dir)

	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{"call_id":"a"}`)))
	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindResponse, "llm.resp", "a.resp", []byte(`{"call_id":"a"}`)))

	assert.Equal(t, []string{`{"call_id":"a"}`}, lines(t, onlyBuffer(t, dir, "llm.req")))
	assert.Equal(t, []string{`{"call_id":"a"}`}, lines(t, onlyBuffer(t, dir, "llm.resp")))
}

func TestEachPublisherWritesItsOwnFile(t *testing.T) {
	dir := t.TempDir()

	require.NoError(t, newPub(t, dir).Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{"call_id":"a"}`)))
	require.NoError(t, newPub(t, dir).Publish(t.Context(), llmcapture.KindRequest, "llm.req", "b.req", []byte(`{"call_id":"b"}`)))

	got := buffers(t, dir, "llm.req")
	require.Len(t, got, 2)
	for _, f := range got {
		assert.Len(t, lines(t, f), 1, f)
	}
}

func TestConcurrentPublishesNeverInterleave(t *testing.T) {
	dir := t.TempDir()
	pub := newPub(t, dir)
	const n = 50
	var wg sync.WaitGroup
	for i := range n {
		wg.Go(func() {
			id := strconv.Itoa(i)
			assert.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", id, []byte(`{"call_id":"`+id+`"}`)))
		})
	}
	wg.Wait()

	got := lines(t, onlyBuffer(t, dir, "llm.req"))
	assert.Len(t, got, n)
	for _, l := range got {
		assert.Regexp(t, `^\{"call_id":"\d+"\}$`, l)
	}
}

func TestPublishRejectsUnsafeSubjects(t *testing.T) {
	pub := newPub(t, t.TempDir())
	for _, name := range []string{"", ".", "..", "a/b", "../x", ".hidden"} {
		assert.Error(t, pub.Publish(t.Context(), llmcapture.KindRequest, name, "id", []byte(`{}`)), "subject %q", name)
	}
}

func TestPublishRejectsInvalidJSON(t *testing.T) {
	err := newPub(t, t.TempDir()).Publish(t.Context(), llmcapture.KindRequest, "llm.req", "abc.req", []byte(`{nope`))
	assert.Error(t, err)
}

func TestPublishHonorsCanceledContext(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	err := newPub(t, t.TempDir()).Publish(ctx, llmcapture.KindRequest, "llm.req", "abc.req", []byte(`{}`))
	assert.ErrorIs(t, err, context.Canceled)
}

// stallingSyncer blocks every JSONL file fsync until release is closed, as a
// stalled disk would.
type stallingSyncer struct{ release chan struct{} }

func (s *stallingSyncer) Sync(f *os.File) error {
	if strings.HasSuffix(f.Name(), ".jsonl") {
		<-s.release
	}
	return fspub.Fsync(f)
}

func TestPublishStopsWaitingForAStalledWriteWhenContextEnds(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dir := t.TempDir()
		pub := newPub(t, dir)
		s := &stallingSyncer{release: make(chan struct{})}
		fspub.SetSyncer(t, s)
		first := make(chan error, 1)
		go func() {
			first <- pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{"call_id":"a"}`))
		}()
		synctest.Wait() // first is stuck in its fsync
		ctx, cancel := context.WithCancel(t.Context())
		second := make(chan error, 1)
		go func() {
			second <- pub.Publish(ctx, llmcapture.KindRequest, "llm.req", "b.req", []byte(`{"call_id":"b"}`))
		}()
		synctest.Wait() // second waits for first

		cancel()

		assert.ErrorIs(t, <-second, context.Canceled)
		close(s.release)
		assert.NoError(t, <-first)
		assert.Equal(t, []string{`{"call_id":"a"}`}, lines(t, onlyBuffer(t, dir, "llm.req")), "the canceled publish wrote nothing")
	})
}

func TestPublisherSealsItsFileAfterAMinute(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dir := t.TempDir()
		pub := newPub(t, dir)
		require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{"call_id":"a"}`)))
		time.Sleep(time.Minute - time.Second)
		synctest.Wait()
		require.Empty(t, segments(t, dir, "llm.req"), "not yet")

		time.Sleep(time.Second)
		synctest.Wait()

		assert.Equal(t, []string{`{"call_id":"a"}`}, segmentLines(t, dir, "llm.req"))
		assert.Empty(t, buffers(t, dir, "llm.req"))
		require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "b.req", []byte(`{"call_id":"b"}`)))
		assert.Equal(t, []string{`{"call_id":"b"}`}, lines(t, onlyBuffer(t, dir, "llm.req")))
	})
}

// syncRecorder records the name of every file and dir fsynced.
type syncRecorder struct {
	mu    sync.Mutex
	names []string
}

func (r *syncRecorder) Sync(f *os.File) error {
	r.mu.Lock()
	r.names = append(r.names, f.Name())
	r.mu.Unlock()
	return fspub.Fsync(f)
}

func TestSealMakesTheSegmentDurableEvenWithNoSync(t *testing.T) {
	dir := t.TempDir()
	pub := newPub(t, dir, fspub.NoSync())
	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{"call_id":"a"}`)))
	buf := onlyBuffer(t, dir, "llm.req")
	r := &syncRecorder{}
	fspub.SetSyncer(t, r)

	require.NoError(t, pub.Close())

	assert.Contains(t, r.names, buf, "the file is fsynced before it becomes a segment")
	assert.Contains(t, r.names, filepath.Join(dir, "llm.req"), "the rename is made durable")
	assert.Equal(t, []string{`{"call_id":"a"}`}, segmentLines(t, dir, "llm.req"))
}

func TestPublisherHoldsItsFileUntilItSealsIt(t *testing.T) {
	dir := t.TempDir()
	pub := newPub(t, dir)
	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{"call_id":"a"}`)))

	assert.True(t, held(t, onlyBuffer(t, dir, "llm.req")), "an idle publisher still holds its file")
	require.NoError(t, pub.Close())
	seg := segments(t, dir, "llm.req")
	require.Len(t, seg, 1)
	assert.False(t, held(t, seg[0]))
}

func TestCloseSealsFiles(t *testing.T) {
	dir := t.TempDir()
	pub := newPub(t, dir)
	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{"call_id":"a"}`)))
	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindResponse, "llm.resp", "a.resp", []byte(`{"call_id":"a"}`)))

	require.NoError(t, pub.Close())

	assert.Equal(t, []string{`{"call_id":"a"}`}, segmentLines(t, dir, "llm.req"))
	assert.Equal(t, []string{`{"call_id":"a"}`}, segmentLines(t, dir, "llm.resp"))
	assert.Empty(t, buffers(t, dir, "llm.req"))
	assert.Empty(t, buffers(t, dir, "llm.resp"))
}

func TestPublishAfterCloseFails(t *testing.T) {
	dir := t.TempDir()
	pub := newPub(t, dir)
	require.NoError(t, pub.Close())

	assert.Error(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{}`)))
	assert.NoDirExists(t, filepath.Join(dir, "llm.req"))
}

// failingSyncer fails the first JSONL file fsync.
type failingSyncer struct{ failed bool }

func (s *failingSyncer) Sync(f *os.File) error {
	if strings.HasSuffix(f.Name(), ".jsonl") && !s.failed {
		s.failed = true
		return errors.New("EIO")
	}
	return fspub.Fsync(f)
}

func TestFailedSyncLeavesTheFileToDrain(t *testing.T) {
	dir := t.TempDir()
	pub := newPub(t, dir)
	fspub.SetSyncer(t, &failingSyncer{})

	require.Error(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{"call_id":"a"}`)))
	failed := onlyBuffer(t, dir, "llm.req")
	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "b.req", []byte(`{"call_id":"b"}`)))

	assert.False(t, held(t, failed), "the abandoned file is released")
	require.NoError(t, fspub.Drain(dir))
	assert.Equal(t, []string{`{"call_id":"a"}`}, segmentLines(t, dir, "llm.req"))
	assert.Equal(t, []string{`{"call_id":"b"}`}, lines(t, onlyBuffer(t, dir, "llm.req")), "the live file stays")
}

func TestFirstPublishSyncsEveryCreatedDirEntry(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "a", "b", "capture")
	r := &syncRecorder{}
	fspub.SetSyncer(t, r)

	require.NoError(t, newPub(t, dir).Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{}`)))

	assert.Subset(t, r.names, []string{
		root,
		filepath.Join(root, "a"),
		filepath.Join(root, "a", "b"),
		dir,
		filepath.Join(dir, "llm.req"),
		filepath.Join(dir, "llm.req", "buffer"),
		onlyBuffer(t, dir, "llm.req"),
	})
}

func TestPublishWorksUnderParentItCannotRead(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root reads any dir")
	}
	parent := filepath.Join(t.TempDir(), "srv")
	dir := filepath.Join(parent, "capture")
	require.NoError(t, os.MkdirAll(dir, 0o700))
	// Traversable but not listable, like a root-owned 0711 dir.
	require.NoError(t, os.Chmod(parent, 0o311))
	t.Cleanup(func() { _ = os.Chmod(parent, 0o700) })

	assert.NoError(t, newPub(t, dir).Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{}`)))
}

func TestPublishSyncsTheParentOfAnExistingDir(t *testing.T) {
	parent := t.TempDir()
	dir := filepath.Join(parent, "capture")
	// Stands in for a publisher that created dir and crashed before syncing parent.
	require.NoError(t, os.Mkdir(dir, 0o700))
	r := &syncRecorder{}
	fspub.SetSyncer(t, r)

	require.NoError(t, newPub(t, dir).Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{}`)))

	assert.Contains(t, r.names, parent)
}

// failingDirSyncer fails the fsync of dir with err, as some filesystems do
// for a dir fsync.
type failingDirSyncer struct {
	dir string
	err error
}

func (s failingDirSyncer) Sync(f *os.File) error {
	if f.Name() == s.dir {
		return s.err
	}
	return fspub.Fsync(f)
}

func TestPublishIgnoresAParentAboveDirThatCannotBeSynced(t *testing.T) {
	for _, errno := range []syscall.Errno{syscall.EINVAL, syscall.ENOTSUP} {
		t.Run(errno.Error(), func(t *testing.T) {
			parent := t.TempDir()
			dir := filepath.Join(parent, "capture")
			// dir is a mount point whose parent's filesystem rejects dir fsyncs.
			fspub.SetSyncer(t, failingDirSyncer{dir: parent, err: errno})

			assert.NoError(t, newPub(t, dir).Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{}`)))
		})
	}
}

func TestPublishFailsWhenDirCannotBeSynced(t *testing.T) {
	dir := t.TempDir()
	fspub.SetSyncer(t, failingDirSyncer{dir: dir, err: syscall.EINVAL})

	assert.ErrorIs(t, newPub(t, dir).Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{}`)), syscall.EINVAL)
}

// contendedFlocker fails every buffer file flock with EWOULDBLOCK and calls
// cancel on the third; after 100 it lets flocks through, so a publish that
// ignores ctx ends instead of hanging the test.
type contendedFlocker struct {
	cancel context.CancelFunc
	calls  atomic.Int32
}

func (c *contendedFlocker) Flock(f *os.File, how int) error {
	if filepath.Ext(f.Name()) != ".jsonl" {
		return fspub.Flock(f, how)
	}
	switch n := c.calls.Add(1); {
	case n == 3:
		c.cancel()
	case n > 100:
		return fspub.Flock(f, how)
	}
	return syscall.EWOULDBLOCK
}

func TestPublishStopsRetryingTheFlockWhenContextEnds(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	fspub.SetFlocker(t, &contendedFlocker{cancel: cancel})

	err := newPub(t, t.TempDir()).Publish(ctx, llmcapture.KindRequest, "llm.req", "a.req", []byte(`{}`))

	assert.ErrorIs(t, err, context.Canceled)
}

func TestPublishCreatesDirUnderParentItCannotRead(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root reads any dir")
	}
	parent := filepath.Join(t.TempDir(), "srv")
	require.NoError(t, os.Mkdir(parent, 0o700))
	// Writable and traversable but not listable.
	require.NoError(t, os.Chmod(parent, 0o311))
	t.Cleanup(func() { _ = os.Chmod(parent, 0o700) })

	assert.NoError(t, newPub(t, filepath.Join(parent, "capture")).Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{}`)))
}

func TestFilesArePrivate(t *testing.T) {
	dir := t.TempDir()
	pub := newPub(t, dir)
	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{}`)))
	writeBuffer(t, dir, "llm.req", "orphan.jsonl", "{}\n")
	require.NoError(t, fspub.Drain(dir))
	require.NoError(t, pub.Close())

	seg := segments(t, dir, "llm.req")
	require.Len(t, seg, 2, "one sealed, one drained")
	for _, f := range seg {
		info, err := os.Stat(f)
		require.NoError(t, err)
		assert.Equal(t, os.FileMode(0o600), info.Mode().Perm(), f)
	}
	for _, d := range []string{filepath.Join(dir, "llm.req"), filepath.Join(dir, "llm.req", "buffer")} {
		di, err := os.Stat(d)
		require.NoError(t, err)
		assert.Equal(t, os.FileMode(0o700), di.Mode().Perm(), d)
	}
}

func TestNoSyncPublishSkipsTheFileFsync(t *testing.T) {
	dir := t.TempDir()
	r := &syncRecorder{}
	fspub.SetSyncer(t, r)
	pub := newPub(t, dir, fspub.NoSync())

	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{"call_id":"a"}`)))

	path := onlyBuffer(t, dir, "llm.req")
	assert.NotContains(t, r.names, path)
	assert.Equal(t, []string{`{"call_id":"a"}`}, lines(t, path))
}

func TestPublishFailsWithEmptyDir(t *testing.T) {
	cwd := t.TempDir()
	t.Chdir(cwd)

	assert.Error(t, newPub(t, "").Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{}`)))
	assert.NoDirExists(t, filepath.Join(cwd, "llm.req"))
}

func TestDrainMovesOrphanedFilesToOneSegmentPerSubject(t *testing.T) {
	dir := t.TempDir()
	writeBuffer(t, dir, "llm.req", "x.jsonl", "{\"call_id\":\"a\"}\n")
	writeBuffer(t, dir, "llm.req", "y.jsonl", "{\"call_id\":\"b\"}\n")
	writeBuffer(t, dir, "llm.resp", "z.jsonl", "{\"call_id\":\"a\"}\n")

	require.NoError(t, fspub.Drain(dir))

	require.Len(t, segments(t, dir, "llm.req"), 1)
	assert.ElementsMatch(t, []string{`{"call_id":"a"}`, `{"call_id":"b"}`}, segmentLines(t, dir, "llm.req"))
	assert.Equal(t, []string{`{"call_id":"a"}`}, segmentLines(t, dir, "llm.resp"))
	assert.Empty(t, buffers(t, dir, "llm.req"))
	assert.Empty(t, buffers(t, dir, "llm.resp"))
}

func TestDrainLeavesFilesAPublisherHolds(t *testing.T) {
	dir := t.TempDir()
	pub := newPub(t, dir)
	require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{"call_id":"a"}`)))

	require.NoError(t, pub.Drain())

	assert.Empty(t, segments(t, dir, "llm.req"))
	assert.Equal(t, []string{`{"call_id":"a"}`}, lines(t, onlyBuffer(t, dir, "llm.req")))
}

func TestDrainDropsLinesThatAreNotCompleteJSON(t *testing.T) {
	dir := t.TempDir()
	// A torn tail; a zeroed page mid-file whose next page survived (NoSync
	// after a power loss).
	writeBuffer(t, dir, "llm.req", "x.jsonl", "{\"call_id\":\"a\"}\n{\"call\x00\x00\x00\"}\n{\"call_id\":\"c\"}\n{\"call_id\":\"d")

	require.NoError(t, fspub.Drain(dir))

	assert.Equal(t, []string{`{"call_id":"a"}`, `{"call_id":"c"}`}, segmentLines(t, dir, "llm.req"))
	assert.Empty(t, buffers(t, dir, "llm.req"))
}

func TestDrainWritesNoSegmentWhenNothingIsLeftToKeep(t *testing.T) {
	dir := t.TempDir()
	writeBuffer(t, dir, "llm.req", "x.jsonl", "")
	writeBuffer(t, dir, "llm.req", "y.jsonl", "\x00\x00\x00")

	require.NoError(t, fspub.Drain(dir))

	assert.Empty(t, segments(t, dir, "llm.req"))
	assert.Empty(t, buffers(t, dir, "llm.req"))
}

func TestDrainMakesTheSegmentDurableBeforeRemovingFiles(t *testing.T) {
	dir := t.TempDir()
	writeBuffer(t, dir, "llm.req", "x.jsonl", "{}\n")
	r := &syncRecorder{}
	fspub.SetSyncer(t, r)

	require.NoError(t, fspub.Drain(dir))

	var tmp string
	for _, n := range r.names {
		if strings.HasSuffix(n, ".tmp") {
			tmp = n
		}
	}
	require.NotEmpty(t, tmp, "the segment is fsynced under its temp name")
	assert.Equal(t, filepath.Join(dir, "llm.req"), filepath.Dir(tmp))
	assert.Contains(t, r.names, filepath.Join(dir, "llm.req"), "the segment's rename is made durable")
	assert.NoFileExists(t, tmp)
}

func TestDrainRemovesATempSegmentNoDrainHolds(t *testing.T) {
	dir := t.TempDir()
	require.NoError(t, os.MkdirAll(filepath.Join(dir, "llm.req", "buffer"), 0o700))
	stale := filepath.Join(dir, "llm.req", ".stale.tmp")
	require.NoError(t, os.WriteFile(stale, []byte("{}\n"), 0o600))
	live := filepath.Join(dir, "llm.req", ".live.tmp")
	require.NoError(t, os.WriteFile(live, []byte("{}\n"), 0o600))
	// Stands in for another Drain writing it.
	f, err := os.Open(live)
	require.NoError(t, err)
	defer f.Close()
	require.NoError(t, syscall.Flock(int(f.Fd()), syscall.LOCK_EX))

	require.NoError(t, fspub.Drain(dir))

	assert.NoFileExists(t, stale)
	assert.FileExists(t, live)
}

// gateFlocker blocks the first flock of a file whose base name matches pattern
// until release is closed; later flocks pass.
type gateFlocker struct {
	pattern string
	mu      sync.Mutex
	used    bool
	release chan struct{}
}

func (g *gateFlocker) Flock(f *os.File, how int) error {
	if ok, _ := filepath.Match(g.pattern, filepath.Base(f.Name())); ok {
		g.mu.Lock()
		first := !g.used
		g.used = true
		g.mu.Unlock()
		if first {
			<-g.release
		}
	}
	return fspub.Flock(f, how)
}

func TestDrainSkipsAFileAnotherDrainRemoved(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dir := t.TempDir()
		writeBuffer(t, dir, "llm.req", "x.jsonl", "{}\n")
		g := &gateFlocker{pattern: "x.jsonl", release: make(chan struct{})}
		fspub.SetFlocker(t, g)
		first := make(chan error, 1)
		go func() { first <- fspub.Drain(dir) }()
		synctest.Wait() // first opened x.jsonl and is about to lock it

		require.NoError(t, fspub.Drain(dir))
		close(g.release)

		require.NoError(t, <-first)
		assert.Equal(t, []string{"{}"}, segmentLines(t, dir, "llm.req"), "the line is copied once")
	})
}

func TestPublisherReplacesAFileDrainTookBeforeItLockedIt(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dir := t.TempDir()
		pub := newPub(t, dir)
		g := &gateFlocker{pattern: "*.jsonl", release: make(chan struct{})}
		fspub.SetFlocker(t, g)
		done := make(chan error, 1)
		go func() {
			done <- pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{"call_id":"a"}`))
		}()
		synctest.Wait() // the publisher created its file and is about to lock it

		require.NoError(t, fspub.Drain(dir)) // takes the empty file
		close(g.release)

		require.NoError(t, <-done)
		assert.Equal(t, []string{`{"call_id":"a"}`}, lines(t, onlyBuffer(t, dir, "llm.req")))
	})
}

func TestDrainGoesOnPastAFileItCannotOpen(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root opens any file")
	}
	dir := t.TempDir()
	bad := writeBuffer(t, dir, "llm.req", "x.jsonl", "{\"call_id\":\"a\"}\n")
	require.NoError(t, os.Chmod(bad, 0o000))
	writeBuffer(t, dir, "llm.req", "y.jsonl", "{\"call_id\":\"b\"}\n")

	assert.Error(t, fspub.Drain(dir))

	assert.Equal(t, []string{`{"call_id":"b"}`}, segmentLines(t, dir, "llm.req"))
	assert.FileExists(t, bad)
}

func TestDrainIgnoresFilesItDoesNotOwn(t *testing.T) {
	dir := t.TempDir()
	d := filepath.Join(dir, "llm.req", "buffer")
	require.NoError(t, os.MkdirAll(d, 0o700))
	for _, p := range []string{filepath.Join(dir, "notes"), filepath.Join(d, "notes.txt")} {
		require.NoError(t, os.WriteFile(p, []byte("no newline"), 0o600))
	}

	require.NoError(t, fspub.Drain(dir))

	for _, p := range []string{filepath.Join(dir, "notes"), filepath.Join(d, "notes.txt")} {
		got, err := os.ReadFile(p)
		require.NoError(t, err)
		assert.Equal(t, "no newline", string(got), p)
	}
}

func TestDrainLeavesSegmentsAlone(t *testing.T) {
	dir := t.TempDir()
	require.NoError(t, os.MkdirAll(filepath.Join(dir, "llm.req", "buffer"), 0o700))
	seg := filepath.Join(dir, "llm.req", "s.jsonl")
	require.NoError(t, os.WriteFile(seg, []byte("{}\n"), 0o600))

	require.NoError(t, fspub.Drain(dir))

	assert.Equal(t, []string{seg}, segments(t, dir, "llm.req"))
}

func TestDrainFailsOnMissingDirWithoutCreatingIt(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "typo")

	assert.Error(t, fspub.Drain(dir))
	assert.NoDirExists(t, dir)
}

func TestDrainFailsOnDirItCannotRead(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root reads any dir")
	}
	dir := t.TempDir()
	buf := filepath.Join(dir, "llm.req", "buffer")
	require.NoError(t, os.MkdirAll(buf, 0o700))
	require.NoError(t, os.Chmod(buf, 0o300))
	t.Cleanup(func() { _ = os.Chmod(buf, 0o700) })

	assert.Error(t, fspub.Drain(dir))
}

func TestDrainLeavesSymlinksAlone(t *testing.T) {
	dir := t.TempDir()
	d := filepath.Join(dir, "llm.req", "buffer")
	require.NoError(t, os.MkdirAll(d, 0o700))
	target := filepath.Join(t.TempDir(), "app.jsonl")
	require.NoError(t, os.WriteFile(target, []byte("{}\n"), 0o600))
	require.NoError(t, os.Symlink(target, filepath.Join(d, "x.jsonl")))
	linkedBuf := filepath.Join(t.TempDir(), "buffer")
	require.NoError(t, os.Mkdir(linkedBuf, 0o700))
	linkedFile := filepath.Join(linkedBuf, "y.jsonl")
	require.NoError(t, os.WriteFile(linkedFile, []byte("{}\n"), 0o600))
	require.NoError(t, os.MkdirAll(filepath.Join(dir, "llm.resp"), 0o700))
	require.NoError(t, os.Symlink(linkedBuf, filepath.Join(dir, "llm.resp", "buffer")))

	require.NoError(t, fspub.Drain(dir))

	assert.FileExists(t, filepath.Join(d, "x.jsonl"))
	assert.FileExists(t, linkedFile)
	assert.Empty(t, segments(t, dir, "llm.req"))
	assert.Empty(t, segments(t, dir, "llm.resp"))
}

func TestDrainAddsNothingToDir(t *testing.T) {
	dir := t.TempDir()

	require.NoError(t, fspub.Drain(dir))

	entries, err := os.ReadDir(dir)
	require.NoError(t, err)
	assert.Empty(t, entries)
}

// tmpStallingSyncer blocks the first temp segment fsync until release is
// closed.
type tmpStallingSyncer struct {
	once    sync.Once
	release chan struct{}
}

func (s *tmpStallingSyncer) Sync(f *os.File) error {
	if strings.HasSuffix(f.Name(), ".tmp") {
		s.once.Do(func() { <-s.release })
	}
	return fspub.Fsync(f)
}

func TestDrainLeavesATempSegmentAnotherDrainIsWriting(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dir := t.TempDir()
		writeBuffer(t, dir, "llm.req", "x.jsonl", "{}\n")
		s := &tmpStallingSyncer{release: make(chan struct{})}
		fspub.SetSyncer(t, s)
		first := make(chan error, 1)
		go func() { first <- fspub.Drain(dir) }()
		synctest.Wait() // first is fsyncing its temp segment

		require.NoError(t, fspub.Drain(dir))
		close(s.release)

		require.NoError(t, <-first)
		assert.Equal(t, []string{"{}"}, segmentLines(t, dir, "llm.req"))
	})
}

func TestDrainRetriesATempSegmentAnotherDrainTookFromIt(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dir := t.TempDir()
		writeBuffer(t, dir, "llm.req", "x.jsonl", "{}\n")
		g := &gateFlocker{pattern: ".*.tmp", release: make(chan struct{})}
		fspub.SetFlocker(t, g)
		first := make(chan error, 1)
		go func() { first <- fspub.Drain(dir) }()
		synctest.Wait() // first created its temp segment and is about to lock it

		require.NoError(t, fspub.Drain(dir)) // removes it as a leftover
		close(g.release)

		require.NoError(t, <-first)
		assert.Equal(t, []string{"{}"}, segmentLines(t, dir, "llm.req"))
	})
}

func TestPublishDoesNotWaitForASealInProgress(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dir := t.TempDir()
		pub := newPub(t, dir, fspub.NoSync())
		// Stalls only the seal: a NoSync publish never fsyncs its file.
		s := &stallingSyncer{release: make(chan struct{})}
		fspub.SetSyncer(t, s)
		require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{"call_id":"a"}`)))
		time.Sleep(time.Minute)
		synctest.Wait() // the seal is stuck fsyncing a minute of NoSync writes
		ctx, cancel := context.WithTimeout(t.Context(), 500*time.Millisecond)
		defer cancel()

		err := pub.Publish(ctx, llmcapture.KindRequest, "llm.req", "b.req", []byte(`{"call_id":"b"}`))

		require.NoError(t, err)
		close(s.release)
		synctest.Wait()
		assert.Equal(t, []string{`{"call_id":"a"}`}, segmentLines(t, dir, "llm.req"))
		assert.Equal(t, []string{`{"call_id":"b"}`}, lines(t, onlyBuffer(t, dir, "llm.req")))
	})
}

func TestDrainRemovesATempSegmentWhereNoBufferIsLeft(t *testing.T) {
	dir := t.TempDir()
	require.NoError(t, os.MkdirAll(filepath.Join(dir, "llm.req"), 0o700))
	stale := filepath.Join(dir, "llm.req", ".stale.tmp")
	require.NoError(t, os.WriteFile(stale, []byte("{}\n"), 0o600))

	require.NoError(t, fspub.Drain(dir))

	assert.NoFileExists(t, stale)
}

func TestDrainKeepsALineThatFollowsAZeroedHole(t *testing.T) {
	dir := t.TempDir()
	// NoSync after a power loss: lines a and b came back zeroed, c survived.
	writeBuffer(t, dir, "llm.req", "x.jsonl", "\x00\x00\x00\x00{\"call_id\":\"c\"}\n")

	require.NoError(t, fspub.Drain(dir))

	assert.Equal(t, []string{`{"call_id":"c"}`}, segmentLines(t, dir, "llm.req"))
}

// dirSyncFailer fails every fsync of dir once armed.
type dirSyncFailer struct {
	dir   string
	armed atomic.Bool
}

func (s *dirSyncFailer) Sync(f *os.File) error {
	if s.armed.Load() && f.Name() == s.dir {
		return errors.New("EIO")
	}
	return fspub.Fsync(f)
}

func TestDrainRemovesFilesItCopiedEvenIfTheSegmentRenameIsNotDurable(t *testing.T) {
	dir := t.TempDir()
	writeBuffer(t, dir, "llm.req", "x.jsonl", "{\"call_id\":\"a\"}\n")
	s := &dirSyncFailer{dir: filepath.Join(dir, "llm.req")}
	s.armed.Store(true)
	fspub.SetSyncer(t, s)

	require.Error(t, fspub.Drain(dir))
	s.armed.Store(false)
	require.NoError(t, fspub.Drain(dir))

	assert.Equal(t, []string{`{"call_id":"a"}`}, segmentLines(t, dir, "llm.req"), "no second segment")
	assert.Empty(t, buffers(t, dir, "llm.req"))
}

// logRecorder records the messages of every log record.
type logRecorder struct {
	mu   sync.Mutex
	msgs []string
}

func (r *logRecorder) Enabled(context.Context, slog.Level) bool { return true }
func (r *logRecorder) Handle(_ context.Context, rec slog.Record) error {
	r.mu.Lock()
	r.msgs = append(r.msgs, rec.Message)
	r.mu.Unlock()
	return nil
}
func (r *logRecorder) WithAttrs([]slog.Attr) slog.Handler { return r }
func (r *logRecorder) WithGroup(string) slog.Handler      { return r }

func TestTimerSealFailingAfterTheRenameDoesNotPromiseDrain(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dir := t.TempDir()
		s := &dirSyncFailer{dir: filepath.Join(dir, "llm.req")}
		fspub.SetSyncer(t, s)
		r := &logRecorder{}
		prev := slog.Default()
		slog.SetDefault(slog.New(r))
		t.Cleanup(func() { slog.SetDefault(prev) })
		pub := newPub(t, dir)
		require.NoError(t, pub.Publish(t.Context(), llmcapture.KindRequest, "llm.req", "a.req", []byte(`{"call_id":"a"}`)))
		s.armed.Store(true)

		time.Sleep(time.Minute)
		synctest.Wait()

		require.Len(t, segments(t, dir, "llm.req"), 1, "the file is a segment")
		assert.Equal(t, []string{"fspub: segment rename not made durable"}, r.msgs)
	})
}

// openCounter records the most buffer files held open at any flock.
type openCounter struct {
	locked  []*os.File
	maxOpen int
}

func (c *openCounter) Flock(f *os.File, how int) error {
	if filepath.Base(filepath.Dir(f.Name())) == "buffer" {
		c.locked = append(c.locked, f)
		open := 0
		for _, l := range c.locked {
			if l.Fd() != ^uintptr(0) {
				open++
			}
		}
		c.maxOpen = max(c.maxOpen, open)
	}
	return fspub.Flock(f, how)
}

func TestDrainHoldsABoundedNumberOfFilesOpen(t *testing.T) {
	dir := t.TempDir()
	var want []string
	for i := range 5 {
		line := `{"call_id":"` + strconv.Itoa(i) + `"}`
		writeBuffer(t, dir, "llm.req", strconv.Itoa(i)+".jsonl", line+"\n")
		want = append(want, line)
	}
	fspub.SetDrainBatch(t, 2)
	c := &openCounter{}
	fspub.SetFlocker(t, c)

	require.NoError(t, fspub.Drain(dir))

	assert.LessOrEqual(t, c.maxOpen, 2)
	assert.ElementsMatch(t, want, segmentLines(t, dir, "llm.req"))
	assert.Empty(t, buffers(t, dir, "llm.req"))
}
