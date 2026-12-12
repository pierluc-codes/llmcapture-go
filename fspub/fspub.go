//go:build unix

// Package fspub is an llmcapture.Publisher on the local filesystem.
//
// Each Publisher appends messages to its own buffer file,
// <dir>/<subject>/buffer/<random>.jsonl, one compact JSON object per line, and
// seals it after a minute (or on Close) by renaming it to a segment,
// <dir>/<subject>/<random>.jsonl, which never changes once it exists. Drain
// moves the lines of files a Publisher left behind, by crashing or after a
// failed write, into segments too.
package fspub

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/pierluc-codes/llmcapture-go"
)

const (
	// Messages hold prompts: keep every file and dir private to the owner.
	fileMode = 0o600
	dirMode  = 0o700

	bufferDir = "buffer"
	// tmpExt marks a segment Drain has not yet renamed into place.
	tmpExt = ".tmp"
	// sealAfter is how long a Publisher writes a file before sealing it.
	sealAfter = time.Minute
)

// drainBatch caps how many buffer files Drain holds open at once, well under
// the usual 1024 open-file limit; tests lower it.
var drainBatch = 256

// Publisher appends each message as one line to its own buffer file per
// subject, and returns only once the line is fsynced (unless NoSync), which is
// what llmcapture.Required needs. It holds the file's flock until it seals it,
// so Drain leaves it alone. A retried publish appends a second line: dedupe on
// call_id when reading.
//
// Publishes are serialized; one waiting for another returns ctx.Err() when ctx
// ends. The publish in progress cannot be interrupted, so on a stalled disk it
// alone overruns its ctx.
type Publisher struct {
	dir     string
	lock    chan struct{}    // holds a token while a publish writes or a seal starts
	files   map[string]*file // by subject; guarded by lock
	closed  bool             // guarded by lock
	sealing sync.WaitGroup   // seals the timer started; Close waits for them
	noSync  bool
}

type file struct {
	f    *os.File
	seal *time.Timer
}

// Option configures a Publisher; see NoSync.
type Option func(*Publisher)

// NoSync makes Publish return once the line is written, without fsyncing it:
// it survives the process crashing but not the OS, for llmcapture.BestEffort
// messages (see llmcapture.WithBestEffortPublisher). A power loss can then
// corrupt several of the last lines; Drain drops them. A sealed file is
// fsynced all the same.
func NoSync() Option { return func(p *Publisher) { p.noSync = true } }

func New(dir string, opts ...Option) *Publisher {
	p := &Publisher{dir: dir, lock: make(chan struct{}, 1), files: map[string]*file{}}
	for _, o := range opts {
		o(p)
	}
	return p
}

func (p *Publisher) Publish(ctx context.Context, _ llmcapture.Kind, subject, msgID string, payload []byte) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if p.dir == "" {
		return errors.New("fspub: empty dir") // would write under the working dir
	}
	if err := checkName(subject); err != nil {
		return err
	}
	var line bytes.Buffer
	if err := json.Compact(&line, payload); err != nil {
		return fmt.Errorf("json.Compact(%s): %w", msgID, err)
	}
	line.WriteByte('\n')
	select {
	case p.lock <- struct{}{}:
	case <-ctx.Done():
		return ctx.Err()
	}
	defer func() { <-p.lock }()
	if p.closed {
		return errors.New("fspub: publisher closed")
	}
	return p.append(ctx, subject, line.Bytes())
}

// append writes line to subject's buffer file. After a failed write or fsync
// the file's tail is unknown, so it is released unsealed for Drain, which drops
// whatever partial line it was left with, and the next append starts a new
// file.
func (p *Publisher) append(ctx context.Context, subject string, line []byte) error {
	cur, err := p.file(ctx, subject)
	if err != nil {
		return err
	}
	if _, err := cur.f.Write(line); err != nil {
		p.drop(subject)
		return fmt.Errorf("os.File.Write(%s): %w", cur.f.Name(), err)
	}
	if !p.noSync {
		if err := syncer.fsync(cur.f); err != nil {
			p.drop(subject)
			return err
		}
	}
	return nil
}

// file returns subject's buffer file, creating and flocking a new one if
// needed. Drain takes any file nobody holds, so it can take a new file before
// the flock: then the flock fails or the file is gone, and another is made,
// until ctx ends.
func (p *Publisher) file(ctx context.Context, subject string) (*file, error) {
	if cur := p.files[subject]; cur != nil {
		return cur, nil
	}
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		f, err := create(p.dir, subject)
		if err != nil {
			return nil, err
		}
		err = locker.flock(f, syscall.LOCK_EX|syscall.LOCK_NB)
		if errors.Is(err, syscall.EWOULDBLOCK) {
			f.Close()
			continue
		}
		if err != nil {
			f.Close()
			return nil, err
		}
		if gone, err := moved(f); err != nil || gone {
			f.Close()
			if err != nil {
				return nil, err
			}
			continue
		}
		cur := &file{f: f}
		cur.seal = time.AfterFunc(sealAfter, func() { p.sealOnTimer(subject, cur) })
		p.files[subject] = cur
		return cur, nil
	}
}

// sealOnTimer seals cur unless it was already sealed or dropped. Only taking
// cur out of files needs the lock: the fsync, which can flush a minute of
// NoSync writes, runs without it so publishes go on to a new file. It has no
// caller to return an error to: a file it fails to seal is left for Drain.
func (p *Publisher) sealOnTimer(subject string, cur *file) {
	p.lock <- struct{}{}
	if p.files[subject] != cur {
		<-p.lock
		return
	}
	p.detach(subject)
	p.sealing.Add(1)
	<-p.lock
	defer p.sealing.Done()
	segment, err := seal(cur)
	switch {
	case err != nil && segment != "":
		slog.Error("fspub: segment rename not made durable", "segment", segment, "err", err)
	case err != nil:
		slog.Error("fspub: seal failed, Drain will move the file's lines", "subject", subject, "err", err)
	}
}

// detach takes subject's buffer file out of files, so the next append starts
// a new one, and returns it.
func (p *Publisher) detach(subject string) *file {
	cur := p.files[subject]
	cur.seal.Stop()
	delete(p.files, subject)
	return cur
}

// seal fsyncs cur, renames it to a segment, and releases it. It returns the
// segment's path once the rename is done, even if making it durable fails. A
// file it fails to rename is released all the same, for Drain.
func seal(cur *file) (segment string, err error) {
	defer cur.f.Close() // releases the flock once it is a segment
	if err := syncer.fsync(cur.f); err != nil {
		return "", err
	}
	from := cur.f.Name()
	subjectDir := filepath.Dir(filepath.Dir(from))
	to := filepath.Join(subjectDir, filepath.Base(from))
	if err := os.Rename(from, to); err != nil {
		return "", fmt.Errorf("os.Rename(%s, %s): %w", from, to, err)
	}
	return to, syncDir(subjectDir)
}

// drop releases subject's buffer file unsealed, for Drain.
func (p *Publisher) drop(subject string) {
	p.detach(subject).f.Close()
}

// moved reports whether f is no longer at the path it was opened at, because
// Drain removed it.
func moved(f *os.File) (bool, error) {
	info, err := f.Stat()
	if err != nil {
		return false, fmt.Errorf("os.File.Stat(%s): %w", f.Name(), err)
	}
	at, err := os.Lstat(f.Name())
	if errors.Is(err, fs.ErrNotExist) {
		return true, nil
	}
	if err != nil {
		return false, fmt.Errorf("os.Lstat(%s): %w", f.Name(), err)
	}
	return !os.SameFile(info, at), nil
}

// create makes a new file under <dir>/<subject>/buffer and makes its entry
// durable. Every dir entry is synced even when it existed, in case another
// process created it and crashed before syncing. Parents above <dir> may be
// traversable but unreadable (0711), and when <dir> is a mount point the
// filesystem above may reject a dir fsync, so neither is an error.
func create(dir, subject string) (_ *os.File, err error) {
	subjectDir := filepath.Join(dir, subject)
	bufDir := filepath.Join(subjectDir, bufferDir)
	missing := missingDirs(dir)
	if err := os.MkdirAll(bufDir, dirMode); err != nil {
		return nil, fmt.Errorf("os.MkdirAll(%s): %w", bufDir, err)
	}
	path := filepath.Join(bufDir, rand.Text()+".jsonl")
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND|os.O_CREATE|os.O_EXCL, fileMode)
	if err != nil {
		return nil, fmt.Errorf("os.OpenFile(%s): %w", path, err)
	}
	defer func() {
		if err != nil {
			f.Close()
		}
	}()
	for _, d := range []string{bufDir, subjectDir, dir} {
		if err := syncDir(d); err != nil {
			return nil, err
		}
	}
	above := []string{filepath.Dir(dir)}
	for _, d := range missing {
		if parent := filepath.Dir(d); !slices.Contains(above, parent) {
			above = append(above, parent)
		}
	}
	for _, d := range above {
		if err := syncDir(d); err != nil && !unsyncableParent(err) {
			return nil, err
		}
	}
	return f, nil
}

// unsyncableParent reports whether err is a parent above <dir> that cannot be
// opened, or whose filesystem does not fsync dirs (FUSE, CIFS, 9p).
func unsyncableParent(err error) bool {
	return errors.Is(err, fs.ErrPermission) || errors.Is(err, syscall.EINVAL) || errors.Is(err, syscall.ENOTSUP)
}

// missingDirs returns dir and those of its ancestors that do not exist.
func missingDirs(dir string) []string {
	var missing []string
	for d := dir; ; d = filepath.Dir(d) {
		if _, err := os.Lstat(d); !errors.Is(err, os.ErrNotExist) {
			return missing
		}
		missing = append(missing, d)
	}
}

// checkName rejects subjects that would escape dir or hide their files.
func checkName(name string) error {
	if name == "" || strings.HasPrefix(name, ".") || strings.ContainsAny(name, `/\`) {
		return fmt.Errorf("fspub: invalid name %q", name)
	}
	return nil
}

// fsyncer fsyncs a file or dir; tests swap it to observe or fail syncs.
type fsyncer interface{ fsync(f *os.File) error }

type osSyncer struct{}

var syncer fsyncer = osSyncer{}

func (osSyncer) fsync(f *os.File) error {
	if err := f.Sync(); err != nil {
		return fmt.Errorf("os.File.Sync(%s): %w", f.Name(), err)
	}
	return nil
}

// flocker flocks a file; tests swap it to observe or block locks.
type flocker interface {
	flock(f *os.File, how int) error
}

type osFlocker struct{}

var locker flocker = osFlocker{}

func (osFlocker) flock(f *os.File, how int) error {
	if err := syscall.Flock(int(f.Fd()), how); err != nil {
		return fmt.Errorf("syscall.Flock(%s, %d): %w", f.Name(), how, err)
	}
	return nil
}

func syncDir(dir string) error {
	d, err := os.Open(dir)
	if err != nil {
		return fmt.Errorf("os.Open(%s): %w", dir, err)
	}
	defer d.Close()
	return syncer.fsync(d)
}

// Drain is Drain on the publisher's dir.
func (p *Publisher) Drain() error { return Drain(p.dir) }

// Drain moves the lines of every buffer file no Publisher holds, left by a
// crash or a failed write, into a new segment per subject (one per 256
// files), and removes those files. Lines a crash or a failed write left incomplete or corrupt are
// dropped. A file a Publisher or another Drain holds is skipped without
// waiting. The segment is written under a hidden temp name, fsynced and
// renamed into place, so it is complete whenever it exists. A crash between
// writing the segment and removing what it was built from makes the next run
// copy those lines again: dedupe on call_id.
//
// dir must exist, so a mistyped path is an error; a Publisher creates it only
// on its first publish, so create it at deploy time. Symlinks are skipped, so
// Drain never moves a file outside dir. A subject or file that fails does not
// stop the others: their errors are joined.
func Drain(dir string) error {
	if _, err := os.Stat(dir); err != nil {
		return fmt.Errorf("os.Stat(%s): %w", dir, err)
	}
	var errs []error
	for _, subject := range readDir(dir, &errs) {
		if !subject.IsDir() || checkName(subject.Name()) != nil {
			continue
		}
		errs = append(errs, drainSubject(filepath.Join(dir, subject.Name()))...)
	}
	return errors.Join(errs...)
}

// drainSubject moves the lines of subjectDir's unheld buffer files into new
// segments, one per batch of drainBatch files.
func drainSubject(subjectDir string) []error {
	var errs []error
	for _, e := range readDir(subjectDir, &errs) {
		if strings.HasPrefix(e.Name(), ".") && filepath.Ext(e.Name()) == tmpExt && e.Type().IsRegular() {
			if err := removeUnheld(filepath.Join(subjectDir, e.Name())); err != nil {
				errs = append(errs, err)
			}
		}
	}
	bufDir := filepath.Join(subjectDir, bufferDir)
	// Lstat: a symlink there must not make Drain move files outside dir.
	if info, err := os.Lstat(bufDir); err != nil || !info.IsDir() {
		if err != nil && !errors.Is(err, fs.ErrNotExist) {
			errs = append(errs, fmt.Errorf("os.Lstat(%s): %w", bufDir, err))
		}
		return errs
	}
	var paths []string
	for _, e := range readDir(bufDir, &errs) {
		if e.Type().IsRegular() && !strings.HasPrefix(e.Name(), ".") && filepath.Ext(e.Name()) == ".jsonl" {
			paths = append(paths, filepath.Join(bufDir, e.Name()))
		}
	}
	for batch := range slices.Chunk(paths, drainBatch) {
		errs = append(errs, drainFiles(subjectDir, batch)...)
	}
	return errs
}

// drainFiles moves the lines of the unheld files among paths into a new
// segment in subjectDir, and removes them.
func drainFiles(subjectDir string, paths []string) []error {
	var errs []error
	var orphans []*os.File
	defer func() {
		for _, f := range orphans {
			f.Close()
		}
	}()
	for _, path := range paths {
		f, err := claim(path)
		if err != nil {
			errs = append(errs, err)
		}
		if f != nil {
			orphans = append(orphans, f)
		}
	}
	if len(orphans) == 0 {
		return errs
	}
	copied, err := writeSegment(subjectDir, orphans, &errs)
	if err != nil {
		errs = append(errs, err)
	}
	// Not synced: a removal lost to a power loss only copies lines again.
	for _, f := range copied {
		if err := os.Remove(f.Name()); err != nil {
			errs = append(errs, fmt.Errorf("os.Remove(%s): %w", f.Name(), err))
		}
	}
	return errs
}

// claim opens and flocks the file at path, or returns nil if it is gone or
// someone else holds it: a live Publisher, or another Drain.
func claim(path string) (*os.File, error) {
	// O_NOFOLLOW: path may have been swapped for a symlink since it was listed.
	f, err := os.OpenFile(path, os.O_RDWR|syscall.O_NOFOLLOW, 0 /* perm: the file exists */)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("os.OpenFile(%s): %w", path, err)
	}
	err = locker.flock(f, syscall.LOCK_EX|syscall.LOCK_NB)
	if errors.Is(err, syscall.EWOULDBLOCK) {
		f.Close()
		return nil, nil
	}
	if err != nil {
		f.Close()
		return nil, err
	}
	// Another Drain may have removed it between the open and the flock.
	if gone, err := moved(f); err != nil || gone {
		f.Close()
		return nil, err
	}
	return f, nil
}

// removeUnheld removes the file at path, a temp segment, unless the Drain
// writing it still holds it.
func removeUnheld(path string) error {
	f, err := claim(path)
	if f == nil {
		return err
	}
	defer f.Close()
	if err := os.Remove(path); err != nil {
		return fmt.Errorf("os.Remove(%s): %w", path, err)
	}
	return nil
}

// writeSegment writes the lines to keep of every file in files to a new
// segment in subjectDir, fsynced and renamed into place, and returns the
// files it copied, also when the error is that the rename is not durable. A
// file it cannot read adds its error to errs and is left
// out. It writes no segment when there is no line to keep.
func writeSegment(subjectDir string, files []*os.File, errs *[]error) (copied []*os.File, err error) {
	tmp, name, err := createTemp(subjectDir)
	if err != nil {
		return nil, err
	}
	tmpPath := tmp.Name()
	renamed := false
	defer func() {
		tmp.Close()
		if !renamed {
			os.Remove(tmpPath)
		}
	}()
	var size int64
	for _, f := range files {
		n, err := copyLines(tmp, f)
		if err != nil {
			*errs = append(*errs, err)
			// Drop what it copied of the file: it stays to be drained again.
			if err := tmp.Truncate(size); err != nil {
				return nil, fmt.Errorf("os.File.Truncate(%s, %d): %w", tmpPath, size, err)
			}
			if _, err := tmp.Seek(size, io.SeekStart); err != nil {
				return nil, fmt.Errorf("os.File.Seek(%s, %d): %w", tmpPath, size, err)
			}
			continue
		}
		size += n
		copied = append(copied, f)
	}
	if size == 0 {
		return copied, nil
	}
	if err := syncer.fsync(tmp); err != nil {
		return nil, err
	}
	path := filepath.Join(subjectDir, name+".jsonl")
	if err := os.Rename(tmpPath, path); err != nil {
		return nil, fmt.Errorf("os.Rename(%s, %s): %w", tmpPath, path, err)
	}
	renamed = true
	// The segment exists either way, so its sources go: keeping them would copy
	// their lines again.
	return copied, syncDir(subjectDir)
}

// createTemp creates and flocks a new temp segment in subjectDir, and
// returns it with the name its segment will have. The flock keeps another
// Drain from removing it as a crashed Drain's leftover; one that took it
// before the flock makes it try another name.
func createTemp(subjectDir string) (*os.File, string, error) {
	for {
		name := rand.Text()
		path := filepath.Join(subjectDir, "."+name+tmpExt)
		// O_EXCL|O_NOFOLLOW: a symlink planted there must not redirect the segment.
		tmp, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL|syscall.O_NOFOLLOW, fileMode)
		if errors.Is(err, fs.ErrExist) {
			continue
		}
		if err != nil {
			return nil, "", fmt.Errorf("os.OpenFile(%s): %w", path, err)
		}
		err = locker.flock(tmp, syscall.LOCK_EX|syscall.LOCK_NB)
		if errors.Is(err, syscall.EWOULDBLOCK) {
			tmp.Close()
			continue
		}
		if err != nil {
			tmp.Close()
			return nil, "", err
		}
		gone, err := moved(tmp)
		if err != nil {
			tmp.Close()
			return nil, "", err
		}
		if gone {
			tmp.Close()
			continue
		}
		return tmp, name, nil
	}
}

// copyLines writes the lines to keep of f to w and returns how many bytes it
// wrote.
func copyLines(w io.Writer, f *os.File) (int64, error) {
	bw := bufio.NewWriter(w)
	r := bufio.NewReader(f)
	var n int64
	for {
		line, rerr := r.ReadBytes('\n')
		if rerr != nil && !errors.Is(rerr, io.EOF) {
			return 0, fmt.Errorf("bufio.Reader.ReadBytes(%s): %w", f.Name(), rerr)
		}
		// A zeroed hole has no newline, so it is read with the line after it.
		line = bytes.TrimLeft(line, "\x00")
		if keep(line) {
			if _, err := bw.Write(line); err != nil {
				return 0, fmt.Errorf("bufio.Writer.Write(%s): %w", f.Name(), err)
			}
			n += int64(len(line))
		}
		if rerr != nil {
			break
		}
	}
	if err := bw.Flush(); err != nil {
		return 0, fmt.Errorf("bufio.Writer.Flush(%s): %w", f.Name(), err)
	}
	return n, nil
}

// keep reports whether line, read up to and including its newline, stays: it
// must end in a newline and be valid JSON. A line whose middle came back
// zeroed after a crash is invalid: JSON forbids a raw NUL.
func keep(line []byte) bool {
	return len(line) > 0 && line[len(line)-1] == '\n' && json.Valid(line[:len(line)-1])
}

// readDir lists dir, adding a failure to errs.
func readDir(dir string, errs *[]error) []os.DirEntry {
	entries, err := os.ReadDir(dir)
	if err != nil {
		*errs = append(*errs, fmt.Errorf("os.ReadDir(%s): %w", dir, err))
	}
	return entries
}

// Close seals every file once the publish in progress, if any, ends, and
// waits for seals the timer started; on a stalled disk it waits as long as
// they do. Publish after Close returns an error.
func (p *Publisher) Close() error {
	p.lock <- struct{}{}
	defer func() { <-p.lock }()
	var errs []error
	for subject := range p.files {
		_, err := seal(p.detach(subject))
		errs = append(errs, err)
	}
	p.sealing.Wait()
	p.closed = true
	return errors.Join(errs...)
}
