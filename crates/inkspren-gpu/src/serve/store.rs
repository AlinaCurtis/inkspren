//! Checkpoint store that survives restarts (`--parking-store`, lever 26, `KV_DISK.md`).
//!
//! One file per checkpoint, `<dir>/<hash>.ikvs`: a header padded to 4 KiB, then the payload
//! exactly as the in-process disk tier writes it (`Checkpoint::write_parked`). The header holds
//! the payload's length and CRC-32, the server's compatibility block, the checkpoint's
//! metadata (prompt tokens, image digests, shape), and its own CRC-32. A file is used only if
//! its compatibility block equals the running server's byte for byte. Files are staged in an
//! anonymous `O_TMPFILE` inode and linked into place once complete (leaving no `.tmp` file if
//! interrupted), falling back to `<name>.tmp` + rename on filesystems without `O_TMPFILE`; a
//! file cut short or corrupted fails its length or CRC check and is refused. Least recently used
//! files (by mtime, touched on every read) go first when a new file would exceed the budget.

use crate::cache::backing::PageBacking;
use inkspren_core::runtime::parking::Store as Limits;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

const MAGIC: [u8; 8] = *b"INKSPKV1";
const FORMAT: u32 = 1;
const ALIGN: u64 = 4096;
const SUFFIX: &str = "ikvs";

/// A checkpoint's metadata as the store keeps it.
#[derive(Clone)]
pub(super) struct Record {
    pub tokens: Box<[u32]>,
    /// `(start, digest)` of each image inside the prefix.
    pub images: Vec<(u64, [u8; 32])>,
    pub pos: u64,
    pub dense_rows: u64,
    pub has_wht: bool,
    pub packed_pages: Vec<u32>,
    /// 0 none, 1 five minutes, 2 one hour.
    pub ttl: u8,
    pub anchor: bool,
    /// A hash of the request's prefix scope (0 for none); only for pruning older tips.
    pub scope: u64,
}

/// An opened store file: its record, payload and payload CRC.
pub(super) struct Opened {
    pub record: Record,
    pub payload: PageBacking,
    pub crc: u32,
    pub name: String,
}

struct Indexed {
    name: String,
    tokens: Box<[u32]>,
    scope: u64,
    anchor: bool,
    bytes: u64,
    used: SystemTime,
}

pub(super) enum WriteOutcome {
    Written(u64),
    AlreadyPresent,
    Skipped,
}

pub(super) struct Store {
    dir: PathBuf,
    budget: u64,
    after: Duration,
    compat: Option<Vec<u8>>,
    index: Vec<Indexed>,
}

fn log(msg: std::fmt::Arguments<'_>) {
    eprintln!("[store] {msg}");
}

impl Store {
    pub(super) fn new(limits: &Limits) -> Self {
        Self {
            dir: limits.dir.clone(),
            budget: limits.bytes,
            after: limits.after,
            compat: None,
            index: Vec::new(),
        }
    }

    pub(super) fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    pub(super) fn after(&self) -> Duration {
        self.after
    }

    pub(super) fn loaded(&self) -> bool {
        self.compat.is_some()
    }

    fn total(&self) -> u64 {
        self.index.iter().map(|e| e.bytes).sum()
    }

    /// Scans the folder once, with the running server's compatibility block.
    pub(super) fn load(&mut self, compat: impl FnOnce() -> Vec<u8>) {
        if self.compat.is_some() {
            return;
        }
        let started = Instant::now();
        let compat = compat();
        if let Err(error) = fs::create_dir_all(&self.dir) {
            log(format_args!("event=error dir={} error={error}", self.dir.display()));
        }
        let mut refused = 0;
        if let Ok(entries) = fs::read_dir(&self.dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let Some(name) = path.file_name().and_then(|n| n.to_str()).map(str::to_owned) else {
                    continue;
                };
                if name.ends_with(".tmp") {
                    // A write that never finished.
                    let _ = fs::remove_file(&path);
                    log(format_args!("event=remove reason=unfinished file={name}"));
                    continue;
                }
                if !name.ends_with(SUFFIX) {
                    continue;
                }
                match read_header(&path) {
                    Ok((header, record, _, _)) if header.compat == compat => {
                        let used = entry.metadata().and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
                        self.index.push(Indexed {
                            name,
                            tokens: record.tokens,
                            scope: record.scope,
                            anchor: record.anchor,
                            bytes: header.file_len,
                            used,
                        });
                    }
                    Ok(_) => {
                        refused += 1;
                        log(format_args!("event=refuse reason=mismatch file={name}"));
                    }
                    Err(error) => {
                        refused += 1;
                        log(format_args!("event=refuse reason=bad_header file={name} error={error}"));
                    }
                }
            }
        }
        self.compat = Some(compat);
        log(format_args!(
            "event=load dir={} entries={} bytes={} refused={refused} budget={} elapsed_ms={:.1}",
            self.dir.display(), self.index.len(), self.total(), self.budget,
            started.elapsed().as_secs_f64() * 1000.
        ));
    }

    /// The longest stored prompt that `tokens` strictly extends and `usable` accepts.
    pub(super) fn best(&self, tokens: &[u32], usable: impl Fn(&[u32]) -> bool) -> Option<usize> {
        self.index
            .iter()
            .enumerate()
            .filter(|(_, e)| e.tokens.len() < tokens.len() && tokens.starts_with(&e.tokens))
            .filter(|(_, e)| usable(&e.tokens))
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, _)| i)
    }

    /// The prompt tokens of every stored checkpoint.
    pub(super) fn prompts(&self) -> impl Iterator<Item = &[u32]> {
        self.index.iter().map(|entry| &*entry.tokens)
    }

    #[cfg(test)]
    pub(super) fn tokens(&self, i: usize) -> usize {
        self.index[i].tokens.len()
    }

    /// Opens entry `i` and checks its header again; a bad file is removed.
    pub(super) fn open(&mut self, i: usize) -> Option<Opened> {
        let name = self.index[i].name.clone();
        let path = self.dir.join(&name);
        match read_header(&path) {
            Ok((header, record, file, crc)) if Some(&header.compat) == self.compat.as_ref() => {
                let now = SystemTime::now();
                let _ = file.set_modified(now);
                self.index[i].used = now;
                let payload = PageBacking::read_at(file, header.header_len, header.payload_len);
                Some(Opened { record, payload, crc, name })
            }
            Ok(_) => {
                log(format_args!("event=refuse reason=mismatch file={name}"));
                self.index.remove(i);
                None
            }
            Err(error) => {
                log(format_args!("event=refuse reason=bad_header file={name} error={error}"));
                self.discard(&name);
                None
            }
        }
    }

    /// Deletes a file whose payload failed its check.
    pub(super) fn discard(&mut self, name: &str) {
        let _ = fs::remove_file(self.dir.join(name));
        self.index.retain(|e| e.name != name);
        log(format_args!("event=remove reason=corrupt file={name}"));
    }

    /// Writes one checkpoint unless the store has it; returns whether the store holds it.
    pub(super) fn write(
        &mut self,
        record: &Record,
        payload_bytes: u64,
        write_payload: impl FnOnce(&mut PageBacking) -> io::Result<()>,
    ) -> io::Result<bool> {
        Ok(!matches!(
            self.write_entry(record, payload_bytes, write_payload)?,
            WriteOutcome::Skipped
        ))
    }

    /// Writes one checkpoint unless the store already has it, reporting whether a new file
    /// was written (`Written(bytes)`), it already existed (`AlreadyPresent`), or was skipped.
    pub(super) fn write_entry(
        &mut self,
        record: &Record,
        payload_bytes: u64,
        write_payload: impl FnOnce(&mut PageBacking) -> io::Result<()>,
    ) -> io::Result<WriteOutcome> {
        let Some(compat) = self.compat.clone() else {
            return Ok(WriteOutcome::Skipped);
        };
        let name = file_name(&compat, &record.tokens);
        // A file refused at restore (bad CRC) is deleted by serve; write it again.
        let dir = &self.dir;
        self.index.retain(|e| e.name != name || dir.join(&e.name).exists());
        if let Some(e) = self.index.iter_mut().find(|e| e.name == name) {
            e.used = SystemTime::now();
            return Ok(WriteOutcome::AlreadyPresent);
        }
        let started = Instant::now();
        let meta = encode_record(record);
        let used = header_used(compat.len(), meta.len());
        let header_len = (used as u64).div_ceil(ALIGN) * ALIGN;
        let file_len = header_len + payload_bytes;
        if file_len > self.budget {
            log(format_args!("event=skip reason=larger_than_budget bytes={file_len} budget={}", self.budget));
            return Ok(WriteOutcome::Skipped);
        }
        while self.total() + file_len > self.budget {
            let oldest = (0..self.index.len()).min_by_key(|&i| self.index[i].used).unwrap();
            let gone = self.index.remove(oldest);
            let _ = fs::remove_file(self.dir.join(&gone.name));
            log(format_args!("event=evict reason=budget file={} bytes={}", gone.name, gone.bytes));
        }
        let dest = self.dir.join(&name);
        let tmp = self.dir.join(format!("{name}.tmp"));
        let mut cleanup_tmp = false;
        let result = (|| -> io::Result<()> {
            let (file, anonymous) = open_staging(&self.dir, &tmp)?;
            if !anonymous {
                cleanup_tmp = true;
            }
            let mut out = PageBacking::write_at(file, header_len, payload_bytes);
            write_payload(&mut out)?;
            if out.len_bytes() != payload_bytes {
                return Err(io::Error::other("payload length differs from its estimate"));
            }
            let crc = out.checksum().unwrap();
            let file = out.file().unwrap();
            let header = encode_header(&compat, &meta, header_len, payload_bytes, crc);
            file.write_all_at(&header, 0)?;
            // Start writeback now; a crash before it ends leaves a file that fails its CRC.
            unsafe {
                libc::sync_file_range(file.as_raw_fd(), 0, 0, libc::SYNC_FILE_RANGE_WRITE);
            }
            if anonymous {
                publish_anonymous(file.as_raw_fd(), &dest, &tmp)?;
            } else {
                fs::rename(&tmp, &dest)?;
                cleanup_tmp = false;
            }
            Ok(())
        })();
        if let Err(error) = result {
            if cleanup_tmp {
                let _ = fs::remove_file(&tmp);
            }
            log(format_args!("event=write_failed file={name} error={error}"));
            return Err(error);
        }
        // An older tip of the same conversation that this one extends is no longer needed.
        let mut pruned = 0;
        self.index.retain(|e| {
            let older_tip = record.scope != 0
                && e.scope == record.scope
                && !e.anchor
                && e.tokens.len() < record.tokens.len()
                && record.tokens.starts_with(&e.tokens);
            if older_tip {
                let _ = fs::remove_file(self.dir.join(&e.name));
                pruned += 1;
            }
            !older_tip
        });
        self.index.push(Indexed {
            name: name.clone(),
            tokens: record.tokens.clone(),
            scope: record.scope,
            anchor: record.anchor,
            bytes: file_len,
            used: SystemTime::now(),
        });
        log(format_args!(
            "event=write file={name} tokens={} bytes={file_len} pruned={pruned} entries={} total_bytes={} elapsed_ms={:.1}",
            record.tokens.len(), self.index.len(), self.total(), started.elapsed().as_secs_f64() * 1000.
        ));
        Ok(WriteOutcome::Written(file_len))
    }
}

/// Opens an anonymous `O_TMPFILE` inode in `dir` so an interrupted write leaves no directory
/// entry behind. Falls back to a named `.tmp` file if the filesystem does not support `O_TMPFILE`.
fn open_staging(dir: &Path, tmp: &Path) -> io::Result<(File, bool)> {
    match OpenOptions::new()
        .read(true)
        .write(true)
        .mode(0o600)
        .custom_flags(libc::O_TMPFILE | libc::O_CLOEXEC)
        .open(dir)
    {
        Ok(file) => Ok((file, true)),
        Err(err) if matches!(err.raw_os_error(), Some(libc::EOPNOTSUPP | libc::EINVAL | libc::EISDIR)) => {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .custom_flags(libc::O_CLOEXEC)
                .open(tmp)?;
            Ok((file, false))
        }
        Err(err) => Err(err),
    }
}

fn link_fd(fd: std::os::unix::io::RawFd, dest: &Path) -> io::Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let src = CString::new(format!("/proc/self/fd/{fd}"))
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid proc fd path"))?;
    let dst = CString::new(dest.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))?;
    // SAFETY: `src` and `dst` are valid NUL-terminated C strings.
    let rc = unsafe {
        libc::linkat(
            libc::AT_FDCWD,
            src.as_ptr(),
            libc::AT_FDCWD,
            dst.as_ptr(),
            libc::AT_SYMLINK_FOLLOW,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Links an `O_TMPFILE` inode into `dest`. If an unindexed file already sits at `dest`, links to
/// `tmp` and atomically renames over `dest`.
fn publish_anonymous(fd: std::os::unix::io::RawFd, dest: &Path, tmp: &Path) -> io::Result<()> {
    match link_fd(fd, dest) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            let _ = fs::remove_file(tmp);
            link_fd(fd, tmp)?;
            if let Err(err) = fs::rename(tmp, dest) {
                let _ = fs::remove_file(tmp);
                return Err(err);
            }
            Ok(())
        }
        Err(err) => Err(err),
    }
}

fn file_name(compat: &[u8], tokens: &[u32]) -> String {
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
    ctx.update(compat);
    for t in tokens {
        ctx.update(&t.to_le_bytes());
    }
    let digest = ctx.finish();
    let hex: String = digest.as_ref()[..16].iter().map(|b| format!("{b:02x}")).collect();
    format!("{hex}.{SUFFIX}")
}

// Header: magic, format, header_len (u64, the payload offset), payload_len (u64), payload_crc,
// header_crc (over the used bytes with this field zeroed), used (u32), compat_len (u32),
// compat, record_len (u32), record.
const HEADER_CRC_AT: usize = 8 + 4 + 8 + 8 + 4;
/// Magic through `used`; the compatibility block's length follows.
const FIXED: usize = HEADER_CRC_AT + 4 + 4;

fn header_used(compat: usize, meta: usize) -> usize {
    FIXED + 4 + compat + 4 + meta
}

fn encode_header(compat: &[u8], meta: &[u8], header_len: u64, payload_len: u64, crc: u32) -> Vec<u8> {
    let used = header_used(compat.len(), meta.len());
    let mut h = Vec::with_capacity(header_len as usize);
    h.extend_from_slice(&MAGIC);
    h.extend_from_slice(&FORMAT.to_le_bytes());
    h.extend_from_slice(&header_len.to_le_bytes());
    h.extend_from_slice(&payload_len.to_le_bytes());
    h.extend_from_slice(&crc.to_le_bytes());
    h.extend_from_slice(&0u32.to_le_bytes());
    h.extend_from_slice(&(used as u32).to_le_bytes());
    h.extend_from_slice(&(compat.len() as u32).to_le_bytes());
    h.extend_from_slice(compat);
    h.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    h.extend_from_slice(meta);
    assert_eq!(h.len(), used);
    let header_crc = crc32fast::hash(&h);
    h[HEADER_CRC_AT..HEADER_CRC_AT + 4].copy_from_slice(&header_crc.to_le_bytes());
    h.resize(header_len as usize, 0);
    h
}

fn encode_record(r: &Record) -> Vec<u8> {
    let mut m = Vec::with_capacity(64 + r.tokens.len() * 4);
    m.extend_from_slice(&r.pos.to_le_bytes());
    m.extend_from_slice(&r.dense_rows.to_le_bytes());
    m.push(r.has_wht.into());
    m.push(r.ttl);
    m.push(r.anchor.into());
    m.push(0);
    m.extend_from_slice(&r.scope.to_le_bytes());
    m.extend_from_slice(&(r.packed_pages.len() as u32).to_le_bytes());
    for p in &r.packed_pages {
        m.extend_from_slice(&p.to_le_bytes());
    }
    m.extend_from_slice(&(r.images.len() as u32).to_le_bytes());
    for (start, digest) in &r.images {
        m.extend_from_slice(&start.to_le_bytes());
        m.extend_from_slice(digest);
    }
    m.extend_from_slice(&(r.tokens.len() as u32).to_le_bytes());
    for t in r.tokens.iter() {
        m.extend_from_slice(&t.to_le_bytes());
    }
    m
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take(&mut self, n: usize) -> io::Result<&[u8]> {
        if self.0.len() < n {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "short header"));
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn count(&mut self, each: usize) -> io::Result<usize> {
        let n = self.u32()? as usize;
        if n.saturating_mul(each) > self.0.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "count past header"));
        }
        Ok(n)
    }
}

fn decode_record(m: &[u8]) -> io::Result<Record> {
    let mut r = Reader(m);
    let pos = r.u64()?;
    let dense_rows = r.u64()?;
    let has_wht = r.u8()? == 1;
    let ttl = r.u8()?;
    let anchor = r.u8()? == 1;
    let _ = r.u8()?;
    let scope = r.u64()?;
    let n = r.count(4)?;
    let packed_pages = (0..n).map(|_| r.u32()).collect::<io::Result<Vec<_>>>()?;
    let n = r.count(40)?;
    let mut images = Vec::with_capacity(n);
    for _ in 0..n {
        let start = r.u64()?;
        let digest: [u8; 32] = r.take(32)?.try_into().unwrap();
        images.push((start, digest));
    }
    let n = r.count(4)?;
    let tokens = (0..n).map(|_| r.u32()).collect::<io::Result<Box<[u32]>>>()?;
    if !r.0.is_empty() || tokens.len() as u64 != pos || ttl > 2 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "inconsistent record"));
    }
    Ok(Record { tokens, images, pos, dense_rows, has_wht, packed_pages, ttl, anchor, scope })
}

struct Header {
    compat: Vec<u8>,
    header_len: u64,
    payload_len: u64,
    file_len: u64,
}

/// Reads and checks a file's header: magic, format, header CRC, and that the file is exactly
/// header + payload long. Returns the open file and the payload CRC.
fn read_header(path: &Path) -> io::Result<(Header, Record, File, u32)> {
    let bad = |what: &str| io::Error::new(io::ErrorKind::InvalidData, what.to_owned());
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut fixed = [0u8; FIXED];
    file.read_exact_at(&mut fixed, 0)?;
    let mut r = Reader(&fixed);
    if r.take(8)? != MAGIC {
        return Err(bad("not a checkpoint store file"));
    }
    if r.u32()? != FORMAT {
        return Err(bad("another store format"));
    }
    let header_len = r.u64()?;
    let payload_len = r.u64()?;
    let crc = r.u32()?;
    let header_crc = r.u32()?;
    let used = r.u32()? as u64;
    if used < FIXED as u64 || used > header_len || header_len % ALIGN != 0 || header_len > 1 << 30 {
        return Err(bad("bad header length"));
    }
    if header_len.checked_add(payload_len) != Some(file_len) {
        return Err(bad("file length differs from its header (cut short?)"));
    }
    let mut h = vec![0u8; used as usize];
    file.read_exact_at(&mut h, 0)?;
    h[HEADER_CRC_AT..HEADER_CRC_AT + 4].fill(0);
    if crc32fast::hash(&h) != header_crc {
        return Err(bad("header CRC mismatch"));
    }
    let mut r = Reader(&h[FIXED..]);
    let n = r.u32()? as usize;
    let compat = r.take(n)?.to_vec();
    let n = r.u32()? as usize;
    let record = decode_record(r.take(n)?)?;
    Ok((Header { compat, header_len, payload_len, file_len }, record, file, crc))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(tokens: &[u32], scope: u64, anchor: bool) -> Record {
        Record {
            tokens: tokens.into(),
            images: vec![(3, [7; 32])],
            pos: tokens.len() as u64,
            dense_rows: 0,
            has_wht: true,
            packed_pages: vec![0; 48],
            ttl: 1,
            anchor,
            scope,
        }
    }

    fn store(dir: &Path, budget: u64) -> Store {
        let mut s = Store::new(&Limits { dir: dir.to_owned(), bytes: budget, after: Duration::ZERO });
        s.load(|| b"compat-a".to_vec());
        s
    }

    fn put(s: &mut Store, r: &Record, words: &[u16]) -> bool {
        s.write(r, size_of_val(words) as u64, |out| out.append(words).map(|_| ())).unwrap()
    }

    #[test]
    fn round_trip_restart_prune_and_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let words: Vec<u16> = (0..10_000u32).map(|i| (i * 7) as u16).collect();
        let mut s = store(dir.path(), 1 << 20);
        assert!(put(&mut s, &record(&[1, 2, 3], 9, true), &words));
        assert!(put(&mut s, &record(&[1, 2, 3, 4], 9, false), &words));
        assert!(put(&mut s, &record(&[1, 2, 3, 4, 5], 9, false), &words));
        // The older tip [1,2,3,4] was pruned; the anchor stays.
        assert_eq!(s.index.len(), 2);
        drop(s);
        // A restart finds both; a leftover .tmp is removed.
        fs::write(dir.path().join("dead.ikvs.tmp"), b"x").unwrap();
        let mut s = store(dir.path(), 1 << 20);
        assert_eq!(s.index.len(), 2);
        assert!(!dir.path().join("dead.ikvs.tmp").exists());
        let i = s.best(&[1, 2, 3, 4, 5, 6], |_| true).unwrap();
        assert_eq!(s.tokens(i), 5);
        let opened = s.open(i).unwrap();
        assert_eq!(&*opened.record.tokens, &[1, 2, 3, 4, 5]);
        assert_eq!(opened.record.images, vec![(3, [7; 32])]);
        let mut back = vec![0u16; words.len()];
        opened.payload.read(0, &mut back).unwrap();
        assert_eq!(back, words);
        assert_eq!(opened.payload.read_checksum().unwrap(), opened.crc);
        // An identical prompt is not a strict extension.
        assert!(s.best(&[1, 2, 3, 4, 5], |_| true).map(|i| s.tokens(i)) == Some(3));
        // Flip one payload byte: the header still reads, the payload CRC no longer matches.
        let path = dir.path().join(&opened.name);
        let f = OpenOptions::new().write(true).open(&path).unwrap();
        f.write_all_at(&[0xAA], ALIGN + 100).unwrap();
        let opened = s.open(i).unwrap();
        assert_ne!(opened.payload.read_checksum().unwrap(), opened.crc);
        // Cut a file short: refused at load.
        let f = OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(ALIGN + 10).unwrap();
        drop(s);
        let s = store(dir.path(), 1 << 20);
        assert_eq!(s.index.len(), 1);
        // Another compatibility block: refused, not deleted.
        let mut other = Store::new(&Limits { dir: dir.path().to_owned(), bytes: 1 << 20, after: Duration::ZERO });
        other.load(|| b"compat-b".to_vec());
        assert_eq!(other.index.len(), 0);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[test]
    fn budget_evicts_least_recently_used() {
        let dir = tempfile::tempdir().unwrap();
        let words = vec![5u16; 4096];
        let each = ALIGN + size_of_val(words.as_slice()) as u64;
        let mut s = store(dir.path(), 2 * each);
        assert!(put(&mut s, &record(&[1], 0, false), &words));
        std::thread::sleep(Duration::from_millis(5));
        assert!(put(&mut s, &record(&[2], 0, false), &words));
        std::thread::sleep(Duration::from_millis(5));
        let i = s.best(&[1, 9], |_| true).unwrap();
        s.open(i).unwrap(); // [1] is now the most recently used
        std::thread::sleep(Duration::from_millis(5));
        assert!(put(&mut s, &record(&[3], 0, false), &words));
        let mut kept: Vec<_> = s.index.iter().map(|e| e.tokens[0]).collect();
        kept.sort();
        assert_eq!(kept, [1, 3]);
        assert!(!put(&mut s, &record(&[4], 0, false), &vec![0u16; 1 << 20]));
    }

    #[test]
    fn write_entry_distinguishes_written_present_and_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let words = vec![3u16; 4096];
        let payload = size_of_val(words.as_slice()) as u64;
        let each = ALIGN + payload;
        let mut s = store(dir.path(), 2 * each);
        let r1 = record(&[1, 2], 0, false);
        assert!(matches!(
            s.write_entry(&r1, payload, |out| out.append(&words).map(|_| ())).unwrap(),
            WriteOutcome::Written(n) if n == each
        ));
        assert!(matches!(
            s.write_entry(&r1, payload, |out| out.append(&words).map(|_| ())).unwrap(),
            WriteOutcome::AlreadyPresent
        ));
        let too_big = vec![0u16; 1 << 20];
        assert!(matches!(
            s.write_entry(&record(&[3], 0, false), size_of_val(too_big.as_slice()) as u64, |out| {
                out.append(&too_big).map(|_| ())
            }).unwrap(),
            WriteOutcome::Skipped
        ));
    }

    #[test]
    fn failed_write_leaves_no_tmp_and_replaces_stale_unindexed_file() {
        let dir = tempfile::tempdir().unwrap();
        let words = vec![9u16; 2048];
        let payload = size_of_val(words.as_slice()) as u64;
        let mut s = store(dir.path(), 1 << 20);
        let r = record(&[42, 43], 0, false);

        // An aborted/failed payload write leaves zero files in the store dir.
        let err = s.write_entry(&r, payload, |out| {
            out.append(&words[..16])?;
            Err(io::Error::other("simulated interrupt"))
        });
        assert!(err.is_err());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);

        // Pre-plant a stale unindexed file at the exact target name: publish_anonymous handles EEXIST.
        let name = file_name(b"compat-a", &r.tokens);
        fs::write(dir.path().join(&name), b"stale").unwrap();
        assert!(matches!(
            s.write_entry(&r, payload, |out| out.append(&words).map(|_| ())).unwrap(),
            WriteOutcome::Written(_)
        ));
        let opened = s.open(0).unwrap();
        assert_eq!(opened.payload.read_checksum().unwrap(), opened.crc);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
