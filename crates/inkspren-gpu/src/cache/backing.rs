//! Private session backing for native FP16 tiles. Offsets are byte offsets.

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;

const WORD_BYTES: u64 = size_of::<u16>() as u64;
const RAM_BLOCK_WORDS: usize = 32 * 1024;

pub struct PageBacking {
    medium: Medium,
    len_bytes: u64,
    max_bytes: u64,
    /// Running CRC-32 of every appended byte, for files of the checkpoint store.
    crc: Option<crc32fast::Hasher>,
}

enum Medium {
    Ram {
        first: usize,
        blocks: VecDeque<Vec<u16>>,
    },
    /// Byte offset 0 of the backing is byte `base` of the file.
    Disk { file: File, base: u64 },
}

impl PageBacking {
    pub fn ram(max_bytes: u64) -> Self {
        Self {
            medium: Medium::Ram {
                first: 0,
                blocks: VecDeque::new(),
            },
            len_bytes: 0,
            max_bytes,
            crc: None,
        }
    }

    /// Open an anonymous read/write inode in `dir`. Its last close releases it.
    /// A filesystem without O_TMPFILE support returns its original error.
    pub fn temporary(dir: &Path, max_bytes: u64) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .mode(0o600)
            .custom_flags(libc::O_TMPFILE | libc::O_EXCL | libc::O_CLOEXEC)
            .open(dir)?;
        Ok(Self {
            medium: Medium::Disk { file, base: 0 },
            len_bytes: 0,
            max_bytes: max_bytes.min(i64::MAX as u64),
            crc: None,
        })
    }

    /// An empty backing that appends to `file` from byte `base` on and keeps a CRC-32 of
    /// what it appends ([`Self::checksum`]); used to write a checkpoint-store file.
    pub(crate) fn write_at(file: File, base: u64, max_bytes: u64) -> Self {
        Self {
            medium: Medium::Disk { file, base },
            len_bytes: 0,
            max_bytes: max_bytes.min(i64::MAX as u64 - base),
            crc: Some(crc32fast::Hasher::new()),
        }
    }

    /// A read-only view of `len` committed bytes of `file`, starting at byte `base`.
    pub(crate) fn read_at(file: File, base: u64, len: u64) -> Self {
        Self {
            medium: Medium::Disk { file, base },
            len_bytes: len,
            max_bytes: len,
            crc: None,
        }
    }

    /// CRC-32 of every byte appended since [`Self::write_at`].
    pub(crate) fn checksum(&self) -> Option<u32> {
        self.crc.as_ref().map(|crc| crc.clone().finalize())
    }

    /// The file behind a disk backing, e.g. to flush or rename it.
    pub(crate) fn file(&self) -> Option<&File> {
        match &self.medium {
            Medium::Disk { file, .. } => Some(file),
            Medium::Ram { .. } => None,
        }
    }

    /// CRC-32 of the committed bytes, read back from the medium in 8 MiB chunks.
    pub(crate) fn read_checksum(&self) -> io::Result<u32> {
        const CHUNK_WORDS: usize = 4 << 20;
        let mut crc = crc32fast::Hasher::new();
        let mut buf = vec![0u16; CHUNK_WORDS.min(word_index(self.len_bytes)?)];
        let mut offset = 0;
        while offset < self.len_bytes {
            let words = (CHUNK_WORDS as u64).min((self.len_bytes - offset) / WORD_BYTES) as usize;
            let dst = &mut buf[..words];
            self.read(offset, dst)?;
            // Any u16 bit pattern is initialized bytes.
            crc.update(unsafe {
                std::slice::from_raw_parts(dst.as_ptr().cast::<u8>(), size_of_val(dst))
            });
            offset += size_of_val(dst) as u64;
        }
        Ok(crc.finalize())
    }

    /// Absolute append offset; releasing RAM blocks does not rebase it.
    #[cfg(feature = "serve")]
    pub(crate) fn retained_ram_bytes(&self) -> usize {
        match &self.medium {
            Medium::Ram { blocks, .. } => {
                blocks.len().saturating_sub(1) * RAM_BLOCK_WORDS * size_of::<u16>()
                    + blocks
                        .back()
                        .map_or(0, |block| block.len() * size_of::<u16>())
            }
            _ => 0,
        }
    }

    pub fn len_bytes(&self) -> u64 {
        self.len_bytes
    }

    /// Return the starting byte offset. On failure, no new bytes become readable.
    pub fn append(&mut self, words: &[u16]) -> io::Result<u64> {
        let start = self.len_bytes;
        let end = checked_end(start, words.len())?;
        let origin = match &self.medium {
            Medium::Ram { first, .. } => *first as u64 * RAM_BLOCK_WORDS as u64 * WORD_BYTES,
            Medium::Disk { .. } => 0,
        };
        if end - origin > self.max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::StorageFull,
                "page backing limit exceeded",
            ));
        }
        if words.is_empty() {
            return Ok(start);
        }
        match &mut self.medium {
            Medium::Ram { first, blocks } => {
                let a = word_index(start)?;
                let b = word_index(end)?;
                let old_count = blocks.len();
                let needed = b.div_ceil(RAM_BLOCK_WORDS) - *first;
                blocks.try_reserve(needed - old_count).map_err(allocation)?;
                let cap = self.max_bytes / WORD_BYTES;
                for i in old_count..needed {
                    let base = i as u64 * RAM_BLOCK_WORDS as u64;
                    let n = (cap - base).min(RAM_BLOCK_WORDS as u64) as usize;
                    let mut block = Vec::new();
                    if let Err(err) = block.try_reserve_exact(n) {
                        blocks.truncate(old_count);
                        return Err(allocation(err));
                    }
                    block.resize(n, 0);
                    blocks.push_back(block);
                }
                let mut offset = a;
                let mut src = words;
                while !src.is_empty() {
                    let block = &mut blocks[offset / RAM_BLOCK_WORDS - *first];
                    let within = offset % RAM_BLOCK_WORDS;
                    let count = src.len().min(block.len() - within);
                    block[within..within + count].copy_from_slice(&src[..count]);
                    offset += count;
                    src = &src[count..];
                }
            }
            Medium::Disk { file, base } => {
                // Any u16 bit pattern is valid and all its bytes are initialized.
                let bytes = unsafe {
                    std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), size_of_val(words))
                };
                file.write_all_at(bytes, start + *base)?;
                if let Some(crc) = &mut self.crc {
                    crc.update(bytes);
                }
            }
        }
        self.len_bytes = end;
        Ok(start)
    }

    /// Fill the caller's buffer with committed words, possibly across tile boundaries.
    /// On an I/O error the contents of `dst` are unspecified.
    pub fn read(&self, byte_offset: u64, dst: &mut [u16]) -> io::Result<()> {
        let end = checked_end(byte_offset, dst.len())?;
        if end > self.len_bytes {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "read past committed page backing",
            ));
        }
        if dst.is_empty() {
            return Ok(());
        }
        match &self.medium {
            Medium::Ram { first, blocks } => {
                let mut offset = word_index(byte_offset)?;
                if offset / RAM_BLOCK_WORDS < *first {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "read before retained RAM backing",
                    ));
                }
                let mut remaining = dst;
                while !remaining.is_empty() {
                    let block = &blocks[offset / RAM_BLOCK_WORDS - *first];
                    let within = offset % RAM_BLOCK_WORDS;
                    let count = remaining.len().min(block.len() - within);
                    let (out, rest) = remaining.split_at_mut(count);
                    out.copy_from_slice(&block[within..within + count]);
                    offset += count;
                    remaining = rest;
                }
                Ok(())
            }
            Medium::Disk { file, base } => {
                // A byte overwrite cannot make a u16 invalid.
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), size_of_val(dst))
                };
                file.read_exact_at(bytes, byte_offset + *base)
            }
        }
    }

    /// Drop a trailing range after its replacement has been committed elsewhere.
    pub fn truncate(&mut self, offset: u64) -> io::Result<()> {
        let words = word_index(checked_end(offset, 0)?)?;
        if offset > self.len_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "truncate past committed backing",
            ));
        }
        match &mut self.medium {
            Medium::Ram { first, blocks } => {
                if words < *first * RAM_BLOCK_WORDS {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "truncate before retained RAM backing",
                    ));
                }
                blocks.truncate(words.div_ceil(RAM_BLOCK_WORDS) - *first);
            }
            Medium::Disk { file, base } => {
                if self.crc.is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "a checksummed backing only appends",
                    ));
                }
                file.set_len(offset + *base)?
            }
        }
        self.len_bytes = offset;
        Ok(())
    }

    #[cfg(feature = "iq3")]
    pub(super) fn discard_ram_prefix(&mut self, end: u64) {
        let words = usize::try_from(end / WORD_BYTES).unwrap();
        assert!(
            end <= self.len_bytes
                && end.is_multiple_of(WORD_BYTES)
                && words.is_multiple_of(RAM_BLOCK_WORDS)
        );
        let Medium::Ram { first, blocks } = &mut self.medium else {
            unreachable!()
        };
        let remove = words / RAM_BLOCK_WORDS - *first;
        blocks.drain(..remove);
        *first += remove;
    }

    #[cfg(test)]
    pub fn reset(&mut self) -> io::Result<()> {
        self.truncate(0)
    }
}

fn checked_end(offset: u64, words: usize) -> io::Result<u64> {
    if !offset.is_multiple_of(WORD_BYTES) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "unaligned FP16 offset",
        ));
    }
    u64::try_from(words)
        .ok()
        .and_then(|words| words.checked_mul(WORD_BYTES))
        .and_then(|bytes| offset.checked_add(bytes))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "page backing offset overflow"))
}

fn word_index(byte_offset: u64) -> io::Result<usize> {
    usize::try_from(byte_offset / WORD_BYTES).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "RAM page offset exceeds address space",
        )
    })
}

fn allocation(err: std::collections::TryReserveError) -> io::Error {
    io::Error::new(io::ErrorKind::OutOfMemory, err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::MetadataExt;

    const BOUNDARY: usize = RAM_BLOCK_WORDS;

    fn exact_tiles(mut backing: PageBacking) {
        // Include signed zero, infinities and a signalling-NaN payload. No f16 conversion.
        let left: Vec<u16> = (0..BOUNDARY - 2)
            .map(|i| (i as u16).wrapping_mul(271))
            .collect();
        let right = [0x0000, 0x8000, 0x7c00, 0xfc00, 0x7d01, 0xffff];
        assert_eq!(backing.append(&[]).unwrap(), 0);
        assert_eq!(backing.append(&left).unwrap(), 0);
        let edge = ((BOUNDARY - 2) * 2) as u64;
        assert_eq!(backing.append(&right).unwrap(), edge);
        let end = ((BOUNDARY + 4) * 2) as u64;
        assert_eq!(backing.len_bytes(), end);
        assert_eq!(backing.append(&[]).unwrap(), end);

        let mut tail = [0; 8];
        backing.read(edge - 4, &mut tail).unwrap();
        assert_eq!(tail[..2], left[left.len() - 2..]);
        assert_eq!(tail[2..], right);
        assert_eq!(
            backing.append(&[12]).unwrap_err().kind(),
            io::ErrorKind::StorageFull
        );
        assert_eq!(backing.len_bytes(), end);
        assert_eq!(
            backing.read(end, &mut [0]).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
        assert_eq!(
            backing.read(1, &mut [0]).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            backing.read(u64::MAX - 1, &mut [0]).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        backing.read(end, &mut []).unwrap();

        backing.reset().unwrap();
        assert_eq!(backing.len_bytes(), 0);
        assert_eq!(
            backing.read(edge, &mut [0]).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
        assert_eq!(backing.append(&[0x3c00]).unwrap(), 0);
        let mut one = [0];
        backing.read(0, &mut one).unwrap();
        assert_eq!(one, [0x3c00]);
    }

    #[cfg(feature = "iq3")]
    #[test]
    fn ram_discards_sealed_prefix_without_rebasing_or_retaining_blocks() {
        let bytes = (RAM_BLOCK_WORDS * 2) as u64;
        let mut backing = PageBacking::ram(2 * bytes);
        let block = vec![0xffff; RAM_BLOCK_WORDS];
        backing.append(&block).unwrap();
        backing.append(&vec![0x8123; RAM_BLOCK_WORDS]).unwrap();
        assert_eq!(
            backing.append(&[0]).unwrap_err().kind(),
            io::ErrorKind::StorageFull
        );
        backing.discard_ram_prefix(bytes);
        let Medium::Ram { first, blocks } = &backing.medium else {
            unreachable!()
        };
        assert_eq!((*first, blocks.len()), (1, 1));
        assert_eq!(backing.len_bytes(), 2 * bytes);
        assert!(backing.read(bytes - 2, &mut [0]).is_err());
        let mut suffix = [0];
        backing.read(bytes, &mut suffix).unwrap();
        assert_eq!(suffix, [0x8123]);
        assert_eq!(backing.append(&block).unwrap(), 2 * bytes);
        assert_eq!(backing.len_bytes(), 3 * bytes);
        assert_eq!(
            backing.append(&[0]).unwrap_err().kind(),
            io::ErrorKind::StorageFull
        );
        backing.discard_ram_prefix(3 * bytes);
        assert_eq!(backing.append(&[0x7d01]).unwrap(), 3 * bytes);
        backing.read(3 * bytes, &mut suffix).unwrap();
        assert_eq!(suffix, [0x7d01]);
        backing.truncate(3 * bytes).unwrap();
        assert!(backing.truncate(0).is_err());
    }

    #[test]
    fn ram_crosses_blocks_and_resets_without_padding_or_stale_reads() {
        exact_tiles(PageBacking::ram(((BOUNDARY + 4) * 2 + 1) as u64));
    }

    #[test]
    fn disk_crosses_tiles_and_resets_without_padding_or_stale_reads() {
        exact_tiles(
            PageBacking::temporary(&std::env::temp_dir(), ((BOUNDARY + 4) * 2 + 1) as u64).unwrap(),
        );
    }

    #[test]
    fn disk_real_sparse_append_above_u32_range_and_anonymous_lifetime() {
        let high = (1u64 << 34) + 0x1234;
        let mut backing = PageBacking::temporary(&std::env::temp_dir(), high + 8).unwrap();
        let proc_fd = {
            let Medium::Disk { file, .. } = &backing.medium else {
                unreachable!()
            };
            assert_eq!(file.metadata().unwrap().nlink(), 0);
            assert_eq!(file.metadata().unwrap().mode() & 0o777, 0o600);
            // Seed a sparse committed prefix only in this test. The public API never seeks
            // forward or publishes holes. The append/read below use the real public path.
            file.set_len(high).unwrap();
            format!("/proc/self/fd/{}", file.as_raw_fd())
        };
        backing.len_bytes = high;
        assert_eq!(
            backing.append(&[0x1357, 0xabcd, 0x8000, 0xffff]).unwrap(),
            high
        );
        let mut words = [0; 4];
        backing.read(high, &mut words).unwrap();
        assert_eq!(words, [0x1357, 0xabcd, 0x8000, 0xffff]);
        let actual = std::fs::metadata(&proc_fd).unwrap();
        assert_eq!(actual.len(), high + 8);
        assert!(
            actual.blocks() * 512 < 1024 * 1024,
            "high seek allocated the prefix"
        );
        backing.reset().unwrap();
        assert_eq!(std::fs::metadata(&proc_fd).unwrap().len(), 0);
        // Avoid asserting that a numeric fd is still unoccupied after close: another
        // concurrent test may reuse it. The inode had no directory link to leave behind.
        drop(backing);
    }
}
