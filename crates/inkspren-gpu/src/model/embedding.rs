use crate::{
    cache::DedicatedBuffer,
    model::{RuntimeModel, EMBED_SET},
    Result,
};
use crate::driver::{Buffer, HostBuffer, HostPrefix, Stream};
use std::sync::Arc;

enum Tile {
    Ordinary(Buffer<u8>),
    Dedicated(DedicatedBuffer<u8>),
}

pub(crate) struct EmbeddingStage {
    scalar: HostBuffer<u8>,
    batch: HostBuffer<u8>,
    tile: Tile,
}

impl EmbeddingStage {
    pub(crate) fn new(stream: &Arc<Stream>, batch_bytes: usize, row_bytes: usize) -> Result<Self> {
        Self::with_tile(stream, batch_bytes, row_bytes, || {
            Ok(Tile::Ordinary(stream.alloc_zeros(batch_bytes)?))
        })
    }

    pub(crate) fn dedicated(
        stream: &Arc<Stream>,
        batch_bytes: usize,
        row_bytes: usize,
        tile: DedicatedBuffer<u8>,
    ) -> Result<Self> {
        Self::with_tile(stream, batch_bytes, row_bytes, || Ok(Tile::Dedicated(tile)))
    }

    fn with_tile(
        stream: &Arc<Stream>,
        batch_bytes: usize,
        row_bytes: usize,
        tile: impl FnOnce() -> Result<Tile>,
    ) -> Result<Self> {
        let pinned = |bytes| -> Result<_> {
            let mut buffer =
                unsafe { crate::driver::alloc_pinned::<u8>(stream.context(), bytes)? };
            // A short chunk fills only the prefix of its pinned allocation.
            unsafe { buffer.as_mut_ptr()?.write_bytes(0, bytes) };
            Ok(buffer)
        };
        Ok(Self {
            scalar: pinned(row_bytes.next_multiple_of(4)
                + if cfg!(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")) { 32 } else { 0 })?,
            batch: pinned(batch_bytes)?,
            tile: tile()?,
        })
    }

    pub(crate) fn tile(&self) -> &Buffer<u8> {
        match &self.tile {
            Tile::Ordinary(tile) => tile,
            Tile::Dedicated(tile) => tile.buffer(),
        }
    }

    pub(crate) fn retire(self) -> Result<()> {
        if let Tile::Dedicated(tile) = self.tile {
            tile.retire()?;
        }
        Ok(())
    }

    pub(crate) fn upload(
        &mut self,
        stream: &Arc<Stream>,
        model: &RuntimeModel,
        ids: &[u32],
    ) -> Result<()> {
        self.upload_inner(stream, model, ids, &[]).map(|_| ())
    }

    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    pub(crate) fn upload_step(
        &mut self,
        stream: &Arc<Stream>,
        model: &RuntimeModel,
        token: u32,
        meta: [u32; 8],
    ) -> Result<[u32; 2]> {
        use crate::driver::DevicePtr;
        let offset = self.upload_inner(stream, model, &[token], &meta)? as u64;
        let address = crate::driver::address(self.tile().device_ptr(stream).0) + offset;
        Ok([address as u32, (address >> 32) as u32])
    }

    fn upload_inner(
        &mut self,
        stream: &Arc<Stream>,
        model: &RuntimeModel,
        ids: &[u32],
        meta: &[u32],
    ) -> Result<usize> {
        let stride = model.tok_embd.row_bytes as usize;
        let table = model.weights[EMBED_SET].packed_span(
            &model.g,
            model.tok_embd.off as usize,
            model.tok_embd.rows as usize * stride,
        );
        let host = if ids.len() == 1 {
            &mut self.scalar
        } else {
            &mut self.batch
        };
        let host_bytes = host.as_mut_slice()?;
        gather(table, stride, ids, host_bytes);
        let bytes = ids.len() * stride;
        let meta_offset = bytes.next_multiple_of(4);
        let upload_bytes = if meta.is_empty() {
            bytes
        } else {
            assert_eq!(ids.len(), 1);
            let end = meta_offset + std::mem::size_of_val(meta);
            for (slot, word) in host_bytes[meta_offset..end].chunks_exact_mut(4).zip(meta) {
                slot.copy_from_slice(&word.to_le_bytes());
            }
            end
        };
        let tile = match &mut self.tile {
            Tile::Ordinary(tile) => tile,
            Tile::Dedicated(tile) => tile.buffer_mut(),
        };
        // Only the gathered rows travel; no kernel reads the tile past this chunk.
        stream.memcpy_htod(&HostPrefix(host, upload_bytes), tile)?;
        Ok(meta_offset)
    }
}

fn gather(table: &[u8], stride: usize, ids: &[u32], dst: &mut [u8]) {
    for (&id, row) in ids
        .iter()
        .zip(dst[..ids.len() * stride].chunks_exact_mut(stride))
    {
        let first = id as usize * stride;
        row.copy_from_slice(&table[first..first + stride]);
    }
}

#[cfg(test)]
mod tests {
    use super::gather;

    #[test]
    fn gathers_first_last_and_repeated_packed_rows_without_touching_tail() {
        let table = [0, 128, 255, 1, 129, 254, 2, 130, 253];
        let mut tile = [7; 12];
        gather(&table, 3, &[2, 0, 2], &mut tile);
        assert_eq!(tile, [2, 130, 253, 0, 128, 255, 2, 130, 253, 7, 7, 7]);
        gather(&table, 3, &[1], &mut tile[..3]);
        assert_eq!(&tile[..6], &[1, 129, 254, 0, 128, 255]);
    }
}
