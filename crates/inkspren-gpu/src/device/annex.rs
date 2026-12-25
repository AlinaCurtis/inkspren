//! The expert annex (2026-12-24, docs/engine/EXPERT_ANNEX.md): while one request decodes, VRAM
//! that is free for now holds more slots of the decode expert cache (`experts::spill`), so fewer
//! experts come over PCIe.
//!
//! The annex must not change any other decision, or the output could change with it:
//! - `physical_headroom` counts it as free, so KV placement and prefill widths are planned as if
//!   it weren't there;
//! - `Engine::renew_annex` sizes it to leave room for everything decode allocates until a
//!   given row, and renews it there, or earlier if another program takes the room;
//! - whatever else allocates (prefill, a restore, a second request) releases it first.
use super::*;

impl Device {
    fn annex_owner(&mut self) -> Option<&mut crate::expert_spill::Spill> {
        match &mut self.weights {
            #[cfg(feature = "iq3")]
            WeightStorage::Iq3 { spill: Some(spill), .. } => Some(spill),
            _ => None,
        }
    }

    pub(crate) fn annex_bytes(&self) -> usize {
        match &self.weights {
            #[cfg(feature = "iq3")]
            WeightStorage::Iq3 { spill: Some(spill), .. } => spill.annex_bytes(),
            _ => 0,
        }
    }

    /// Installs an annex of at most `spare` bytes for decode from row `pos`.
    pub(crate) fn install_annex(&mut self, spare: usize, pos: usize) -> Result<()> {
        let started = std::time::Instant::now();
        let stream = Arc::clone(&self.stream);
        let Some(spill) = self.annex_owner() else {
            return Ok(());
        };
        let slots = spill.install_annex(&stream, spare)?;
        eprintln!(
            "[experts] event=annex pos={pos} slots={slots} mib={} spare_mib={} elapsed_ms={:.1}",
            self.annex_bytes() >> 20,
            spare >> 20,
            started.elapsed().as_secs_f64() * 1000.
        );
        Ok(())
    }

    /// Gives the annex's VRAM back, after the kernels and copies that use it.
    pub(crate) fn release_annex(&mut self) -> Result<()> {
        let stream = Arc::clone(&self.stream);
        self.annex_owner().map_or(Ok(()), |spill| spill.release_annex(&stream))
    }
}
