use std::num::NonZeroUsize;

// Dense attention addresses each of the two allocations in u32 elements, not bytes.
const MAX_DENSE_ELEMENTS: usize = u32::MAX as usize;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct KvShape {
    pub heads: usize,
    pub head_width: usize,
    pub dtype_bytes: usize,
    pub window_visits: usize,
    pub full_visits: usize,
    pub window_rows: usize,
}

/// Live free space sampled after existing weights, KV and workspaces were allocated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Headroom {
    pub hip_free: usize,
    pub pci_free: usize,
    pub reserve_bytes: usize,
}

impl Headroom {
    pub(crate) fn with_reclaim(self, bytes: usize) -> Self {
        Self {
            hip_free: self.hip_free.saturating_add(bytes),
            pci_free: self.pci_free.saturating_add(bytes),
            ..self
        }
    }

    /// Counts `bytes` that are free as used.
    pub(crate) fn without(self, bytes: usize) -> Self {
        Self {
            hip_free: self.hip_free.saturating_sub(bytes),
            pci_free: self.pci_free.saturating_sub(bytes),
            ..self
        }
    }

    pub(crate) fn available(self) -> usize {
        self.hip_free
            .min(self.pci_free)
            .saturating_sub(self.reserve_bytes)
    }

    pub(super) fn gpu_pages(self, page_bytes: NonZeroUsize, requested_pages: usize) -> usize {
        requested_pages.min(self.available() / page_bytes.get())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DensePlan {
    Keep,
    Resize {
        capacities: [usize; 2],
        additional_bytes: usize,
    },
    Spill(DenseLimit),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DenseLimit {
    Addressing,
    Memory,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, facet::Facet)]
#[repr(u8)]
#[facet(derive(Error))]
pub enum PlacementError {
    /// invalid KV placement geometry
    InvalidGeometry,
    /// invalid dense KV growth bounds
    InvalidGrowth,
    /// KV placement arithmetic overflow
    Overflow,
}

impl KvShape {
    fn elements_per_row(self) -> Result<[usize; 2], PlacementError> {
        if self.heads == 0
            || self.head_width == 0
            || self.dtype_bytes == 0
            || (self.window_visits > 0 && self.window_rows == 0)
        {
            return Err(PlacementError::InvalidGeometry);
        }
        let plane_pair = self
            .heads
            .checked_mul(self.head_width)
            .and_then(|values| values.checked_mul(2))
            .ok_or(PlacementError::Overflow)?;
        Ok([
            plane_pair
                .checked_mul(self.window_visits)
                .ok_or(PlacementError::Overflow)?,
            plane_pair
                .checked_mul(self.full_visits)
                .ok_or(PlacementError::Overflow)?,
        ])
    }

    fn target(self, current: [usize; 2], elements: [usize; 2], rows: usize) -> [usize; 2] {
        let min_rows = [rows.min(self.window_rows), rows];
        std::array::from_fn(|kind| {
            if elements[kind] == 0 {
                current[kind]
            } else {
                current[kind].max(min_rows[kind])
            }
        })
    }

    /// Try the amortized growth size, then only the rows this request needs.
    /// On spill the caller keeps the old dense storage and commits the transition.
    pub(super) fn plan_dense(
        self,
        current: [usize; 2],
        required: usize,
        preferred: usize,
        headroom: Headroom,
    ) -> Result<DensePlan, PlacementError> {
        let elements = self.elements_per_row()?;
        if (elements[0] > 0 && current[0] > self.window_rows)
            || preferred < required
            || !addressable(current, elements)
        {
            return Err(PlacementError::InvalidGrowth);
        }
        let required = self.target(current, elements, required);
        if required == current {
            return Ok(DensePlan::Keep);
        }
        if !addressable(required, elements) {
            return Ok(DensePlan::Spill(DenseLimit::Addressing));
        }
        let preferred = self.target(current, elements, preferred);
        let available = headroom.available();
        for capacities in [preferred, required] {
            if !addressable(capacities, elements) {
                continue;
            }
            // Old buffers are reflected in live free bytes. During resize all of
            // them stay alive, and only replacement buffers add to the peak.
            let mut additional_bytes = 0usize;
            for kind in 0..2 {
                if capacities[kind] != current[kind] {
                    let replacement = (capacities[kind] * elements[kind])
                        .checked_mul(self.dtype_bytes)
                        .ok_or(PlacementError::Overflow)?;
                    additional_bytes = additional_bytes
                        .checked_add(replacement)
                        .ok_or(PlacementError::Overflow)?;
                }
            }
            if additional_bytes <= available {
                return Ok(DensePlan::Resize {
                    capacities,
                    additional_bytes,
                });
            }
        }
        Ok(DensePlan::Spill(DenseLimit::Memory))
    }
}

fn addressable(rows: [usize; 2], elements: [usize; 2]) -> bool {
    rows.into_iter().zip(elements).all(|(rows, elements)| {
        u32::try_from(rows).is_ok()
            && rows
                .checked_mul(elements)
                .is_some_and(|n| n <= MAX_DENSE_ELEMENTS)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: usize = 1 << 30;
    // Both archived Inkling2 formats have 40 SWA and eight full-attention visits.
    const INKLING: KvShape = KvShape {
        heads: 8,
        head_width: 128,
        dtype_bytes: size_of::<u16>(),
        window_visits: 40,
        full_visits: 8,
        window_rows: 1024,
    };
    const FULL_ROW: usize = 32_768;
    const SWA_ROW: usize = 163_840;
    const PAGE_B: NonZeroUsize = NonZeroUsize::new(4_194_304).unwrap();

    fn free(bytes: usize) -> Headroom {
        Headroom {
            hip_free: bytes,
            pci_free: bytes,
            reserve_bytes: 0,
        }
    }

    #[test]
    fn reserve_subtracts_once_and_the_stricter_live_reading_wins() {
        for (hip_free, pci_free) in [(9 * GIB, 5 * GIB), (5 * GIB, 9 * GIB)] {
            let live = Headroom {
                hip_free,
                pci_free,
                reserve_bytes: 2 * GIB,
            };
            assert_eq!(live.available(), 3 * GIB);
            assert_eq!(live.gpu_pages(PAGE_B, usize::MAX), 768);
            assert_eq!(live.gpu_pages(PAGE_B, 2), 2);
        }
        let exhausted = Headroom {
            hip_free: GIB,
            pci_free: 8 * GIB,
            reserve_bytes: 2 * GIB,
        };
        assert_eq!(exhausted.gpu_pages(PAGE_B, 1), 0);
    }

    #[test]
    fn peak_charges_the_replacement_instead_of_delta_or_existing_buffers(
    ) -> Result<(), PlacementError> {
        let current = [1024, 64_000];
        let required = 65_536;
        let preferred = 69_632;
        let exact_growth = DensePlan::Resize {
            capacities: [1024, required],
            additional_bytes: required * FULL_ROW,
        };
        assert_eq!(
            INKLING.plan_dense(current, required, preferred, free(required * FULL_ROW))?,
            exact_growth
        );
        assert_eq!(
            INKLING.plan_dense(current, required, preferred, free(required * FULL_ROW - 1))?,
            DensePlan::Spill(DenseLimit::Memory)
        );
        assert_eq!(
            INKLING.plan_dense(current, required, preferred, free(preferred * FULL_ROW))?,
            DensePlan::Resize {
                capacities: [1024, preferred],
                additional_bytes: preferred * FULL_ROW,
            }
        );
        assert_eq!(
            INKLING.plan_dense(current, 64_000, preferred, free(0))?,
            DensePlan::Keep
        );
        let sum = (SWA_ROW + FULL_ROW) * 65;
        assert_eq!(
            INKLING.plan_dense([64, 64], 65, 128, free(sum))?,
            DensePlan::Resize {
                capacities: [65, 65],
                additional_bytes: sum
            }
        );
        Ok(())
    }

    #[test]
    fn known_first_turn_can_fit_before_a_later_replacement_would_spill(
    ) -> Result<(), PlacementError> {
        let required = 10_684;
        let preferred = 11_392;
        let landed_first_file = [1_024, 5_696];
        let early_bytes = preferred * FULL_ROW + 1_024 * SWA_ROW;
        let headroom_after_first =
            early_bytes - landed_first_file[0] * SWA_ROW - landed_first_file[1] * FULL_ROW;
        assert!(matches!(
            INKLING.plan_dense([64, 64], required, preferred, free(early_bytes))?,
            DensePlan::Resize {
                capacities: [1_024, 11_392],
                ..
            }
        ));
        assert_eq!(
            INKLING.plan_dense(
                landed_first_file,
                required,
                preferred,
                free(headroom_after_first)
            )?,
            DensePlan::Spill(DenseLimit::Memory)
        );
        Ok(())
    }

    #[test]
    fn a_large_card_can_page_without_using_host_memory() -> Result<(), PlacementError> {
        let live = free(32 * GIB);
        let limit = u32::MAX as usize / (FULL_ROW / size_of::<u16>());
        let current = [1024, 131_072];
        assert_eq!(
            INKLING.plan_dense(current, limit, limit + 1, live)?,
            DensePlan::Resize {
                capacities: [1024, limit],
                additional_bytes: limit * FULL_ROW,
            }
        );
        assert_eq!(
            INKLING.plan_dense(current, limit + 1, limit + 1, live)?,
            DensePlan::Spill(DenseLimit::Addressing)
        );
        assert_eq!(
            live.gpu_pages(PAGE_B, INKLING.full_visits),
            INKLING.full_visits
        );
        let competing = free(PAGE_B.get() - 1);
        assert_eq!(competing.gpu_pages(PAGE_B, 1), 0);
        Ok(())
    }

    #[test]
    fn balance_counts_heads_width_visits_windows_and_dtype_not_model_labels(
    ) -> Result<(), PlacementError> {
        let model = KvShape {
            heads: 4,
            head_width: 64,
            dtype_bytes: 4,
            window_visits: 16,
            full_visits: 24,
            window_rows: 512,
        };
        let required = 1024;
        let expected = 2 * 4 * 64 * 4 * (16 * 512 + 24 * required);
        assert_eq!(
            model.plan_dense([128, 128], required, required, free(expected))?,
            DensePlan::Resize {
                capacities: [512, required],
                additional_bytes: expected,
            }
        );
        let local = KvShape {
            full_visits: 0,
            ..model
        };
        assert_eq!(
            local.plan_dense([512, 128], usize::MAX, usize::MAX, free(0))?,
            DensePlan::Keep
        );
        Ok(())
    }

    #[test]
    fn shared_weights_are_charged_once_and_two_histories_move_the_24_gib_crossover(
    ) -> Result<(), PlacementError> {
        // Representative archived placement costs, not card measurements for this test.
        const Q4: usize = 9_980_807_040 + 758_996_352;
        const IQ3: usize = 11_243_310_208;
        const WORKSPACE: usize = 768 << 20;
        const COMPETITOR: usize = 3 * GIB;
        const RESERVE: usize = 2 * GIB;
        let current = [1024, 64_000];
        let first_device_kv = current[0] * SWA_ROW + current[1] * FULL_ROW;
        for (bank, limits_24) in [
            (Q4, [201_143, 180_023, 132_023]),
            (IQ3, [185_777, 164_657, 116_657]),
        ] {
            for card in [24, 32, 48] {
                let second_device_kv = [0, 1024 * SWA_ROW + 16_000 * FULL_ROW, first_device_kv];
                for (second, limit_24) in second_device_kv.into_iter().zip(limits_24) {
                    let hip_free = card * GIB - bank - WORKSPACE - first_device_kv - second;
                    // PCI includes the competitor. A parked history only becomes zero
                    // device bytes after its actual allocations are released.
                    let live = Headroom {
                        hip_free,
                        pci_free: hip_free - COMPETITOR,
                        reserve_bytes: RESERVE,
                    };
                    let (limit, reason) = if card == 24 {
                        (limit_24, DenseLimit::Memory)
                    } else {
                        (262_143, DenseLimit::Addressing)
                    };
                    assert_eq!(
                        INKLING.plan_dense(current, limit, limit, live)?,
                        DensePlan::Resize {
                            capacities: [1024, limit],
                            additional_bytes: limit * FULL_ROW,
                        }
                    );
                    assert_eq!(
                        INKLING.plan_dense(current, limit + 1, limit + 1, live)?,
                        DensePlan::Spill(reason)
                    );
                    // The failed dense replacement leaves the old KV and still-free live
                    // bytes available, so small independent pages need not use RAM.
                    assert_eq!(
                        live.gpu_pages(PAGE_B, INKLING.full_visits),
                        INKLING.full_visits
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn invalid_current_geometry_and_overflow_are_not_memory_pressure() {
        let huge = free(usize::MAX);
        assert_eq!(
            INKLING.plan_dense([2_048, 0], 1, 1, huge),
            Err(PlacementError::InvalidGrowth)
        );
        assert_eq!(
            INKLING.plan_dense([1, 1], 2, 1, huge),
            Err(PlacementError::InvalidGrowth)
        );
        assert_eq!(
            INKLING.plan_dense([1024, usize::MAX], 1, 1, huge),
            Err(PlacementError::InvalidGrowth)
        );
        assert_eq!(
            KvShape {
                heads: 0,
                ..INKLING
            }
            .plan_dense([0, 0], 1, 1, huge),
            Err(PlacementError::InvalidGeometry)
        );
        assert_eq!(
            KvShape {
                head_width: usize::MAX,
                ..INKLING
            }
            .plan_dense([0, 0], 1, 1, huge),
            Err(PlacementError::Overflow)
        );
        assert_eq!(
            KvShape {
                dtype_bytes: usize::MAX,
                ..INKLING
            }
            .plan_dense([0, 0], 1, 1, huge),
            Err(PlacementError::Overflow)
        );
    }
}
