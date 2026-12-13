use super::*;
use crate::model::abi::{ArgPack, AttnArgs};
use crate::driver::{self, DevicePtr, LaunchConfig, PushKernelArg};
use crate::model::kernel::KernelId;

const VISIT: u32 = 11;
const FAR: usize = 35;
const TOP: usize = 24;
const POS: usize = (FAR + 8) * PAGE_ROWS - 1;
const ROWS: usize = 3;
const PAGES: usize = (POS + ROWS).div_ceil(PAGE_ROWS);
const PLANE: usize = PAGE_ROWS * NKV;
const CODE_BYTES: usize = 2 * PLANE * HD / 2;
const PAGE_BYTES: usize = CODE_BYTES + 4 * PLANE;
const Q: usize = 0;
const K: usize = Q + NH * HD;
const V: usize = K + NKV * HD;
const R: usize = V + NKV * HD;
const SINK: usize = R + 16 * NH;
const GATE: usize = SINK + NH;
const OUT: usize = GATE + NH * HD;
const PART: usize = OUT + NH * HD;
const STRIDE: usize = PART + PARTIAL_WORDS;
const LAST_BIAS: f64 = 0.1875;

fn season(head: usize, dim: usize) -> f64 {
    let mut x = VISIT.wrapping_mul(2_654_435_761)
        ^ (head as u32).wrapping_mul(2_246_822_519)
        ^ (dim as u32).wrapping_mul(3_266_489_917);
    x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
    if (x ^ (x >> 13)) & 1 == 0 { 1. } else { -1. }
}

fn walsh(row: usize, col: usize) -> f64 {
    if (row & col).count_ones() % 2 == 0 {
        1.
    } else {
        -1.
    }
}

// The 35 far pages use a different strict permutation of amplitudes for every
// KV head. Equal adjacent rows and a single WHT coefficient make the expected
// WHT2 ranking analytic (without invoking the selector or sorting device scores).
fn amplitude(page: usize, head: usize) -> i64 {
    if page < 2 {
        (page + 1) as i64
    } else {
        (3 + ((page - 2) * [1, 2, 4, 5, 7, 8, 10, 13][head] + 3 * head) % (FAR - 2)) as i64
    }
}

fn components(page: usize, row: usize, head: usize, value: bool) -> [(usize, f64); 3] {
    if value {
        let a = ((page * 3 + row + head * 2) % 19) as f64 - 9.;
        let b = ((page + 2 * row + head) % 11) as f64 - 4.875;
        [(3, a), (61, b), (101, 1.125)]
    } else {
        [(head + 1, amplitude(page, head) as f64), (0, 0.), (0, 0.)]
    }
}

fn sample(page: usize, row: usize, head: usize, dim: usize, value: bool) -> f32 {
    let x: f64 = components(page, row, head, value)
        .into_iter()
        .map(|(i, x)| x * walsh(i, dim))
        .sum();
    (season(head, dim) * x / 256.) as f32
}

fn scalar_wht(values: &[f64; HD]) -> [f64; HD] {
    std::array::from_fn(|i| {
        (0..HD).map(|j| walsh(i, j) * values[j]).sum::<f64>() / (HD as f64).sqrt()
    })
}

fn pack_vector(values: &[f64; HD]) -> ([u8; HD / 2], u16) {
    let peak = values.iter().map(|v| (*v as f32).abs()).fold(0.0, f32::max);
    let scale = (peak / 7.).max(1e-7);
    let nibble = |x: f64| (((x as f32) / scale).round_ties_even().clamp(-7., 7.) + 8.) as u8;
    let code = std::array::from_fn(|i| nibble(values[2 * i]) | nibble(values[2 * i + 1]) << 4);
    // Fixture scales are positive, finite and normal in binary16.
    let exp = ((scale.to_bits() >> 23) & 255) as i32 - 127;
    assert!((-14..=15).contains(&exp));
    let sig = (f64::from(scale) * 2f64.powi(10 - exp)).round_ties_even() as u16;
    (code, ((exp + 14) as u16) * 1024 + sig)
}

fn packed_ref(page: usize, valid: usize) -> Vec<u8> {
    let mut out = vec![0; PAGE_BYTES];
    for value in [false, true] {
        for head in 0..NKV {
            for row in 0..valid {
                // Orthogonal Walsh columns isolate the three nonzero coefficients.
                let mut rotated = [0.; HD];
                for (i, x) in components(page, row, head, value) {
                    rotated[i] += x * (HD as f64).sqrt() / 256.;
                }
                let (code, scale) = pack_vector(&rotated);
                let i = (usize::from(value) * NKV + head) * PAGE_ROWS + row;
                let n = i * HD / 2;
                out[n..n + HD / 2].copy_from_slice(&code);
                out[CODE_BYTES + 2 * i..CODE_BYTES + 2 * i + 2]
                    .copy_from_slice(&scale.to_le_bytes());
            }
        }
    }
    out
}

fn decode(code: &[u8], scale: u16, dim: usize) -> f64 {
    let q = (code[dim / 2] >> ((dim % 2) * 4)) & 15;
    let sc = if scale == 0 {
        0.
    } else {
        (1. + f64::from(scale & 1023) / 1024.) * 2f64.powi(i32::from(scale >> 10) - 15)
    };
    (f64::from(q) - 8.) * sc
}

fn vector(page: &[u8], row: usize, head: usize, value: bool) -> [f64; HD] {
    let i = (usize::from(value) * NKV + head) * PAGE_ROWS + row;
    let scale_at = CODE_BYTES + 2 * i;
    let scale = u16::from_le_bytes(page[scale_at..scale_at + 2].try_into().unwrap());
    let code = &page[i * HD / 2..][..HD / 2];
    std::array::from_fn(|d| decode(code, scale, d))
}

fn centroid(page: &[u8], head: usize) -> [f64; HD] {
    let mut sum = [0.; HD];
    for i in 0..PAGE_ROWS {
        for (s, v) in sum.iter_mut().zip(vector(page, i, head, true)) {
            *s += v;
        }
    }
    let (code, scale) = pack_vector(&sum.map(|x| x / PAGE_ROWS as f64));
    std::array::from_fn(|d| decode(&code, scale, d))
}

fn selected(head: usize, negative: bool, page: usize) -> bool {
    let amp = amplitude(page, head) as usize;
    if negative {
        amp <= TOP
    } else {
        amp > FAR - TOP
    }
}

fn input(pos: usize, rows: usize, negative: bool) -> Vec<f32> {
    let mut a = vec![0.; rows * STRIDE];
    for (i, row) in a.chunks_exact_mut(STRIDE).rev().enumerate() {
        let abs = pos + i;
        for h in 0..NH {
            let g = h / 3;
            row[SINK + h] = (h % 3) as f32 * 0.125;
            row[R + h * 16] = (1 + h % 3) as f32 * 0.25;
            for d in 0..HD {
                row[Q + h * HD + d] = (if negative { -1. } else { 1. }
                    * season(g, d)
                    * walsh(g + 1, d)
                    * (1 + h % 3) as f64
                    / 32.) as f32;
                row[GATE + h * HD + d] = (d as f32 % 5. - 2.) * 0.25;
            }
        }
        for g in 0..NKV {
            for d in 0..HD {
                row[K + g * HD + d] = sample(abs / PAGE_ROWS, abs % PAGE_ROWS, g, d, false);
                row[V + g * HD + d] = sample(abs / PAGE_ROWS, abs % PAGE_ROWS, g, d, true);
            }
        }
    }
    a
}

fn rel_bias(distance: usize) -> f64 {
    (distance % 5) as f64 / 64. - 0.03125
}

fn attention_ref(
    pages: &[Vec<u8>],
    pos: usize,
    far: usize,
    sparse: bool,
    negative: bool,
) -> Vec<f64> {
    let mut output = Vec::with_capacity(NH * HD);
    for h in 0..NH {
        let g = h / 3;
        let q = if negative { -1. } else { 1. } * (1 + h % 3) as f64 / 32.;
        let sink = (h % 3) as f64 * 0.125;
        let rel = (1 + h % 3) as f64 * 0.25;
        let mut total = 1.; // null-attention sink
        let mut vs = [0.; HD];
        for (page, packed) in pages.iter().enumerate().take(pos / PAGE_ROWS + 1) {
            let n = (pos + 1 - page * PAGE_ROWS).min(PAGE_ROWS);
            let background = sparse && page < far && !selected(g, negative, page);
            let key = vector(packed, 0, g, false)[g + 1];
            if background {
                // These fixture keys are row-constant, but the compressed centroid
                // still has its own FP16 scale and round-to-even quantization.
                let (code, sc) = pack_vector(&vector(packed, 0, g, false));
                let weight = (q * decode(&code, sc, g + 1) - sink).exp() * n as f64;
                total += weight;
                for (s, v) in vs.iter_mut().zip(centroid(packed, g)) {
                    *s += weight * v;
                }
            } else {
                for i in 0..n {
                    let distance = pos - page * PAGE_ROWS - i;
                    let relative = if distance < EXT {
                        rel * rel_bias(distance)
                    } else {
                        0.
                    };
                    let last = if distance == 0 { LAST_BIAS } else { 0. };
                    let weight = (q * key + relative + last - sink).exp();
                    total += weight;
                    for (s, v) in vs.iter_mut().zip(vector(packed, i, g, true)) {
                        *s += weight * v;
                    }
                }
            }
        }
        for (d, y) in scalar_wht(&vs).into_iter().enumerate() {
            let gate = (d % 5) as f64 * 0.25 - 0.5;
            output.push(y * season(g, d) / (total * (1. + (-gate).exp())));
        }
    }
    output
}

/// The tensor-core fold rounds its sums in another order and feeds P·V in FP16, so it is held
/// to a looser bound than the scalar fold's 2e-6.
/// The scalar fold's own tolerance (attention outputs here peak around 1e-3, so fp16
/// probabilities give ~1e-7).
const TENSOR_TOL: f64 = 2e-6;

/// Max abs error of a tensor-fold arena against the f64 reference, and max abs difference to
/// the scalar fold's arena, over every row's attention output.
fn tensor_errors(
    pages: &[Vec<u8>],
    rows: usize,
    far: usize,
    sparse: bool,
    negative: bool,
    tensor: &[f32],
    scalar: &[f32],
) -> (f64, f64) {
    let (mut ref_err, mut fold_diff, mut peak) = (0.0f64, 0.0f64, 0.0f64);
    for r in 0..rows {
        let expected = attention_ref(pages, POS + r, far, sparse, negative);
        peak = expected.iter().fold(peak, |m, &e| m.max(e.abs()));
        let at = (rows - 1 - r) * STRIDE + OUT;
        for i in 0..NH * HD {
            let (t, s) = (tensor[at + i], scalar[at + i]);
            assert!(t.is_finite(), "tensor fold row={r} coord={i}: {t}");
            ref_err = ref_err.max((f64::from(t) - expected[i]).abs());
            fold_diff = fold_diff.max((t - s).abs() as f64);
        }
    }
    eprintln!("  (reference outputs peak at {peak:.3e})");
    (ref_err, fold_diff)
}

fn args(pos: usize, rows: usize) -> WhtArgs {
    let attn = AttnArgs {
        pos: pos as u32,
        q_off: Q as u32,
        k_off: K as u32,
        v_off: V as u32,
        r_off: R as u32,
        sink_off: SINK as u32,
        gate_off: GATE as u32,
        out_off: OUT as u32,
        part_off: PART as u32,
        qclip_w: 0,
        relclip_w: (NH * HD * 4) as u32,
        relbias_w: (NH * (HD + 16) * 4) as u32,
        lastbias: LAST_BIAS as f32,
        ..AttnArgs::default()
    };
    WhtArgs {
        chunk: PagedArgs::new(
            attn,
            ((rows - 1) * STRIDE) as u32,
            STRIDE as u32,
            &vec![1.; rows],
        ),
        visit: VISIT,
        mode: Mode::Kv4,
        page_start: 0,
        valid_rows: 0,
        first_row: 0,
        row_count: 0,
        v2: 0,
        mu: [0, 0],
    }
}

#[test]
#[ignore = "requires an explicitly assigned ROCm or CUDA GPU; no model required"]
fn cuda_hip_kv4_oracle() -> Result<()> {
    let ctx = driver::new_context(driver::device_ordinal()?)?;
    driver::validate_device(&ctx)?;
    let stream = ctx.new_stream()?;
    let module = driver::load_module(
        &ctx,
        include_bytes!(concat!(env!("OUT_DIR"), "/wht_attention.module")),
    )?;
    let mut raw_params = vec![1.; NH * (HD + 16)];
    raw_params.extend((0..EXT).flat_map(|d| {
        let mut row = [0.; 16];
        row[0] = rel_bias(d) as f32;
        row
    }));
    let params = stream.clone_htod(&raw_params)?;
    let null = 0u64;
    let launch =
        |id: KernelId, packed: ArgPack, arena: &mut Buffer<f32>, grid, threads| -> Result<()> {
            let fun = module.load_function(id.name())?;
            let mut builder = stream.launch_builder(&fun);
            builder
                .arg(&null)
                .arg(&params)
                .arg(arena)
                .arg(&null)
                .arg(&null)
                .arg(&null)
                .arg(&packed);
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: grid,
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                })?
            };
            Ok(())
        };
    let mut page_buffers: Vec<Buffer<u16>> = (0..PAGES)
        .map(|_| stream.alloc_zeros(PAGE_BYTES / 2))
        .collect::<std::result::Result<_, _>>()?;
    let addresses: Vec<u64> = page_buffers
        .iter()
        .map(|pg| pg.device_ptr(&stream).0 as u64)
        .collect();
    let page_table = stream.clone_htod(&addresses)?;
    let summary: Buffer<u32> = stream.alloc_zeros(PAGES * SUMMARY_WORDS)?;
    let words = FAR.div_ceil(32);
    let select_buf: Buffer<u32> = stream.alloc_zeros(NKV * (FAR + words))?;
    let union_buf: Buffer<u32> = stream.alloc_zeros(NKV * words)?;
    let partial: Buffer<f32> = stream.alloc_zeros(B1_PARTIAL_WORDS)?;
    let summary_addr = address(summary.device_ptr(&stream).0 as usize);
    let select_addr = address(select_buf.device_ptr(&stream).0 as usize);
    let partial_addr = partial.device_ptr(&stream).0 as usize;
    let sparse = |base| SparseArgs {
        base,
        summary: summary_addr,
        work: select_addr,
        pins: [0, 0],
        counters: [0, 0],
        style: 1,
        far: FAR as u32,
        top: TOP as u32,
        words: words as u32,
        masks: [0, 0],
        km: [0, 0],
    };
    // Append across every page boundary, including a final 1+2 tail crossing.
    let mut pos = 0;
    while pos < POS + ROWS {
        let rows = if pos == POS {
            ROWS
        } else {
            (POS - pos).min(127)
        };
        let base = args(pos, rows);
        let mut arena = stream.clone_htod(&input(pos, rows, false))?;
        let start = pos / PAGE_ROWS;
        let view = page_table.slice(start..);
        let table = view.device_ptr(&stream).0 as usize;
        let fold = FoldArgs::new(
            base,
            Some(sparse(base)),
            table,
            0,
            start..(pos + rows).div_ceil(PAGE_ROWS),
            rows,
            true,
        );
        launch(
            KernelId::WhtAppendChunk,
            ArgPack::new(&[fold]),
            &mut arena,
            (rows as u32, NKV as u32, 1),
            128,
        )?;
        let sealed = (pos + rows) / PAGE_ROWS - start;
        if sealed > 0 {
            launch(
                KernelId::WhtSealChunk,
                ArgPack::new(&[fold]),
                &mut arena,
                (NKV as u32, sealed as u32, 1),
                128,
            )?;
        }
        pos += rows;
    }
    stream.synchronize()?;
    let mut pages = Vec::new();
    for (i, b) in page_buffers.iter().enumerate() {
        let valid = (POS + ROWS - i * PAGE_ROWS).min(PAGE_ROWS);
        let expected = packed_ref(i, valid);
        let data = stream.clone_dtoh(b)?;
        stream.synchronize()?;
        let bytes: Vec<_> = data.into_iter().flat_map(u16::to_le_bytes).collect();
        assert_eq!(bytes.len(), expected.len());
        if let Some(at) = bytes.iter().zip(&expected).position(|(a, b)| a != b) {
            panic!(
                "packed page {i}, byte {at}: got {:02x}, expected {:02x}",
                bytes[at], expected[at]
            );
        }
        pages.push(expected);
    }
    assert_eq!(far_pages(POS), FAR);
    let dir = tempfile::tempdir()?;
    let mut cold = cold::Cold::new(cold::Backing::new(
        PAGE_BYTES,
        PAGE_BYTES as u64,
        ((FAR - 1) * PAGE_BYTES) as u64,
        Some(dir.path().to_owned()),
    ));
    let places: Vec<_> = page_buffers
        .drain(..FAR)
        .map(|page| cold.spill(&stream, &page, |_| Ok(())))
        .collect::<Result<_>>()?;
    assert_eq!(
        cold.bytes(),
        [PAGE_BYTES as u64, ((FAR - 1) * PAGE_BYTES) as u64]
    );
    assert_eq!(cold.traffic.d2h, (FAR * PAGE_BYTES) as u64);
    let mut max_err = 0.0f64;
    for (is_sparse, rows, negative) in [(false, 1, false), (true, 1, false), (true, ROWS, true)] {
        let base = args(POS, rows);
        let selection = is_sparse.then(|| sparse(base));
        let mut arena = stream.clone_htod(&input(POS, rows, negative))?;
        launch(
            KernelId::WhtQuery,
            ArgPack::new(&[base]),
            &mut arena,
            (rows as u32, NKV as u32, 1),
            128,
        )?;
        let union = if let Some(s) = selection {
            launch(
                KernelId::WhtSelectScore,
                ArgPack::new(&[s]),
                &mut arena,
                (1, NKV as u32, FAR.div_ceil(SELECT_TILE_PAGES) as u32),
                256,
            )?;
            launch(
                KernelId::WhtSelectTopk,
                ArgPack::new(&[s]),
                &mut arena,
                (1, NKV as u32, 1),
                256,
            )?;
            let fetch = FetchArgs::new(s, union_buf.device_ptr(&stream).0 as usize, words);
            launch(
                KernelId::WhtFetchUnion,
                ArgPack::new(&[fetch]),
                &mut arena,
                (1, 1, 1),
                128,
            )?;
            let masks = stream.clone_dtoh(&select_buf)?;
            let heads = stream.clone_dtoh(&union_buf)?;
            stream.synchronize()?;
            let union: Vec<u32> =
                (0..words).map(|w| (0..NKV).fold(0, |bits, g| bits | heads[g * words + w])).collect();
            let mut expected_union = vec![0; words];
            let mut ids = Vec::new();
            for g in 0..NKV {
                let start = g * (FAR + words) + FAR;
                let actual = &masks[start..start + words];
                let mut expected = vec![0; words];
                let mut head_ids = Vec::new();
                for p in (0..FAR).filter(|&p| selected(g, negative, p)) {
                    expected[p / 32] |= 1 << (p % 32);
                    expected_union[p / 32] |= 1 << (p % 32);
                    head_ids.push(p);
                }
                assert_eq!(head_ids.len(), TOP);
                assert_eq!(actual, expected, "selector head {g}, rows {rows}");
                assert_eq!(&heads[g * words..][..words], &expected[..], "fetch union head {g}, rows {rows}");
                ids.push(head_ids);
            }
            assert_eq!(union, expected_union);
            eprintln!("KV4 rows={rows}, selected={ids:?}, union={union:08x?}");
            Some(union)
        } else {
            None
        };
        let end = (POS + rows).div_ceil(PAGE_ROWS);
        let h2d = cold.traffic.h2d;
        let skipped = cold.traffic.skipped_cold;
        let ram = cold.traffic.ram_read;
        let disk = cold.traffic.disk_read;
        let needs = |p: usize| {
            union
                .as_ref()
                .is_none_or(|u| u[p / 32] & (1 << (p % 32)) != 0)
        };
        // Real decode partial merges across each cold window and the hot tail. `tensor` runs the
        // prefill tensor-core fold instead (rows > 1 only).
        let fold_all = |cold: &mut cold::Cold, arena: &mut Buffer<f32>, tensor: bool| -> Result<()> {
            let cold_windows = (0..FAR)
                .step_by(cold::FETCH_PAGES)
                .map(|p| (p..(p + cold::FETCH_PAGES).min(FAR), false));
            for (batch, (range, emit)) in cold_windows.chain([(FAR..end, true)]).enumerate() {
                let hot;
                let staged;
                let (table, guard) = if emit {
                    hot = page_table.slice(range.start..);
                    hot.device_ptr(&stream)
                } else {
                    let wanted: Vec<_> = range
                        .clone()
                        .map(|p| needs(p).then_some(places[p]))
                        .collect();
                    staged = cold.fetch_batch(&stream, &wanted, batch % 2)?;
                    staged.device_ptr(&stream)
                };
                let table = table as usize;
                let (_, tiles) = fold_shape(range.len(), rows);
                let fold = FoldArgs::new(base, selection, table, partial_addr, range, rows, emit);
                if tensor {
                    launch(
                        KernelId::WhtFoldPagesKv4Tc,
                        ArgPack::new(&[fold]),
                        arena,
                        (rows.div_ceil(QUERY_GROUP) as u32, NKV as u32, (NH / NKV) as u32),
                        128,
                    )?;
                } else {
                    launch(
                        KernelId::WhtFoldPagesKv4,
                        ArgPack::new(&[fold]),
                        arena,
                        (rows as u32, NKV as u32, tiles as u32),
                        128,
                    )?;
                }
                if tiles > 1 && !tensor {
                    launch(
                        KernelId::WhtMergePages,
                        ArgPack::new(&[fold]),
                        arena,
                        (1, NH as u32, 1),
                        128,
                    )?;
                }
                drop(guard);
            }
            Ok(())
        };
        fold_all(&mut cold, &mut arena, false)?;
        let fetched = (0..FAR).filter(|&p| needs(p)).count();
        let read = (fetched * PAGE_BYTES) as u64;
        assert_eq!(cold.traffic.h2d - h2d, read);
        assert_eq!(cold.traffic.skipped_cold - skipped, (FAR - fetched) as u64);
        assert_eq!(
            cold.traffic.ram_read - ram,
            u64::from(needs(0)) * PAGE_BYTES as u64
        );
        assert_eq!(
            cold.traffic.disk_read - disk,
            read - u64::from(needs(0)) * PAGE_BYTES as u64
        );
        eprintln!("KV4 rows={rows}, sparse={is_sparse}, fetched={fetched}/{FAR}, h2d={read} bytes");
        let data = stream.clone_dtoh(&arena)?;
        stream.synchronize()?;
        for r in 0..rows {
            let expected = attention_ref(&pages, POS + r, FAR, is_sparse, negative);
            let got = &data[(rows - 1 - r) * STRIDE + OUT..][..NH * HD];
            for (i, (&a, &b)) in got.iter().zip(&expected).enumerate() {
                let err = (f64::from(a) - b).abs();
                assert!(
                    err < 2e-6,
                    "attention sparse={is_sparse} row={r} coord={i}: {a} vs {b}"
                );
                max_err = max_err.max(err);
            }
        }
        if rows > 1 {
            fold_all(&mut cold, &mut arena, true)?;
            let tensor = stream.clone_dtoh(&arena)?;
            stream.synchronize()?;
            let (ref_err, fold_diff) = tensor_errors(&pages, rows, FAR, is_sparse, negative, &tensor, &data);
            eprintln!("KV4 tensor fold rows={rows} sparse={is_sparse}: max abs error {ref_err:.3e} vs reference, {fold_diff:.3e} vs scalar fold");
            assert!(ref_err < TENSOR_TOL, "tensor fold error {ref_err:.3e} vs reference");
        }
    }
    // Verify GPU-resident ColdCache single-pass fold matches reference and hits 100% on reuse.
    let dir_cached = tempfile::tempdir()?;
    let mut cached_cold = cold::Cold::new(cold::Backing::new(
        PAGE_BYTES,
        (FAR * PAGE_BYTES) as u64,
        (FAR * PAGE_BYTES) as u64,
        Some(dir_cached.path().to_owned()),
    ))
    .with_regions(Mode::Kv4.head_regions())
    .with_cache_reserve(64);
    let cached_places: Vec<_> = (0..FAR)
        .map(|i| {
            let words = cold.read_page(places[i])?;
            cached_cold.spill_host(&stream, &words, |_| Ok(()))
        })
        .collect::<Result<_>>()?;
    for pass in 0..2 {
        let rows = ROWS;
        let base = args(POS, rows);
        let selection = Some(sparse(base));
        let mut arena = stream.clone_htod(&input(POS, rows, true))?;
        launch(
            KernelId::WhtQuery,
            ArgPack::new(&[base]),
            &mut arena,
            (rows as u32, NKV as u32, 1),
            128,
        )?;
        let s = selection.unwrap();
        launch(
            KernelId::WhtSelectScore,
            ArgPack::new(&[s]),
            &mut arena,
            (1, NKV as u32, FAR.div_ceil(SELECT_TILE_PAGES) as u32),
            256,
        )?;
        launch(
            KernelId::WhtSelectTopk,
            ArgPack::new(&[s]),
            &mut arena,
            (1, NKV as u32, 1),
            256,
        )?;
        let fetch = FetchArgs::new(s, union_buf.device_ptr(&stream).0 as usize, words);
        launch(
            KernelId::WhtFetchUnion,
            ArgPack::new(&[fetch]),
            &mut arena,
            (1, 1, 1),
            128,
        )?;
        let heads = stream.clone_dtoh(&union_buf)?;
        stream.synchronize()?;
        let selected_cold: Vec<_> = (0..FAR)
            .filter_map(|p| {
                let mask = (0..NKV).fold(0u8, |mask, g| {
                    mask | (((heads[g * words + p / 32] >> (p % 32)) & 1) as u8) << g
                });
                (mask != 0).then(|| (p, cached_places[p], mask))
            })
            .collect();
        let selected_heads: usize = selected_cold.iter().map(|&(.., mask)| mask.count_ones() as usize).sum();
        assert!(selected_cold.iter().any(|&(.., mask)| mask != 0xff), "some pages need only some heads");
        let h2d_before = cached_cold.traffic.h2d;
        let hits_before = cached_cold.traffic.cache_hits;
        let table_buf = cached_cold
            .fetch_cached_range(&stream, FAR, &selected_cold, cold::Victims::ScanResistant, |args, count| {
                launch(KernelId::WhtGatherHeads, ArgPack::new(&[args]), &mut arena, (count as u32, 4, 1), 256)
            })?
            .expect("ColdCache should be allocated for 64-page reserve");
        let end = (POS + rows).div_ceil(PAGE_ROWS);
        // The cold fold leaves a partial that the hot fold merges and emits; folds read only the
        // query side of the arena, so each kernel can rerun the pair on the same arena.
        let fold_pair = |kernel: KernelId, arena: &mut Buffer<f32>| -> Result<Vec<f32>> {
            let grid = if kernel == KernelId::WhtFoldPagesKv4Tc {
                (rows.div_ceil(QUERY_GROUP) as u32, NKV as u32, (NH / NKV) as u32)
            } else {
                (rows as u32, NKV as u32, 1)
            };
            let (cold_ptr, cold_guard) = table_buf.device_ptr(&stream);
            let fold_cold = FoldArgs::new(
                base,
                selection,
                cold_ptr as usize,
                partial_addr,
                0..FAR,
                rows,
                false,
            )
            .per_head(true);
            launch(kernel, ArgPack::new(&[fold_cold]), arena, grid, 128)?;
            drop(cold_guard);
            let hot = page_table.slice(FAR..);
            let (hot_ptr, hot_guard) = hot.device_ptr(&stream);
            let fold_hot = FoldArgs::new(
                base,
                selection,
                hot_ptr as usize,
                partial_addr,
                FAR..end,
                rows,
                true,
            );
            launch(kernel, ArgPack::new(&[fold_hot]), arena, grid, 128)?;
            drop(hot_guard);
            let data = stream.clone_dtoh(arena)?;
            stream.synchronize()?;
            Ok(data)
        };
        let data = fold_pair(KernelId::WhtFoldPagesKv4, &mut arena)?;
        // The folds that share each q load over fewer key blocks must match the default fold
        // bit for bit, including the partial last page.
        for kernel in [KernelId::WhtFoldPagesKv4Kb1, KernelId::WhtFoldPagesKv4Kb2] {
            let multi = fold_pair(kernel, &mut arena)?;
            for r in 0..rows {
                let at = (rows - 1 - r) * STRIDE + OUT;
                let (a, b) = (&data[at..][..NH * HD], &multi[at..][..NH * HD]);
                if let Some(i) = a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits()) {
                    panic!("{kernel:?} row={r} coord={i}: {} vs default fold {}", b[i], a[i]);
                }
            }
        }
        let tensor = fold_pair(KernelId::WhtFoldPagesKv4Tc, &mut arena)?;
        let (ref_err, fold_diff) = tensor_errors(&pages, rows, FAR, true, true, &tensor, &data);
        eprintln!("KV4 tensor fold, cached cold pass={pass}: max abs error {ref_err:.3e} vs reference, {fold_diff:.3e} vs scalar fold");
        assert!(ref_err < TENSOR_TOL, "tensor fold error {ref_err:.3e} vs reference (cached cold)");
        if pass == 0 {
            assert_eq!(
                cached_cold.traffic.h2d - h2d_before,
                (selected_heads * PAGE_BYTES / NKV) as u64
            );
            assert_eq!(cached_cold.traffic.cache_hits - hits_before, 0);
        } else {
            assert_eq!(cached_cold.traffic.h2d - h2d_before, 0);
            assert_eq!(
                cached_cold.traffic.cache_hits - hits_before,
                selected_heads as u64
            );
        }
        for r in 0..rows {
            let expected = attention_ref(&pages, POS + r, FAR, true, true);
            let got = &data[(rows - 1 - r) * STRIDE + OUT..][..NH * HD];
            for (i, (&a, &b)) in got.iter().zip(&expected).enumerate() {
                let err = (f64::from(a) - b).abs();
                assert!(
                    err < 2e-6,
                    "cached cold attention pass={pass} row={r} coord={i}: {a} vs {b}"
                );
                max_err = max_err.max(err);
            }
        }
    }
    // Prefill with several selection groups (16 + 16 + 5 rows, the last one ragged), every page
    // resident again: the tensor fold against the scalar fold, folding all pages in one range
    // and in two (a partial that the second range merges and emits). Rows past POS + ROWS - 1
    // read keys that were never appended (zero pages), which both folds see alike.
    {
        let rows = 37usize;
        let groups = rows.div_ceil(QUERY_GROUP);
        let resident: Vec<Buffer<u16>> = pages
            .iter()
            .map(|bytes| {
                let words: Vec<u16> = bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
                stream.clone_htod(&words)
            })
            .collect::<std::result::Result<_, _>>()?;
        let addresses: Vec<u64> = resident.iter().map(|b| b.device_ptr(&stream).0 as u64).collect();
        let table = stream.clone_htod(&addresses)?;
        let work: Buffer<u32> = stream.alloc_zeros(groups * NKV * (FAR + words))?;
        let base = args(POS, rows);
        let selection = SparseArgs { work: address(work.device_ptr(&stream).0 as usize), ..sparse(base) };
        let mut arena = stream.clone_htod(&input(POS, rows, true))?;
        launch(KernelId::WhtQuery, ArgPack::new(&[base]), &mut arena, (rows as u32, NKV as u32, 1), 128)?;
        launch(
            KernelId::WhtSelectScore,
            ArgPack::new(&[selection]),
            &mut arena,
            (groups as u32, NKV as u32, FAR.div_ceil(SELECT_TILE_PAGES) as u32),
            256,
        )?;
        launch(KernelId::WhtSelectTopk, ArgPack::new(&[selection]), &mut arena, (groups as u32, NKV as u32, 1), 256)?;
        let end = (POS + rows).div_ceil(PAGE_ROWS);
        let mut fold = |kernel: KernelId, split: usize| -> Result<Vec<f32>> {
            let grid = if kernel == KernelId::WhtFoldPagesKv4Tc {
                (groups as u32, NKV as u32, (NH / NKV) as u32)
            } else {
                (rows as u32, NKV as u32, 1)
            };
            for (range, emit) in [(0..split, false), (split..end, true)] {
                if range.is_empty() {
                    continue;
                }
                let view = table.slice(range.start..);
                let (ptr, guard) = view.device_ptr(&stream);
                let args = FoldArgs::new(base, Some(selection), ptr as usize, partial_addr, range, rows, emit);
                launch(kernel, ArgPack::new(&[args]), &mut arena, grid, 128)?;
                drop(guard);
            }
            let data = stream.clone_dtoh(&arena)?;
            stream.synchronize()?;
            Ok(data)
        };
        for split in [0, FAR] {
            let scalar = fold(KernelId::WhtFoldPagesKv4, split)?;
            let tensor = fold(KernelId::WhtFoldPagesKv4Tc, split)?;
            let mut diff = 0.0f64;
            for r in 0..rows {
                let at = (rows - 1 - r) * STRIDE + OUT;
                for i in 0..NH * HD {
                    let (t, s) = (tensor[at + i], scalar[at + i]);
                    assert!(t.is_finite(), "tensor fold, {rows} rows, row={r} coord={i}: {t}");
                    diff = diff.max((t - s).abs() as f64);
                }
            }
            let (ref_err, _) = tensor_errors(&pages, ROWS, FAR, true, true,
                &tensor[(rows - ROWS) * STRIDE..], &scalar[(rows - ROWS) * STRIDE..]);
            eprintln!("KV4 tensor fold, {rows} rows in {groups} groups, split at {split}: max abs difference {diff:.3e} vs scalar fold; first {ROWS} rows {ref_err:.3e} vs reference");
            assert!(diff < TENSOR_TOL && ref_err < TENSOR_TOL, "tensor fold, {rows} rows, split {split}: {diff:.3e} / {ref_err:.3e}");
        }
    }
    eprintln!(
        "KV4 verified {} exact packed bytes (including zeroed tail); max abs attention error {max_err:.3e}",
        PAGES * PAGE_BYTES
    );
    Ok(())
}

/// The split selector (tiled scores, then top-k) must reproduce the fused reference kernel
/// bit for bit: scores, masks and tie order, for decode rows, prefill groups, ragged
/// groups, per-row trials, pinned pages and zero-scale sub-blocks.
#[test]
#[ignore = "requires an explicitly assigned ROCm or CUDA GPU; no model required"]
fn split_selector_matches_fused() -> Result<()> {
    const WHT2_WORDS: usize = 104;
    let ctx = driver::new_context(driver::device_ordinal()?)?;
    driver::validate_device(&ctx)?;
    let stream = ctx.new_stream()?;
    let module = driver::load_module(
        &ctx,
        include_bytes!(concat!(env!("OUT_DIR"), "/wht_attention.module")),
    )?;
    let params: Buffer<f32> = stream.alloc_zeros(16)?;
    let null = 0u64;
    let launch = |id: KernelId, args: SparseArgs, arena: &Buffer<f32>, grid| -> Result<()> {
        let fun = module.load_function(id.name())?;
        let packed = ArgPack::new(&[args]);
        let mut builder = stream.launch_builder(&fun);
        builder
            .arg(&null)
            .arg(&params)
            .arg(arena)
            .arg(&null)
            .arg(&null)
            .arg(&null)
            .arg(&packed);
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: grid,
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?
        };
        Ok(())
    };
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for (far, rows, independent, pinned) in [
        (2519, 1, false, false),
        (815, 128, false, true),
        (300, 37, false, false),
        (777, 20, true, false),
        (64, 16, false, false),
        (65, 3, false, true),
    ] {
        let mut words = vec![0u32; far * NKV * WHT2_WORDS];
        for summary in words.chunks_exact_mut(WHT2_WORDS) {
            for word in &mut summary[..64] {
                *word = next() as u32;
            }
            for sb in 0..8 {
                // Positive normal f16 scales between 2^-6 and 2, with some empty sub-blocks.
                let bits = if next() % 19 == 0 {
                    0
                } else {
                    ((9 + next() % 7) << 10 | next() % 1024) as u32
                };
                summary[96 + sb / 2] |= bits << (16 * (sb % 2));
            }
            summary[101] = PAGE_ROWS as u32;
        }
        // Duplicate pages so ties must resolve to the lower logical page in both paths.
        for page in (5..far).step_by(41) {
            let (before, after) = words.split_at_mut(page * NKV * WHT2_WORDS);
            after[..NKV * WHT2_WORDS].copy_from_slice(&before[(page - 1) * NKV * WHT2_WORDS..]);
        }
        let mask_words = far.div_ceil(32);
        let pins = pinned.then(|| {
            let mut bits = vec![0u32; mask_words];
            for page in (3..far).step_by(far / 4) {
                bits[page / 32] |= 1 << (page % 32);
            }
            bits
        });
        let mut arena = vec![0f32; rows * STRIDE];
        for value in &mut arena {
            *value = ((next() % 2001) as f32 - 1000.) / 2000.;
        }
        let groups = if independent { rows } else { rows.div_ceil(QUERY_GROUP) };
        let summary = stream.clone_htod(&words)?;
        let pins = pins.map(|bits| stream.clone_htod(&bits)).transpose()?;
        let arena = stream.clone_htod(&arena)?;
        let garbage = vec![0xdead_beefu32; groups * NKV * (far + mask_words)];
        let fused = stream.clone_htod(&garbage)?;
        let split = stream.clone_htod(&garbage)?;
        let sparse = |work: &Buffer<u32>| SparseArgs {
            base: args(POS, rows),
            summary: address(summary.device_ptr(&stream).0 as usize),
            work: address(work.device_ptr(&stream).0 as usize),
            pins: pins
                .as_ref()
                .map_or([0, 0], |p| address(p.device_ptr(&stream).0 as usize)),
            counters: [0, 0],
            style: 1,
            far: far as u32,
            top: TOP as u32,
            words: mask_words as u32,
            masks: [0, 0],
            km: [0, 0],
        };
        let grid = (groups as u32, NKV as u32, 1);
        let tiles = far.div_ceil(SELECT_TILE_PAGES) as u32;
        let (reference, score, topk) = if independent {
            (
                KernelId::WhtSelectIndependent,
                KernelId::WhtSelectScoreIndependent,
                KernelId::WhtSelectTopkIndependent,
            )
        } else {
            (KernelId::WhtSelect, KernelId::WhtSelectScore, KernelId::WhtSelectTopk)
        };
        launch(reference, sparse(&fused), &arena, grid)?;
        launch(score, sparse(&split), &arena, (grid.0, grid.1, tiles))?;
        launch(topk, sparse(&split), &arena, grid)?;
        let expected = stream.clone_dtoh(&fused)?;
        let got = stream.clone_dtoh(&split)?;
        stream.synchronize()?;
        for (block, (want, have)) in expected
            .chunks_exact(far + mask_words)
            .zip(got.chunks_exact(far + mask_words))
            .enumerate()
        {
            let selected: u32 = want[far..].iter().map(|w| w.count_ones()).sum();
            assert_eq!(selected as usize, TOP, "far={far} rows={rows} block={block}");
            if let Some(at) = want.iter().zip(have).position(|(a, b)| a != b) {
                panic!(
                    "far={far} rows={rows} independent={independent} block={block} word={at}: \
                     fused {:#x}, split {:#x}",
                    want[at], have[at]
                );
            }
        }
        eprintln!("split selector matches fused: far={far} rows={rows} groups={groups}");
    }
    Ok(())
}

/// KV4 format v2 (lever 22): the GPU encoder with the 16-level grid and centred keys, against a
/// CPU reference of the same rotation, and `k_wht_query`'s sink fold. Not byte-exact (the GPU
/// rotates in FP32): every code must be the nearest grid level of the reference value, the scale
/// 0.88 * max / 7.5, and the sink must move by exactly q_rot . mu_rot.
#[test]
#[ignore = "requires an explicitly assigned ROCm or CUDA GPU; no model required"]
fn cuda_hip_kv4_v2_encode() -> Result<()> {
    let ctx = driver::new_context(driver::device_ordinal()?)?;
    driver::validate_device(&ctx)?;
    let stream = ctx.new_stream()?;
    let module = driver::load_module(
        &ctx,
        include_bytes!(concat!(env!("OUT_DIR"), "/wht_attention.module")),
    )?;
    let mut raw_params = vec![1.; NH * (HD + 16)];
    raw_params.extend(std::iter::repeat_n(0., EXT * 16));
    let params = stream.clone_htod(&raw_params)?;
    let null = 0u64;
    let launch =
        |id: KernelId, packed: ArgPack, arena: &mut Buffer<f32>, grid, threads| -> Result<()> {
            let fun = module.load_function(id.name())?;
            let mut builder = stream.launch_builder(&fun);
            builder.arg(&null).arg(&params).arg(arena).arg(&null).arg(&null).arg(&null).arg(&packed);
            unsafe {
                builder.launch(LaunchConfig { grid_dim: grid, block_dim: (threads, 1, 1), shared_mem_bytes: 0 })?
            };
            Ok(())
        };
    // An arbitrary mean table (already in the rotated basis, as the kernels read it).
    let mu: Vec<f32> = (0..N_SLOT * NKV * HD)
        .map(|i| ((i % 13) as f32 - 6.) * 0.0021 * (1 + (i / HD) % NKV) as f32)
        .collect();
    let mu_buf = stream.clone_htod(&mu)?;
    let mu_addr = mu_buf.device_ptr(&stream).0 as usize;
    let page: Buffer<u16> = stream.alloc_zeros(PAGE_BYTES / 2)?;
    let table = stream.clone_htod(&[page.device_ptr(&stream).0 as u64])?;
    let summary: Buffer<u32> = stream.alloc_zeros(SUMMARY_WORDS)?;
    let rows = PAGE_ROWS;
    let mut base = args(0, rows);
    base.v2 = V2_GRID | V2_CENTER;
    base.mu = address(mu_addr);
    let sparse = SparseArgs {
        base,
        summary: address(summary.device_ptr(&stream).0 as usize),
        work: [0, 0],
        pins: [0, 0],
        counters: [0, 0],
        style: 1,
        far: 0,
        top: 0,
        words: 0,
        masks: [0, 0],
        km: [0, 0],
    };
    let input_rows = input(0, rows, false);
    let mut arena = stream.clone_htod(&input_rows)?;
    let fold = FoldArgs::new(base, Some(sparse), table.device_ptr(&stream).0 as usize, 0, 0..1, rows, true);
    launch(KernelId::WhtAppendChunk, ArgPack::new(&[fold]), &mut arena, (rows as u32, NKV as u32, 1), 128)?;
    launch(KernelId::WhtSealChunk, ArgPack::new(&[fold]), &mut arena, (NKV as u32, 1, 1), 128)?;
    stream.synchronize()?;
    let words = stream.clone_dtoh(&page)?;
    stream.synchronize()?;
    let bytes: Vec<u8> = words.into_iter().flat_map(u16::to_le_bytes).collect();
    let f16 = |b: u16| -> f64 {
        if b == 0 { 0. } else { (1. + f64::from(b & 1023) / 1024.) * 2f64.powi(i32::from(b >> 10) - 15) }
    };
    let mut codes_seen = [0usize; 16];
    let mut worst = 0f64;
    for value in [false, true] {
        for g in 0..NKV {
            for row in 0..rows {
                // The engine's rotation of this row: WHT-128 / sqrt(128) of sign * x, minus mu.
                let arena_row = &input_rows[(rows - 1 - row) * STRIDE..][..STRIDE];
                let x: [f64; HD] = std::array::from_fn(|d| {
                    f64::from(arena_row[if value { V } else { K } + g * HD + d])
                        * f64::from(wht_sign(VISIT, g as u32, d as u32))
                });
                let reference: [f64; HD] = std::array::from_fn(|i| {
                    let r = (0..HD).map(|j| walsh(i, j) * x[j]).sum::<f64>() / (HD as f64).sqrt();
                    if value { r } else { r - f64::from(mu[(VISIT as usize * NKV + g) * HD + i]) }
                });
                let i = (usize::from(value) * NKV + g) * PAGE_ROWS + row;
                let scale = f16(u16::from_le_bytes(bytes[CODE_BYTES + 2 * i..][..2].try_into().unwrap()));
                let peak = reference.iter().fold(0f64, |m, &v| m.max(v / 7.).max(-v / 8.));
                let want = peak * 0.88;
                assert!((scale - want).abs() <= want * 2e-3, "scale {scale} vs {want} (value={value} g={g} row={row})");
                for d in 0..HD {
                    let c = (bytes[i * HD / 2 + d / 2] >> ((d % 2) * 4)) & 15;
                    codes_seen[usize::from(c)] += 1;
                    let nearest = (reference[d] / scale).round().clamp(-8., 7.);
                    let got = f64::from(c) - 8.;
                    // A reference within 1e-3 steps of a rounding boundary may round either way.
                    let edge = ((reference[d] / scale).fract().abs() - 0.5).abs() < 1e-3;
                    assert!(got == nearest || edge, "code {got} vs {nearest} (value={value} g={g} row={row} d={d})");
                    worst = worst.max((got * scale - reference[d].clamp(-8. * scale, 7. * scale)).abs() / scale);
                }
            }
        }
    }
    assert!(codes_seen[0] > 0, "the -8 level is never used");
    // The sink fold: run k_wht_query on one row with and without centring.
    let one = input(5, 1, false);
    let mut plain = stream.clone_htod(&one)?;
    let mut centred = stream.clone_htod(&one)?;
    let mut off = args(5, 1);
    off.v2 = V2_GRID;
    off.mu = address(mu_addr);
    let mut on = off;
    on.v2 = V2_GRID | V2_CENTER;
    launch(KernelId::WhtQuery, ArgPack::new(&[off]), &mut plain, (1, NKV as u32, 1), 128)?;
    launch(KernelId::WhtQuery, ArgPack::new(&[on]), &mut centred, (1, NKV as u32, 1), 128)?;
    stream.synchronize()?;
    let plain = stream.clone_dtoh(&plain)?;
    let centred = stream.clone_dtoh(&centred)?;
    stream.synchronize()?;
    for h in 0..NH {
        let g = h / 3;
        assert_eq!(plain[Q + h * HD..][..HD], centred[Q + h * HD..][..HD], "q changed");
        assert_eq!(plain[SINK + h], one[SINK + h], "sink moved without centring");
        let dot: f64 = (0..HD)
            .map(|d| f64::from(plain[Q + h * HD + d]) * f64::from(mu[(VISIT as usize * NKV + g) * HD + d]))
            .sum();
        let moved = f64::from(one[SINK + h]) - f64::from(centred[SINK + h]);
        assert!((moved - dot).abs() <= 1e-5 + 1e-4 * dot.abs(), "head {h}: sink moved {moved}, q.mu {dot}");
    }
    eprintln!("KV4 v2 encode: codes {codes_seen:?}, worst |error| {worst:.3} steps");
    Ok(())
}

/// Lever 28 (`INK_KV4_SCORER`): the seal kernel's k-means summary against a CPU k-means of the
/// same 4-bit keys, and the split selector's k-means and LSE scores against a CPU reference.
#[test]
#[ignore = "requires an explicitly assigned ROCm or CUDA GPU; no model required"]
fn cuda_kv4_scorer_kmeans_and_lse() -> Result<()> {
    const WHT2_WORDS: usize = 104;
    let ctx = driver::new_context(driver::device_ordinal()?)?;
    driver::validate_device(&ctx)?;
    let stream = ctx.new_stream()?;
    let module = driver::load_module(
        &ctx,
        include_bytes!(concat!(env!("OUT_DIR"), "/wht_attention.module")),
    )?;
    let mut raw_params = vec![1.; NH * (HD + 16)];
    raw_params.extend(std::iter::repeat_n(0., EXT * 16));
    let params = stream.clone_htod(&raw_params)?;
    let null = 0u64;
    let launch = |id: KernelId, packed: ArgPack, arena: &Buffer<f32>, grid, threads| -> Result<()> {
        let fun = module.load_function(id.name())?;
        let mut builder = stream.launch_builder(&fun);
        builder.arg(&null).arg(&params).arg(arena).arg(&null).arg(&null).arg(&null).arg(&packed);
        unsafe {
            builder.launch(LaunchConfig { grid_dim: grid, block_dim: (threads, 1, 1), shared_mem_bytes: 0 })?
        };
        Ok(())
    };
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // f16 bits of a non-negative value in the normal range (or zero), round to nearest.
    let to_f16 = |v: f64| -> u32 {
        if v == 0. { return 0; }
        let mut e = v.log2().floor() as i32;
        let mut m = ((v / 2f64.powi(e) - 1.) * 1024.).round() as u32;
        if m == 1024 { m = 0; e += 1; }
        ((e + 15) as u32) << 10 | m
    };
    let f16 = |b: u16| -> f64 {
        let e = i32::from((b >> 10) & 31);
        let m = f64::from(b & 1023);
        let v = if e == 0 { m / 1024. * 2f64.powi(-14) } else if e == 31 {
            if m == 0. { f64::INFINITY } else { f64::NAN }
        } else { (1. + m / 1024.) * 2f64.powi(e - 15) };
        if b & 0x8000 != 0 { -v } else { v }
    };

    // A. Summary: one page of random keys through append + seal with V2_KMEANS.
    let rows = PAGE_ROWS;
    let mut arena_rows = vec![0f32; rows * STRIDE];
    for value in &mut arena_rows {
        *value = ((next() % 2001) as f32 - 1000.) / 1000.;
    }
    let arena = stream.clone_htod(&arena_rows)?;
    let page: Buffer<u16> = stream.alloc_zeros(PAGE_BYTES / 2)?;
    let table = stream.clone_htod(&[page.device_ptr(&stream).0 as u64])?;
    let summary: Buffer<u32> = stream.alloc_zeros(SUMMARY_WORDS)?;
    let km: Buffer<u32> = stream.alloc_zeros(KM_WORDS)?;
    let mut base = args(0, rows);
    base.v2 = V2_KMEANS;
    let sparse = SparseArgs {
        base,
        summary: address(summary.device_ptr(&stream).0 as usize),
        work: [0, 0],
        pins: [0, 0],
        counters: [0, 0],
        style: 1,
        far: 0,
        top: 0,
        words: 0,
        masks: [0, 0],
        km: address(km.device_ptr(&stream).0 as usize),
    };
    let fold = FoldArgs::new(base, Some(sparse), table.device_ptr(&stream).0 as usize, 0, 0..1, rows, true);
    launch(KernelId::WhtAppendChunk, ArgPack::new(&[fold]), &arena, (rows as u32, NKV as u32, 1), 128)?;
    launch(KernelId::WhtSealChunk, ArgPack::new(&[fold]), &arena, (NKV as u32, 1, 1), 128)?;
    let page_words = stream.clone_dtoh(&page)?;
    let sum_words = stream.clone_dtoh(&summary)?;
    let km_words = stream.clone_dtoh(&km)?;
    stream.synchronize()?;
    let bytes: Vec<u8> = page_words.into_iter().flat_map(u16::to_le_bytes).collect();
    let mut exact_heads = 0;
    let mut worst = 0f64;
    for g in 0..NKV {
        // The page's 4-bit keys, decoded exactly.
        let keys: Vec<[f64; HD]> = (0..rows).map(|row| {
            let i = g * PAGE_ROWS + row;
            let scale = f16(u16::from_le_bytes(bytes[CODE_BYTES + 2 * i..][..2].try_into().unwrap()));
            std::array::from_fn(|d| (f64::from((bytes[i * HD / 2 + d / 2] >> ((d % 2) * 4)) & 15) - 8.) * scale)
        }).collect();
        // CPU k-means: 8 clusters from the 16-row sub-block means, 10 Lloyd steps, ties low.
        let mut centre: Vec<[f64; HD]> = (0..8).map(|c| std::array::from_fn(|d| {
            (0..16).map(|t| keys[16 * c + t][d]).sum::<f64>() / 16.
        })).collect();
        let mut count = [16usize; 8];
        for _ in 0..10 {
            let assign: Vec<usize> = keys.iter().map(|k| {
                let dist = |c: &[f64; HD]| (0..HD).map(|d| (k[d] - c[d]).powi(2)).sum::<f64>();
                (0..8).fold(0, |best, c| if dist(&centre[c]) < dist(&centre[best]) { c } else { best })
            }).collect();
            count = [0; 8];
            let mut sum = vec![[0f64; HD]; 8];
            for (k, &a) in keys.iter().zip(&assign) {
                count[a] += 1;
                for d in 0..HD { sum[a][d] += k[d]; }
            }
            for c in 0..8 {
                if count[c] > 0 {
                    for d in 0..HD { centre[c][d] = sum[c][d] / count[c] as f64; }
                }
            }
        }
        // The engine's clusters: 0-3 in the WHT2 sketch words, 4-7 in the KmHigh entry.
        let s = &sum_words[g * WHT2_WORDS..][..WHT2_WORDS];
        let h = &km_words[g * 68..][..68];
        let half = |w: &[u32], i: usize| (w[i / 2] >> (16 * (i % 2))) as u16;
        let mut gpu_count = [0usize; 8];
        for c in 0..8 {
            let (codes, scale, logn) = if c < 4 {
                (&s[16 * c..][..16], f16(half(&s[96..], c)), f16(half(&s[96..], 4 + c)))
            } else {
                (&h[16 * (c - 4)..][..16], f16(half(&h[64..], c - 4)), f16(half(&h[66..], c - 4)))
            };
            gpu_count[c] = if logn == f64::NEG_INFINITY { 0 } else { logn.exp().round() as usize };
            if count[c] > 0 {
                for d in 0..HD {
                    let got = (f64::from((codes[d / 8] >> (4 * (d % 8))) & 15) - 8.) * scale;
                    worst = worst.max((got - centre[c][d]).abs() / scale);
                }
            }
        }
        if gpu_count == count { exact_heads += 1; } else {
            eprintln!("head {g}: cluster sizes GPU {gpu_count:?} CPU {count:?}");
        }
    }
    eprintln!("k-means summary: {exact_heads}/8 heads with the CPU's cluster sizes, worst centroid error {worst:.3} steps");
    assert!(exact_heads >= 7, "k-means cluster sizes differ from the CPU on {} heads", 8 - exact_heads);
    // The packer rounds with the fp32 scale and stores it as f16: up to 7 * 2^-11 steps more.
    assert!(worst <= 0.5 + 7. / 2048. + 1e-6, "centroid off the nearest 4-bit level: {worst}");

    // B. Scores: random WHT2 + KmHigh summaries, random queries; GPU vs CPU log-sum-exp.
    for (mode, far, rows, independent) in [
        (V2_KMEANS, 300, 16, false), (V2_KMEANS, 129, 1, false), (V2_KMEANS, 77, 3, true),
        (V2_LSE, 300, 16, false), (V2_LSE, 65, 1, false),
    ] {
        let mut words = vec![0u32; far * NKV * WHT2_WORDS];
        let mut high = vec![0u32; far * NKV * 68];
        let pos_scale = |next: &mut dyn FnMut() -> u64| ((9 + next() % 6) << 10 | next() % 1024) as u32;
        for (sm, hm) in words.chunks_exact_mut(WHT2_WORDS).zip(high.chunks_exact_mut(68)) {
            for w in &mut sm[..64] { *w = next() as u32; }
            for w in &mut hm[..64] { *w = next() as u32; }
            for i in 0..8 {
                let sc = if mode == V2_LSE && next() % 23 == 0 { 0 } else { pos_scale(&mut next) };
                sm[96 + i / 2] |= sc << (16 * (i % 2));
            }
            for i in 0..4 {
                hm[64 + i / 2] |= pos_scale(&mut next) << (16 * (i % 2));
                // ln of 1..=40 rows (f16), or an empty cluster
                let n = next() % 41;
                let ln = if n == 0 { 0xfc00u32 } else { to_f16((n as f64).ln()) };
                hm[66 + i / 2] |= ln << (16 * (i % 2));
                if mode == V2_KMEANS {
                    let n = 1 + next() % 40;
                    let ln = to_f16((n as f64).ln());
                    sm[96 + (4 + i) / 2] = (sm[96 + (4 + i) / 2] & !(0xffff << (16 * (i % 2)))) | ln << (16 * (i % 2));
                }
            }
            sm[101] = PAGE_ROWS as u32;
        }
        let mask_words = far.div_ceil(32);
        let mut arena = vec![0f32; rows * STRIDE];
        for value in &mut arena { *value = ((next() % 2001) as f32 - 1000.) / 4000.; }
        let groups = if independent { rows } else { rows.div_ceil(QUERY_GROUP) };
        let summary = stream.clone_htod(&words)?;
        let km = stream.clone_htod(&high)?;
        let arena_buf = stream.clone_htod(&arena)?;
        let work = stream.clone_htod(&vec![0u32; groups * NKV * (far + mask_words)])?;
        let mut base = args(POS, rows);
        base.v2 = mode;
        let sparse = SparseArgs {
            base,
            summary: address(summary.device_ptr(&stream).0 as usize),
            work: address(work.device_ptr(&stream).0 as usize),
            pins: [0, 0],
            counters: [0, 0],
            style: 1,
            far: far as u32,
            top: TOP as u32,
            words: mask_words as u32,
            masks: [0, 0],
            km: address(km.device_ptr(&stream).0 as usize),
        };
        let (score, topk) = if independent {
            (KernelId::WhtSelectScoreIndependent, KernelId::WhtSelectTopkIndependent)
        } else {
            (KernelId::WhtSelectScore, KernelId::WhtSelectTopk)
        };
        let tiles = far.div_ceil(SELECT_TILE_PAGES) as u32;
        launch(score, ArgPack::new(&[sparse]), &arena_buf, (groups as u32, NKV as u32, tiles), 256)?;
        launch(topk, ArgPack::new(&[sparse]), &arena_buf, (groups as u32, NKV as u32, 1), 256)?;
        let got = stream.clone_dtoh(&work)?;
        stream.synchronize()?;
        let lm2 = [-1.5104176f64, -0.45278004, 0.45278004, 1.5104176];
        let unorder = |u: u32| f32::from_bits(if u >> 31 == 1 { u ^ 0x8000_0000 } else { !u }) as f64;
        let mut worst = 0f64;
        for group in 0..groups {
            let members: Vec<usize> = if independent { vec![group] } else {
                (group * QUERY_GROUP..((group + 1) * QUERY_GROUP).min(rows)).collect()
            };
            for g in 0..NKV {
                let block = &got[(group * NKV + g) * (far + mask_words)..][..far + mask_words];
                let mut want = vec![0f64; far];
                for p in 0..far {
                    let sm = &words[(p * NKV + g) * WHT2_WORDS..][..WHT2_WORDS];
                    let hm = &high[(p * NKV + g) * 68..][..68];
                    let half = |w: &[u32], i: usize| (w[i / 2] >> (16 * (i % 2))) as u16;
                    let mut terms = Vec::new();
                    for &r in &members {
                        let row = &arena[(rows - 1 - r) * STRIDE..][..STRIDE];
                        for hh in 0..3 {
                            let q = &row[Q + (3 * g + hh) * HD..][..HD];
                            let sink = f64::from(row[SINK + 3 * g + hh]);
                            for c in 0..8 {
                                let (x, scale, logn) = if mode == V2_KMEANS {
                                    let codes = if c < 4 { &sm[16 * c..][..16] } else { &hm[16 * (c - 4)..][..16] };
                                    let x: f64 = (0..HD).map(|d| f64::from(q[d])
                                        * (f64::from((codes[d / 8] >> (4 * (d % 8))) & 15) - 8.)).sum();
                                    let (sc, ln) = if c < 4 { (half(&sm[96..], c), half(&sm[96..], 4 + c)) }
                                                   else { (half(&hm[64..], c - 4), half(&hm[66..], c - 4)) };
                                    (x, f16(sc), f16(ln))
                                } else {
                                    let codes = &sm[8 * c..][..8];
                                    let x: f64 = (0..HD).map(|d| f64::from(q[d])
                                        * lm2[((codes[d / 16] >> (2 * (d % 16))) & 3) as usize]).sum();
                                    let sc = f16(half(&sm[96..], c));
                                    (x, sc, if sc > 0. { 0. } else { f64::NEG_INFINITY })
                                };
                                if logn > f64::NEG_INFINITY { terms.push(x * scale + logn - sink); }
                            }
                        }
                    }
                    let m = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    want[p] = m + terms.iter().map(|t| (t - m).exp()).sum::<f64>().ln();
                }
                for p in 0..far {
                    let have = unorder(block[p]);
                    worst = worst.max((have - want[p]).abs() / (1. + want[p].abs()));
                }
                // The mask holds the TOP pages of the GPU's own scores (ties low).
                let mut order: Vec<usize> = (0..far).collect();
                order.sort_by(|&a, &b| block[b].cmp(&block[a]).then(a.cmp(&b)));
                let mut mask = vec![0u32; mask_words];
                for &p in &order[..TOP.min(far)] { mask[p / 32] |= 1 << (p % 32); }
                assert_eq!(&block[far..], &mask[..], "mode {mode} far {far} rows {rows}: mask");
            }
        }
        eprintln!("INK_KV4_SCORER mode {mode}: far {far} rows {rows} independent {independent}: worst score error {worst:.2e}");
        assert!(worst < 2e-4, "mode {mode}: score error {worst}");
    }
    Ok(())
}

/// Lever 28 with lever 26's disk format: a sparse KV4 checkpoint with k-means summaries goes to a
/// disk backing and back with its clusters after the summaries; the same checkpoint without
/// them keeps lever 26's layout, and a flipped format flag no longer matches the file's length.
#[test]
fn wht_disk_round_trip_kmeans() {
    use crate::cache::backing::PageBacking;
    let page_words = Mode::Kv4.page_bytes() / size_of::<u16>();
    let fill16 = |n: usize, salt: u32| -> Vec<u16> {
        (0..n as u32).map(|i| (i.wrapping_mul(2_654_435_761) ^ salt.wrapping_mul(40_503)) as u16).collect()
    };
    let fill32 = |n: usize, salt: u32| -> Vec<u32> {
        (0..n as u32).map(|i| i.wrapping_mul(2_246_822_519) ^ salt.wrapping_mul(3_266_489_917)).collect()
    };
    // (slot, rows, pages, summaries): two visits with summaries, one too short for any.
    let shape = [(5, 300, 3, true), (11, 100, 1, false), (17, 1000, 8, true)];
    let snapshot = |v2: u32| WhtSnapshot {
        mode: Mode::Kv4,
        v2,
        has_recent: false,
        has_selection: true,
        top: 48,
        visits: shape
            .iter()
            .map(|&(slot, rows, pages, summaries)| VisitSnapshot {
                slot,
                rows,
                pages: (0..pages).map(|p| fill16(page_words, (slot * 64 + p) as u32)).collect(),
                summaries: summaries.then(|| fill32(summary_words(rows), slot as u32)),
                km: (summaries && v2 & V2_KMEANS != 0).then(|| fill32(km_len(v2, rows), 1000 + slot as u32)),
            })
            .collect(),
    };
    // An odd-length dense part before the WHT header, as `Checkpoint::write_parked` writes.
    let dense = fill16(37, 9);
    let write = |snap: &WhtSnapshot| {
        let mut file = PageBacking::ram(64 << 20);
        file.append(&dense).unwrap();
        snap.write_disk(&mut file).unwrap();
        assert_eq!(file.len_bytes(), (dense.len() * 2 + snap.disk_bytes()) as u64);
        file
    };
    let offset = (dense.len() * 2) as u64;

    let km = snapshot(V2_KMEANS);
    let file = write(&km);
    let layout = DiskLayout::read(&file, offset).unwrap().unwrap();
    assert_eq!((layout.v2, layout.end, layout.visits.len()), (V2_KMEANS, file.len_bytes(), shape.len()));
    for (vs, dv) in km.visits.iter().zip(&layout.visits) {
        assert_eq!((dv.slot, dv.rows, dv.pages), (vs.slot, vs.rows, vs.pages.len()));
        assert_eq!(dv.summaries, vs.summaries.as_ref().map(Vec::len));
        assert_eq!(dv.km, vs.km.as_ref().map(Vec::len));
        for (index, page) in vs.pages.iter().enumerate() {
            let mut back = vec![0u16; page_words];
            file.read(dv.page_at(index), &mut back).unwrap();
            assert_eq!(&back, page);
        }
        for (want, at) in [(&vs.summaries, dv.summary_offset()), (&vs.km, dv.km_offset())] {
            if let Some(want) = want {
                let mut back = vec![0u32; want.len()];
                file.read(at, u32_words_mut(&mut back)).unwrap();
                assert_eq!(&back, want);
            }
        }
    }
    assert_eq!(layout.visits[0].km, Some(2 * KM_WORDS));
    assert_eq!(layout.visits[1].km, None);
    assert_eq!(layout.visits[2].km, Some(7 * KM_WORDS));

    // Without k-means: lever 26's layout, the clusters' bytes fewer.
    let plain_file = write(&snapshot(0));
    let plain = DiskLayout::read(&plain_file, offset).unwrap().unwrap();
    assert!(plain.visits.iter().all(|v| v.km.is_none()));
    assert_eq!(plain.end, plain_file.len_bytes());
    assert_eq!(file.len_bytes() - plain_file.len_bytes(), (9 * KM_WORDS * 4) as u64);

    // The format word decides the layout: flipped either way, the header no longer ends at the
    // file's end, so `restore_wht_disk` refuses it as unreadable.
    let flip = |file: &PageBacking, v2: u32| {
        let mut words = vec![0u16; (file.len_bytes() / 2) as usize];
        file.read(0, &mut words).unwrap();
        let at = dense.len() + 3 * 2;
        words[at..at + 2].copy_from_slice(&[v2 as u16, (v2 >> 16) as u16]);
        let mut out = PageBacking::ram(64 << 20);
        out.append(&words).unwrap();
        out
    };
    let km_as_plain = flip(&file, 0);
    assert_ne!(DiskLayout::read(&km_as_plain, offset).unwrap().unwrap().end, km_as_plain.len_bytes());
    let plain_as_km = flip(&plain_file, V2_KMEANS);
    assert_ne!(DiskLayout::read(&plain_as_km, offset).unwrap().unwrap().end, plain_as_km.len_bytes());

    // A k-means checkpoint missing its clusters is a bug, not a file to write.
    let mut broken = snapshot(V2_KMEANS);
    broken.visits[0].km = None;
    let wrote = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        broken.write_disk(&mut PageBacking::ram(64 << 20))
    }));
    assert!(wrote.is_err());
}
