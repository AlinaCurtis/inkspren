use crate::experts::dispatch::{load_formats, DownFormat, GuFormat, PostOffsets};
use crate::model::{E, FF, TOPK};
use crate::Result;
use crate::driver::{Buffer, Function, LaunchConfig, PushKernelArg, Stream};
use std::sync::Arc;

const GROUP_COLS: usize = 32;
const GROUP_WORDS: usize = 9;
pub(crate) const MAX_GROUPED_TOKENS: usize = 8;

pub(crate) struct RoutedMmvq {
    quantize_x: Function,
    quantize_x_batch: Function,
    quantize_situ: Function,
    gu: [Function; 5],
    /// Output rows per 128-thread block of the `gu` kernels.
    gu_rows: usize,
    grouped_gu: [Function; 5],
    down: [Option<Function>; 4],
    grouped_down: [Option<Function>; 4],
    down_post: [Function; 4],
    /// Output rows per block of the `down_post` kernels (2 for v1).
    down_post_rows: usize,
    // GU finishes reading before down replaces the groups on the same stream.
    scratch: Buffer<u32>,
    stream: Arc<Stream>,
}

#[derive(Clone, Copy)]
pub(crate) struct MmvqWeights {
    pub stack: u64,
    pub table: u64,
    pub scale: u64,
}

impl RoutedMmvq {
    pub fn new(stream: &Arc<Stream>) -> Result<Self> {
        let ctx = stream.context();
        let module = crate::driver::load_module(
            ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/routed_mmvq.module")),
        )?;
        let load = |name: &str| -> Result<Function> { Ok(module.load_function(name)?) };
        let tcq = crate::driver::load_module(
            ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/routed_tcq.module")),
        )?;
        let (gu_suffix, gu_rows) = gu_kernel();
        let (down_suffix, down_post_rows) = down_post_kernel();
        Ok(Self {
            quantize_x: load("k_mmvq_quantize_x")?,
            quantize_x_batch: load("k_mmvq_quantize_x_batch")?,
            quantize_situ: load("k_mmvq_quantize_situ")?,
            gu: load_formats(GuFormat::ALL, |f| {
                load(&format!("k_mmvq_gu_{}{gu_suffix}", f.suffix()))
            })?,
            gu_rows,
            grouped_gu: load_formats(GuFormat::ALL, |f| {
                load(&format!("k_mmvq_grouped_gu_{}", f.suffix()))
            })?,
            down: load_formats(DownFormat::ALL, |f| {
                (f != DownFormat::Tcq9)
                    .then(|| load(&format!("k_mmvq_down_{}", f.suffix())))
                    .transpose()
            })?,
            grouped_down: load_formats(DownFormat::ALL, |f| {
                (f != DownFormat::Tcq9)
                    .then(|| load(&format!("k_mmvq_grouped_down_{}", f.suffix())))
                    .transpose()
            })?,
            down_post: load_formats(DownFormat::ALL, |f| {
                if f == DownFormat::Tcq9 {
                    return Ok(tcq.load_function("k_mmvq_down_post_tcq9")?);
                }
                load(&format!("k_mmvq_down_post_{}{down_suffix}", f.suffix()))
            })?,
            down_post_rows,
            scratch: stream.alloc_zeros(MAX_GROUPED_TOKENS * TOPK * FF / GROUP_COLS * GROUP_WORDS)?,
            stream: stream.clone(),
        })
    }

    /// Uses the already-validated singleton offsets and weight/scale bindings from NativeExperts.
    /// The referenced pointers and activation spans must stay alive on this stream through launch retirement.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gate_up(
        &mut self,
        format: usize,
        weights: MmvqWeights,
        arena: &Buffer<f32>,
        x: u32,
        routes: u32,
        act: &mut Buffer<f32>,
        beta: f32,
        linear_beta: f32,
    ) -> Result<()> {
        let stream = &self.stream;
        unsafe {
            stream
                .launch_builder(&self.quantize_x)
                .arg(arena)
                .arg(&x)
                .arg(&mut self.scratch)
                .launch(grid((E / GROUP_COLS).div_ceil(16), 1))?;
            stream
                .launch_builder(&self.gu[format])
                .arg(&weights.stack)
                .arg(&weights.table)
                .arg(&weights.scale)
                .arg(arena)
                .arg(&routes)
                .arg(&self.scratch)
                .arg(act)
                .arg(&beta)
                .arg(&linear_beta)
                .arg(&beta.recip())
                .arg(&linear_beta.recip())
                .launch(grid(
                    FF / self.gu_rows,
                    TOPK,
                ))?;
        }
        Ok(())
    }

    /// Uses the same original route slots and emits the layout expected by the unchanged reducer.
    /// The referenced pointers and activation spans must stay alive on this stream through launch retirement.
    pub unsafe fn down(
        &mut self,
        format: usize,
        weights: MmvqWeights,
        arena: &Buffer<f32>,
        routes: u32,
        act: &Buffer<f32>,
        out: &mut Buffer<f32>,
    ) -> Result<()> {
        self.quantize_down(act)?;
        unsafe {
            self.stream
                .launch_builder(self.down[format].as_ref().expect("format with a decode down kernel"))
                .arg(&weights.stack)
                .arg(&weights.table)
                .arg(arena)
                .arg(&routes)
                .arg(&self.scratch)
                .arg(out)
                .launch(grid(E / 4, TOPK))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn down_post(
        &mut self,
        format: usize,
        weights: MmvqWeights,
        arena: &mut Buffer<f32>,
        routes: u32,
        sum: u32,
        act: &Buffer<f32>,
        failed: &mut Buffer<u32>,
        pb: &Buffer<u8>,
        cs: &mut Buffer<f32>,
        post: PostOffsets,
    ) -> Result<()> {
        self.quantize_down(act)?;
        // The trellis kernel spreads its work over one block of 512 threads per SM (RTX 2080: 46).
        #[cfg(feature = "cuda")]
        let (blocks, threads) = if format == DownFormat::Tcq9 as usize {
            (46, 512)
        } else {
            (E / self.down_post_rows, TOPK * (FF / GROUP_COLS))
        };
        unsafe {
            self.stream
                .launch_builder(&self.down_post[format])
                .arg(&weights.stack)
                .arg(&weights.table)
                .arg(&weights.scale)
                .arg(arena)
                .arg(&routes)
                .arg(&sum)
                .arg(&self.scratch)
                .arg(failed)
                .arg(pb)
                .arg(cs)
                .arg(&post)
                .launch(LaunchConfig {
                    #[cfg(feature = "cuda")]
                    grid_dim: (blocks as u32, 1, 1),
                    #[cfg(not(feature = "cuda"))]
                    grid_dim: (E as u32, 1, 1),
                    #[cfg(feature = "cuda")]
                    block_dim: (threads as u32, 1, 1),
                    #[cfg(not(feature = "cuda"))]
                    block_dim: (TOPK as u32 * 32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn grouped_gate_up(
        &mut self,
        format: usize,
        weights: MmvqWeights,
        arena: &Buffer<f32>,
        x: u32,
        stride: i32,
        tokens: usize,
        proj_y: usize,
        act: &mut Buffer<f32>,
        perm: &Buffer<u32>,
        tiles: &Buffer<u32>,
        count: &Buffer<u32>,
        beta: f32,
        linear_beta: f32,
    ) -> Result<()> {
        debug_assert!((2..=MAX_GROUPED_TOKENS).contains(&tokens));
        let stream = &self.stream;
        unsafe {
            stream
                .launch_builder(&self.quantize_x_batch)
                .arg(arena)
                .arg(&x)
                .arg(&stride)
                .arg(&mut self.scratch)
                .launch(grid((E / GROUP_COLS).div_ceil(16), tokens))?;
            stream
                .launch_builder(&self.grouped_gu[format])
                .arg(&weights.stack)
                .arg(&weights.table)
                .arg(&weights.scale)
                .arg(&self.scratch)
                .arg(act)
                .arg(perm)
                .arg(tiles)
                .arg(count)
                .arg(&beta)
                .arg(&linear_beta)
                .arg(&beta.recip())
                .arg(&linear_beta.recip())
                .launch(grid(FF / 4, proj_y))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn grouped_down(
        &mut self,
        format: usize,
        weights: MmvqWeights,
        assignments: usize,
        proj_y: usize,
        act: &Buffer<f32>,
        out: &mut Buffer<f32>,
        perm: &Buffer<u32>,
        tiles: &Buffer<u32>,
        count: &Buffer<u32>,
    ) -> Result<()> {
        debug_assert!(assignments <= MAX_GROUPED_TOKENS * TOPK);
        unsafe {
            self.stream
                .launch_builder(&self.quantize_situ)
                .arg(act)
                .arg(&mut self.scratch)
                .launch(grid((FF / GROUP_COLS).div_ceil(16), assignments))?;
            self.stream
                .launch_builder(self.grouped_down[format].as_ref().expect("format with a grouped decode kernel"))
                .arg(&weights.stack)
                .arg(&weights.table)
                .arg(&self.scratch)
                .arg(out)
                .arg(perm)
                .arg(tiles)
                .arg(count)
                .launch(grid(E / 4, proj_y))?;
        }
        Ok(())
    }

    fn quantize_down(&mut self, act: &Buffer<f32>) -> Result<()> {
        unsafe {
            self.stream
                .launch_builder(&self.quantize_situ)
                .arg(act)
                .arg(&mut self.scratch)
                .launch(grid((FF / GROUP_COLS).div_ceil(16), TOPK))?;
        }
        Ok(())
    }
}

/// The CUDA decode gate_up variants, as (kernel suffix, rows per block); all are bit-identical.
/// `""` is the loads-first kernel of 2026-12-04, `"_ref"` the one before it, and `"_r1"` the
/// lane-per-group kernel of 2026-12-05 (gate+up v2, DECODE_SHORTCTX.md section 14).
pub(crate) const GU_VARIANTS: [(&str, usize); 3] = [("", 16), ("_ref", 16), ("_r1", 16)];

/// The CUDA default is `_r1`. `INK_MMVQ_GU=v1|ref|r1` picks another variant for A/B runs
/// (`v1` = the 2026-12-04 kernel); `INK_MMVQ_GU_REF=1` is `ref`. HIP has one kernel.
fn gu_kernel() -> (&'static str, usize) {
    if !cfg!(feature = "cuda") {
        return ("", 4);
    }
    let name = if std::env::var_os("INK_MMVQ_GU_REF").is_some_and(|v| v == "1") {
        "ref".to_string()
    } else {
        std::env::var("INK_MMVQ_GU").unwrap_or_default()
    };
    let suffix = match name.trim() {
        "" => "_r1",
        "v1" => "",
        other => match GU_VARIANTS.iter().find(|(s, _)| s.strip_prefix('_') == Some(other)) {
            Some((s, _)) => *s,
            None => {
                eprintln!("[inkspren] INK_MMVQ_GU={other:?} is not a gate_up variant; using r1");
                "_r1"
            }
        },
    };
    if !name.trim().is_empty() {
        eprintln!("[inkspren] decode gate_up: k_mmvq_gu_*{suffix} (INK_MMVQ_GU={})", name.trim());
    }
    *GU_VARIANTS.iter().find(|(s, _)| *s == suffix).expect("listed variant")
}

/// The CUDA decode down + post variants, as (kernel suffix, output rows per block); all are
/// bit-identical. `""` is the 2-row kernel (v1); `"_r<R>"` read R rows per block (lever 8 item 4,
/// DECODE_ITEMS.md). The default is `_r4` (fastest in-stream, 2026-12-12).
pub(crate) const DOWN_POST_VARIANTS: [(&str, usize); 6] =
    [("", 2), ("_r4", 4), ("_r6", 6), ("_r8", 8), ("_r12", 12), ("_r16", 16)];

/// `INK_MMVQ_DOWN=v1|r4|r6|r8|r12|r16` picks the CUDA down + post kernel for A/B runs.
fn down_post_kernel() -> (&'static str, usize) {
    if !cfg!(feature = "cuda") {
        return ("", 1);
    }
    let name = std::env::var("INK_MMVQ_DOWN").unwrap_or_default();
    let suffix = match name.trim() {
        "" => "_r4",
        "v1" => "",
        other => match DOWN_POST_VARIANTS.iter().find(|(s, _)| s.strip_prefix('_') == Some(other)) {
            Some((s, _)) => *s,
            None => {
                eprintln!("[inkspren] INK_MMVQ_DOWN={other:?} is not a down variant; using r4");
                "_r4"
            }
        },
    };
    if !name.trim().is_empty() {
        eprintln!("[inkspren] decode down: k_mmvq_down_post_*{suffix} (INK_MMVQ_DOWN={})", name.trim());
    }
    *DOWN_POST_VARIANTS.iter().find(|(s, _)| *s == suffix).expect("listed variant")
}

fn grid(rows: usize, slots: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (rows as u32, slots as u32, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::DevicePtr;

    const GU_BYTES: [usize; 4] = [66, 74, 82, 98];
    const IQ4: [i32; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    const FP4: [i32; 8] = [0, 1, 2, 3, 4, 6, 8, 12];
    const ROUTES: [usize; TOPK] = [6, 2, 0, 7, 1, 5, 3, 4];

    struct Group {
        q: [i32; 32],
        ds: u32,
    }

    fn fp16(x: f32) -> u16 {
        let sign = ((x.to_bits() >> 16) & 0x8000) as u16;
        let magnitude = f64::from(x.abs());
        if magnitude == 0.0 {
            return sign;
        }
        if magnitude >= 65520.0 {
            return sign | 0x7c00;
        }
        let e = ((x.to_bits() >> 23) & 255) as i32 - 127;
        let step = 2f64.powi(e.max(-14) - 10);
        let mantissa = (magnitude / step).round_ties_even() as u16;
        sign | if e < -14 {
            mantissa
        } else {
            (((e + 14) as u16) << 10) + mantissa
        }
    }

    fn from_half(bits: u16) -> f64 {
        let e = (bits >> 10) & 31;
        let m = bits & 1023;
        let x = if e == 0 {
            f64::from(m) * 2f64.powi(-24)
        } else if e == 31 {
            if m == 0 {
                f64::INFINITY
            } else {
                f64::NAN
            }
        } else {
            f64::from(1024 + m) * 2f64.powi(i32::from(e) - 25)
        };
        if bits & 0x8000 == 0 {
            x
        } else {
            -x
        }
    }

    fn quantize(input: &[f32]) -> Vec<Group> {
        input
            .as_chunks::<32>()
        .0
        .iter()
            .map(|x| {
                let max = x.iter().fold(0.0f32, |a, b| a.max(b.abs()));
                let d = max / 127.0;
                let q = std::array::from_fn(|i| {
                    if max == 0.0 {
                        0
                    } else {
                        let y = if d > 0.0 {
                            x[i] / d
                        } else {
                            x[i] / max * 127.0
                        };
                        (y.round() as i32).clamp(-127, 127)
                    }
                });
                let ds = u32::from(fp16(d)) | (u32::from(fp16(d * q.iter().sum::<i32>() as f32)) << 16);
                Group { q, ds }
            })
            .collect()
    }

    fn groups_words(g: &[Group]) -> Vec<u32> {
        g.iter()
            .flat_map(|x| {
                let mut words = [0; 9];
                words[0] = x.ds;
                for (n, y) in x.q.as_chunks::<4>().0.iter().enumerate() {
                    words[n + 1] = u32::from_le_bytes(std::array::from_fn(|i| y[i] as u8));
                }
                words
            })
            .collect()
    }

    fn tables() -> [Vec<u64>; 4] {
        let src = include_str!("../kernels/routed_codebooks.h");
        ["iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs"].map(|name| {
            let values = src.split_once(&format!("grid_{name}[")).unwrap().1;
            let values = values.split_once('{').unwrap().1.split_once('}').unwrap().0;
            values
                .split(',')
                .filter_map(|x| {
                    let x = x.split_whitespace().next()?;
                    Some(
                        u64::from_str_radix(
                            x.strip_prefix("0x")
                                .unwrap()
                                .trim_end_matches(['U', 'L', 'u', 'l']),
                            16,
                        )
                        .unwrap(),
                    )
                })
                .collect()
        })
    }

    fn half(b: &[u8]) -> f64 {
        from_half(u16::from_le_bytes(b[..2].try_into().unwrap()))
    }

    fn gu_row(bytes: &[u8], q: &[Group], ty: usize, tables: &[Vec<u64>; 4]) -> f64 {
        let sizes = GU_BYTES[ty];
        let mut all = 0.0;
        for (b, x) in bytes.chunks_exact(sizes).zip(q.as_chunks::<8>().0.iter()) {
            for (g, rhs) in x.iter().enumerate() {
                let mut dot = [0; 2];
                let mut scale = [0; 2];
                let aux = if ty == 0 || ty == 3 {
                    let p = if ty == 0 { 6 + g * 8 } else { 66 + g * 4 };
                    u32::from_le_bytes(b[p..p + 4].try_into().unwrap())
                } else {
                    0
                };
                for j in 0..32 {
                    let a = g * 4 + j / 8;
                    let within = j % 8;
                    let split = j / 16;
                    let u = u16::from_le_bytes(b[2 + 2 * a..4 + 2 * a].try_into().unwrap()) as usize;
                    let (word, mut sign, nibble) = match ty {
                        0 => (
                            tables[ty][b[2 + g * 8 + j / 8] as usize],
                            (aux >> (j / 8 * 7)) as usize & 127,
                            aux >> 28,
                        ),
                        1 => (
                            tables[ty][u & 511],
                            u >> 9,
                            u32::from(b[66 + g] >> (4 * split) & 15),
                        ),
                        2 => {
                            let hi = (b[66 + g] >> (2 * (j / 8))) & 3;
                            (
                                tables[ty][usize::from(b[2 + a]) + 256 * usize::from(hi)],
                                usize::from(b[34 + a]),
                                u32::from(b[74 + g] >> (4 * split) & 15),
                            )
                        }
                        3 => {
                            let index = b[2 + 2 * a + within / 4] as usize;
                            (
                                tables[ty][index],
                                (aux >> (j / 8 * 7)) as usize & 127,
                                aux >> 28,
                            )
                        }
                        _ => unreachable!(),
                    };
                    if ty != 2 {
                        sign |= (sign.count_ones() as usize & 1) << 7;
                    }
                    let position = if ty == 3 { within % 4 } else { within };
                    let magnitude = (word >> (8 * position)) as u8 as i32;
                    let product = magnitude * rhs.q[j];
                    dot[split] += if sign & (1 << within) == 0 {
                        product
                    } else {
                        -product
                    };
                    scale[split] = nibble as i32;
                }
                let sum = dot[0] + dot[1];
                let scaled = match ty {
                    0 => sum * (2 * scale[0] + 1) / 8,
                    3 => (scale[0] * sum + sum / 2) / 2,
                    _ => (scale[0] * dot[0] + scale[1] * dot[1] + sum / 2) / 4,
                };
                all += f64::from(scaled) * half(b) * from_half(rhs.ds as u16);
            }
        }
        all
    }

    fn down_row(bytes: &[u8], q: &[Group], ty: usize) -> f64 {
        let mut sum = 0.0;
        if ty == 2 {
            for g in 0..q.len() / 2 {
                let b = &bytes[g * 18..(g + 1) * 18];
                let d = half(b);
                for sub in 0..2 {
                    let rhs = &q[g * 2 + sub];
                    let dot: i32 = (0..32)
                        .map(|i| {
                            let j = sub * 32 + i;
                            let lv = (((b[2 + j / 4] >> (2 * (j % 4))) & 3) as i32) - 1;
                            lv * rhs.q[i]
                        })
                        .sum();
                    sum += f64::from(dot) * d * from_half(rhs.ds as u16);
                }
            }
            return sum;
        }
        for (g, rhs) in q.iter().enumerate() {
            if ty == 1 {
                let b = &bytes[g * 18..g * 18 + 18];
                let dot: i32 = (0..32)
                    .map(|i| {
                        let code = (b[2 + i % 16] >> (4 * (i / 16))) & 15;
                        IQ4[code as usize] * rhs.q[i]
                    })
                    .sum();
                sum += f64::from(dot) * half(b) * from_half(rhs.ds as u16);
            } else {
                let b = &bytes[g / 2 * 36..(g / 2 + 1) * 36];
                for sub in 0..2 {
                    let k = g % 2 * 2 + sub;
                    let sb = b[k];
                    let exponent = (sb >> 3) & 15;
                    let m = sb & 7;
                    let scale = match (sb, exponent) {
                        (127, _) => 0.0,
                        (_, 0) => f64::from(m) / 1024.0,
                        (_, e) => f64::from(8 + m) * 2f64.powi(i32::from(e) - 11),
                    };
                    let dot: i32 = (0..16)
                        .map(|i| {
                            let code = (b[4 + k * 8 + i % 8] >> (4 * (i / 8))) & 15;
                            let value = FP4[(code & 7) as usize];
                            (if code < 8 { value } else { -value }) * rhs.q[sub * 16 + i]
                        })
                        .sum();
                    sum += f64::from(dot) * scale * from_half(rhs.ds as u16);
                }
            }
        }
        sum
    }

    fn pattern(data: &mut [u8], size: usize, row: usize, id: usize, nvfp4: bool) {
        for (block, b) in data.chunks_exact_mut(size).enumerate() {
            for (k, v) in b.iter_mut().enumerate() {
                *v = (id.wrapping_mul(23) + row.wrapping_mul(17) + block * 27 + k * k * 11 + 29 * k)
                    as u8;
            }
            if nvfp4 {
                b[..4].copy_from_slice(&[51, 48, 55, 127]);
            } else {
                b[..2].copy_from_slice(&0x1c00u16.to_le_bytes());
            }
        }
    }

    /// Every CUDA decode gate_up variant (`GU_VARIANTS`) must match the oldest one
    /// (`k_mmvq_gu_*_ref`) bit for bit, on random weights for every row of every routed expert,
    /// in all five formats.
    #[test]
    #[ignore = "requires an exclusive supported GPU lease"]
    fn gate_up_matches_reference() -> Result<()> {
        if !cfg!(feature = "cuda") {
            return Ok(());
        }
        let ctx = crate::driver::new_context(crate::driver::device_ordinal()?)?;
        crate::driver::validate_device(&ctx)?;
        let stream = ctx.default_stream();
        let mut op = RoutedMmvq::new(&stream)?;
        let module = crate::driver::load_module(
            stream.context(),
            include_bytes!(concat!(env!("OUT_DIR"), "/routed_mmvq.module")),
        )?;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let scales: [f32; 8] = std::array::from_fn(|id| 0.75 + id as f32 / 16.0);
        let dev_scales = stream.clone_htod(&scales)?;
        let scale = dev_scales.device_ptr(&stream).0 as u64;
        let x = 16usize;
        let routes = E + 32;
        let mut arena = vec![0.0f32; E + 64];
        for v in &mut arena[x..x + E] {
            *v = ((next() % 20001) as f32 - 10000.0) / 4096.0;
        }
        arena[x + 40..x + 72].fill(0.0);
        for (i, &id) in ROUTES.iter().enumerate() {
            arena[routes + i] = id as f32;
            arena[routes + TOPK + i] = (i + 1) as f32 / 32.0;
        }
        let arena = stream.clone_htod(&arena)?;
        let mut act = stream.alloc_zeros::<f32>(FF * TOPK)?;
        let mut act_ref = stream.alloc_zeros::<f32>(FF * TOPK)?;
        let (beta, lbeta) = (7.0f32, 3.0f32);
        for (fi, format) in GuFormat::ALL.into_iter().enumerate() {
            let block = [66usize, 74, 82, 98, 50][fi];
            let rb = E / 256 * block;
            let mut data = vec![0u8; TOPK * E * rb];
            for b in data.chunks_exact_mut(block) {
                for v in b.iter_mut() {
                    *v = next() as u8;
                }
                // A finite block scale, +-2^-10..2^-4.
                let bits = (next() as u16 & 0x83ff) | ((5 + (next() % 7) as u16) << 10);
                b[..2].copy_from_slice(&bits.to_le_bytes());
            }
            let dev = stream.clone_htod(&data)?;
            let w = MmvqWeights { stack: dev.device_ptr(&stream).0 as u64, table: 0, scale };
            // The default kernel through gate_up, which also quantizes x into op.scratch.
            unsafe {
                op.gate_up(fi, w, &arena, x as u32, routes as u32, &mut act, beta, lbeta)?;
            }
            let suffix = format.suffix();
            let launch = |name: &str, rows: usize, out: &mut Buffer<f32>| -> Result<()> {
                let f = module.load_function(&format!("k_mmvq_gu_{suffix}{name}"))?;
                unsafe {
                    stream
                        .launch_builder(&f)
                        .arg(&w.stack)
                        .arg(&w.table)
                        .arg(&w.scale)
                        .arg(&arena)
                        .arg(&(routes as u32))
                        .arg(&op.scratch)
                        .arg(out)
                        .arg(&beta)
                        .arg(&lbeta)
                        .arg(&beta.recip())
                        .arg(&lbeta.recip())
                        .launch(grid(FF / rows, TOPK))?;
                }
                Ok(())
            };
            launch("_ref", 16, &mut act_ref)?;
            let expected = stream.clone_dtoh(&act_ref)?;
            assert!(expected.iter().all(|v| v.is_finite()), "{suffix}: reference not finite");
            let check = |what: &str, seen: Vec<f32>| {
                let diff = expected.iter().zip(&seen).position(|(a, b)| a.to_bits() != b.to_bits());
                if let Some(i) = diff {
                    panic!("{suffix}{what}: first difference at {i}: {} vs reference {}", seen[i], expected[i]);
                }
            };
            check(" (default)", stream.clone_dtoh(&act)?);
            for (name, rows) in GU_VARIANTS {
                if name == "_ref" {
                    continue;
                }
                stream.memset_zeros(&mut act)?;
                launch(name, rows, &mut act)?;
                check(name, stream.clone_dtoh(&act)?);
            }
        }
        Ok(())
    }

    /// Every CUDA decode down + post variant (`DOWN_POST_VARIANTS`) must match the 2-row v1
    /// kernel bit for bit: the routed sums, the post outputs, the conv history and the failure
    /// flag, on random weights for every row, in all three down formats, through the address
    /// table and the stack, with valid routes and with one invalid route.
    #[test]
    #[ignore = "requires an exclusive supported GPU lease"]
    fn down_post_matches_v1() -> Result<()> {
        if !cfg!(feature = "cuda") {
            return Ok(());
        }
        let ctx = crate::driver::new_context(crate::driver::device_ordinal()?)?;
        crate::driver::validate_device(&ctx)?;
        let stream = ctx.default_stream();
        let mut op = RoutedMmvq::new(&stream)?;
        let module = crate::driver::load_module(
            stream.context(),
            include_bytes!(concat!(env!("OUT_DIR"), "/routed_mmvq.module")),
        )?;
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let scales: Vec<f32> = (0..TOPK).map(|id| 0.75 + id as f32 / 16.0).collect();
        let dev_scales = stream.clone_htod(&scales)?;
        let scale = dev_scales.device_ptr(&stream).0 as u64;
        let input: Vec<f32> = (0..TOPK * FF)
            .map(|_| ((next() % 20001) as f32 - 10000.0) / 4096.0)
            .collect();
        let act = stream.clone_htod(&input)?;
        let taps: Vec<f32> = (0..4 * E).map(|_| ((next() % 2001) as f32 - 1000.0) / 1024.0).collect();
        let pb = stream.clone_htod(&taps.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<u8>>())?;
        let history: Vec<f32> = (0..3 * E).map(|_| ((next() % 2001) as f32 - 1000.0) / 512.0).collect();
        let residual: Vec<f32> = (0..E).map(|_| ((next() % 2001) as f32 - 1000.0) / 256.0).collect();
        let (sum_off, out_off) = (2 * TOPK + E, 2 * TOPK + 2 * E);
        let post = PostOffsets {
            history: 0,
            convw: 0,
            residual: (2 * TOPK) as u32,
            out: out_off as u32,
        };
        for (fi, format) in DownFormat::ALL.into_iter().filter(|f| *f != DownFormat::Tcq9).enumerate() {
            let (block, rb) = match fi {
                0 => (36usize, 648usize),
                1 => (18, 648),
                _ => (18, 324),
            };
            let mut data = vec![0u8; TOPK * E * rb];
            for b in data.chunks_exact_mut(block) {
                for v in b.iter_mut() {
                    *v = next() as u8;
                }
                if block == 18 {
                    // A finite block scale, +-2^-10..2^-4.
                    let bits = (next() as u16 & 0x83ff) | ((5 + (next() % 7) as u16) << 10);
                    b[..2].copy_from_slice(&bits.to_le_bytes());
                }
            }
            let dev = stream.clone_htod(&data)?;
            let stack = dev.device_ptr(&stream).0 as u64;
            let addrs: Vec<u64> = (0..TOPK)
                .flat_map(|id| [0u64, stack + (id * E * rb) as u64])
                .collect();
            let dev_table = stream.clone_htod(&addrs)?;
            let table = dev_table.device_ptr(&stream).0 as u64;
            let suffix = format.suffix();
            for (case, invalid_slot) in [None, Some(3usize)].into_iter().enumerate() {
                let mut fused = vec![0.0f32; 3 * E + 2 * TOPK];
                for (i, &id) in ROUTES.iter().enumerate() {
                    fused[i] = if Some(i) == invalid_slot { -1.0 } else { id as f32 };
                    fused[TOPK + i] = (i + 1) as f32 / 32.0;
                }
                fused[2 * TOPK..2 * TOPK + E].copy_from_slice(&residual);
                for use_table in [false, true] {
                    let w = MmvqWeights { stack, table: if use_table { table } else { 0 }, scale };
                    let mut run = |name: &str, rows: usize| -> Result<(Vec<f32>, Vec<f32>, Vec<u32>)> {
                        let mut arena = stream.clone_htod(&fused)?;
                        let mut cs = stream.clone_htod(&history)?;
                        let mut failed = stream.alloc_zeros::<u32>(1)?;
                        // quantize_down writes op.scratch, as down_post does before its kernel.
                        op.quantize_down(&act)?;
                        let f = module.load_function(&format!("k_mmvq_down_post_{suffix}{name}"))?;
                        unsafe {
                            stream
                                .launch_builder(&f)
                                .arg(&w.stack)
                                .arg(&w.table)
                                .arg(&w.scale)
                                .arg(&mut arena)
                                .arg(&0u32)
                                .arg(&(sum_off as u32))
                                .arg(&op.scratch)
                                .arg(&mut failed)
                                .arg(&pb)
                                .arg(&mut cs)
                                .arg(&post)
                                .launch(LaunchConfig {
                                    grid_dim: ((E / rows) as u32, 1, 1),
                                    block_dim: ((TOPK * (FF / GROUP_COLS)) as u32, 1, 1),
                                    shared_mem_bytes: 0,
                                })?;
                        }
                        Ok((stream.clone_dtoh(&arena)?, stream.clone_dtoh(&cs)?, stream.clone_dtoh(&failed)?))
                    };
                    let (ea, ec, ef) = run("", 2)?;
                    if invalid_slot.is_none() {
                        assert!(ea[sum_off..].iter().all(|v| v.is_finite()), "{suffix}: v1 not finite");
                        assert_eq!(ef, [0]);
                    } else {
                        assert_eq!(ef, [1], "{suffix}: invalid route not flagged");
                    }
                    for (name, rows) in DOWN_POST_VARIANTS {
                        if name.is_empty() {
                            continue;
                        }
                        let (sa, sc, sf) = run(name, rows)?;
                        let what = format!("{suffix}{name} case {case} table {use_table}");
                        if let Some(i) = ea.iter().zip(&sa).position(|(a, b)| a.to_bits() != b.to_bits()) {
                            panic!("{what}: arena differs at {i}: {} vs v1 {}", sa[i], ea[i]);
                        }
                        if let Some(i) = ec.iter().zip(&sc).position(|(a, b)| a.to_bits() != b.to_bits()) {
                            panic!("{what}: conv history differs at {i}: {} vs v1 {}", sc[i], ec[i]);
                        }
                        assert_eq!(sf, ef, "{what}: failure flag");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn q8_reference_handles_exact_ties_and_zero() {
        let mut input = [0.; 64];
        input[32..39].copy_from_slice(&[127., -127., 0.5, -0.5, 1.5, -1.5, -0.]);
        let q = quantize(&input);
        assert_eq!(q[0].q, [0; 32]);
        assert_eq!(q[0].ds, 0);
        assert_eq!(q[1].q[..7], [127, -127, 1, -1, 2, -2, 0]);
        assert_eq!(groups_words(&q)[9], 0x00003c00);
        assert_eq!(groups_words(&q)[10], 0xff01817f);
    }

    #[test]
    #[ignore = "requires an exclusive supported GPU lease"]
    fn integer_oracle_on_device() -> Result<()> {
        let ctx = crate::driver::new_context(crate::driver::device_ordinal()?)?;
        crate::driver::validate_device(&ctx)?;
        let stream = ctx.default_stream();
        let mut op = RoutedMmvq::new(&stream)?;
        let scales: [f32; 8] = std::array::from_fn(|id| 1.0 + id as f32 / 32.0);
        let dev_scales = stream.clone_htod(&scales)?;
        let scale = dev_scales.device_ptr(&stream).0 as u64;
        let mut arena = vec![-777.0; E + 64];
        let x = 16;
        let routes = E + 32;
        for (i, v) in arena[x..x + E].iter_mut().enumerate() {
            *v = ((i * 19 % 187) as f32 - 93.0) / 16384.0;
        }
        arena[x + 15..x + 48].fill(0.0);
        for (i, &id) in ROUTES.iter().enumerate() {
            arena[routes + i] = id as f32;
        }
        let q = quantize(&arena[x..x + E]);
        for (slot, v) in arena[routes + TOPK..routes + 2 * TOPK]
            .iter_mut()
            .enumerate()
        {
            *v = (slot + 1) as f32 / 32.0;
        }
        let route_and_weights = arena[routes..routes + 2 * TOPK].to_vec();
        let arena = stream.clone_htod(&arena)?;
        let mut act = stream.alloc_zeros(FF * TOPK)?;
        let mut out = stream.alloc_zeros(E * TOPK)?;
        let codebooks = tables();
        assert_eq!(codebooks.each_ref().map(|x| x.len()), [256, 512, 1024, 256]);
        let sample = [0, 1, 17, FF / 2, FF - 1];
        for (ty, block) in GU_BYTES.into_iter().enumerate() {
            let rb = E / 256 * block;
            let mut data = vec![0u8; TOPK * E * rb];
            for id in 0..TOPK {
                for i in sample.into_iter().flat_map(|j| [j, j + FF]) {
                    let p = (id * E + i) * rb;
                    pattern(&mut data[p..p + rb], block, i, id, false);
                }
            }
            let dev = stream.clone_htod(&data)?;
            let stack = dev.device_ptr(&stream).0 as u64;
            unsafe {
                op.gate_up(
                    ty,
                    MmvqWeights {
                        stack,
                        table: 0,
                        scale,
                    },
                    &arena,
                    x as u32,
                    routes as u32,
                    &mut act,
                    7.0,
                    7.0,
                )?;
            }
            assert_eq!(
                stream.clone_dtoh(&op.scratch.slice(..q.len() * 9))?,
                groups_words(&q)
            );
            let observed = stream.clone_dtoh(&act)?;
            for (slot, id) in ROUTES.into_iter().enumerate() {
                for i in sample {
                    let row = |r| {
                        let p = (id * E + r) * rb;
                        gu_row(&data[p..p + rb], &q, ty, &codebooks) * f64::from(scales[id])
                    };
                    let g = row(i);
                    let u = row(i + FF);
                    let expected = 49.0 * (g / 7.0).tanh() * (u / 7.0).tanh() / (1.0 + (-g).exp());
                    let seen = f64::from(observed[slot * FF + i]);
                    assert!(
                        (seen - expected).abs() <= 3e-6 + expected.abs() * 3e-5,
                        "GU {ty} slot {slot} row {i}: {seen} != {expected}"
                    );
                }
            }
        }
        let input: Vec<f32> = (0..TOPK * FF)
            .map(|i| ((i * 19 % 263) as f32 - 131.0) / 16384.0 * (1 + i / FF) as f32)
            .collect();
        stream.memcpy_htod(&input, &mut act)?;
        let q = quantize(&input);
        let words = groups_words(&q);
        let words = if cfg!(feature = "cuda") {
            words
                .as_chunks::<{ FF / GROUP_COLS * GROUP_WORDS }>()
            .0
            .iter()
                .flat_map(|route| {
                    (0..GROUP_WORDS).flat_map(move |word| route.iter().skip(word).step_by(GROUP_WORDS))
                })
                .copied()
                .collect()
        } else {
            words
        };
        let residual = vec![0.25f32; E];
        let weights = [0.125f32, -0.25, 0.375, 0.5];
        let pb = stream.clone_htod(
            &weights
                .into_iter()
                .cycle()
                .take(E * 4)
                .flat_map(f32::to_ne_bytes)
                .collect::<Vec<_>>(),
        )?;
        let history: Vec<f32> = [0.25, -0.5, 0.75].into_iter().cycle().take(3 * E).collect();
        let mut fused = vec![0.0; 3 * E + 2 * TOPK];
        fused[..2 * TOPK].copy_from_slice(&route_and_weights);
        fused[2 * TOPK..2 * TOPK + E].copy_from_slice(&residual);
        let mut fused = stream.clone_htod(&fused)?;
        let mut cs = stream.clone_htod(&history)?;
        let mut failed = stream.alloc_zeros(1)?;
        for ty in 0..2 {
            let block = if ty == 0 { 36 } else { 18 };
            let rb = 648;
            let mut data = vec![0u8; TOPK * E * rb];
            for id in 0..TOPK {
                for i in [0, 1, 17, E / 2, E - 1] {
                    let p = (id * E + i) * rb;
                    pattern(&mut data[p..p + rb], block, i, id, ty == 0);
                }
            }
            let dev = stream.clone_htod(&data)?;
            let stack = dev.device_ptr(&stream).0 as u64;
            unsafe {
                op.down(
                    ty,
                    MmvqWeights {
                        stack,
                        table: 0,
                        scale: 0,
                    },
                    &arena,
                    routes as u32,
                    &act,
                    &mut out,
                )?;
            }
            assert_eq!(stream.clone_dtoh(&op.scratch.slice(..words.len()))?, words);
            let observed = stream.clone_dtoh(&out)?;
            for (slot, id) in ROUTES.into_iter().enumerate() {
                for i in [0, 1, 17, E / 2, E - 1] {
                    let p = (id * E + i) * rb;
                    let expected = down_row(
                        &data[p..p + rb],
                        &q[slot * FF / 32..(slot + 1) * FF / 32],
                        ty,
                    );
                    let seen = f64::from(observed[slot * E + i]);
                    assert!(
                        (seen - expected).abs() <= 3e-6 + expected.abs() * 3e-5,
                        "down {ty} slot {slot} row {i}: {seen} != {expected}"
                    );
                }
            }
            stream.memcpy_htod(&history, &mut cs)?;
            let sum_off = 2 * TOPK + E;
            let out_off = sum_off + E;
            unsafe {
                op.down_post(
                    ty,
                    MmvqWeights {
                        stack,
                        table: 0,
                        scale,
                    },
                    &mut fused,
                    0,
                    sum_off as u32,
                    &act,
                    &mut failed,
                    &pb,
                    &mut cs,
                    PostOffsets {
                        history: 0,
                        convw: 0,
                        residual: (2 * TOPK) as u32,
                        out: out_off as u32,
                    },
                )?;
            }
            assert_eq!(stream.clone_dtoh(&op.scratch.slice(..words.len()))?, words);
            assert_eq!(stream.clone_dtoh(&failed)?, [0]);
            let fused_out = stream.clone_dtoh(&fused)?;
            let cs_out = stream.clone_dtoh(&cs)?;
            for i in 0..E {
                let mut terms = ROUTES.into_iter().enumerate().map(|(slot, id)| {
                    (observed[slot * E + i] * scales[id]) * ((slot + 1) as f32 / 32.0)
                });
                let first = terms.next().unwrap();
                let sum = terms.fold(first, |a, b| a + b);
                assert_eq!(
                    fused_out[sum_off + i].to_bits(),
                    sum.to_bits(),
                    "fused sum {ty} row {i}"
                );
                let [h0, h1, h2] = <[f32; 3]>::try_from(&history[3 * i..3 * i + 3]).unwrap();
                let conv = weights[0] * h0 + weights[1] * h1 + weights[2] * h2 + weights[3] * sum;
                let expected = residual[i] + (sum + conv) * 0.447_213_6;
                assert!((fused_out[out_off + i] - expected).abs() <= f32::EPSILON);
                assert_eq!(
                    <[f32; 3]>::try_from(&cs_out[3 * i..3 * i + 3])
                        .unwrap()
                        .map(f32::to_bits),
                    [h1.to_bits(), h2.to_bits(), sum.to_bits()]
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an exclusive supported GPU lease"]
    fn grouped_down_oracle_on_device() -> Result<()> {
        let ctx = crate::driver::new_context(crate::driver::device_ordinal()?)?;
        crate::driver::validate_device(&ctx)?;
        let stream = ctx.default_stream();
        let mut op = RoutedMmvq::new(&stream)?;
        // Cover tile counts 1, 2, 3, and 4 across multiple tokens and experts.
        // Experts:
        //   0 -> 4 assignments (tile count 4)
        //   1 -> 3 assignments (tile count 3)
        //   2 -> 2 assignments (tile count 2)
        //   3 -> 1 assignment  (tile count 1)
        //   4..8 -> 2..4 assignments across tokens=2..4
        let n_experts = 8usize;
        let sample_rows = [0, 1, 17, E / 2, E - 1];
        for tokens in [2usize, 3, 4] {
            let assignments = tokens * TOPK;
            let mut perm = Vec::with_capacity(assignments);
            let mut tiles_u32 = Vec::<u32>::new();
            let mut expert_buckets: Vec<Vec<u32>> = vec![Vec::new(); n_experts];
            for tok in 0..tokens {
                for slot in 0..TOPK {
                    let a = (tok * TOPK + slot) as u32;
                    let ex = match tok {
                        0 => slot,                 // 0..7
                        1 => [0, 1, 2, 0, 1, 4, 5, 6][slot],
                        2 => [0, 1, 0, 2, 4, 5, 6, 7][slot],
                        _ => [0, 1, 4, 5, 6, 7, 2, 0][slot],
                    };
                    expert_buckets[ex].push(a);
                }
            }
            let mut tile_count_val = 0u32;
            for (ex, list) in expert_buckets.iter().enumerate() {
                let first = perm.len() as u32;
                perm.extend_from_slice(list);
                for chunk in list.chunks(4).enumerate() {
                    let (ci, c) = chunk;
                    tiles_u32.push(ex as u32);
                    tiles_u32.push(first + (ci * 4) as u32);
                    tiles_u32.push(c.len() as u32);
                    tile_count_val += 1;
                }
            }
            let dev_perm = stream.clone_htod(&perm)?;
            let dev_tiles = stream.clone_htod(&tiles_u32)?;
            let dev_count = stream.clone_htod(&[tile_count_val])?;
            let input: Vec<f32> = (0..assignments * FF)
                .map(|i| (((i * 19 + i / FF * 7) % 263) as f32 - 131.0) / 16384.0)
                .collect();
            let q = quantize(&input);
            let act = stream.clone_htod(&input)?;
            let mut out = stream.alloc_zeros(assignments * E)?;
            for ty in 0..3 {
                let (block, rb) = match ty {
                    0 => (36usize, 648usize),
                    1 => (18usize, 648usize),
                    _ => (18usize, 324usize),
                };
                let mut data = vec![0u8; n_experts * E * rb];
                for id in 0..n_experts {
                    for &r in &sample_rows {
                        let p = (id * E + r) * rb;
                        pattern(&mut data[p..p + rb], block, r, id, ty == 0);
                    }
                }
                let dev = stream.clone_htod(&data)?;
                let stack = dev.device_ptr(&stream).0 as u64;
                // Build an indirect ExpertAddress table too ([gu=0, down=stack + id*expert_bytes]).
                let expert_bytes = E * rb;
                let mut addrs = Vec::with_capacity(n_experts * 2);
                for id in 0..n_experts {
                    addrs.push(0u64);
                    addrs.push(stack + (id * expert_bytes) as u64);
                }
            let dev_table = stream.clone_htod(&addrs)?;
            let table = dev_table.device_ptr(&stream).0 as u64;
            for &use_table in &[false, true] {
                    stream.memset_zeros(&mut out)?;
                    unsafe {
                        op.grouped_down(
                            ty,
                            MmvqWeights {
                                stack,
                                table: if use_table { table } else { 0 },
                                scale: 0,
                            },
                            assignments,
                            tile_count_val as usize,
                            &act,
                            &mut out,
                            &dev_perm,
                            &dev_tiles,
                            &dev_count,
                        )?;
                    }
                    let observed = stream.clone_dtoh(&out)?;
                    for (ex, list) in expert_buckets.iter().enumerate() {
                        for &a in list {
                            let slot = a as usize;
                            for &r in &sample_rows {
                                let p = (ex * E + r) * rb;
                                let expected = down_row(
                                    &data[p..p + rb],
                                    &q[slot * (FF / 32)..(slot + 1) * (FF / 32)],
                                    ty,
                                );
                                let seen = f64::from(observed[slot * E + r]);
                                assert!(
                                    (seen - expected).abs() <= 3e-6 + expected.abs() * 3e-5,
                                    "grouped_down ty={ty} tokens={tokens} table={use_table} ex={ex} asgn={slot} row={r}: {seen} != {expected}"
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
