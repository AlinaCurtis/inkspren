//! Inkling 2 Mini's pinned image preprocessing, in Rust: a compressed PNG or
//! JPEG in, the projector's padded interleaved-RGB F32 tensor out.
//!
//! The rules are the ones the pinned llama.cpp `mtmd` build (b80ec40d,
//! `tools/mtmd/mtmd-image.cpp`, `mtmd_image_preprocessor_inkling2v::preprocess`)
//! applies to the pinned `mmproj-F16.gguf`: whole 20-pixel patches in 2x2 patch
//! grids, a right and bottom pad to that 40-pixel grid, a downsample only when
//! the padded image would exceed the projector's 4096-token budget, and the
//! projector's own `clip.vision.image_mean`/`image_std` normalization. The pad
//! is the normalized value of -1.0 on the 0..255 scale, so it stays negative.
//!
//! Inkling 2's reference processor (`image_processing_inkling2.py`) resizes
//! nothing and normalizes `(v - 127.5) / 127.5`; the budget is the pinned
//! projector's addition, and the two agree pixel for pixel on every image that
//! fits it.
//!
//! Decoding is `image`'s PNG and JPEG readers. It keeps the caller's format
//! instead of sniffing the bytes again, and its decoded dimensions, not the
//! caller's, are what the grid is built from: a payload whose frames disagree
//! with the dimensions its sender declared is refused rather than silently
//! processed at a size the caller never budgeted for. Alpha is dropped, as the
//! projector's `stb_image` call drops it, and a sixteen-bit PNG keeps the high
//! byte of each sample, which is `stb_image`'s reduction; `image`'s own
//! conversion rounds instead, one step away on some values.

use image::{DynamicImage, ImageFormat, ImageReader, RgbImage};

/// The side in pixels of one image token: a 20-pixel patch in a 2x2 grid.
pub(super) const TOKEN_PX: usize = 40;

/// The pinned projector's image-token budget (`set_limit_image_tokens(1, 4096)`).
const MAX_TOKENS: usize = 4096;

/// The largest padded area the projector accepts: the token budget in pixels.
const MAX_PIXELS: usize = MAX_TOKENS * TOKEN_PX * TOKEN_PX;

/// The pad pixel before normalization (`fill_value` of the reference).
const PAD_VALUE: f32 = -1.0;

use super::{Result, VisionErrorKind};

/// The projector's RGB view of a decoded image: `stb_image`'s reductions for the
/// cases `image` converts differently.
fn projector_rgb(decoded: DynamicImage) -> RgbImage {
    match decoded {
        DynamicImage::ImageLuma16(_)
        | DynamicImage::ImageLumaA16(_)
        | DynamicImage::ImageRgb16(_)
        | DynamicImage::ImageRgba16(_) => {
            let rgb = decoded.into_rgb16();
            let raw = rgb
                .as_raw()
                .iter()
                .map(|sample| (sample >> 8) as u8)
                .collect();
            RgbImage::from_raw(rgb.width(), rgb.height(), raw)
                .expect("the decoded buffer matches its dimensions")
        }
        other => other.into_rgb8(),
    }
}

/// One preprocessed image: `pixels` holds `width * height` interleaved RGB F32
/// triples, row-major, right and bottom padded to [`TOKEN_PX`]'s grid.
#[derive(Debug)]
pub(super) struct Prepared {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<f32>,
}

/// Decodes and preprocesses one PNG or JPEG image. `width` and `height` are the
/// dimensions the caller read from the header and sized its buffers for; the
/// decoded frame must agree with them. `mean` and `std` are the projector's
/// per-channel `clip.vision.image_mean`/`image_std` values.
pub(super) fn prepare(
    compressed: &[u8],
    width: u32,
    height: u32,
    format: ImageFormat,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<Prepared> {
    if !matches!(format, ImageFormat::Png | ImageFormat::Jpeg) {
        return Err(VisionErrorKind::UnsupportedPreprocessFormat.into());
    }
    let decoded = ImageReader::with_format(std::io::Cursor::new(compressed), format).decode()?;
    if (decoded.width(), decoded.height()) != (width, height) {
        return Err(VisionErrorKind::DecodedDimensionMismatch {
            decoded_width: decoded.width(),
            decoded_height: decoded.height(),
            declared_width: width,
            declared_height: height,
        }
        .into());
    }

    let target = target_size(width as usize, height as usize);
    let mut rgb = projector_rgb(decoded);
    if (rgb.width() as usize, rgb.height() as usize) != target {
        rgb = resample(&rgb, target.0, target.1);
    }

    // The projector normalizes raw 0..255 samples by mean * 255 and std * 255,
    // in one fused pass that also covers the pad, rather than the 0..1 scale of
    // its u8 entry point; the float operations are kept in that order.
    let mean = mean.map(|value| value * 255.0);
    let std = std.map(|value| value * 255.0);
    let pad = [
        (PAD_VALUE - mean[0]) / std[0],
        (PAD_VALUE - mean[1]) / std[1],
        (PAD_VALUE - mean[2]) / std[2],
    ];

    let content_width = rgb.width() as usize;
    let content_height = rgb.height() as usize;
    let content = rgb.as_raw();
    let out_width = align_up(content_width);
    let out_height = align_up(content_height);
    let mut pixels = Vec::with_capacity(out_width * out_height * 3);
    for y in 0..out_height {
        if y < content_height {
            let row = &content[y * content_width * 3..][..content_width * 3];
            for pixel in row.as_chunks::<3>().0 {
                for channel in 0..3 {
                    pixels.push((f32::from(pixel[channel]) - mean[channel]) / std[channel]);
                }
            }
            for _ in content_width..out_width {
                pixels.extend_from_slice(&pad);
            }
        } else {
            for _ in 0..out_width {
                pixels.extend_from_slice(&pad);
            }
        }
    }
    Ok(Prepared {
        width: out_width,
        height: out_height,
        pixels,
    })
}

/// Bits of fractional precision of the resampler's fixed-point weights.
const PRECISION_BITS: u32 = 22;

/// The half-step bias each pass starts its accumulators with, in fixed point.
const ROUNDING: i64 = 1 << (PRECISION_BITS - 1);

/// The pinned processor's resampler: Pillow-compatible separable bicubic
/// (a = -0.5), 22-bit fixed-point weights, a horizontal pass followed by a
/// vertical pass over an 8-bit intermediate. It mirrors `img_tool::resize_pillow`
/// of the pinned llama.cpp `mtmd` build (b80ec40d, MIT), which is itself adapted
/// from Pillow's `src/libImaging/Resample.c`; a library resampler rounds
/// differently, and the projector's bytes are what the engine has to match.
fn resample(source: &RgbImage, target_width: usize, target_height: usize) -> RgbImage {
    let (source_width, source_height) = (source.width() as usize, source.height() as usize);
    let source_pixels = source.as_raw();
    let (width, height, raw) = match (target_width != source_width, target_height != source_height)
    {
        (true, true) => {
            let horizontal = weights(source_width, target_width);
            let intermediate = resample_horizontal(
                source_pixels,
                source_width,
                source_height,
                target_width,
                &horizontal,
            );
            let vertical = weights(source_height, target_height);
            let raw = resample_vertical(&intermediate, target_width, target_height, &vertical);
            (target_width, target_height, raw)
        }
        (true, false) => {
            let horizontal = weights(source_width, target_width);
            let raw = resample_horizontal(
                source_pixels,
                source_width,
                source_height,
                target_width,
                &horizontal,
            );
            (target_width, source_height, raw)
        }
        (false, true) => {
            let vertical = weights(source_height, target_height);
            let raw = resample_vertical(source_pixels, source_width, target_height, &vertical);
            (source_width, target_height, raw)
        }
        (false, false) => (source_width, source_height, source_pixels.to_vec()),
    };
    RgbImage::from_raw(width as u32, height as u32, raw)
        .expect("the resampled buffer matches its dimensions")
}

/// One dimension's filter taps: for each output pixel the first input pixel it
/// reads and how many, and the fixed-point weights of those pixels.
struct Kernel {
    /// Weight slots per output pixel: the widest kernel this axis can need.
    stride: usize,
    /// `(first, count)` per output pixel.
    bounds: Vec<(usize, usize)>,
    weights: Vec<i64>,
}

impl Kernel {
    fn taps(&self, output: usize) -> &[i64] {
        let (_, count) = self.bounds[output];
        &self.weights[output * self.stride..][..count]
    }
}

/// The bicubic kernel Pillow uses, with a = -0.5.
fn bicubic(distance: f64) -> f64 {
    let x = distance.abs();
    const A: f64 = -0.5;
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Computes one axis's taps for an input of `input` pixels becoming `output`.
/// The filter widens with the downscale factor so a reduction averages instead
/// of aliasing, and is kept at its own width when enlarging.
fn weights(input: usize, output: usize) -> Kernel {
    let scale = input as f64 / output as f64;
    // Pillow clamps the filter's scale at 1: enlarging never widens the kernel.
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let taps = support.ceil() as usize * 2 + 1;
    let mut pre_weights = vec![0.0f64; output * taps];
    let mut bounds = vec![(0usize, 0usize); output];
    for out in 0..output {
        let center = (out as f64 + 0.5) * scale;
        let step = 1.0 / filterscale;
        let mut first = (center - support + 0.5) as i64;
        if first < 0 {
            first = 0;
        }
        let mut end = (center + support + 0.5) as i64;
        if end > input as i64 {
            end = input as i64;
        }
        let count = (end - first).max(0) as usize;
        let mut sum = 0.0;
        for tap in 0..count {
            let weight = bicubic((tap as f64 + first as f64 - center + 0.5) * step);
            pre_weights[out * taps + tap] = weight;
            sum += weight;
        }
        if sum != 0.0 {
            for tap in 0..count {
                pre_weights[out * taps + tap] /= sum;
            }
        }
        bounds[out] = (first as usize, count);
    }
    // Pillow rounds to fixed point by adding the sign's half step and truncating;
    // `as i64` truncates toward zero in the same way.
    let mut fixed = vec![0i64; output * taps];
    let scale = f64::from(1u32 << PRECISION_BITS);
    for (fixed, pre) in fixed.iter_mut().zip(&pre_weights) {
        *fixed = (*pre * scale + if *pre < 0.0 { -0.5 } else { 0.5 }) as i64;
    }
    Kernel {
        stride: taps,
        bounds,
        weights: fixed,
    }
}

fn resample_horizontal(
    source: &[u8],
    input_width: usize,
    input_height: usize,
    output_width: usize,
    kernel: &Kernel,
) -> Vec<u8> {
    let mut out = vec![0u8; output_width * input_height * 3];
    for y in 0..input_height {
        let row = &source[y * input_width * 3..][..input_width * 3];
        let out_row = &mut out[y * output_width * 3..][..output_width * 3];
        for x in 0..output_width {
            let (first, _) = kernel.bounds[x];
            let mut sums = [ROUNDING; 3];
            for (tap, weight) in kernel.taps(x).iter().enumerate() {
                let pixel = &row[(first + tap) * 3..][..3];
                for (sum, value) in sums.iter_mut().zip(pixel) {
                    *sum += i64::from(*value) * weight;
                }
            }
            for (value, sum) in out_row[x * 3..][..3].iter_mut().zip(sums) {
                *value = clip8(sum >> PRECISION_BITS);
            }
        }
    }
    out
}

fn resample_vertical(
    source: &[u8],
    width: usize,
    output_height: usize,
    kernel: &Kernel,
) -> Vec<u8> {
    let row_len = width * 3;
    let mut out = vec![0u8; row_len * output_height];
    let mut sums = vec![ROUNDING; row_len];
    for y in 0..output_height {
        let (first, _) = kernel.bounds[y];
        sums.fill(ROUNDING);
        for (tap, weight) in kernel.taps(y).iter().enumerate() {
            let row = &source[(first + tap) * row_len..][..row_len];
            for (sum, value) in sums.iter_mut().zip(row) {
                *sum += i64::from(*value) * weight;
            }
        }
        let out_row = &mut out[y * row_len..][..row_len];
        for (value, sum) in out_row.iter_mut().zip(&sums) {
            *value = clip8(*sum >> PRECISION_BITS);
        }
    }
    out
}

fn clip8(value: i64) -> u8 {
    value.clamp(0, 255) as u8
}

/// The size the projector hands its resampler: the image's own size while its
/// padded area fits the token budget, otherwise the aspect-preserving size of
/// `img_tool::calc_size_preserved_ratio`.
fn target_size(width: usize, height: usize) -> (usize, usize) {
    if align_up(width) * align_up(height) <= MAX_PIXELS {
        return (width, height);
    }
    // Only the budget branch of calc_size_preserved_ratio is reachable: the
    // pinned projector's minimum of one token cannot exceed the budget. It
    // rounds each side to the token grid, then scales both by one beta and
    // floors them back onto it, so the aspect ratio survives and nothing crops.
    let round_to_grid = |size: f32| (size / TOKEN_PX as f32).round() as usize * TOKEN_PX;
    let mut fit_width = round_to_grid(width as f32).max(TOKEN_PX);
    let mut fit_height = round_to_grid(height as f32).max(TOKEN_PX);
    if fit_width * fit_height > MAX_PIXELS {
        let beta = ((height as f32) * (width as f32) / (MAX_PIXELS as f32)).sqrt();
        let floor_to_grid = |size: f32| (size / TOKEN_PX as f32).floor() as usize * TOKEN_PX;
        fit_height = floor_to_grid(height as f32 / beta).max(TOKEN_PX);
        fit_width = floor_to_grid(width as f32 / beta).max(TOKEN_PX);
    }
    (fit_width, fit_height)
}

/// The rows [`prepare`] makes for an image of this decoded size: the target size padded
/// to the token grid, one row per 40x40 cell. Needs only the header dimensions.
pub(super) fn planned_rows(width: usize, height: usize) -> usize {
    let (width, height) = target_size(width, height);
    (align_up(width) / TOKEN_PX) * (align_up(height) / TOKEN_PX)
}

/// The smallest whole token-grid side that holds `size`: the projector's
/// `MTMD_ALIGN`, a right and bottom pad only.
fn align_up(size: usize) -> usize {
    size.div_ceil(TOKEN_PX) * TOKEN_PX
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage, Rgba, RgbaImage};

    const HALF: [f32; 3] = [0.5; 3];

    fn gradient(x: u32, y: u32) -> [u8; 3] {
        [x as u8, y as u8, (x as u8).wrapping_add(y as u8)]
    }

    fn png_of(rgb: &RgbImage) -> Vec<u8> {
        let mut bytes = std::io::Cursor::new(Vec::new());
        rgb.write_to(&mut bytes, ImageFormat::Png).unwrap();
        bytes.into_inner()
    }

    fn gradient_png(width: u32, height: u32) -> Vec<u8> {
        let mut rgb = RgbImage::new(width, height);
        for (x, y, pixel) in rgb.enumerate_pixels_mut() {
            *pixel = Rgb(gradient(x, y));
        }
        png_of(&rgb)
    }

    fn normalized(value: f32, channel: usize, mean: [f32; 3], std: [f32; 3]) -> f32 {
        (value - mean[channel] * 255.0) / (std[channel] * 255.0)
    }

    #[test]
    fn planned_rows_match_the_prepared_grid() {
        // Game Boy screens at 1x, 2.5x and 4x, odd sides, and one over the 4096-row budget.
        for (width, height) in [(160, 144), (400, 360), (640, 576), (61, 43), (4000, 2600)] {
            let prepared =
                prepare(&gradient_png(width, height), width, height, ImageFormat::Png, HALF, HALF)
                    .unwrap();
            let rows = (prepared.width / TOKEN_PX) * (prepared.height / TOKEN_PX);
            assert_eq!(planned_rows(width as usize, height as usize), rows, "{width}x{height}");
        }
        assert_eq!(planned_rows(400, 360), 90);
        assert_eq!(planned_rows(640, 576), 240);
    }

    #[test]
    fn pads_odd_sides_to_the_token_grid() {
        let prepared =
            prepare(&gradient_png(61, 43), 61, 43, ImageFormat::Png, HALF, HALF).unwrap();
        assert_eq!((prepared.width, prepared.height), (80, 80));
        assert_eq!(prepared.pixels.len(), 80 * 80 * 3);
        for (x, y) in [(0, 0), (60, 42), (17, 31)] {
            let at = 3 * (y * 80 + x);
            for channel in 0..3 {
                assert_eq!(
                    prepared.pixels[at + channel],
                    normalized(
                        f32::from(gradient(x as u32, y as u32)[channel]),
                        channel,
                        HALF,
                        HALF
                    ),
                    "content pixel {x}x{y}"
                );
            }
        }
        for (x, y) in [(61, 0), (0, 43), (61, 43), (79, 79)] {
            let at = 3 * (y * 80 + x);
            for channel in 0..3 {
                assert_eq!(
                    prepared.pixels[at + channel],
                    normalized(PAD_VALUE, channel, HALF, HALF),
                    "pad pixel {x}x{y}"
                );
            }
        }
    }

    #[test]
    fn keeps_a_strip_on_one_unaligned_side() {
        let prepared =
            prepare(&gradient_png(1, 240), 1, 240, ImageFormat::Png, HALF, HALF).unwrap();
        assert_eq!((prepared.width, prepared.height), (40, 240));
        for y in 0..240 {
            let at = 3 * y * 40;
            assert_eq!(prepared.pixels[at], normalized(0.0, 0, HALF, HALF));
            assert_eq!(
                prepared.pixels[at + 1],
                normalized(f32::from(y as u8), 1, HALF, HALF)
            );
            for x in 1..40 {
                for channel in 0..3 {
                    assert_eq!(
                        prepared.pixels[3 * (y * 40 + x) + channel],
                        normalized(PAD_VALUE, channel, HALF, HALF)
                    );
                }
            }
        }
    }

    #[test]
    fn leaves_an_aligned_image_at_its_own_size() {
        let prepared = prepare(
            &gradient_png(240, 120),
            240,
            120,
            ImageFormat::Png,
            HALF,
            HALF,
        )
        .unwrap();
        assert_eq!((prepared.width, prepared.height), (240, 120));
        for (x, y) in [(0, 0), (239, 119), (120, 60)] {
            let at = 3 * (y * 240 + x);
            for channel in 0..3 {
                assert_eq!(
                    prepared.pixels[at + channel],
                    normalized(
                        f32::from(gradient(x as u32, y as u32)[channel]),
                        channel,
                        HALF,
                        HALF
                    )
                );
            }
        }
    }

    #[test]
    fn normalizes_the_pad_with_the_projector_mean_and_std() {
        let mean = [0.485, 0.456, 0.406];
        let std = [0.229, 0.224, 0.225];
        let prepared = prepare(&gradient_png(41, 41), 41, 41, ImageFormat::Png, mean, std).unwrap();
        assert_eq!((prepared.width, prepared.height), (80, 80));
        for channel in 0..3 {
            assert_eq!(
                prepared.pixels[3 * (79 * 80 + 79) + channel],
                normalized(PAD_VALUE, channel, mean, std)
            );
            assert_eq!(
                prepared.pixels[3 * (41 * 80 + 41) + channel],
                normalized(PAD_VALUE, channel, mean, std)
            );
        }
    }

    #[test]
    fn drops_png_alpha_like_the_projector_decoder() {
        let mut rgba = RgbaImage::new(40, 40);
        for pixel in rgba.pixels_mut() {
            *pixel = Rgba([200, 100, 50, 0]);
        }
        let mut bytes = std::io::Cursor::new(Vec::new());
        rgba.write_to(&mut bytes, ImageFormat::Png).unwrap();
        let prepared = prepare(bytes.get_ref(), 40, 40, ImageFormat::Png, HALF, HALF).unwrap();
        for channel in 0..3 {
            assert_eq!(
                prepared.pixels[channel],
                normalized([200.0, 100.0, 50.0][channel], channel, HALF, HALF)
            );
        }
    }

    #[test]
    fn decodes_jpeg_at_its_declared_size() {
        let mut rgb = RgbImage::new(80, 40);
        for (x, y, pixel) in rgb.enumerate_pixels_mut() {
            *pixel = Rgb([(x * 3) as u8, (y * 6) as u8, 128]);
        }
        let mut bytes = std::io::Cursor::new(Vec::new());
        let encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 95);
        rgb.write_with_encoder(encoder).unwrap();
        let prepared = prepare(bytes.get_ref(), 80, 40, ImageFormat::Jpeg, HALF, HALF).unwrap();
        assert_eq!((prepared.width, prepared.height), (80, 40));
        assert!(prepared.pixels.iter().all(|value| value.is_finite()));
        assert!(prepared
            .pixels
            .as_chunks::<3>()
            .0
            .iter()
            .all(|pixel| pixel.iter().all(|value| (-1.0..=1.0).contains(value))));
    }

    #[test]
    fn takes_the_high_byte_of_a_sixteen_bit_png() {
        let mut rgb: image::ImageBuffer<image::Rgb<u16>, Vec<u16>> =
            image::ImageBuffer::new(40, 40);
        for pixel in rgb.pixels_mut() {
            *pixel = image::Rgb([0, 511, u16::MAX]);
        }
        let mut bytes = std::io::Cursor::new(Vec::new());
        rgb.write_to(&mut bytes, ImageFormat::Png).unwrap();
        let prepared = prepare(bytes.get_ref(), 40, 40, ImageFormat::Png, HALF, HALF).unwrap();
        assert_eq!(prepared.pixels[0], normalized(0.0, 0, HALF, HALF));
        assert_eq!(prepared.pixels[1], normalized(1.0, 1, HALF, HALF));
        assert_eq!(prepared.pixels[2], normalized(255.0, 2, HALF, HALF));
    }

    #[test]
    fn refuses_a_payload_that_disagrees_with_its_declared_size() {
        let error = prepare(&gradient_png(4, 4), 8, 4, ImageFormat::Png, HALF, HALF).unwrap_err();
        assert!(
            matches!(
                error.kind(),
                VisionErrorKind::DecodedDimensionMismatch {
                    decoded_width: 4,
                    decoded_height: 4,
                    declared_width: 8,
                    declared_height: 4,
                }
            ),
            "{error}"
        );
    }

    #[test]
    fn refuses_formats_the_projector_cannot_take() {
        let error = prepare(b"RIFF....WEBPVP8 ", 1, 1, ImageFormat::WebP, HALF, HALF).unwrap_err();
        assert!(
            matches!(error.kind(), VisionErrorKind::UnsupportedPreprocessFormat),
            "{error}"
        );
    }

    #[test]
    fn refuses_bytes_that_are_not_the_declared_format() {
        let error = prepare(b"not a png", 1, 1, ImageFormat::Png, HALF, HALF).unwrap_err();
        assert!(
            matches!(error.kind(), VisionErrorKind::ImageDecode(_)),
            "{error}"
        );
    }

    #[test]
    fn picks_the_pinned_target_size() {
        // Every shape that fits the 4096-token budget is kept as it is, and only
        // its padding and grid rounding are applied afterwards.
        assert_eq!(target_size(1920, 1080), (1920, 1080));
        assert_eq!(target_size(2560, 1440), (2560, 1440));
        assert_eq!(target_size(61, 43), (61, 43));
        assert_eq!(target_size(1, 240), (1, 240));
        assert_eq!(target_size(2560, 2560), (2560, 2560));
        // Above it, calc_size_preserved_ratio's beta search lands on the grid.
        assert_eq!(target_size(2600, 2600), (2560, 2560));
        assert_eq!(target_size(8192, 8192), (2560, 2560));
        assert_eq!(target_size(16384, 900), (10920, 600));
        assert_eq!(target_size(3000, 3000), (2560, 2560));
        for (width, height) in [(2600, 2600), (8192, 8192), (16384, 900), (3000, 3000)] {
            let (fit_width, fit_height) = target_size(width, height);
            assert!(fit_width % TOKEN_PX == 0 && fit_height % TOKEN_PX == 0);
            assert!(fit_width * fit_height <= MAX_PIXELS);
            assert!(align_up(width) * align_up(height) > MAX_PIXELS);
        }
    }

    fn pattern(x: u32, y: u32) -> [u8; 3] {
        [
            ((x * 7) % 256) as u8,
            ((y * 11) % 256) as u8,
            ((x * y) % 256) as u8,
        ]
    }

    fn fnv1a(bytes: &[u8]) -> u32 {
        bytes.iter().fold(0x811c_9dc5u32, |hash, byte| {
            (hash ^ u32::from(*byte)).wrapping_mul(0x0100_0193)
        })
    }

    #[test]
    fn matches_the_pinned_resampler() {
        // 100x60 -> 40x40 by the pinned `mtmd_image_preprocessor_inkling2v` run
        // at a one-token budget: the u8 bytes of `img_tool::resize_pillow`.
        let mut source = RgbImage::new(100, 60);
        for (x, y, pixel) in source.enumerate_pixels_mut() {
            *pixel = Rgb(pattern(x, y));
        }
        let resized = resample(&source, 40, 40);
        assert_eq!(resized.dimensions(), (40, 40));
        assert_eq!(fnv1a(resized.as_raw()), 0xa0b0_c6ae);
    }

    #[test]
    fn keeps_a_constant_image_constant() {
        let source = RgbImage::from_pixel(200, 120, Rgb([37, 200, 5]));
        let resized = resample(&source, 80, 48);
        assert_eq!(resized.dimensions(), (80, 48));
        for pixel in resized.pixels() {
            for (channel, value) in pixel.0.iter().enumerate() {
                let expected = [37u8, 200, 5][channel];
                assert!(value.abs_diff(expected) <= 1, "{pixel:?} vs {expected}");
            }
        }
    }

    #[test]
    fn resamples_nothing_at_the_same_size() {
        let mut source = RgbImage::new(80, 40);
        for (x, y, pixel) in source.enumerate_pixels_mut() {
            *pixel = Rgb(pattern(x, y));
        }
        assert_eq!(resample(&source, 80, 40).as_raw(), source.as_raw());
    }

    #[test]
    fn resizes_one_axis_at_a_time() {
        let source = RgbImage::from_pixel(100, 60, Rgb([37, 200, 5]));
        let wide = resample(&source, 40, 60);
        assert_eq!(wide.dimensions(), (40, 60));
        assert!(wide.pixels().all(|pixel| pixel.0[1].abs_diff(200) <= 1));
        let tall = resample(&source, 100, 24);
        assert_eq!(tall.dimensions(), (100, 24));
        assert!(tall.pixels().all(|pixel| pixel.0[0].abs_diff(37) <= 1));
    }

    #[test]
    fn downsamples_an_image_above_the_token_budget() {
        let prepared = prepare(
            &gradient_png(2600, 2600),
            2600,
            2600,
            ImageFormat::Png,
            HALF,
            HALF,
        )
        .unwrap();
        assert_eq!((prepared.width, prepared.height), (2560, 2560));
        assert_eq!(prepared.pixels.len(), 2560 * 2560 * 3);
        assert!(prepared.pixels.iter().all(|value| value.is_finite()));
        assert!(prepared
            .pixels
            .iter()
            .all(|value| (-1.0..=1.0).contains(value)));
        // The gradient survives the downsample: the top-left stays dark, the
        // bottom-right stays light, and the shape is preserved rather than
        // cropped or letterboxed.
        let corner = |x: usize, y: usize| prepared.pixels[3 * (y * 2560 + x)];
        assert!(corner(0, 0) < corner(2559, 2559));
    }
}
