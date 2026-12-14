//! Native Inkling 2 Mini image encoder and projector.

mod encoder;
mod preprocess;
mod weights;

use facet::Facet;
use facet_error as error;
use smol_str::SmolStr;
use std::path::Path;
use std::time::{Duration, Instant};

/// Compact boxed error type for image validation, preprocessing, projector weights, and encoding.
///
/// Follows the `serde_json::Error` pattern so `Result<T, VisionError>` is pointer-sized on stack.
#[derive(Debug)]
pub struct VisionError {
    kind: Box<VisionErrorKind>,
}

const _: () = assert!(std::mem::size_of::<VisionError>() == std::mem::size_of::<usize>());
const _: () = assert!(std::mem::size_of::<Result<()>>() == std::mem::size_of::<usize>());

impl VisionError {
    #[cold]
    #[inline(never)]
    pub fn new(kind: VisionErrorKind) -> Self {
        Self {
            kind: Box::new(kind),
        }
    }

    pub fn kind(&self) -> &VisionErrorKind {
        &self.kind
    }

    pub fn into_kind(self) -> VisionErrorKind {
        *self.kind
    }
}

impl std::fmt::Display for VisionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&*self.kind, f)
    }
}

impl std::error::Error for VisionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.kind.source()
    }
}

macro_rules! impl_from_vision_kind {
    ($($ty:ty),* $(,)?) => {
        $(
            impl From<$ty> for VisionError {
                #[cold]
                #[inline(never)]
                fn from(err: $ty) -> Self {
                    Self::new(VisionErrorKind::from(err))
                }
            }
        )*
    };
}

impl_from_vision_kind!(
    VisionErrorKind,
    image::ImageError,
    rayon::ThreadPoolBuildError,
    std::io::Error,
);

/// Structured error categories for image validation, preprocessing, projector weights, and encoding.
#[derive(Debug, Facet)]
#[repr(u8)]
#[facet(derive(Error))]
#[non_exhaustive]
pub enum VisionErrorKind {
    /// request exceeds {limit} projected image positions (got {rows})
    PositionBudgetExceeded { rows: usize, limit: usize },

    /// unsupported image media type `{media_type}`; expected image/png or image/jpeg
    UnsupportedMediaType { media_type: SmolStr },

    /// image bytes are neither PNG nor JPEG
    UnrecognizedImageBytes,

    /// declared {declared} but image bytes are {actual}
    MediaTypeMismatch {
        declared: &'static str,
        actual: &'static str,
    },

    /// image header dimensions {width}x{height} are empty
    EmptyDimensions { width: u32, height: u32 },

    /// image header dimensions {width}x{height} exceed the {limit}-pixel edge limit
    EdgeLimitExceeded { width: u32, height: u32, limit: u32 },

    /// image header dimensions {width}x{height} exceed the {limit}-pixel limit
    PixelLimitExceeded { width: u32, height: u32, limit: u64 },

    /// PNG is truncated or does not start with an IHDR chunk
    InvalidPngHeader,

    /// JPEG segment markers are malformed
    MalformedJpegMarkers,

    /// JPEG segment length is malformed
    MalformedJpegSegmentLength,

    /// JPEG frame header is truncated
    TruncatedJpegFrameHeader,

    /// JPEG has no frame header before its first scan
    MissingJpegFrameHeader,

    /// unsupported image format for preprocessing; expected PNG or JPEG
    UnsupportedPreprocessFormat,

    /// image decode failed
    ImageDecode(
        #[facet(opaque)]
        #[facet(error::from)]
        image::ImageError,
    ),

    /// image decoded to {decoded_width}x{decoded_height}, but header declared {declared_width}x{declared_height}
    DecodedDimensionMismatch {
        decoded_width: u32,
        decoded_height: u32,
        declared_width: u32,
        declared_height: u32,
    },

    /// projector path is not valid UTF-8
    NonUtf8ProjectorPath,

    /// incompatible Inkling 2 Mini vision projector geometry
    IncompatibleProjectorGeometry,

    /// invalid Inkling vision layer-norm epsilon
    InvalidLayerNormEpsilon,

    /// missing Inkling vision metadata `{key}`
    MissingMetadata { key: &'static str },

    /// expected 3 components in metadata `{key}`, got {got}
    InvalidRgbMetadata { key: &'static str, got: usize },

    /// invalid Inkling vision channel normalization
    InvalidChannelNormalization,

    /// unaligned FP16 projector tensor `{name}`
    UnalignedTensor { name: SmolStr },

    /// missing projector tensor `{name}`
    MissingTensor { name: SmolStr },

    /// unexpected projector tensor `{name}`: got type {got_ty} (expected {expected_ty}), shape {got_shape:?} (expected {expected_shape:?})
    UnexpectedTensorLayout {
        name: SmolStr,
        got_ty: u32,
        expected_ty: u32,
        got_shape: Vec<u64>,
        expected_shape: Vec<u64>,
    },

    /// encoder input dimensions {width}x{height} must be positive multiples of patch side {patch}
    InvalidEncoderDimensions {
        width: usize,
        height: usize,
        patch: usize,
    },

    /// encoder pixel buffer holds {got} floats, expected {expected} for {width}x{height} RGB
    PixelBufferLengthMismatch {
        got: usize,
        expected: usize,
        width: usize,
        height: usize,
    },

    /// encoder weight `{tensor}` holds {got} elements, expected {expected}
    InvalidWeightLength {
        tensor: SmolStr,
        got: usize,
        expected: usize,
    },

    /// encoder tower holds {got} blocks, expected {expected}
    InvalidBlockCount { got: usize, expected: usize },

    /// vision thread pool initialization failed
    ThreadPool(
        #[facet(opaque)]
        #[facet(error::from)]
        rayon::ThreadPoolBuildError,
    ),

    /// vision I/O failure
    Io(
        #[facet(opaque)]
        #[facet(error::from)]
        std::io::Error,
    ),
}

pub type Error = VisionError;
pub type Result<T> = std::result::Result<T, VisionError>;

/// Width of one projected row: the Inkling 2 Mini residual width.
pub const LATENT_WIDTH: usize = 2304;
/// Per-request projected positions. The decoder pixel safety limits are separate.
pub const MAX_ROWS: usize = 4096;
const MAX_PIXELS: u64 = 64 << 20;
const MAX_EDGE: u32 = 16_384;

pub fn validate_input(compressed: &[u8], media_type: &str) -> Result<()> {
    Image::parse(compressed, media_type).map(|_| ())
}

/// The number of rows [`Projector::project`] returns for this image, read from its header
/// without decoding the pixels, with the same position-budget check. Lets a caller lay out
/// the prompt and start prefill while the projection runs on another thread.
pub fn planned_rows(compressed: &[u8], media_type: &str, remaining: usize) -> Result<usize> {
    let image = Image::parse(compressed, media_type)?;
    let rows = preprocess::planned_rows(image.width as usize, image.height as usize);
    if rows > remaining {
        return Err(VisionErrorKind::PositionBudgetExceeded {
            rows,
            limit: remaining,
        }
        .into());
    }
    Ok(rows)
}

pub struct Projector {
    weights: weights::Weights,
    pool: rayon::ThreadPool,
}

pub struct Projection {
    pub values: Vec<f32>,
    pub width: usize,
    pub height: usize,
    pub preprocess: Duration,
    pub encode: Duration,
}

impl Projector {
    pub fn open(projector: &Path) -> Result<Self> {
        // INK_VISION_THREADS sets the encoder's thread count (default: one per core, at most
        // 12), e.g. to leave a core to the prefill thread while an image encodes beside it.
        let threads = match std::env::var("INK_VISION_THREADS").ok().and_then(|v| v.parse().ok()) {
            Some(threads) if threads > 0 => threads,
            _ => std::thread::available_parallelism()?.get().min(12),
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        let weights = weights::Weights::open(projector)?;
        Ok(Self { weights, pool })
    }

    pub fn encode(&self, compressed: &[u8], media_type: &str) -> Result<Vec<f32>> {
        Ok(self.project(compressed, media_type, MAX_ROWS)?.values)
    }

    /// The remaining position budget is checked before running the transformer.
    pub fn project(
        &self,
        compressed: &[u8],
        media_type: &str,
        remaining: usize,
    ) -> Result<Projection> {
        let started = Instant::now();
        let image = Image::parse(compressed, media_type)?;
        let prepared = preprocess::prepare(
            compressed,
            image.width,
            image.height,
            image.format,
            self.weights.mean,
            self.weights.std,
        )?;
        let width = prepared.width;
        let height = prepared.height;
        const GRID: usize = 40;
        let rows = (width / GRID) * (height / GRID);
        if rows > remaining {
            return Err(VisionErrorKind::PositionBudgetExceeded {
                rows,
                limit: remaining,
            }
            .into());
        }
        let preprocess = started.elapsed();
        let started = Instant::now();
        let values = self
            .pool
            .install(|| encoder::encode(&self.weights, &prepared.pixels, width, height))?;
        assert_eq!(values.len(), rows * LATENT_WIDTH);
        Ok(Projection {
            values,
            width,
            height,
            preprocess,
            encode: started.elapsed(),
        })
    }
}

/// The header dimensions Rust accepted, already checked against the decode limits.
#[derive(Debug)]
struct Image {
    width: u32,
    height: u32,
    format: image::ImageFormat,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Format {
    Png,
    Jpeg,
}

impl Format {
    fn of(bytes: &[u8]) -> Option<Self> {
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            Some(Self::Png)
        } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            Some(Self::Jpeg)
        } else {
            None
        }
    }

    fn media_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
        }
    }
}

impl Image {
    fn parse(compressed: &[u8], media_type: &str) -> Result<Self> {
        let essence = media_type
            .split(';')
            .next()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        let declared = match essence.as_str() {
            "image/png" => Format::Png,
            "image/jpeg" => Format::Jpeg,
            other => {
                return Err(VisionErrorKind::UnsupportedMediaType {
                    media_type: other.into(),
                }
                .into())
            }
        };
        let Some(actual) = Format::of(compressed) else {
            return Err(VisionErrorKind::UnrecognizedImageBytes.into());
        };
        if actual != declared {
            return Err(VisionErrorKind::MediaTypeMismatch {
                declared: declared.media_type(),
                actual: actual.media_type(),
            }
            .into());
        }
        let (width, height) = match declared {
            Format::Png => png_size(compressed)?,
            Format::Jpeg => jpeg_size(compressed)?,
        };
        if width == 0 || height == 0 {
            return Err(VisionErrorKind::EmptyDimensions { width, height }.into());
        }
        if width > MAX_EDGE || height > MAX_EDGE {
            return Err(VisionErrorKind::EdgeLimitExceeded {
                width,
                height,
                limit: MAX_EDGE,
            }
            .into());
        }
        if u64::from(width) * u64::from(height) > MAX_PIXELS {
            return Err(VisionErrorKind::PixelLimitExceeded {
                width,
                height,
                limit: MAX_PIXELS,
            }
            .into());
        }
        Ok(Self {
            width,
            height,
            format: match declared {
                Format::Png => image::ImageFormat::Png,
                Format::Jpeg => image::ImageFormat::Jpeg,
            },
        })
    }
}

fn png_size(bytes: &[u8]) -> Result<(u32, u32)> {
    // IHDR is the first chunk of every PNG, right after the 8-byte signature.
    if bytes.len() < 24 || bytes[12..16] != *b"IHDR" {
        return Err(VisionErrorKind::InvalidPngHeader.into());
    }
    let width = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    Ok((width, height))
}

fn jpeg_size(bytes: &[u8]) -> Result<(u32, u32)> {
    // Walk the marker segments up to the frame header; entropy data is never
    // reached because the frame header precedes the first scan.
    let mut at = 2usize;
    while at + 1 < bytes.len() {
        if bytes[at] != 0xFF {
            return Err(VisionErrorKind::MalformedJpegMarkers.into());
        }
        let mut marker_at = at + 1;
        while marker_at < bytes.len() && bytes[marker_at] == 0xFF {
            marker_at += 1;
        }
        let Some(&marker) = bytes.get(marker_at) else {
            break;
        };
        at = marker_at + 1;
        match marker {
            // standalone markers carry no payload
            0xD8 | 0x01 | 0xD0..=0xD7 => continue,
            0xD9 => break,
            _ => {}
        }
        let Some(length) = bytes.get(at..at + 2) else {
            break;
        };
        let length = usize::from(u16::from_be_bytes([length[0], length[1]]));
        if length < 2 {
            return Err(VisionErrorKind::MalformedJpegSegmentLength.into());
        }
        // SOF0..SOF3, SOF5..SOF7, SOF9..SOF11 and SOF13..SOF15 carry the frame size.
        if matches!(marker, 0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF) {
            let Some(frame) = bytes.get(at..at + 7) else {
                return Err(VisionErrorKind::TruncatedJpegFrameHeader.into());
            };
            let height = u32::from(u16::from_be_bytes([frame[3], frame[4]]));
            let width = u32::from(u16::from_be_bytes([frame[5], frame[6]]));
            return Ok((width, height));
        }
        at += length;
    }
    Err(VisionErrorKind::MissingJpegFrameHeader.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend_from_slice(&13u32.to_be_bytes());
        bytes.extend_from_slice(b"IHDR");
        bytes.extend_from_slice(&width.to_be_bytes());
        bytes.extend_from_slice(&height.to_be_bytes());
        bytes
    }

    fn jpeg(width: u16, height: u16) -> Vec<u8> {
        // SOI, one APP0 segment, then SOF0 with the frame size.
        let mut bytes = vec![0xFF, 0xD8];
        bytes.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00]);
        bytes.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 0x08]);
        bytes.extend_from_slice(&height.to_be_bytes());
        bytes.extend_from_slice(&width.to_be_bytes());
        bytes.extend_from_slice(&[0x03, 0x01, 0x11, 0x00]);
        bytes
    }

    #[test]
    fn reads_png_header_dimensions() {
        let image = Image::parse(&png(640, 488), "image/png").unwrap();
        assert_eq!((image.width, image.height), (640, 488));
    }

    #[test]
    fn reads_jpeg_frame_dimensions_after_other_segments() {
        let image = Image::parse(&jpeg(640, 488), "image/jpeg").unwrap();
        assert_eq!((image.width, image.height), (640, 488));
    }

    #[test]
    fn media_type_parameters_and_case_are_accepted() {
        assert!(Image::parse(&png(4, 4), "IMAGE/PNG; charset=binary").is_ok());
    }

    #[test]
    fn rejects_a_media_type_that_disagrees_with_the_bytes() {
        let error = Image::parse(&png(4, 4), "image/jpeg").unwrap_err();
        assert!(error.to_string().contains("bytes are image/png"), "{error}");
    }

    #[test]
    fn rejects_media_types_this_projector_cannot_decode() {
        let error = Image::parse(b"RIFF....WEBPVP8 ", "image/webp").unwrap_err();
        assert!(
            matches!(error.kind(), VisionErrorKind::UnsupportedMediaType { media_type } if media_type == "image/webp"),
            "{error}"
        );
    }

    #[test]
    fn rejects_bytes_that_are_neither_png_nor_jpeg() {
        let error = Image::parse(b"GIF89a\x01\x00\x01\x00", "image/png").unwrap_err();
        assert!(
            error.to_string().contains("neither PNG nor JPEG"),
            "{error}"
        );
    }

    #[test]
    fn rejects_oversized_headers_before_any_decoding() {
        let area = Image::parse(&png(9000, 9000), "image/png").unwrap_err();
        assert!(area.to_string().contains("pixel limit"), "{area}");
        let edge = Image::parse(&png(MAX_EDGE + 1, 1), "image/png").unwrap_err();
        assert!(edge.to_string().contains("edge limit"), "{edge}");
    }

    #[test]
    fn rejects_empty_header_dimensions() {
        let error = Image::parse(&png(0, 512), "image/png").unwrap_err();
        assert!(error.to_string().contains("are empty"), "{error}");
    }

    #[test]
    fn rejects_truncated_headers() {
        let truncated_png = png(640, 488)[..20].to_vec();
        assert!(Image::parse(&truncated_png, "image/png")
            .unwrap_err()
            .to_string()
            .contains("IHDR"));
        assert!(Image::parse(&[0xFF, 0xD8, 0xFF, 0xE0], "image/jpeg")
            .unwrap_err()
            .to_string()
            .contains("frame header"));
    }

    #[test]
    fn rejects_a_jpeg_whose_frame_header_is_cut_short() {
        let cut = jpeg(640, 488)[..14].to_vec();
        let error = Image::parse(&cut, "image/jpeg").unwrap_err();
        assert!(
            error.to_string().contains("frame header is truncated"),
            "{error}"
        );
    }

    /// Real projector run against the pinned GGUFs; not part of the default suite.
    #[test]
    #[ignore = "requires INK_VISION_PROJECTOR and INK_VISION_IMAGE"]
    fn projects_the_fixture_image_into_finite_latents() {
        let projector = std::env::var("INK_VISION_PROJECTOR").expect("set INK_VISION_PROJECTOR");
        let image = std::env::var("INK_VISION_IMAGE").expect("set INK_VISION_IMAGE");
        let media_type = if image.ends_with(".jpeg") || image.ends_with(".jpg") {
            "image/jpeg"
        } else {
            "image/png"
        };
        let compressed = std::fs::read(&image).unwrap();
        let projector = Projector::open(Path::new(&projector)).unwrap();
        let latents = projector.encode(&compressed, media_type).unwrap();
        let rows = latents.len() / LATENT_WIDTH;
        assert!(rows > 0, "no projected rows");
        assert_eq!(latents.len(), rows * LATENT_WIDTH);
        assert!(
            latents.iter().all(|value| value.is_finite()),
            "non-finite latents"
        );
        for row in 0..rows {
            let norm: f32 = latents[row * LATENT_WIDTH..(row + 1) * LATENT_WIDTH]
                .iter()
                .map(|value| value * value)
                .sum();
            assert!(norm > 1e-6, "row {row} is all but zero");
        }
        if let Some(path) = std::env::var_os("INK_VISION_OUTPUT") {
            use std::io::{BufWriter, Write};
            let mut file = BufWriter::new(std::fs::File::create(path).unwrap());
            for value in &latents {
                file.write_all(&value.to_le_bytes()).unwrap();
            }
            file.flush().unwrap();
        }
        let digest = latents
            .iter()
            .fold(0xcbf2_9ce4_8422_2325u64, |digest, value| {
                value
                    .to_bits()
                    .to_le_bytes()
                    .iter()
                    .fold(digest, |digest, byte| {
                        (digest ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
                    })
            });
        let sum: f32 = latents.iter().sum();
        let min = latents.iter().copied().fold(f32::INFINITY, f32::min);
        let max = latents.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        println!(
            "projected {rows} rows of {LATENT_WIDTH}, mean {:.6}, min {min:.4}, max {max:.4}, digest {digest:016x}",
            sum / latents.len() as f32
        );
    }
}
