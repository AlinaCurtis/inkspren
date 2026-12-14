use super::{encode_text, prefix, Failure, Protocol, Request, Tokenizer};
use crate::{ImageRows, ImageValues};
use std::sync::Arc;

#[cfg(feature = "vision")]
use inkspren_serve::prefix::PrefixAccess;
#[cfg(feature = "vision")]
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

const MAX_ROWS: usize = 4096;

#[derive(Default)]
pub(super) struct Vision {
    #[cfg(feature = "vision")]
    projector: Option<Arc<inkspren_vision::Projector>>,
    #[cfg(feature = "vision")]
    retained: ImageCache,
    #[cfg(feature = "vision")]
    trace: bool,
    /// `INK_VISION_SYNC=1`: project each image before the request is admitted, as before
    /// the overlap, instead of on a worker thread while prefill runs.
    #[cfg(feature = "vision")]
    sync: bool,
}

impl Vision {
    pub(super) fn with_trace(trace: bool) -> Self {
        #[cfg(feature = "vision")]
        {
            Self {
                trace,
                sync: std::env::var_os("INK_VISION_SYNC").is_some_and(|value| value != "0"),
                ..Self::default()
            }
        }
        #[cfg(not(feature = "vision"))]
        {
            let _ = trace;
            Self::default()
        }
    }
}

pub(super) struct Prompt {
    pub tokens: Vec<u32>,
    pub bounds: prefix::Boundaries,
    pub images: Vec<ImageRows>,
}

impl Vision {
    pub(super) fn prompt(
        &mut self,
        protocol: &Protocol,
        tk: &Tokenizer,
        request: &Request,
        effort: &str,
    ) -> Result<Prompt, Failure> {
        let mut images = Vec::new();
        let mut image_rows = 0;
        let mut identities = Vec::new();
        let (tokens, mut bounds) = protocol.render_prompt(
            request,
            effort,
            |text| encode_text(tk, text),
            |text, ids, end| super::token_prefix(text, ids, end, |id| tk.decode_bytes(id)),
            |tokens, image| {
                let kind = visual_token(tk, "<|content_image|>")?;
                let placeholder = visual_token(tk, "<|unused_200054|>")?;
                let digest = ring::digest::digest(&ring::digest::SHA256, &image.encoded);
                let digest = digest.as_ref().try_into().unwrap();
                let remaining = MAX_ROWS - image_rows;
                let values = self.project(image, &request.prefix_access, digest, remaining)?;
                let n = values.rows();
                assert!(n > 0);
                image_rows += n;
                tokens.push(kind);
                identities.push(prefix::ImageIdentity {
                    start: tokens.len(),
                    digest,
                });
                images.push(ImageRows::new(tokens.len(), values));
                tokens.resize(tokens.len() + n, placeholder);
                Ok(())
            },
        )?;
        bounds.images = identities;
        Ok(Prompt {
            tokens,
            bounds,
            images,
        })
    }

    /// The image's rows: cached, or laid out from its header while a worker thread
    /// projects it. Prefill waits for the values at the image's first row
    /// (`stage_media_row`), so the projection overlaps the prefill of the text before it.
    #[cfg(feature = "vision")]
    fn project(
        &mut self,
        image: &inkspren_serve::media::Image,
        access: &PrefixAccess,
        digest: [u8; 32],
        remaining: usize,
    ) -> Result<Arc<ImageValues>, Failure> {
        if let Some(values) = self.retained.read(access, digest) {
            inkspren_vision::validate_input(&image.encoded, &image.media_type)
                .map_err(|error| Failure::Invalid(error.to_string()))?;
            let rows = values.rows();
            if rows > remaining {
                return Err(Failure::Invalid(
                    "request exceeds 4096 projected image positions".into(),
                ));
            }
            if self.trace {
                eprintln!("[inkspren] vision cache=hit rows={rows}");
            }
            return Ok(values);
        }
        let rows = inkspren_vision::planned_rows(&image.encoded, &image.media_type, remaining)
            .map_err(|error| Failure::Invalid(error.to_string()))?;
        let mut load = Duration::ZERO;
        if self.projector.is_none() {
            let started = Instant::now();
            let path = inkspren_core::assets::resolve_mmproj()
                .map_err(|error| Failure::Internal(error.to_string()))?;
            self.projector = Some(Arc::new(
                inkspren_vision::Projector::open(&path).map_err(super::quantum::internal)?,
            ));
            load = started.elapsed();
        }
        let values = ImageValues::pending(rows);
        let job = {
            let (projector, values) = (self.projector.clone().unwrap(), values.clone());
            let (encoded, media_type) = (image.encoded.clone(), image.media_type.clone());
            let (trace, queued) = (self.trace, Instant::now());
            move || {
                // Prefill waits on these values: fill them with an error if this thread
                // unwinds before it fills them (a later `fill` is ignored).
                struct Unfilled(Arc<ImageValues>);
                impl Drop for Unfilled {
                    fn drop(&mut self) {
                        self.0.fill(Err("vision worker stopped before projecting the image".into()));
                    }
                }
                let _unfilled = Unfilled(values.clone());
                let started = Instant::now();
                let projected = projector.project(&encoded, &media_type, remaining);
                if trace {
                    if let Ok(projected) = &projected {
                        eprintln!("[inkspren] vision cache=miss plan=cpu decoded_to={}x{} rows={} load_us={} start_us={} preprocess_us={} encode_us={}",
                            projected.width, projected.height, projected.values.len() / crate::model::E,
                            load.as_micros(), (started - queued).as_micros(),
                            projected.preprocess.as_micros(), projected.encode.as_micros());
                    }
                }
                values.fill(projected.map(|projected| projected.values).map_err(|error| error.to_string().into()));
            }
        };
        if self.sync {
            job();
        } else if let Err(error) = std::thread::Builder::new().name("inkling-vision".into()).spawn(job) {
            return Err(Failure::Internal(format!("vision worker: {error}")));
        }
        if self.sync {
            if let Err(error) = values.wait() {
                return Err(Failure::Invalid(error.to_string()));
            }
        }
        self.retained.write(access, digest, values.clone());
        Ok(values)
    }

    #[cfg(not(feature = "vision"))]
    fn project(
        &mut self,
        _: &inkspren_serve::media::Image,
        _: &inkspren_serve::prefix::PrefixAccess,
        _: [u8; 32],
        _: usize,
    ) -> Result<Arc<ImageValues>, Failure> {
        Err(Failure::Invalid(
            "image input is unavailable in this build".into(),
        ))
    }
}

#[cfg(feature = "vision")]
#[derive(Default)]
struct ImageCache {
    entries: VecDeque<ImageEntry>,
    floats: usize,
}

#[cfg(feature = "vision")]
struct ImageEntry {
    scope: inkspren_serve::prefix::PrefixScope,
    digest: [u8; 32],
    expires: Instant,
    values: Arc<ImageValues>,
}

#[cfg(feature = "vision")]
impl ImageCache {
    fn read(&mut self, access: &PrefixAccess, digest: [u8; 32]) -> Option<Arc<ImageValues>> {
        let PrefixAccess::Scoped(scope) = access else {
            return None;
        };
        let now = Instant::now();
        let index = self.entries.iter().position(|entry| {
            &entry.scope == scope && entry.digest == digest && entry.expires > now
        })?;
        let entry = self.entries.remove(index).unwrap();
        if entry.values.failed() {
            // A projection that failed is projected again rather than served from here.
            self.floats -= entry.values.rows() * crate::model::E;
            return None;
        }
        let values = entry.values.clone();
        self.entries.push_back(entry);
        Some(values)
    }

    fn write(&mut self, access: &PrefixAccess, digest: [u8; 32], values: Arc<ImageValues>) {
        let PrefixAccess::Scoped(scope) = access else {
            return;
        };
        let max_floats = MAX_ROWS * crate::model::E;
        let floats = values.rows() * crate::model::E;
        while self.floats + floats > max_floats {
            self.floats -= self.entries.pop_front().unwrap().values.rows() * crate::model::E;
        }
        self.floats += floats;
        self.entries.push_back(ImageEntry {
            scope: scope.clone(),
            digest,
            expires: Instant::now() + Duration::from_secs(300),
            values,
        });
    }
}

fn visual_token(tk: &Tokenizer, token: &str) -> Result<u32, Failure> {
    match tk.encode(token, true).as_slice() {
        &[id] if tk.is_special(id) => Ok(id),
        _ => Err(Failure::Internal(format!(
            "Inkling tokenizer missing {token}"
        ))),
    }
}
