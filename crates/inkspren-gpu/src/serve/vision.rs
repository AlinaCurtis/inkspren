use super::{encode_text, prefix, replies::Replies, Failure, Protocol, Request, Tokenizer};
use crate::{ImageRows, ImageValues};
use std::sync::Arc;

#[cfg(feature = "vision")]
use inkspren_serve::prefix::PrefixAccess;
#[cfg(feature = "vision")]
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

/// Image positions per request, over every image in it, earlier turns included: clients send
/// a conversation's images again with each request. One image takes at most 4096
/// (`inkspren_vision::MAX_ROWS`). The GPU holds the rows of the images prefill reads until the
/// request ends (~9 KiB a row, 144 MiB at the limit when nothing is restored).
const MAX_ROWS: usize = 16384;
/// Projected rows kept between requests (`ImageCache`), ~36 MiB.
#[cfg(feature = "vision")]
const RETAINED_ROWS: usize = 4096;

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
    /// The last `newest` images come after the last assistant turn: see [`Self::start_newest`].
    newest: usize,
}

impl Prompt {
    /// Start projecting the images after the last assistant turn, so the projection overlaps
    /// the queue, restore and prefill. Call it once the request has passed its checks: a
    /// refused request projects nothing. Earlier images were sent before and usually lie in a
    /// parked prefix; they start once the restore shows prefill needs them
    /// (`ImageRows::start_from`), or never.
    pub(super) fn start_newest(&self) {
        #[cfg(feature = "vision")]
        for image in &self.images[self.images.len() - self.newest..] {
            image.start_projection();
        }
    }
}

impl Vision {
    pub(super) fn prompt(
        &mut self,
        protocol: &Protocol,
        tk: &Tokenizer,
        request: &Request,
        effort: &str,
        replies: Option<&Replies>,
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
                let values = self.project(image, &request.prefix_access, digest, image_rows)?;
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
            replies,
        )?;
        bounds.images = identities;
        // Every image block becomes an entry of `images`, in order.
        let newest = image_counts(&request.messages).1.min(images.len());
        Ok(Prompt {
            tokens,
            bounds,
            images,
            newest,
        })
    }

    /// The image's rows: cached, or laid out from its header with a deferred projection that
    /// a worker thread runs once started (`Prompt::start_newest`, `ImageRows::start_from`).
    /// Prefill waits for the values at the image's first row (`stage_media_row`), so the
    /// projection overlaps the prefill of the text before it.
    #[cfg(feature = "vision")]
    fn project(
        &mut self,
        image: &inkspren_serve::media::Image,
        access: &PrefixAccess,
        digest: [u8; 32],
        used: usize,
    ) -> Result<Arc<ImageValues>, Failure> {
        if let Some(values) = self.retained.read(access, digest) {
            inkspren_vision::validate_input(&image.encoded, &image.media_type)
                .map_err(|error| Failure::Invalid(error.to_string()))?;
            let rows = values.rows();
            check_rows(used, rows)?;
            if self.trace {
                eprintln!("[inkspren] vision cache=hit rows={rows}");
            }
            return Ok(values);
        }
        let rows = inkspren_vision::planned_rows(
            &image.encoded,
            &image.media_type,
            inkspren_vision::MAX_ROWS,
        )
        .map_err(|error| Failure::Invalid(error.to_string()))?;
        check_rows(used, rows)?;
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
        let job: crate::ProjectionJob = {
            let projector = self.projector.clone().unwrap();
            let (encoded, media_type) = (image.encoded.clone(), image.media_type.clone());
            let (trace, queued) = (self.trace, Instant::now());
            Box::new(move || {
                let started = Instant::now();
                let projected = projector.project(&encoded, &media_type, rows);
                if trace {
                    if let Ok(projected) = &projected {
                        eprintln!("[inkspren] vision cache=miss plan=cpu decoded_to={}x{} rows={} load_us={} start_us={} preprocess_us={} encode_us={}",
                            projected.width, projected.height, projected.values.len() / crate::model::E,
                            load.as_micros(), (started - queued).as_micros(),
                            projected.preprocess.as_micros(), projected.encode.as_micros());
                    }
                }
                projected.map(|projected| projected.values).map_err(|error| error.to_string().into())
            })
        };
        let values = ImageValues::deferred(rows, job);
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
        let max_floats = RETAINED_ROWS * crate::model::E;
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

/// Refuses an image that would take the request past [`MAX_ROWS`] image positions.
fn check_rows(used: usize, rows: usize) -> Result<(), Failure> {
    if used + rows <= MAX_ROWS {
        return Ok(());
    }
    Err(Failure::Invalid(format!(
        "the images in this request need more than {MAX_ROWS} image positions ({used} for the \
         images before this one, {rows} for this one); every image in the conversation counts, \
         so start a new conversation or remove images"
    )))
}

/// `(all, newest)`: the image blocks in `messages`, and those after the last assistant turn.
fn image_counts(messages: &[inkspren_serve::tools::Turn]) -> (usize, usize) {
    use inkspren_serve::{media::Part, tools::Turn};
    let images = |turn: &Turn| match turn {
        Turn::UserMedia(parts) | Turn::ResultMedia { parts, .. } => {
            parts.iter().filter(|part| matches!(part, Part::Image(_))).count()
        }
        _ => 0,
    };
    let newest = messages.iter().rposition(|turn| matches!(turn, Turn::Assistant { .. })).map_or(0, |i| i + 1);
    (messages.iter().map(images).sum(), messages[newest..].iter().map(images).sum())
}

fn visual_token(tk: &Tokenizer, token: &str) -> Result<u32, Failure> {
    match tk.encode(token, true).as_slice() {
        &[id] if tk.is_special(id) => Ok(id),
        _ => Err(Failure::Internal(format!(
            "Inkling tokenizer missing {token}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::{check_rows, image_counts, MAX_ROWS};
    use inkspren_serve::{
        media::{Image, Part},
        tools::Turn,
    };

    fn image() -> Part {
        Part::Image(Image { media_type: "image/png".into(), encoded: Vec::new() })
    }

    #[test]
    fn counts_the_images_after_the_last_assistant_turn_as_newest() {
        let assistant = || Turn::Assistant { thinking: String::new(), text: "ok".into(), calls: Vec::new() };
        let screenshot = |n| Turn::UserMedia((0..n).map(|_| image()).collect());
        let read = |n| Turn::ResultMedia { name: "read".into(), parts: (0..n).map(|_| image()).collect(), is_error: false };
        assert_eq!(image_counts(&[]), (0, 0));
        assert_eq!(image_counts(&[screenshot(2)]), (2, 2));
        // History images (a pasted screenshot, an image the agent read) wait for the restore;
        // only the tool result after the last assistant turn is new.
        let chat = [screenshot(1), assistant(), read(2), assistant(), read(1), Turn::User("next".into())];
        assert_eq!(image_counts(&chat), (4, 1));
        assert_eq!(image_counts(&chat[..4]), (3, 0));
    }

    #[test]
    fn the_budget_covers_every_image_in_the_request() {
        assert!(check_rows(0, 4096).is_ok());
        assert!(check_rows(MAX_ROWS - 625, 625).is_ok());
        let refused = check_rows(MAX_ROWS - 346, 625).unwrap_err().to_string();
        assert!(refused.contains("every image in the conversation counts"), "{refused}");
        assert!(refused.contains(&format!("{}", MAX_ROWS - 346)), "{refused}");
    }
}
