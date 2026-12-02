//! Pinned startup artifacts. Explicit local target paths are never downloaded or substituted.

use ring::digest::{Context, SHA256};
use std::env;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const STAMP_MIN_BYTES: u64 = 16 * 1024 * 1024;
const SAMPLE_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DraftKind {
    DSpark,
    DFlash2,
}

pub struct DraftAssets {
    pub kind: DraftKind,
    pub model: PathBuf,
    pub shortlist: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TargetKind {
    Iq3,
    Iq2,
    Q4,
}

pub enum TargetChoice {
    Registered(TargetKind),
    Local(PathBuf),
}

struct HubSource {
    repo: &'static str,
    rev: &'static str,
}

#[derive(Clone, Copy)]
struct Asset {
    name: &'static str,
    bytes: u64,
    sha256: &'static str,
    hub: Option<&'static HubSource>,
    url: &'static str,
}

impl Asset {
    fn url(self) -> String {
        match self.hub {
            Some(hub) => format!(
                "https://huggingface.co/{}/resolve/{}/{}",
                hub.repo, hub.rev, self.name
            ),
            None => self.url.into(),
        }
    }
}

const UNSLOTH: HubSource = HubSource {
    repo: "unsloth/Inkling-2-Mini-GGUF",
    rev: "8078d149286eec7193795413b9e0643da6d11fa1",
};
const LM_STUDIO: HubSource = HubSource {
    repo: "lmstudio-community/Inkling-2-Mini-GGUF",
    rev: "23c938b028945d4b0fa9f71fb603b5cd1a683e71",
};
const TMI: HubSource = HubSource {
    repo: "thinkingmachines/Inkling-2-Mini",
    rev: "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
};
const INCO: HubSource = HubSource {
    repo: "incoai/Inkling-2-Mini-DFlash2",
    rev: "4f9088ea66c21f2b99ed657d1941c306b03e84d2",
};

const IQ3: Asset = Asset {
    name: "Inkling-2-Mini-UD-IQ3_XXS.gguf",
    bytes: 11_663_310_784,
    sha256: "fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657",
    hub: Some(&UNSLOTH),
    url: "",
};
const IQ2: Asset = Asset {
    name: "Inkling-2-Mini-UD-IQ2_XXS.gguf",
    bytes: 8_486_237_632,
    sha256: "2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544",
    hub: Some(&UNSLOTH),
    url: "",
};
const Q4: Asset = Asset {
    name: "Inkling-2-Mini-Q4_K_M.gguf",
    bytes: 17_478_094_048,
    sha256: "dac3702abcb5684cbcb1fbd148d94b2d531283be974630ac61964d194db483de",
    hub: Some(&LM_STUDIO),
    url: "",
};
const MMPROJ: Asset = Asset {
    name: "mmproj-F16.gguf",
    bytes: 639_348_160,
    sha256: "3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f",
    hub: Some(&UNSLOTH),
    url: "",
};

pub fn resolve_mmproj() -> io::Result<PathBuf> {
    Cache::from_env().resolve(MMPROJ, None, None, download)
}

const DSPARK: Asset = Asset {
    name: "mtp.safetensors",
    bytes: 635_801_416,
    sha256: "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2",
    hub: Some(&TMI),
    url: "",
};
const DFLASH2: Asset = Asset {
    name: "model.safetensors",
    bytes: 989_975_616,
    sha256: "217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee",
    hub: Some(&INCO),
    url: "",
};
// Apache-2.0 Nib artifact, used solely for DSpark proposal projection. The target still
// verifies the full vocabulary; the shortlist is not part of the official DSpark weights.
const SHORTLIST: Asset = Asset {
    name: "draft_shortlist.bin",
    bytes: 262_144,
    sha256: "6ce69b27d20cbc88a33b85b9acc73ddd35205d09256d207852d78feafeb412a5",
    hub: None,
    url: "https://raw.githubusercontent.com/Chromadera/nib/930d82ba93a5419cec05d7fae3d226fa4e19cf26/models/draft_shortlist.bin",
};

pub fn resolve_target(choice: TargetChoice) -> io::Result<PathBuf> {
    let kind = match choice {
        TargetChoice::Local(path) => return local_file(&path),
        TargetChoice::Registered(kind) => kind,
    };
    let (asset, legacy) = match kind {
        TargetKind::Iq3 => (IQ3, None),
        TargetKind::Iq2 => (IQ2, None),
        TargetKind::Q4 => (
            Q4,
            env_path("HOME").map(|home| {
                home.join(".lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF")
                    .join(Q4.name)
            }),
        ),
    };
    Cache::from_env().resolve(asset, None, legacy.as_deref(), download)
}

pub fn is_draft_target(path: &Path) -> io::Result<bool> {
    let cache = Cache::from_env();
    let stamps = cache.stamp_dir();
    let check = |asset| {
        verified_cached(
            path,
            asset,
            stamps.as_deref(),
            STAMP_MIN_BYTES,
            enabled("INK_VERIFY_ASSETS"),
        )
    };
    Ok(check(IQ3)? || check(IQ2)?)
}

pub fn resolve_draft(kind: DraftKind) -> io::Result<DraftAssets> {
    let cache = Cache::from_env();
    let (asset, override_name) = match kind {
        DraftKind::DSpark => (DSPARK, "INK_DSPARK_MODEL"),
        DraftKind::DFlash2 => (DFLASH2, "INK_DFLASH2_MODEL"),
    };
    let model = cache.resolve(asset, env_path(override_name).as_deref(), None, download)?;
    let shortlist = match kind {
        DraftKind::DSpark => Some(cache.resolve(
            SHORTLIST,
            env_path("INK_DSPARK_SHORTLIST").as_deref(),
            None,
            download,
        )?),
        DraftKind::DFlash2 => None,
    };
    Ok(DraftAssets {
        kind,
        model,
        shortlist,
    })
}

fn local_file(path: &Path) -> io::Result<PathBuf> {
    let checked = (|| {
        let canonical = fs::canonicalize(path)?;
        if !fs::metadata(&canonical)?.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "not a regular file",
            ));
        }
        Ok(canonical)
    })();
    checked.map_err(|e: io::Error| at_path("open explicit asset", path, e))
}

fn at_path(operation: &str, path: &Path, error: io::Error) -> io::Error {
    io::Error::new(
        error.kind(),
        format!("{operation} {}: {error}", path.display()),
    )
}

fn env_path(name: &str) -> Option<PathBuf> {
    env::var_os(name)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn enabled(name: &str) -> bool {
    env::var(name)
        .is_ok_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

struct Cache {
    local: Option<PathBuf>,
    hub: Option<PathBuf>,
    offline: bool,
}

impl Cache {
    fn from_env() -> Self {
        let xdg = env_path("XDG_CACHE_HOME")
            .filter(|p| p.is_absolute())
            .or_else(|| env_path("HOME").map(|p| p.join(".cache")));
        Self {
            // The cache directory keeps the upstream name so existing downloads keep verifying.
            local: env_path("INK_ASSET_CACHE")
                .or_else(|| xdg.as_ref().map(|p| p.join("inkling/assets"))),
            hub: env_path("HF_HUB_CACHE")
                .or_else(|| env_path("HUGGINGFACE_HUB_CACHE"))
                .or_else(|| env_path("HF_HOME").map(|p| p.join("hub")))
                .or_else(|| xdg.map(|p| p.join("huggingface/hub"))),
            offline: enabled("INK_OFFLINE") || enabled("HF_HUB_OFFLINE"),
        }
    }

    fn stamp_dir(&self) -> Option<PathBuf> {
        self.local.as_ref().map(|p| p.join(".verified"))
    }

    fn resolve<R: Read>(
        &self,
        asset: Asset,
        explicit: Option<&Path>,
        legacy: Option<&Path>,
        fetch: impl FnOnce(Asset) -> io::Result<R>,
    ) -> io::Result<PathBuf> {
        let stamps = self.stamp_dir();
        let force_full = enabled("INK_VERIFY_ASSETS");
        if let Some(path) = explicit {
            let path = local_file(path)?;
            return match verified_cached(&path, asset, stamps.as_deref(), STAMP_MIN_BYTES, force_full)? {
                true => Ok(path),
                false => Err(at_path("verify explicit asset", &path, invalid(asset))),
            };
        }
        if let (Some(root), Some(source)) = (&self.hub, asset.hub) {
            let repo = root.join(format!("models--{}", source.repo.replace('/', "--")));
            let snapshot = repo.join("snapshots").join(source.rev).join(asset.name);
            let blob = repo.join("blobs").join(asset.sha256);
            // On a normal HF snapshot, both names point at the same blob. Hash it once.
            if let Some(path) = verified_path(&snapshot, asset, stamps.as_deref(), force_full)? {
                return Ok(path);
            }
            if fs::canonicalize(&snapshot).ok().as_ref() != Some(&blob) {
                if let Some(path) = verified_path(&blob, asset, stamps.as_deref(), force_full)? {
                    return Ok(path);
                }
            }
        }
        if let Some(legacy) = legacy {
            if let Some(path) = verified_path(legacy, asset, stamps.as_deref(), force_full)? {
                return Ok(path);
            }
        }
        let dir = self.local.as_ref().map(|p| p.join(asset.sha256));
        if let Some(dir) = &dir {
            if let Some(path) = verified_path(&dir.join(asset.name), asset, stamps.as_deref(), force_full)? {
                return Ok(path);
            }
        }
        if self.offline {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "{} missing or invalid in local caches (offline mode)",
                    asset.name
                ),
            ));
        }
        let dir = dir.ok_or_else(|| {
            io::Error::other("no asset cache; set INK_ASSET_CACHE or XDG_CACHE_HOME")
        })?;
        fs::create_dir_all(dir.parent().unwrap())?;
        let mut builder = DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        if let Err(e) = builder.create(&dir) {
            if e.kind() != io::ErrorKind::AlreadyExists {
                return Err(at_path("create cache", &dir, e));
            }
        }
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join("download.lock"))?;
        lock.lock()?;
        let dest = dir.join(asset.name);
        if let Some(path) = verified_path(&dest, asset, stamps.as_deref(), force_full)? {
            return Ok(path);
        }
        // Under the per-digest lock, this name can only be an interrupted prior write.
        let partial_path = dir.join("download.partial");
        match fs::remove_file(&partial_path) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(at_path("discard incomplete asset", &partial_path, e)),
        }
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&partial_path)?;
        let partial = Partial(partial_path);
        eprintln!(
            "[inkspren] fetching {} ({:.1} MiB)",
            asset.name,
            asset.bytes as f64 / 1048576.0
        );
        let transfer = (|| {
            let mut input = fetch(asset)?;
            transfer(asset, &mut input, Some(&mut file))?;
            file.sync_all()?;
            drop(file);
            fs::rename(&partial.0, &dest)?;
            Ok(())
        })();
        transfer.map_err(|e: io::Error| at_path("fetch pinned asset to", &dest, e))?;
        eprintln!("[inkspren] verified {}", asset.name);
        let canonical = fs::canonicalize(dest)?;
        if asset.bytes >= STAMP_MIN_BYTES {
            if let (Some(stamp_dir), Ok(meta)) = (stamps.as_deref(), fs::metadata(&canonical)) {
                if let Ok(fp) = file_fingerprint(&canonical, &meta) {
                    write_stamp(stamp_dir, asset.sha256, &fp);
                }
            }
        }
        Ok(canonical)
    }
}

struct Partial(PathBuf);
impl Drop for Partial {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn verified_path(
    path: &Path,
    asset: Asset,
    stamp_dir: Option<&Path>,
    force_full: bool,
) -> io::Result<Option<PathBuf>> {
    let canonical = match fs::canonicalize(path) {
        Ok(path) => path,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(at_path("find cached asset", path, e)),
    };
    match verified_cached(&canonical, asset, stamp_dir, STAMP_MIN_BYTES, force_full) {
        Ok(true) => Ok(Some(canonical)),
        Ok(false) => Ok(None),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(at_path("verify cached asset", path, e)),
    }
}

fn verified_cached(
    path: &Path,
    asset: Asset,
    stamp_dir: Option<&Path>,
    stamp_min_bytes: u64,
    force_full: bool,
) -> io::Result<bool> {
    let metadata = fs::metadata(path)?;
    if !metadata.is_file() || metadata.len() != asset.bytes {
        return Ok(false);
    }
    let use_stamp = asset.bytes >= stamp_min_bytes && stamp_dir.is_some();
    if use_stamp && !force_full {
        if let (Some(dir), Ok(fp)) = (stamp_dir, file_fingerprint(path, &metadata)) {
            if read_stamp(dir, asset.sha256).as_deref() == Some(fp.as_str()) {
                return Ok(true);
            }
        }
    }
    let mut file = File::open(path)?;
    match transfer(asset, &mut file, None) {
        Ok(()) => {
            if use_stamp {
                if let (Some(dir), Ok(fp)) = (stamp_dir, file_fingerprint(path, &metadata)) {
                    write_stamp(dir, asset.sha256, &fp);
                }
            }
            Ok(true)
        }
        Err(e) if e.kind() == io::ErrorKind::InvalidData => Ok(false),
        Err(e) => Err(e),
    }
}

fn file_fingerprint(path: &Path, metadata: &fs::Metadata) -> io::Result<String> {
    let len = metadata.len();
    let mut file = File::open(path)?;
    let mut digest = Context::new(&SHA256);
    let mut buf = vec![0u8; (len as usize).min(SAMPLE_BYTES)];
    let chunk = buf.len() as u64;
    let offsets = [
        0u64,
        (len / 2).saturating_sub(chunk / 2),
        len.saturating_sub(chunk),
    ];
    for offset in offsets {
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut buf)?;
        digest.update(&buf);
    }
    let sample: String = digest
        .finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(format!(
            "v1:{}:{}:{}:{}:{}:{}:{}:{sample}",
            metadata.dev(),
            metadata.ino(),
            len,
            metadata.mtime(),
            metadata.mtime_nsec(),
            metadata.ctime(),
            metadata.ctime_nsec(),
        ))
    }
    #[cfg(not(unix))]
    {
        let mtime = metadata
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or((0, 0), |d| (d.as_secs(), d.subsec_nanos()));
        Ok(format!("v1:{len}:{}:{}:{sample}", mtime.0, mtime.1))
    }
}

fn stamp_path(dir: &Path, sha256: &str) -> PathBuf {
    dir.join(format!("{sha256}.stamp"))
}

fn read_stamp(dir: &Path, sha256: &str) -> Option<String> {
    fs::read_to_string(stamp_path(dir, sha256))
        .ok()
        .map(|s| s.trim().to_owned())
}

fn write_stamp(dir: &Path, sha256: &str, fingerprint: &str) {
    if fs::create_dir_all(dir).is_err() {
        return;
    }
    let dst = stamp_path(dir, sha256);
    let tmp = dir.join(format!("{sha256}.{}.tmp", std::process::id()));
    if fs::write(&tmp, fingerprint).is_ok() {
        if fs::rename(&tmp, &dst).is_err() {
            let _ = fs::remove_file(&tmp);
        }
    }
}

fn invalid(asset: Asset) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!(
            "{} does not match the pinned length ({}) and SHA-256 ({})",
            asset.name, asset.bytes, asset.sha256
        ),
    )
}

fn transfer(asset: Asset, from: &mut impl Read, mut to: Option<&mut File>) -> io::Result<()> {
    let mut buf = vec![0; 1024 * 1024];
    let mut digest = Context::new(&SHA256);
    let mut bytes = 0;
    let mut now = Instant::now();
    loop {
        let n = from.read(&mut buf)?;
        if n == 0 {
            break;
        }
        bytes += n as u64;
        if bytes > asset.bytes {
            return Err(invalid(asset));
        }
        digest.update(&buf[..n]);
        if let Some(f) = &mut to {
            f.write_all(&buf[..n])?;
            if now.elapsed() >= Duration::from_secs(5) {
                eprintln!(
                    "[inkspren] {}: {:.1}/{:.1} MiB",
                    asset.name,
                    bytes as f64 / 1048576.0,
                    asset.bytes as f64 / 1048576.0
                );
                now = Instant::now();
            }
        }
    }
    let hash: String = digest
        .finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if bytes != asset.bytes || hash != asset.sha256 {
        return Err(invalid(asset));
    }
    Ok(())
}

fn download(asset: Asset) -> io::Result<impl Read> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .https_only(true)
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(120)))
        .timeout_recv_body(Some(Duration::from_secs(3 * 3600)))
        .build()
        .into();
    let (_, body) = agent
        .get(asset.url())
        .call()
        .map_err(|error| io::Error::other(format!("{}: {error}", asset.url())))?
        .into_parts();
    Ok(body.into_reader())
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{mpsc, Barrier};

    const TARGET_SOURCE: HubSource = HubSource {
        repo: "test/target",
        rev: "012345",
    };
    const TARGET: Asset = Asset {
        name: "target.gguf",
        bytes: 3,
        sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        hub: Some(&TARGET_SOURCE),
        url: "",
    };
    const DRAFT: Asset = Asset {
        name: "draft.safetensors",
        bytes: 5,
        sha256: "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
        hub: None,
        url: "https://example.invalid/draft",
    };

    fn fixture() -> (tempfile::TempDir, Cache) {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache {
            local: Some(dir.path().join("managed")),
            hub: Some(dir.path().join("hub")),
            offline: false,
        };
        (dir, cache)
    }

    #[test]
    fn selected_assets_fetch_only_on_miss_then_reuse_offline() {
        for (target_cached, draft_cached, with_draft) in [
            (false, false, false),
            (false, false, true),
            (false, true, true),
            (true, false, true),
            (true, true, true),
        ] {
            let (_dir, mut cache) = fixture();
            let fetches = std::cell::RefCell::new(Vec::new());
            let fetch = |a: Asset| {
                fetches.borrow_mut().push(a.name);
                Ok(&b"abchello"[if a.name == TARGET.name { 0..3 } else { 3..8 }])
            };
            if target_cached {
                cache.resolve(TARGET, None, None, fetch).unwrap();
            }
            if draft_cached {
                cache.resolve(DRAFT, None, None, fetch).unwrap();
            }
            fetches.borrow_mut().clear();
            let target = cache.resolve(TARGET, None, None, fetch).unwrap();
            assert_eq!(fs::read(&target).unwrap(), b"abc");
            let draft = with_draft.then(|| cache.resolve(DRAFT, None, None, fetch).unwrap());
            if let Some(path) = &draft {
                assert_eq!(fs::read(path).unwrap(), b"hello");
            }
            let expected: Vec<_> = [
                (!target_cached, TARGET.name),
                (with_draft && !draft_cached, DRAFT.name),
            ]
            .into_iter()
            .filter_map(|(need, name)| need.then_some(name))
            .collect();
            assert_eq!(*fetches.borrow(), expected);
            fetches.borrow_mut().clear();
            cache.offline = true;
            assert_eq!(cache.resolve(TARGET, None, None, fetch).unwrap(), target);
            if let Some(path) = draft {
                assert_eq!(cache.resolve(DRAFT, None, None, fetch).unwrap(), path);
            } else {
                assert_eq!(
                    cache.resolve(DRAFT, None, None, fetch).unwrap_err().kind(),
                    io::ErrorKind::NotFound
                );
            }
            assert!(fetches.borrow().is_empty());
        }
    }

    #[test]
    fn reuses_a_verified_hub_snapshot_without_managed_copy() {
        let (_dir, mut cache) = fixture();
        let repo = cache.hub.as_ref().unwrap().join("models--test--target");
        let blob = repo.join("blobs").join(TARGET.sha256);
        let snapshot = repo
            .join("snapshots")
            .join(TARGET_SOURCE.rev)
            .join(TARGET.name);
        fs::create_dir_all(blob.parent().unwrap()).unwrap();
        fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
        fs::write(&blob, b"abc").unwrap();
        std::os::unix::fs::symlink(&blob, snapshot).unwrap();
        cache.offline = true;
        let no_fetch = |_| -> io::Result<&[u8]> { panic!("cache hit tried the network") };
        assert_eq!(cache.resolve(TARGET, None, None, no_fetch).unwrap(), blob);
        assert!(!cache.local.as_ref().unwrap().exists());
        fs::write(&blob, b"bad").unwrap();
        assert_eq!(
            cache
                .resolve(TARGET, None, None, no_fetch)
                .unwrap_err()
                .kind(),
            io::ErrorKind::NotFound
        );
    }

    #[test]
    fn corrupt_and_partial_files_are_not_published_or_reused() {
        let (_dir, cache) = fixture();
        let dir = cache.local.as_ref().unwrap().join(TARGET.sha256);
        fs::create_dir_all(&dir).unwrap();
        let partial = dir.join("download.partial");
        let dest = dir.join(TARGET.name);
        fs::write(&partial, b"interrupted").unwrap();
        for bad in [b"ab".as_slice(), b"wrong", b"xyz"] {
            let failure = cache.resolve(TARGET, None, None, |_| Ok(bad)).unwrap_err();
            assert_eq!(failure.kind(), io::ErrorKind::InvalidData);
            assert!(!dest.exists());
            assert!(!partial.exists());
        }
        fs::write(&dest, b"xyz").unwrap();
        assert!(cache
            .resolve(TARGET, None, None, |_| Err::<&[u8], _>(io::Error::other(
                "remote error"
            )))
            .is_err());
        assert_eq!(fs::read(&dest).unwrap(), b"xyz");
        assert_eq!(
            cache
                .resolve(TARGET, None, None, |_| Ok(b"abc".as_slice()))
                .unwrap(),
            dest
        );
        assert_eq!(fs::read(&dest).unwrap(), b"abc");
    }

    #[test]
    fn explicit_paths_are_authoritative() {
        let (dir, cache) = fixture();
        let path = dir.path().join("local.gguf");
        assert_eq!(
            resolve_target(TargetChoice::Local(path.clone()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::NotFound
        );
        fs::write(&path, b"custom").unwrap();
        assert_eq!(
            resolve_target(TargetChoice::Local(path.clone())).unwrap(),
            path
        );
        let r = cache.resolve(TARGET, Some(&path), None, |_| -> io::Result<&[u8]> {
            panic!("invalid explicit override fetched")
        });
        assert_eq!(r.unwrap_err().kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn concurrent_resolvers_share_one_atomic_publish() {
        let (_dir, cache) = fixture();
        let start = Barrier::new(5);
        let fetches = AtomicUsize::new(0);
        let (requested, entered) = mpsc::channel();
        let (release, released) = mpsc::channel();
        let released = std::sync::Mutex::new(released);
        let dest = cache
            .local
            .as_ref()
            .unwrap()
            .join(TARGET.sha256)
            .join(TARGET.name);
        std::thread::scope(|scope| {
            let threads: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        cache.resolve(TARGET, None, None, |_| {
                            if fetches.fetch_add(1, Ordering::SeqCst) == 0 {
                                requested.send(()).unwrap();
                                released
                                    .lock()
                                    .unwrap()
                                    .recv_timeout(Duration::from_secs(3))
                                    .unwrap();
                            }
                            Ok(b"abc".as_slice())
                        })
                    })
                })
                .collect();
            start.wait();
            entered.recv_timeout(Duration::from_secs(3)).unwrap();
            assert!(!dest.exists(), "published a file before any body was read");
            release.send(()).unwrap();
            for t in threads {
                assert_eq!(t.join().unwrap().unwrap(), dest);
            }
        });
        assert_eq!(fetches.load(Ordering::SeqCst), 1);
        assert_eq!(fs::read(dest).unwrap(), b"abc");
    }

    #[test]
    fn verification_stamp_caches_valid_asset_and_rejects_mutations() {
        let (dir, _) = fixture();
        let stamp_dir = dir.path().join("stamps");
        let file = dir.path().join("target.gguf");
        fs::write(&file, b"abc").unwrap();

        assert!(verified_cached(&file, TARGET, Some(&stamp_dir), 1, false).unwrap());
        assert!(stamp_path(&stamp_dir, TARGET.sha256).exists());

        // Second check hits the stamp cleanly.
        assert!(verified_cached(&file, TARGET, Some(&stamp_dir), 1, false).unwrap());

        // Mutating content in-place invalidates the sample fingerprint even if timestamps match.
        fs::write(&file, b"axc").unwrap();
        assert!(!verified_cached(&file, TARGET, Some(&stamp_dir), 1, false).unwrap());

        // Restoring valid bytes re-verifies and refreshes the stamp, and force_full still works.
        fs::write(&file, b"abc").unwrap();
        assert!(verified_cached(&file, TARGET, Some(&stamp_dir), 1, true).unwrap());
        assert!(verified_cached(&file, TARGET, Some(&stamp_dir), 1, false).unwrap());
    }
}
