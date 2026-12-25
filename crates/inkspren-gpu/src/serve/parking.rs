//! Worker-owned, best-effort storage of scoped prompt checkpoints.

use crate::cache::backing::PageBacking;
use inkspren_serve::parking::Limits;
use std::{
    cell::Cell,
    io,
    rc::{Rc, Weak},
    time::Duration,
};

pub(super) trait Payload {
    fn bytes(&self) -> u64;
    /// Bytes [`Self::write_disk`] writes; a format header may add to [`Self::bytes`].
    fn disk_bytes(&self) -> u64 {
        self.bytes()
    }
    fn write_disk(&self, target: &mut PageBacking) -> io::Result<()>;
}

fn log_event(event: &str, reason: &str, bytes: u64, tier: &str, ram: u64, disk: u64, entries: usize) {
    eprintln!("[parking] event={event} reason={reason} bytes={bytes} tier={tier} entries={entries} ram_bytes={ram} disk_bytes={disk}");
}

pub(super) enum Residence<R> {
    Ram(R),
    Disk(PageBacking),
}

impl<R: Payload> Residence<R> {
    fn bytes(&self) -> u64 {
        match self {
            Self::Ram(data) => data.bytes(),
            Self::Disk(data) => data.len_bytes(),
        }
    }

    fn tier(&self) -> Tier {
        match self {
            Self::Ram(_) => Tier::Ram,
            Self::Disk(_) => Tier::Disk,
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Tier {
    Ram,
    Disk,
}

#[derive(Default)]
struct Usage {
    ram: Cell<u64>,
    disk: Cell<u64>,
}

struct Image<M, R: Payload> {
    metadata: M,
    metadata_bytes: u64,
    payload: Residence<R>,
    usage: Rc<Usage>,
}

impl<M, R: Payload> Image<M, R> {
    fn ram_bytes(&self) -> u64 {
        self.metadata_bytes
            + if self.payload.tier() == Tier::Ram {
                self.payload.bytes()
            } else {
                0
            }
    }
}

impl<M, R: Payload> Drop for Image<M, R> {
    fn drop(&mut self) {
        self.usage.ram.set(self.usage.ram.get() - self.ram_bytes());
        if self.payload.tier() == Tier::Disk {
            self.usage
                .disk
                .set(self.usage.disk.get() - self.payload.bytes());
        }
    }
}

struct Entry<K, M, R: Payload> {
    key: K,
    image: Rc<Image<M, R>>,
    revision: u64,
    // An evicted newer entry must still fence any older live claim.
    fence: Option<Rc<Cell<u64>>>,
    anchor: bool,
    completed: Duration,
    /// Written to the checkpoint store (`--parking-store`), or read from it.
    persisted: bool,
    /// The state after a reply (`--reply-checkpoint`), beside its conversation's prompt-end
    /// checkpoint. It serves the next turn only, so it never becomes an anchor.
    reply: bool,
    /// A reply checkpoint extends this one, so the store gets that one instead.
    deferred: bool,
}

impl<K, M, R: Payload> Entry<K, M, R> {
    fn unsaved(&self) -> bool {
        !self.persisted && !self.deferred && self.image.payload.tier() == Tier::Ram
    }
}

/// Where a finished request's reply checkpoint goes (`--reply-checkpoint`).
pub(super) struct ReplySlot<K> {
    key: K,
    key_bytes: u64,
    revision: u64,
    fence: Option<Rc<Cell<u64>>>,
}

pub(super) struct Parking<K, M, R: Payload> {
    limits: Limits,
    // Oldest completed first, stable even when two jobs share one clock tick.
    entries: Vec<Entry<K, M, R>>,
    usage: Rc<Usage>,
    revision: u64,
    fences: Vec<(K, Weak<Cell<u64>>)>,
    /// Claims alive now: requests in flight that use parking.
    live: Rc<Cell<usize>>,
}

/// Counts a claim in [`Parking::live_claims`] until it is dropped.
struct LiveClaim(Rc<Cell<usize>>);

impl LiveClaim {
    fn new(live: &Rc<Cell<usize>>) -> Self {
        live.set(live.get() + 1);
        Self(live.clone())
    }
}

impl Drop for LiveClaim {
    fn drop(&mut self) {
        self.0.set(self.0.get() - 1);
    }
}

impl<K: Eq + Clone, M, R: Payload> Parking<K, M, R> {
    pub(super) fn new(limits: Limits) -> Self {
        Self {
            limits,
            entries: Vec::new(),
            usage: Rc::default(),
            revision: 0,
            fences: Vec::new(),
            live: Rc::default(),
        }
    }

    /// Requests in flight that hold a claim.
    pub(super) fn live_claims(&self) -> usize {
        self.live.get()
    }

    /// The best score any entry gets, without claiming it.
    pub(super) fn best<S: Ord>(&self, mut score: impl FnMut(&K, &M) -> Option<S>) -> Option<S> {
        self.entries
            .iter()
            .filter_map(|e| score(&e.key, &e.image.metadata))
            .max()
    }

    /// Adds a completed checkpoint that already lives on disk (one read from the checkpoint
    /// store), as the newest entry. Makes room under the session cap like a publication;
    /// returns whether it was added.
    pub(super) fn insert_disk(
        &mut self,
        key: K,
        metadata: M,
        metadata_bytes: u64,
        payload: PageBacking,
        at: Duration,
    ) -> bool {
        if self.limits.sessions == 0 {
            return false;
        }
        if self.entries.len() >= self.limits.sessions {
            let Some(i) = self.least_useful(evictable) else {
                return false;
            };
            self.remove_logged(i, "session_cap");
        }
        let bytes = payload.len_bytes();
        self.usage.ram.set(self.ram_bytes() + metadata_bytes);
        self.usage.disk.set(self.disk_bytes() + bytes);
        let image = Rc::new(Image {
            metadata,
            metadata_bytes,
            payload: Residence::Disk(payload),
            usage: self.usage.clone(),
        });
        self.entries.push(Entry {
            key,
            image,
            revision: 0,
            fence: None,
            anchor: false,
            completed: at,
            persisted: true,
            reply: false,
            deferred: false,
        });
        log_event("import", "store", bytes, "disk", self.ram_bytes(), self.disk_bytes(), self.entries.len());
        true
    }

    /// Calls `persist` for each RAM entry not yet written to the store whose completion is at
    /// least `after` old (oldest first) and marks the ones it wrote. Stops at the first error.
    pub(super) fn persist_pending<E>(
        &mut self,
        now: Duration,
        after: Duration,
        mut persist: impl FnMut(&K, &M, bool, &R) -> Result<bool, E>,
    ) -> Result<(), E> {
        for entry in &mut self.entries {
            if !entry.unsaved() || now < entry.completed.saturating_add(after) {
                continue;
            }
            let Residence::Ram(payload) = &entry.image.payload else {
                continue;
            };
            if persist(&entry.key, &entry.image.metadata, entry.anchor, payload)? {
                entry.persisted = true;
            }
        }
        Ok(())
    }

    /// Visits every RAM entry not yet written to the store (oldest first), ignoring age.
    pub(super) fn pending_ram(&self, mut visit: impl FnMut(&K, &M, bool, &R)) {
        for entry in &self.entries {
            if !entry.unsaved() {
                continue;
            }
            if let Residence::Ram(payload) = &entry.image.payload {
                visit(&entry.key, &entry.image.metadata, entry.anchor, payload);
            }
        }
    }

    /// Calls `persist` for each RAM entry not yet written to the store (oldest first), ignoring
    /// age, and marks the ones it handled.
    pub(super) fn flush_pending<E>(
        &mut self,
        mut persist: impl FnMut(&K, &M, bool, &R) -> Result<bool, E>,
    ) -> Result<(), E> {
        for entry in &mut self.entries {
            if !entry.unsaved() {
                continue;
            }
            let Residence::Ram(payload) = &entry.image.payload else {
                continue;
            };
            if persist(&entry.key, &entry.image.metadata, entry.anchor, payload)? {
                entry.persisted = true;
            }
        }
        Ok(())
    }

    /// When the store holds an entry: the time its pending write is due.
    pub(super) fn next_persist(&self, after: Duration) -> Option<Duration> {
        self.entries
            .iter()
            .filter(|e| e.unsaved())
            .map(|e| e.completed.saturating_add(after))
            .min()
    }

    fn remove_logged(&mut self, i: usize, reason: &str) -> Entry<K, M, R> {
        let entry = self.entries.remove(i);
        let tier = match entry.image.payload.tier() {
            Tier::Ram => "ram",
            Tier::Disk => "disk",
        };
        let bytes = entry.image.payload.bytes();
        let held = if evictable(&entry) { "" } else { "_held" };
        // A claim may still hold the image: its storage is released when the claim ends.
        log_event(&format!("drop{held}"), reason, bytes, tier, self.ram_bytes(), self.disk_bytes(), self.entries.len());
        entry
    }

    pub(super) fn any(&self, mut predicate: impl FnMut(&M) -> bool) -> bool {
        self.entries.iter().any(|entry| predicate(&entry.image.metadata))
    }

    #[cfg(test)]
    pub(super) fn claim(&mut self, key: K, key_bytes: u64) -> Claim<K, M, R> {
        let destination = key.clone();
        self.claim_by(key, key_bytes, |key, _| (*key == destination).then_some(()))
    }

    pub(super) fn claim_by<S: Ord>(
        &mut self,
        key: K,
        key_bytes: u64,
        score: impl FnMut(&K, &M) -> Option<S>,
    ) -> Claim<K, M, R> {
        let mut prior = [None, None];
        for entry in self
            .entries
            .iter()
            .filter(|e| e.fence.is_some() && e.key == key)
        {
            prior[usize::from(entry.anchor)] = Some(entry.image.clone());
        }
        let mut claim = self.claim_distinct(key, key_bytes, score);
        self.fences.retain(|(_, fence)| fence.strong_count() != 0);
        let fence = self
            .fences
            .iter()
            .find(|(dest, _)| dest == &claim.key)
            .map(|(_, fence)| fence.upgrade().unwrap())
            .unwrap_or_else(|| {
                let fence = Rc::new(Cell::new(0));
                self.fences.push((claim.key.clone(), Rc::downgrade(&fence)));
                fence
            });
        claim.fence = Some(fence);
        claim.prior = prior;
        claim
    }

    /// Content identity decides the read; hints only influence its score.
    /// A completed candidate appends instead of replacing entries with this hint.
    pub(super) fn claim_distinct<S: Ord>(
        &mut self,
        hint: K,
        hint_bytes: u64,
        mut score: impl FnMut(&K, &M) -> Option<S>,
    ) -> Claim<K, M, R> {
        let source = self
            .entries
            .iter()
            .filter_map(|e| score(&e.key, &e.image.metadata).map(|score| (e, score)))
            .max_by(|a, b| a.1.cmp(&b.1))
            .map(|(entry, _)| (entry.revision, entry.image.clone()));
        self.revision = self
            .revision
            .checked_add(1)
            .expect("Messages revision exhausted");
        Claim {
            key: hint,
            key_bytes: hint_bytes,
            revision: self.revision,
            fence: None,
            prior: [None, None],
            source,
            candidate: None,
            used: false,
            discard: false,
            keep_level: false,
            _live: LiveClaim::new(&self.live),
        }
    }

    pub(super) fn next_expiry(&self, ttl: impl Fn(&M) -> Option<Duration>) -> Option<Duration> {
        self.entries
            .iter()
            .filter_map(|entry| Some(entry.completed.saturating_add(ttl(&entry.image.metadata)?)))
            .min()
    }

    pub(super) fn expire(&mut self, now: Duration, ttl: impl Fn(&M) -> Option<Duration>) {
        // Active claims keep their immutable storage charged, even if expiry removes their entry.
        while let Some(i) = self.entries.iter().position(|entry| {
            ttl(&entry.image.metadata).is_some_and(|ttl| now >= entry.completed.saturating_add(ttl))
        }) {
            self.remove_logged(i, "ttl");
        }
    }

    /// The worker can sleep until this deadline; pinned entries cannot demote.
    pub(super) fn next_deadline(&self) -> Option<Duration> {
        let disk = self.limits.disk.as_ref()?;
        self.entries
            .iter()
            .find(|e| evictable(e) && e.image.payload.tier() == Tier::Ram)
            .map(|e| e.completed.saturating_add(disk.after))
    }

    pub(super) fn maintain(&mut self, now: Duration) {
        if !self.next_deadline().is_some_and(|deadline| now >= deadline) {
            return;
        }
        let started = std::time::Instant::now();
        let (ram_before, disk_before) = (self.ram_bytes(), self.disk_bytes());
        let mut processed = 0;
        while self.next_deadline().is_some_and(|deadline| now >= deadline) {
            let i = self
                .entries
                .iter()
                .position(|e| evictable(e) && e.image.payload.tier() == Tier::Ram)
                .unwrap();
            self.demote_or_evict(i);
            processed += 1;
        }
        eprintln!("[inkspren] Messages idle parking: processed={processed} ram_before={ram_before} ram_after={} disk_before={disk_before} disk_after={} elapsed_ms={:.3}",
            self.ram_bytes(), self.disk_bytes(), started.elapsed().as_secs_f64() * 1000.);
    }

    /// After `level` became an anchor, keep at most one other anchor in its conversation:
    /// the root, which is a prefix of every other anchor there (system and tools, say).
    /// Older levels between the root and `level` are dropped.
    fn keep_root_and_level(
        &mut self,
        belongs: &impl Fn(&Entry<K, M, R>) -> bool,
        level: usize,
        matches_anchor: &impl Fn(&M, &M) -> bool,
    ) {
        let level = self.entries[level].image.clone();
        let others: Vec<Rc<Image<M, R>>> = self
            .entries
            .iter()
            .filter(|entry| belongs(entry) && entry.anchor && !Rc::ptr_eq(&entry.image, &level))
            .map(|entry| entry.image.clone())
            .collect();
        if others.len() < 2 {
            return;
        }
        let root = others
            .iter()
            .find(|root| {
                others
                    .iter()
                    .all(|other| Rc::ptr_eq(root, other) || matches_anchor(&root.metadata, &other.metadata))
            })
            .cloned();
        drop(others);
        while let Some(i) = self.entries.iter().position(|entry| {
            belongs(entry)
                && entry.anchor
                && !Rc::ptr_eq(&entry.image, &level)
                && root.as_ref().is_none_or(|root| !Rc::ptr_eq(&entry.image, root))
        }) {
            self.remove_logged(i, "older_level");
        }
    }

    pub(super) fn ram_bytes(&self) -> u64 {
        self.usage.ram.get()
    }
    pub(super) fn disk_bytes(&self) -> u64 {
        self.usage.disk.get()
    }

    /// Adds the state after a finished reply beside its conversation's other checkpoints,
    /// replacing the conversation's previous one. It must not cost anyone else a checkpoint:
    /// without free room it takes the place of the conversation's own prompt-end checkpoint
    /// (this request's, or an earlier one if this request saved none), and otherwise it is skipped.
    pub(super) fn publish_reply<E>(
        &mut self,
        slot: ReplySlot<K>,
        metadata_bytes: u64,
        payload_bytes: u64,
        at: Duration,
        capture: impl FnOnce() -> Result<Option<(M, R)>, E>,
    ) -> Result<bool, E> {
        let skip = |parking: &Self, reason: &str| {
            log_event("skip_reply", reason, payload_bytes, "ram", parking.ram_bytes(), parking.disk_bytes(), parking.entries.len());
            Ok(false)
        };
        if slot.fence.as_ref().is_some_and(|fence| fence.get() > slot.revision) {
            return skip(self, "newer_revision");
        }
        while let Some(i) = self
            .entries
            .iter()
            .position(|entry| entry.reply && same_fence(&entry.fence, &slot.fence))
        {
            self.remove_logged(i, "superseded");
        }
        let own = |entry: &Entry<K, M, R>| {
            !entry.reply && !entry.anchor && (entry.revision == slot.revision || same_fence(&entry.fence, &slot.fence))
        };
        let metadata_bytes = metadata_bytes + slot.key_bytes;
        let bytes = metadata_bytes + payload_bytes;
        let fits = |ram: u64, entries: usize| {
            ram.checked_add(bytes).is_some_and(|ram| ram <= self.limits.ram_bytes) && entries < self.limits.sessions
        };
        if !fits(self.ram_bytes(), self.entries.len()) {
            let Some(i) = self.entries.iter().position(|entry| own(entry) && evictable(entry)) else {
                return skip(self, "no_free_room");
            };
            if !fits(self.ram_bytes() - self.entries[i].image.ram_bytes(), self.entries.len() - 1) {
                return skip(self, "no_free_room");
            }
            self.remove_logged(i, "replaced_by_reply");
        }
        let Some((metadata, payload)) = capture()? else {
            return Ok(false);
        };
        assert_eq!(payload.bytes(), payload_bytes);
        self.usage.ram.set(self.ram_bytes() + bytes);
        if let Some(entry) = self.entries.iter_mut().find(|entry| own(entry)) {
            entry.deferred = true;
        }
        self.entries.push(Entry {
            key: slot.key,
            image: Rc::new(Image {
                metadata,
                metadata_bytes,
                payload: Residence::Ram(payload),
                usage: self.usage.clone(),
            }),
            revision: slot.revision,
            fence: slot.fence,
            anchor: false,
            completed: at,
            persisted: false,
            reply: true,
            deferred: false,
        });
        log_event("publish", "reply", payload_bytes, "ram", self.ram_bytes(), self.disk_bytes(), self.entries.len());
        Ok(true)
    }

    fn demote_or_evict(&mut self, mut i: usize) {
        let mut entry = self.entries.remove(i);
        let image = Rc::get_mut(&mut entry.image).unwrap();
        let Residence::Ram(source) = &image.payload else {
            unreachable!()
        };
        let len = source.bytes();
        let disk_len = source.disk_bytes();
        let dropped = |parking: &Self, why: &str| {
            log_event("drop", why, len, "ram", parking.ram_bytes() - len, parking.disk_bytes(), parking.entries.len());
        };
        let Some(disk) = &self.limits.disk else {
            dropped(self, "ram_full_no_disk_tier");
            return;
        };
        let Some(available) = disk.bytes.checked_sub(disk_len) else {
            dropped(self, "larger_than_disk_tier");
            return;
        };
        let reclaimable = self.entries[..i]
            .iter()
            .filter(|e| evictable(e) && e.image.payload.tier() == Tier::Disk)
            .map(|e| e.image.payload.bytes())
            .sum::<u64>();
        if self.disk_bytes() - reclaimable > available {
            dropped(self, "disk_tier_full");
            return;
        }
        while self.disk_bytes() > available {
            let older = self.entries[..i]
                .iter()
                .position(|e| evictable(e) && e.image.payload.tier() == Tier::Disk)
                .unwrap();
            self.remove_logged(older, "disk_full");
            i -= 1;
        }
        let Some(disk) = &self.limits.disk else { unreachable!() };
        let demote = || -> io::Result<PageBacking> {
            let mut target = PageBacking::temporary(&disk.dir, disk_len)?;
            source.write_disk(&mut target)?;
            assert_eq!(target.len_bytes(), disk_len);
            Ok(target)
        };
        match demote() {
            Ok(file) => {
                image.payload = Residence::Disk(file);
                self.usage.ram.set(self.ram_bytes() - len);
                self.usage.disk.set(self.disk_bytes() + disk_len);
                log_event("demote", "ram_full_or_idle", disk_len, "disk", self.ram_bytes(), self.disk_bytes(), self.entries.len() + 1);
                self.entries.insert(i, entry);
            }
            Err(error) => {
                eprintln!("[parking] event=demote_failed bytes={disk_len} error={error}");
                dropped(self, "demote_failed");
            }
        }
    }

    /// Whether a reply checkpoint of the same request holds everything `entry` does.
    fn extended(&self, entry: &Entry<K, M, R>) -> bool {
        !entry.reply
            && !entry.anchor
            && self.entries.iter().any(|other| other.reply && other.revision == entry.revision)
    }

    /// The entry to give up first: the oldest prompt end that a reply checkpoint extends, so that
    /// keeping replies costs no other conversation its only checkpoint, then the oldest of all.
    fn least_useful(&self, may_go: impl Fn(&Entry<K, M, R>) -> bool) -> Option<usize> {
        self.entries
            .iter()
            .position(|entry| may_go(entry) && self.extended(entry))
            .or_else(|| self.entries.iter().position(&may_go))
    }

    fn make_ram_room(&mut self, bytes: u64) {
        let available = self.limits.ram_bytes - bytes;
        while self.ram_bytes() > available {
            let in_ram = |e: &Entry<K, M, R>| evictable(e) && e.image.payload.tier() == Tier::Ram;
            if let Some(i) = self.least_useful(in_ram) {
                if self.extended(&self.entries[i]) {
                    self.remove_logged(i, "extended_by_reply");
                } else {
                    self.demote_or_evict(i);
                }
            } else {
                let i = self.entries.iter().position(evictable).unwrap();
                self.remove_logged(i, "ram_full");
            }
        }
    }
}

fn evictable<K, M, R: Payload>(entry: &Entry<K, M, R>) -> bool {
    Rc::strong_count(&entry.image) == 1
}

fn same_fence(a: &Option<Rc<Cell<u64>>>, b: &Option<Rc<Cell<u64>>>) -> bool {
    matches!((a, b), (Some(a), Some(b)) if Rc::ptr_eq(a, b))
}

pub(super) struct Claim<K, M, R: Payload> {
    key: K,
    key_bytes: u64,
    revision: u64,
    fence: Option<Rc<Cell<u64>>>,
    prior: [Option<Rc<Image<M, R>>>; 2],
    source: Option<(u64, Rc<Image<M, R>>)>,
    candidate: Option<Rc<Image<M, R>>>,
    used: bool,
    discard: bool,
    /// The restored checkpoint sits at one of this request's inner cache marks.
    keep_level: bool,
    _live: LiveClaim,
}

impl<K: Eq + Clone, M, R: Payload> Claim<K, M, R> {
    pub(super) fn revision(&self) -> u64 {
        self.revision
    }

    pub(super) fn source_revision(&self) -> Option<u64> {
        self.source.as_ref().map(|(revision, _)| *revision)
    }

    pub(super) fn checkpoint(&self) -> Option<(&M, &Residence<R>)> {
        self.source
            .as_ref()
            .map(|(_, image)| (&image.metadata, &image.payload))
    }

    pub(super) fn reply_slot(&self) -> ReplySlot<K> {
        ReplySlot {
            key: self.key.clone(),
            key_bytes: self.key_bytes,
            revision: self.revision,
            fence: self.fence.clone(),
        }
    }

    /// Whether this request continues from the state after a reply.
    pub(super) fn restored_reply(&self, parking: &Parking<K, M, R>) -> bool {
        self.used
            && self.source.as_ref().is_some_and(|(_, image)| {
                parking.entries.iter().any(|entry| entry.reply && Rc::ptr_eq(&entry.image, image))
            })
    }

    /// The conversation's saved prompt ends (not its replies).
    pub(super) fn prompt_ends<'a>(&'a self, parking: &'a Parking<K, M, R>) -> impl Iterator<Item = &'a M> {
        parking
            .entries
            .iter()
            .filter(|entry| !entry.reply && same_fence(&entry.fence, &self.fence))
            .map(|entry| &entry.image.metadata)
    }

    pub(super) fn has_candidate(&self) -> bool {
        self.candidate.is_some()
    }

    fn may_publish(&self) -> bool {
        self.fence
            .as_ref()
            .is_none_or(|fence| fence.get() <= self.revision)
    }

    pub(super) fn payload_budget(&self, parking: &Parking<K, M, R>) -> u64 {
        if parking.limits.sessions == 0 || !self.may_publish() {
            return 0;
        }
        let reclaimable = parking
            .entries
            .iter()
            .filter(|entry| evictable(entry))
            .map(|entry| entry.image.ram_bytes())
            .sum::<u64>();
        parking
            .limits
            .ram_bytes
            .saturating_sub(parking.ram_bytes() - reclaimable)
            .saturating_sub(self.key_bytes)
    }

    pub(super) fn capture<E>(
        &mut self,
        parking: &mut Parking<K, M, R>,
        metadata_bytes: u64,
        payload_bytes: u64,
        capture: impl FnOnce() -> Result<Option<(M, R)>, E>,
    ) -> Result<bool, E> {
        assert!(self.candidate.is_none());
        let budget = self.payload_budget(parking);
        if budget == 0
            || metadata_bytes
                .checked_add(payload_bytes)
                .is_none_or(|bytes| bytes > budget)
        {
            return Ok(false);
        }
        let metadata_bytes = metadata_bytes + self.key_bytes;
        let bytes = metadata_bytes + payload_bytes;
        parking.make_ram_room(bytes);
        let Some((metadata, payload)) = capture()? else {
            return Ok(false);
        };
        assert_eq!(payload.bytes(), payload_bytes);
        parking.usage.ram.set(parking.ram_bytes() + bytes);
        self.candidate = Some(Rc::new(Image {
            metadata,
            metadata_bytes,
            payload: Residence::Ram(payload),
            usage: parking.usage.clone(),
        }));
        Ok(true)
    }

    /// Attach optional RAM metadata without evicting another target checkpoint.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn attach<E>(
        &mut self,
        parking: &Parking<K, M, R>,
        bytes: u64,
        attach: impl FnOnce(&mut M) -> Result<bool, E>,
    ) -> Result<bool, E> {
        let image = Rc::get_mut(self.candidate.as_mut().expect("captured target")).unwrap();
        if bytes > parking.limits.ram_bytes - parking.ram_bytes() || !attach(&mut image.metadata)? {
            return Ok(false);
        }
        image.metadata_bytes += bytes;
        parking.usage.ram.set(parking.ram_bytes() + bytes);
        Ok(true)
    }

    pub(super) fn used(&mut self) {
        self.used = true;
    }

    pub(super) fn discard(&mut self) {
        self.discard = true;
    }

    /// Keep the restored checkpoint as an anchor when this request publishes a longer one.
    ///
    /// For a restore at one of the request's own inner cache marks: the client marks that
    /// prefix as a level its requests share (an agent's memory before its per-step text).
    /// Without this, the request's longer capture (its prompt end) supersedes that level,
    /// and the next request that shares the level but not the end falls back to an older,
    /// shorter anchor.
    pub(super) fn keep_source_as_level(&mut self) {
        self.keep_level = true;
    }

    /// Returns whether this completed request published a new checkpoint.
    pub(super) fn complete(self, parking: &mut Parking<K, M, R>, at: Duration) -> bool {
        self.complete_with_anchor(parking, at, |_, _| false)
    }

    pub(super) fn complete_with_anchor(
        mut self,
        parking: &mut Parking<K, M, R>,
        at: Duration,
        matches_anchor: impl Fn(&M, &M) -> bool,
    ) -> bool {
        let level = self
            .source
            .as_ref()
            .filter(|_| self.keep_level && self.used)
            .map(|(_, image)| image.clone());
        let restored = self
            .source
            .as_ref()
            .filter(|_| self.used)
            .map(|(_, image)| image.clone());
        let source = self.source.take().and_then(|(_, image)| {
            parking
                .entries
                .iter()
                .position(|entry| Rc::ptr_eq(&entry.image, &image))
        });
        self.prior = [None, None];
        if let Some(i) = source.filter(|_| self.used || self.discard) {
            if self.discard {
                parking.remove_logged(i, "unreadable");
            } else {
                let source = parking.entries.remove(i);
                // The anchors this checkpoint extends (its conversation's root, say) were used
                // through it, so they move up too. Otherwise a root that serves every restart of
                // its conversation ages behind the tips and is the first to go when RAM is full.
                let mut used = Vec::new();
                let mut j = 0;
                while j < parking.entries.len() {
                    let entry = &parking.entries[j];
                    let extended = entry.anchor
                        && same_fence(&entry.fence, &source.fence)
                        && matches_anchor(&entry.image.metadata, &source.image.metadata);
                    if extended {
                        used.push(parking.entries.remove(j));
                    } else {
                        j += 1;
                    }
                }
                for mut entry in used.into_iter().chain(std::iter::once(source)) {
                    entry.completed = at;
                    parking.entries.push(entry);
                }
            }
        }
        let Some(image) = self.candidate.take() else {
            return false;
        };
        if !self.may_publish() {
            let bytes = image.payload.bytes();
            drop(image);
            log_event("skip_publish", "newer_revision", bytes, "ram", parking.ram_bytes(), parking.disk_bytes(), parking.entries.len());
            return false;
        }
        // A reply checkpoint serves one turn: this request's checkpoint takes over, both from
        // the one it restored and from any other in its conversation.
        while let Some(i) = parking.entries.iter().position(|entry| {
            entry.reply
                && (restored.as_ref().is_some_and(|image| Rc::ptr_eq(image, &entry.image))
                    || same_fence(&entry.fence, &self.fence))
        }) {
            parking.remove_logged(i, "superseded");
        }
        drop(restored);
        if let Some(fence) = &self.fence {
            let belongs = |entry: &Entry<K, M, R>| {
                entry
                    .fence
                    .as_ref()
                    .is_some_and(|owner| Rc::ptr_eq(owner, fence))
            };
            // Keep the oldest still-useful anchor, or promote the previous tip
            // without evicting an unrelated entry just to make an extra slot.
            let mut anchored = false;
            parking.entries.retain(|entry| {
                if !belongs(entry) || !entry.anchor {
                    return true;
                }
                let keep = matches_anchor(&entry.image.metadata, &image.metadata);
                anchored |= keep;
                keep
            });
            if let Some(i) = parking
                .entries
                .iter()
                .position(|entry| belongs(entry) && !entry.anchor)
            {
                let is_level = level
                    .as_ref()
                    .is_some_and(|level| Rc::ptr_eq(&parking.entries[i].image, level));
                let room = parking.entries.len() < parking.limits.sessions;
                if room
                    && (!anchored || is_level)
                    && matches_anchor(&parking.entries[i].image.metadata, &image.metadata)
                {
                    parking.entries[i].anchor = true;
                    parking.entries[i].deferred = false;
                    if is_level {
                        parking.keep_root_and_level(&belongs, i, &matches_anchor);
                    }
                } else {
                    parking.remove_logged(i, "superseded");
                }
            }
        }
        if parking.entries.len() >= parking.limits.sessions {
            let Some(i) = parking.least_useful(evictable) else {
                let bytes = image.payload.bytes();
                drop(image);
                log_event("skip_publish", "session_cap_held", bytes, "ram", parking.ram_bytes(), parking.disk_bytes(), parking.entries.len());
                return false;
            };
            parking.remove_logged(i, "session_cap");
        }
        if let Some(fence) = &self.fence {
            fence.set(self.revision);
        }
        let bytes = image.payload.bytes();
        parking.entries.push(Entry {
            key: self.key,
            image,
            revision: self.revision,
            fence: self.fence,
            anchor: false,
            completed: at,
            persisted: false,
            reply: false,
            deferred: false,
        });
        log_event("publish", "complete", bytes, "ram", parking.ram_bytes(), parking.disk_bytes(), parking.entries.len());
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inkspren_serve::parking::Disk;
    use std::{fs, os::unix::fs::MetadataExt};

    const COPY_WORDS: usize = 32 * 1024;

    struct Words(Vec<u16>);

    impl Payload for Words {
        fn bytes(&self) -> u64 {
            size_of_val(self.0.as_slice()) as u64
        }
        fn write_disk(&self, target: &mut PageBacking) -> io::Result<()> {
            for words in self.0.chunks(COPY_WORDS) {
                target.append(words)?;
            }
            Ok(())
        }
    }

    fn disk(backing: &Residence<Words>) -> &PageBacking {
        let Residence::Disk(data) = backing else {
            panic!("expected disk parity check");
        };
        data
    }

    fn secs(n: u64) -> Duration {
        Duration::from_secs(n)
    }

    fn cache(
        ram_bytes: u64,
        sessions: usize,
        disk_bytes: Option<u64>,
    ) -> Parking<&'static str, u32, Words> {
        Parking::new(Limits {
            ram_bytes,
            sessions,
            disk: disk_bytes.map(|bytes| Disk {
                dir: std::env::temp_dir(),
                bytes,
                after: secs(10),
            }),
            store: None,
            min_free_bytes: 0,
        })
    }

    /// A claim on one key that already counts as used, as a serial turn does.
    fn turn<K: Eq + Clone, M, R: Payload>(
        cache: &mut Parking<K, M, R>,
        key: K,
        key_bytes: u64,
    ) -> Claim<K, M, R> {
        let mut claim = cache.claim(key, key_bytes);
        claim.used();
        claim
    }

    fn save(cache: &mut Parking<&'static str, u32, Words>, key: &'static str, words: &[u16], at: u64) {
        let mut claim = turn(cache, key, 0);
        assert!(claim
            .capture(cache, 4, size_of_val(words) as u64, || Ok::<_, io::Error>(
                Some((123, Words(words.to_vec())))
            ))
            .unwrap());
        claim.complete(cache, secs(at));
    }

    #[test]
    fn virtual_a_b_a_uses_only_own_exact_payload_and_a_completed_turn_refreshes_age() {
        let mut p = cache(64, 2, Some(128));
        save(&mut p, "A", &[0x8000, 0x7d01, 0xffff], 1);
        save(&mut p, "B", &[0, 12], 6);
        assert_eq!(p.next_deadline(), Some(secs(11)));
        p.maintain(secs(10));
        assert_eq!(p.disk_bytes(), 0);
        p.maintain(secs(11));
        assert_eq!((p.ram_bytes(), p.disk_bytes()), (12, 6));
        assert_eq!(p.next_deadline(), Some(secs(16)));
        let a = turn(&mut p, "A", 0);
        let (meta, backing) = a.checkpoint().unwrap();
        assert_eq!(*meta, 123);
        let mut bits = [0; 3];
        disk(backing).read(0, &mut bits).unwrap();
        assert_eq!(bits, [0x8000, 0x7d01, 0xffff]);
        drop(a); // cancelled: A is still oldest when a session must be evicted
        save(&mut p, "C", &[1], 11);
        assert!(turn(&mut p, "A", 0).checkpoint().is_none());
        turn(&mut p, "B", 0).complete(&mut p, secs(12));
        assert_eq!(p.next_deadline(), Some(secs(21)));
        p.maintain(secs(21));
        assert_eq!(p.next_deadline(), Some(secs(22)));
        assert_eq!(p.disk_bytes(), 2);
    }

    #[test]
    fn ram_pressure_demotes_oldest_and_disk_never_sacrifices_newer_for_older() {
        let mut p = cache(16, 4, Some(8));
        save(&mut p, "A", &[11; 4], 0);
        save(&mut p, "B", &[22; 4], 0);
        assert_eq!(
            p.entries.iter().map(|v| v.key).collect::<Vec<_>>(),
            ["A", "B"]
        );
        assert_eq!((p.ram_bytes(), p.disk_bytes()), (16, 8));
        save(&mut p, "C", &[33; 4], 0);
        assert!(turn(&mut p, "A", 0).checkpoint().is_none());
        assert_eq!(
            p.entries.iter().map(|v| v.key).collect::<Vec<_>>(),
            ["B", "C"]
        );
        turn(&mut p, "B", 0).complete(&mut p, secs(1)); // revisit disk B without allocating another host copy
        p.maintain(secs(10)); // C is older than B and cannot evict it from disk
        assert!(turn(&mut p, "C", 0).checkpoint().is_none());
        let b = turn(&mut p, "B", 0);
        let mut words = [0; 4];
        disk(b.checkpoint().unwrap().1).read(0, &mut words).unwrap();
        assert_eq!(words, [22; 4]);
    }

    /// One request of conversation `key` that reuses its longest checkpoint (metadata is the
    /// length here) and saves one at `len`, then a reply checkpoint at `reply`.
    fn turn_with_reply(p: &mut Parking<&'static str, u32, Words>, key: &'static str, len: u32, reply: u32, at: u64) -> (Option<u32>, bool) {
        let mut claim = p.claim_by(key, 0, |k, meta| (*k == key && *meta < len).then_some(*meta));
        let source = claim.checkpoint().map(|(meta, _)| *meta);
        if source.is_some() {
            claim.used();
        }
        let slot = claim.reply_slot();
        assert!(claim.capture(p, 0, 8, || Ok::<_, io::Error>(Some((len, Words(vec![1; 4]))))).unwrap());
        assert!(claim.complete_with_anchor(p, secs(at), |a, b| a < b));
        let saved = p.publish_reply(slot, 0, 8, secs(at), || Ok::<_, io::Error>(Some((reply, Words(vec![2; 4]))))).unwrap();
        (source, saved)
    }

    fn shape(p: &Parking<&'static str, u32, Words>) -> Vec<(&'static str, u32, bool, bool)> {
        p.entries.iter().map(|e| (e.key, e.image.metadata, e.anchor, e.reply)).collect()
    }

    #[test]
    fn a_reply_checkpoint_sits_beside_its_prompt_end_and_serves_one_turn() {
        let mut p = cache(1000, 8, None);
        assert_eq!(turn_with_reply(&mut p, "A", 10, 15, 0), (None, true));
        assert_eq!(shape(&p), [("A", 10, false, false), ("A", 15, false, true)]);
        // The next turn restores the reply; the first prompt end becomes the anchor, not the reply.
        assert_eq!(turn_with_reply(&mut p, "A", 20, 25, 1), (Some(15), true));
        assert_eq!(shape(&p), [("A", 10, true, false), ("A", 20, false, false), ("A", 25, false, true)]);
        // A client that didn't keep the reply falls back to the prompt end.
        assert_eq!(turn_with_reply(&mut p, "A", 24, 28, 2), (Some(20), true));
        assert_eq!(shape(&p), [("A", 10, true, false), ("A", 24, false, false), ("A", 28, false, true)]);
        // Another conversation keeps its own.
        assert_eq!(turn_with_reply(&mut p, "B", 5, 6, 3), (None, true));
        assert_eq!(p.entries.len(), 5);
        assert_eq!(p.ram_bytes(), 40);
    }

    /// A turn that continues from a reply and saves only its own reply, not its prompt end.
    fn turn_in_one_piece(p: &mut Parking<&'static str, u32, Words>, key: &'static str, len: u32, reply: Option<u32>, at: u64) -> (bool, Vec<u32>, bool) {
        let mut claim = p.claim_by(key, 0, |k, meta| (*k == key && *meta < len).then_some(*meta));
        claim.used();
        let (after_reply, ends) = (claim.restored_reply(p), claim.prompt_ends(p).copied().collect());
        let slot = claim.reply_slot();
        assert!(!claim.complete_with_anchor(p, secs(at), |a, b| a < b));
        let saved = reply.is_some_and(|reply| {
            p.publish_reply(slot, 0, 8, secs(at), || Ok::<_, io::Error>(Some((reply, Words(vec![2; 4]))))).unwrap()
        });
        (after_reply, ends, saved)
    }

    #[test]
    fn turns_in_one_piece_keep_the_last_prompt_end_and_one_reply() {
        let mut p = cache(1000, 8, None);
        assert_eq!(turn_with_reply(&mut p, "A", 10, 15, 0), (None, true));
        assert_eq!(turn_in_one_piece(&mut p, "A", 20, Some(25), 1), (true, vec![10], true));
        assert_eq!(shape(&p), [("A", 10, false, false), ("A", 25, false, true)]);
        // A reply that isn't kept: the next turn continues from the one before.
        assert_eq!(turn_in_one_piece(&mut p, "A", 30, None, 2), (true, vec![10], false));
        assert_eq!(turn_in_one_piece(&mut p, "A", 40, Some(45), 3), (true, vec![10], true));
        assert_eq!(shape(&p), [("A", 10, false, false), ("A", 45, false, true)]);
        // A client that changed the reply falls back to the prompt end, which isn't a reply.
        assert_eq!(turn_with_reply(&mut p, "A", 44, 48, 4), (Some(10), true));
        assert_eq!(shape(&p), [("A", 10, true, false), ("A", 44, false, false), ("A", 48, false, true)]);
        let claim = p.claim_by("B", 0, |k, meta| (*k == "B").then_some(*meta));
        assert!(!claim.restored_reply(&p) && claim.prompt_ends(&p).next().is_none());
        drop(claim);
        // Without room for both, the reply takes the place of the earlier prompt end.
        let mut p = cache(16, 8, None);
        assert_eq!(turn_with_reply(&mut p, "A", 10, 15, 0), (None, true));
        let mut claim = p.claim_by("A", 0, |_, meta| (*meta < 20).then_some(*meta));
        claim.used();
        let slot = claim.reply_slot();
        assert!(!claim.complete_with_anchor(&mut p, secs(1), |a, b| a < b));
        assert!(p.publish_reply(slot, 0, 12, secs(1), || Ok::<_, io::Error>(Some((25, Words(vec![2; 6]))))).unwrap());
        assert_eq!(shape(&p), [("A", 25, false, true)]);
    }

    #[test]
    fn a_reply_checkpoint_never_evicts_another_conversation() {
        // Room for three: B's reply takes the place of B's own prompt end.
        let mut p = cache(24, 8, None);
        assert_eq!(turn_with_reply(&mut p, "A", 10, 15, 0), (None, true));
        assert_eq!(turn_with_reply(&mut p, "B", 5, 6, 1), (None, true));
        assert_eq!(shape(&p), [("A", 10, false, false), ("A", 15, false, true), ("B", 6, false, true)]);
        // The session cap counts too.
        let mut p = cache(1000, 1, None);
        assert_eq!(turn_with_reply(&mut p, "A", 10, 15, 0), (None, true));
        assert_eq!(shape(&p), [("A", 15, false, true)]);
        // Larger than everything of its own: skipped, and the prompt end stays.
        let mut p = cache(12, 8, None);
        let mut claim = p.claim("A", 0);
        let slot = claim.reply_slot();
        assert!(claim.capture(&mut p, 0, 8, || Ok::<_, io::Error>(Some((1, Words(vec![1; 4]))))).unwrap());
        assert!(claim.complete(&mut p, secs(0)));
        assert!(!p.publish_reply(slot, 0, 14, secs(0), || -> io::Result<Option<(u32, Words)>> { panic!("no room") }).unwrap());
        assert_eq!(shape(&p), [("A", 1, false, false)]);
    }

    #[test]
    fn a_full_cache_gives_up_extended_prompt_ends_before_another_conversations_only_checkpoint() {
        // Room for five, by size or by the session cap: C is the oldest and has one checkpoint,
        // A and B have two each.
        for (ram, sessions) in [(40, 8), (1000, 5)] {
            let mut p = cache(ram, sessions, None);
            let mut claim = p.claim("C", 0);
            assert!(claim.capture(&mut p, 0, 8, || Ok::<_, io::Error>(Some((3, Words(vec![1; 4]))))).unwrap());
            assert!(claim.complete(&mut p, secs(0)));
            assert_eq!(turn_with_reply(&mut p, "A", 10, 15, 1), (None, true));
            assert_eq!(turn_with_reply(&mut p, "B", 5, 6, 2), (None, true));
            assert_eq!(p.entries.len(), 5);
            // D needs room twice: for its prompt end, and none is left for its reply.
            assert_eq!(turn_with_reply(&mut p, "D", 7, 9, 3), (None, true));
            assert_eq!(shape(&p), [("C", 3, false, false), ("A", 15, false, true), ("B", 5, false, false), ("B", 6, false, true), ("D", 9, false, true)]);
            assert_eq!(turn_with_reply(&mut p, "E", 7, 9, 4), (None, true));
            assert_eq!(shape(&p), [("C", 3, false, false), ("A", 15, false, true), ("B", 6, false, true), ("D", 9, false, true), ("E", 9, false, true)]);
            // Only then the oldest goes, as without reply checkpoints.
            assert_eq!(turn_with_reply(&mut p, "F", 7, 9, 5), (None, true));
            assert_eq!(shape(&p), [("A", 15, false, true), ("B", 6, false, true), ("D", 9, false, true), ("E", 9, false, true), ("F", 9, false, true)]);
        }
    }

    #[test]
    fn a_reply_older_than_the_conversations_newest_request_is_not_kept() {
        let mut p = cache(1000, 8, None);
        let old = turn(&mut p, "A", 0);
        let slot = old.reply_slot();
        save(&mut p, "A", &[1; 4], 0);
        assert!(!p.publish_reply(slot, 0, 8, secs(1), || -> io::Result<Option<(u32, Words)>> { panic!("stale") }).unwrap());
        drop(old);
        assert_eq!(p.entries.len(), 1);
    }

    #[test]
    fn the_store_gets_the_reply_checkpoint_instead_of_the_prompt_end_it_extends() {
        let mut p = cache(1000, 8, None);
        turn_with_reply(&mut p, "A", 10, 15, 0);
        assert_eq!(p.next_persist(secs(5)), Some(secs(5)));
        let mut written = Vec::new();
        let mut write = |p: &mut Parking<&'static str, u32, Words>, at| {
            p.persist_pending(secs(at), secs(5), |_, meta, _, _| { written.push(*meta); Ok::<_, ()>(true) }).unwrap();
        };
        write(&mut p, 5);
        assert_eq!(p.next_persist(secs(5)), None);
        // As an anchor the first prompt end is worth a file of its own.
        turn_with_reply(&mut p, "A", 20, 25, 6);
        write(&mut p, 20);
        assert_eq!(written, [15, 10, 25]);
    }

    #[test]
    fn partial_capture_cancellation_and_unusable_paths_do_not_publish_state() {
        let mut p = cache(8, 1, None);
        let mut a = turn(&mut p, "A", 0);
        assert!(!a
            .capture(&mut p, 4, 6, || -> io::Result<Option<(u32, Words)>> {
                panic!("must reject before allocation")
            })
            .unwrap());
        assert!(a
            .capture(&mut p, 4, 4, || Err::<Option<(u32, Words)>, _>(
                io::Error::other("test copy fault")
            ))
            .is_err());
        assert!(a.checkpoint().is_none());
        assert!(a
            .capture(&mut p, 4, 4, || Ok::<_, io::Error>(Some((
                123,
                Words(vec![1, 2])
            ))))
            .unwrap());
        drop(a);
        assert!(turn(&mut p, "A", 0).checkpoint().is_none());
        assert_eq!(p.ram_bytes(), 0);
        assert_eq!(p.next_deadline(), None);
        p.limits.disk = Some(Disk {
            dir: "/dev/null".into(),
            bytes: 128,
            after: secs(10),
        });
        save(&mut p, "A", &[3], 0);
        p.maintain(secs(10));
        assert!(turn(&mut p, "A", 0).checkpoint().is_none());
        assert_eq!(p.next_deadline(), None);
    }

    #[test]
    fn demotion_writes_exact_chunks_to_an_unlinked_private_inode() {
        let mut p = cache(1 << 20, 1, Some(1 << 20));
        let words: Vec<u16> = (0..COPY_WORDS + 7)
            .map(|i| (i as u16).wrapping_mul(257))
            .collect();
        save(&mut p, "A", &words, 0);
        let open_inodes = || {
            fs::read_dir("/proc/self/fd")
                .unwrap()
                .filter_map(Result::ok)
                .filter_map(|e| fs::metadata(e.path()).ok())
                .filter(|m| m.nlink() == 0 && m.len() == size_of_val(words.as_slice()) as u64)
                .map(|m| (m.dev(), m.ino(), m.mode() & 0o777))
                .collect::<Vec<_>>()
        };
        let before = open_inodes();
        p.maintain(secs(10));
        let list = open_inodes();
        let own: Vec<_> = list.iter().filter(|m| !before.contains(m)).collect();
        assert_eq!(own.len(), 1);
        assert_eq!(own[0].2, 0o600);
        let a = turn(&mut p, "A", 0);
        let mut result = vec![0; words.len()];
        disk(a.checkpoint().unwrap().1)
            .read(0, &mut result)
            .unwrap();
        assert_eq!(result, words);
        drop(a);
        drop(p);
        assert!(!open_inodes().contains(own[0]));
    }

    #[test]
    fn cancelled_or_failed_replacement_preserves_authoritative_entry_and_budget() {
        let mut p = cache(20, 1, None);
        save(&mut p, "A", &[9; 4], 1);
        let mut a = turn(&mut p, "A", 0);
        assert_eq!(a.payload_budget(&p), 8);
        assert!(!a
            .capture(&mut p, 4, 6, || -> io::Result<_> {
                panic!("must charge the old entry")
            })
            .unwrap());
        assert!(a
            .capture(&mut p, 4, 4, || Err::<_, _>(io::Error::other("copy fault")))
            .is_err());
        a.discard();
        assert!(a
            .capture(&mut p, 4, 4, || Ok::<_, io::Error>(Some((
                456,
                Words(vec![5, 6])
            ))))
            .unwrap());
        assert_eq!(*a.checkpoint().unwrap().0, 123);
        drop(a);
        let mut a = turn(&mut p, "A", 0);
        assert_eq!(*a.checkpoint().unwrap().0, 123);
        assert!(a
            .capture(&mut p, 4, 4, || Ok::<_, io::Error>(Some((
                456,
                Words(vec![5, 6])
            ))))
            .unwrap());
        a.complete(&mut p, secs(2));
        assert_eq!(p.ram_bytes(), 8);
        assert_eq!(*turn(&mut p, "A", 0).checkpoint().unwrap().0, 456);
    }

    #[test]
    fn cancelled_capture_cannot_indirectly_evict_its_parked_disk_entry() {
        let mut p = cache(24, 3, Some(8));
        save(&mut p, "A", &[11; 4], 0);
        p.maintain(secs(10));
        save(&mut p, "B", &[22; 4], 10);
        let mut a = turn(&mut p, "A", 0);
        assert!(!a
            .capture(&mut p, 4, 16, || Ok::<_, io::Error>(None))
            .unwrap());
        drop(a);
        let a = turn(&mut p, "A", 0);
        let mut words = [0; 4];
        disk(a.checkpoint().unwrap().1).read(0, &mut words).unwrap();
        assert_eq!(words, [11; 4]);
    }

    fn candidate(
        parking: &mut Parking<&'static str, u32, Words>,
        claim: &mut Claim<&'static str, u32, Words>,
        tag: u32,
        words: &[u16],
    ) -> bool {
        claim
            .capture(parking, 4, size_of_val(words) as u64, || {
                Ok::<_, io::Error>(Some((tag, Words(words.to_vec()))))
            })
            .unwrap()
    }

    #[test]
    fn claims_share_immutable_source_without_doubling_charge() {
        let mut p = cache(36, 2, Some(64));
        save(&mut p, "A", &[9; 4], 1);
        let mut older = p.claim("A", 0);
        let mut newer = p.claim("A", 0);
        assert!(older.revision() < newer.revision());
        assert_eq!(older.source_revision(), newer.source_revision());
        assert_eq!(p.ram_bytes(), 12);
        assert_eq!(p.next_deadline(), None);
        assert!(candidate(&mut p, &mut older, 1, &[11; 4]));
        assert!(candidate(&mut p, &mut newer, 2, &[22; 4]));
        assert_eq!(p.ram_bytes(), 36);
        assert!(newer.complete(&mut p, secs(3)));
        assert_eq!(*older.checkpoint().unwrap().0, 123);
        assert_eq!(p.ram_bytes(), 36);
        assert!(!older.complete(&mut p, secs(4)));
        assert_eq!(p.ram_bytes(), 12);
        assert_eq!(*p.claim("A", 0).checkpoint().unwrap().0, 2);
    }

    #[test]
    fn eviction_of_newer_publication_does_not_open_fence_to_older_candidate() {
        let mut p = cache(36, 1, None);
        let mut old = p.claim("A", 0);
        let mut new = p.claim("A", 0);
        assert!(candidate(&mut p, &mut old, 1, &[1]));
        assert!(candidate(&mut p, &mut new, 2, &[2]));
        assert!(new.complete(&mut p, secs(1)));
        save(&mut p, "B", &[3], 2);
        assert!(p.claim("A", 0).checkpoint().is_none());
        assert!(!old.complete(&mut p, secs(3)));
        assert!(p.claim("A", 0).checkpoint().is_none());
        assert_eq!(p.ram_bytes(), 6);
    }

    #[test]
    fn lookup_identity_is_not_the_destination_and_pinned_disk_stays_charged() {
        let mut p = cache(36, 2, Some(8));
        save(&mut p, "A", &[9; 4], 1);
        p.maintain(secs(11));
        let detached = p.claim_by("new-dest", 0, |key, meta| (*key == "A").then_some(*meta));
        let mut writer = p.claim_by("new-dest", 0, |_, meta| Some(*meta));
        assert_eq!(detached.source_revision(), writer.source_revision());
        assert!(candidate(&mut p, &mut writer, 456, &[5, 6]));
        assert!(writer.complete(&mut p, secs(12)));
        assert_eq!(*p.claim("A", 0).checkpoint().unwrap().0, 123);
        assert_eq!(*p.claim("new-dest", 0).checkpoint().unwrap().0, 456);
        assert_eq!(p.disk_bytes(), 8);
        let mut invalidator = p.claim("A", 0);
        invalidator.discard();
        assert!(!invalidator.complete(&mut p, secs(13)));
        assert!(p.claim("A", 0).checkpoint().is_none());
        assert_eq!(
            p.disk_bytes(),
            8,
            "retired image is still live in its claimant"
        );
        drop(detached);
        assert_eq!(p.disk_bytes(), 0);
    }

    #[test]
    fn under_pressure_capture_declines_rather_than_evict_pinned_request() {
        let mut p = cache(20, 1, None);
        save(&mut p, "running", &[9; 4], 1);
        let busy = p.claim("running", 0);
        let mut unrelated = p.claim("other", 0);
        assert_eq!(unrelated.payload_budget(&p), 8);
        assert!(!candidate(&mut p, &mut unrelated, 20, &[1, 2, 3]));
        assert!(candidate(&mut p, &mut unrelated, 20, &[1, 2]));
        assert!(
            !unrelated.complete(&mut p, secs(2)),
            "session cap cannot evict pinned source"
        );
        assert_eq!(p.ram_bytes(), 12);
        assert!(busy.checkpoint().is_some());
    }

    #[test]
    fn distinct_turn_keeps_same_hint_images_and_can_read_by_content_under_other_hint() {
        let mut p = cache(64, 3, None);
        for tag in [1, 2] {
            let mut turn = p.claim_distinct("hint-a", 0, |_, _: &u32| None::<usize>);
            assert!(turn
                .capture(&mut p, 4, 2, || Ok::<_, io::Error>(Some((
                    tag,
                    Words(vec![tag as u16])
                ))))
                .unwrap());
            turn.complete(&mut p, secs(tag as u64));
        }
        let score_one = |_: &&str, tag: &u32| (*tag == 1).then_some(1);
        let mut b = p.claim_distinct("hint-b", 0, score_one);
        assert_eq!(*b.checkpoint().unwrap().0, 1);
        b.used();
        assert!(candidate(&mut p, &mut b, 3, &[3]));
        assert!(b.complete(&mut p, secs(3)));
        assert_eq!(
            p.entries
                .iter()
                .map(|e| (e.key, e.image.metadata))
                .collect::<Vec<_>>(),
            [("hint-a", 2), ("hint-a", 1), ("hint-b", 3)]
        );
        assert_eq!(
            *p.claim_distinct("no-hint", 0, score_one)
                .checkpoint()
                .unwrap()
                .0,
            1
        );
    }

    #[test]
    fn distinct_recency_requires_restoration_and_a_completed_response() {
        let mut p = cache(64, 2, Some(64));
        save(&mut p, "source", &[1], 1);
        let choose = |_: &&str, _: &u32| Some(());
        assert!(!p
            .claim_distinct("other", 0, choose)
            .complete(&mut p, secs(2)));
        let mut cancelled = p.claim_distinct("other", 0, choose);
        cancelled.used();
        drop(cancelled);
        assert_eq!(p.next_deadline(), Some(secs(11)));
        let mut restored = p.claim_distinct("other", 0, choose);
        restored.used();
        restored.complete(&mut p, secs(4));
        assert_eq!(p.next_deadline(), Some(secs(14)));
    }

    #[test]
    fn distinct_pinned_reader_does_not_change_scoped_fence_or_block_its_own_serial_retirement() {
        let mut p = cache(64, 1, None);
        let mut a = p.claim_distinct("same-hint", 0, |_, _: &u32| None::<usize>);
        assert!(candidate(&mut p, &mut a, 1, &[1]));
        assert!(a.complete(&mut p, secs(1)));
        let mut b = p.claim_distinct("same-hint", 0, |_, _: &u32| Some(()));
        b.used();
        assert!(candidate(&mut p, &mut b, 2, &[2]));
        assert!(
            b.complete(&mut p, secs(2)),
            "own pin may release when the request completes"
        );
        assert_eq!(p.entries[0].image.metadata, 2);
    }

    #[test]
    fn expired_selected_entry_remains_charged_only_to_existing_claim() {
        let mut p = cache(64, 2, None);
        save(&mut p, "A", &[11, 12], 5);
        let ttl = |_: &u32| Some(secs(300));
        let match_a = |key: &&str, _: &u32| (*key == "A").then_some(());
        let mut leased = p.claim_distinct("fork", 0, match_a);
        let charge = p.ram_bytes();
        assert_eq!(p.next_expiry(ttl), Some(secs(305)));
        p.expire(secs(305), ttl);
        assert_eq!(p.next_expiry(ttl), None);
        assert!(p.claim_distinct("new", 0, match_a).checkpoint().is_none());
        assert_eq!(p.ram_bytes(), charge);
        assert!(leased.checkpoint().is_some());
        leased.used();
        assert!(!leased.complete(&mut p, secs(310)));
        assert!(p.claim_distinct("new", 0, match_a).checkpoint().is_none());
        assert_eq!(p.ram_bytes(), 0);
    }

    #[test]
    fn expiry_refresh_requires_successful_reuse() {
        let mut p = cache(64, 3, Some(128));
        save(&mut p, "A", &[11, 12], 5);
        save(&mut p, "B", &[13, 14], 10);
        let ttl = |_: &u32| Some(secs(300));
        let match_key = |wanted| move |key: &&str, _: &u32| (*key == wanted).then_some(());
        let mut failed = p.claim_distinct("A", 0, match_key("A"));
        failed.used();
        drop(failed);
        p.claim_distinct("A", 0, match_key("A"))
            .complete(&mut p, secs(250));
        let mut used = p.claim_distinct("B", 0, match_key("B"));
        used.used();
        used.complete(&mut p, secs(200));
        assert_eq!(p.next_expiry(ttl), Some(secs(305)));
        p.expire(secs(305), ttl);
        assert!(p
            .claim_distinct("A", 0, match_key("A"))
            .checkpoint()
            .is_none());
        assert!(p
            .claim_distinct("B", 0, match_key("B"))
            .checkpoint()
            .is_some());
        assert_eq!(p.next_expiry(ttl), Some(secs(500)));
        p.expire(secs(500), ttl);
        assert!(p
            .claim_distinct("B", 0, match_key("B"))
            .checkpoint()
            .is_none());
    }

    #[test]
    fn content_selects_longest_complete_checkpoint_across_scopes() {
        use crate::serve::prefix::match_score;
        let mut cache = Parking::new(Limits {
            ram_bytes: 1024,
            sessions: 8,
            disk: None,
            store: None,
            min_free_bytes: 0,
        });
        let a = Some("A");
        let b = Some("B");
        for (hint, tokens) in [
            (None, &[1, 2][..]),
            (a, &[1, 2, 3]),
            (b, &[1, 2, 3]),
            (None, &[1, 2, 4]),
        ] {
            let mut claim = cache.claim_distinct(hint, 0, |_, _: &(&[u32], Option<&str>)| None::<()>);
            assert!(claim
                .capture(&mut cache, size_of_val(tokens) as u64, 2, || Ok::<
                    _,
                    io::Error,
                >(
                    Some(((tokens, hint), Words(vec![0])))
                ))
                .unwrap());
            claim.complete(&mut cache, secs(1));
        }
        let mut score = |hint: Option<&'static str>, tokens: &[u32]| {
            let candidates = cache.claim_distinct(hint, 0, |saved_hint, (saved, _)| {
                match_score(saved, tokens, true, hint.is_some() && hint == *saved_hint)
            });
            candidates.checkpoint().map(|(meta, _)| *meta)
        };
        assert_eq!(score(None, &[1, 2, 4, 5]), Some((&[1, 2, 4][..], None)));
        assert_eq!(score(a, &[1, 2, 3, 5]), Some((&[1, 2, 3][..], a)));
        assert_eq!(score(None, &[1, 2, 3, 5]), Some((&[1, 2, 3][..], b)));
        assert_eq!(score(b, &[1, 2, 4, 5]), Some((&[1, 2, 4][..], None)));
        assert_eq!(score(a, &[1, 2, 3]), Some((&[1, 2][..], None)));
        assert_eq!(score(a, &[1, 2, 9, 5]), Some((&[1, 2][..], None)));
        assert_eq!(score(a, &[1, 9, 3, 5]), None);
        assert_eq!(score(a, &[9, 1, 2, 3, 5]), None);
    }

    #[test]
    fn cancelled_foreign_capture_preserves_source_and_does_not_publish_candidate() {
        let mut p = cache(24, 3, Some(8));
        save(&mut p, "A", &[11; 4], 0);
        p.maintain(secs(10));
        save(&mut p, "B", &[22; 4], 10);
        let mut foreign = p.claim_distinct("C", 0, |hint, _| (*hint == "A").then_some(()));
        foreign.used();
        assert!(foreign
            .capture(&mut p, 4, 16, || Ok::<_, io::Error>(Some((
                456,
                Words(vec![33; 8])
            ))))
            .unwrap());
        drop(foreign);
        assert!(p
            .claim_distinct("C", 0, |hint, _| (*hint == "C").then_some(()))
            .checkpoint()
            .is_none());
        let source = p.claim_distinct("A", 0, |hint, _| (*hint == "A").then_some(()));
        let (meta, backing) = source.checkpoint().unwrap();
        let mut words = [0; 4];
        disk(backing).read(0, &mut words).unwrap();
        assert_eq!((*meta, words), (123, [11; 4]));
    }

    type BranchParking = Parking<&'static str, Vec<u32>, Words>;

    fn branch_claim(
        p: &mut BranchParking,
        scope: &'static str,
        tokens: &[u32],
    ) -> Claim<&'static str, Vec<u32>, Words> {
        p.claim_by(scope, 0, |hint, saved| {
            super::super::prefix::match_score(saved, tokens, true, *hint == scope)
        })
    }

    fn branch_seed(
        p: &mut BranchParking,
        claim: &mut Claim<&'static str, Vec<u32>, Words>,
        tokens: &[u32],
    ) -> bool {
        claim
            .capture(p, size_of_val(tokens) as u64, 8, || {
                Ok::<_, io::Error>(Some((tokens.to_vec(), Words(vec![0; 4]))))
            })
            .unwrap()
    }

    fn branch_publish(
        p: &mut BranchParking,
        claim: Claim<&'static str, Vec<u32>, Words>,
        at: u64,
    ) -> bool {
        claim.complete_with_anchor(p, secs(at), |saved, tip| {
            crate::chat::prompt_prefix::strict_match(saved, tip)
        })
    }

    #[test]
    fn fork_children_use_the_older_anchor_and_parent_append_uses_the_tip() {
        let mut p = BranchParking::new(Limits {
            sessions: 4,
            ram_bytes: 128,
            disk: None,
            store: None,
            min_free_bytes: 0,
        });
        let mut root = branch_claim(&mut p, "parent", &[1, 2]);
        assert!(branch_seed(&mut p, &mut root, &[1, 2]));
        assert!(branch_publish(&mut p, root, 1));
        let mut parent = branch_claim(&mut p, "parent", &[1, 2, 3]);
        assert_eq!(parent.checkpoint().unwrap().0, &[1, 2]);
        parent.used();
        assert!(branch_seed(&mut p, &mut parent, &[1, 2, 3]));
        assert!(branch_publish(&mut p, parent, 2));
        let mut sibling = branch_claim(&mut p, "sibling", &[1, 2, 4]);
        let mut child = branch_claim(&mut p, "child", &[1, 2, 5]);
        assert_eq!(child.source_revision(), sibling.source_revision());
        assert_eq!(child.checkpoint().unwrap().0, &[1, 2]);
        child.used();
        assert!(branch_seed(&mut p, &mut child, &[1, 2, 5]));
        assert!(branch_publish(&mut p, child, 3));
        sibling.used();
        assert!(branch_seed(&mut p, &mut sibling, &[1, 2, 4]));
        drop(sibling); // Cancel after capture, before publication.
        assert_eq!(p.ram_bytes(), 56);
        assert_eq!(
            branch_claim(&mut p, "sibling", &[1, 2, 4, 9])
                .checkpoint()
                .unwrap()
                .0,
            &[1, 2]
        );
        assert_eq!(
            branch_claim(&mut p, "child", &[1, 2, 5, 9])
                .checkpoint()
                .unwrap()
                .0,
            &[1, 2, 5]
        );
        assert_eq!(
            branch_claim(&mut p, "parent", &[1, 2, 3, 9])
                .checkpoint()
                .unwrap()
                .0,
            &[1, 2, 3]
        );
        let mut replace = branch_claim(&mut p, "parent", &[1, 2, 6]);
        assert!(branch_seed(&mut p, &mut replace, &[1, 2, 6]));
        assert!(branch_publish(&mut p, replace, 4));
        assert_eq!(
            branch_claim(&mut p, "parent", &[1, 2, 3, 9])
                .checkpoint()
                .unwrap()
                .0,
            &[1, 2]
        );
        assert_eq!(
            branch_claim(&mut p, "parent", &[1, 2, 6, 9])
                .checkpoint()
                .unwrap()
                .0,
            &[1, 2, 6]
        );
        assert_eq!(p.entries.len(), 3);
        assert_eq!(p.ram_bytes(), 56);
    }

    #[test]
    fn a_restored_inner_level_stays_an_anchor_beside_the_root() {
        let mut p = BranchParking::new(Limits {
            sessions: 8,
            ram_bytes: 1024,
            disk: None,
            store: None,
            min_free_bytes: 0,
        });
        let step = |p: &mut BranchParking, prompt: &[u32], capture: &[u32], level: bool, at: u64| {
            let mut claim = branch_claim(p, "agent", prompt);
            if claim.checkpoint().is_some() {
                claim.used();
            }
            if level {
                claim.keep_source_as_level();
            }
            assert!(branch_seed(p, &mut claim, capture));
            assert!(branch_publish(p, claim, at));
        };
        let restores = |p: &mut BranchParking, prompt: &[u32]| {
            branch_claim(p, "agent", prompt).checkpoint().map(|(tokens, _)| tokens.clone())
        };
        // [1, 2] is system and tools; [1, 2, 3] the memory; anything after it one step's text.
        step(&mut p, &[1, 2, 3, 4], &[1, 2], false, 1);
        step(&mut p, &[1, 2, 3, 4], &[1, 2, 3], false, 2);
        // A step that restores the memory level captures its own prompt end...
        step(&mut p, &[1, 2, 3, 4], &[1, 2, 3, 4], true, 3);
        // ...and the next step, with new text after the memory, still restores the memory.
        assert_eq!(restores(&mut p, &[1, 2, 3, 5]), Some(vec![1, 2, 3]));
        step(&mut p, &[1, 2, 3, 6], &[1, 2, 3, 6], true, 4);
        assert_eq!(restores(&mut p, &[1, 2, 3, 5]), Some(vec![1, 2, 3]));
        assert_eq!(p.entries.len(), 3);
        // The memory grows: the new level replaces the old one, and the root stays.
        step(&mut p, &[1, 2, 3, 7, 8], &[1, 2, 3, 7], false, 5);
        step(&mut p, &[1, 2, 3, 7, 9], &[1, 2, 3, 7, 9], true, 6);
        assert_eq!(restores(&mut p, &[1, 2, 3, 7, 5]), Some(vec![1, 2, 3, 7]));
        assert_eq!(restores(&mut p, &[1, 2, 4]), Some(vec![1, 2]));
        assert_eq!(p.entries.len(), 3);
        // Without the flag (a continuation, or a client without inner marks) nothing changes:
        // the older anchors stay and the previous tip is superseded.
        step(&mut p, &[1, 2, 3, 7, 9, 10], &[1, 2, 3, 7, 9, 10], false, 7);
        assert_eq!(restores(&mut p, &[1, 2, 3, 7, 9, 11]), Some(vec![1, 2, 3, 7]));
        assert_eq!(p.entries.len(), 3);
    }

    #[test]
    fn a_root_used_through_its_tip_outlives_an_idle_conversation_when_ram_is_full() {
        let mut p = BranchParking::new(Limits {
            sessions: 8,
            ram_bytes: 80,
            disk: None,
            store: None,
            min_free_bytes: 0,
        });
        let step = |p: &mut BranchParking, scope: &'static str, prompt: &[u32], capture: &[u32], at: u64| {
            let mut claim = branch_claim(p, scope, prompt);
            if claim.checkpoint().is_some() {
                claim.used();
            }
            assert!(branch_seed(p, &mut claim, capture));
            assert!(branch_publish(p, claim, at));
        };
        // Conversation a: the root [1, 2] becomes an anchor beside the tip [1, 2, 3].
        step(&mut p, "a", &[1, 2, 3], &[1, 2], 1);
        step(&mut p, "a", &[1, 2, 3], &[1, 2, 3], 2);
        // Conversation b parks once and goes idle.
        step(&mut p, "b", &[8, 9], &[8, 9], 3);
        // a continues from its tip: the root is used through it.
        step(&mut p, "a", &[1, 2, 3, 4], &[1, 2, 3, 4], 4);
        assert_eq!(p.entries.len(), 3);
        // A new conversation needs room: b's idle checkpoint goes, not a's root.
        step(&mut p, "c", &[5, 6, 7, 8, 9, 10], &[5, 6, 7, 8, 9, 10], 5);
        assert!(p.ram_bytes() <= 80);
        let restores = |p: &mut BranchParking, scope: &'static str, prompt: &[u32]| {
            branch_claim(p, scope, prompt).checkpoint().map(|(tokens, _)| tokens.clone())
        };
        assert_eq!(restores(&mut p, "a", &[1, 2, 7]), Some(vec![1, 2]));
        assert_eq!(restores(&mut p, "b", &[8, 9, 1]), None);
    }

    #[test]
    fn optional_older_anchor_does_not_take_an_unavailable_slot_or_displace_a_claim() {
        for (sessions, ram) in [(1, 96), (2, 36)] {
            let mut p = BranchParking::new(Limits {
                sessions,
                ram_bytes: ram,
                disk: None,
                store: None,
                min_free_bytes: 0,
            });
            let mut root = branch_claim(&mut p, "a", &[1, 2]);
            assert!(branch_seed(&mut p, &mut root, &[1, 2]));
            assert!(branch_publish(&mut p, root, 1));
            let mut tip = branch_claim(&mut p, "a", &[1, 2, 3]);
            assert_eq!(tip.payload_budget(&p), ram - 16);
            assert!(branch_seed(&mut p, &mut tip, &[1, 2, 3]));
            assert!(branch_publish(&mut p, tip, 2));
            assert!(p.ram_bytes() <= ram && p.entries.len() <= sessions);
            if sessions == 1 {
                assert!(branch_claim(&mut p, "fork", &[1, 2, 4])
                    .checkpoint()
                    .is_none());
            } else {
                let read = branch_claim(&mut p, "fork", &[1, 2, 4]);
                assert_eq!(read.checkpoint().unwrap().0, &[1, 2]);
                let mut cold = branch_claim(&mut p, "elsewhere", &[8, 9]);
                assert!(branch_seed(&mut p, &mut cold, &[8, 9]));
                assert!(branch_publish(&mut p, cold, 3));
                assert_eq!(read.checkpoint().unwrap().0, &[1, 2]);
                assert_eq!(p.ram_bytes(), 32);
            }
        }
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    #[test]
    fn companion_uses_slack_and_shares_target_claim_lifetime() {
        let mut p = cache(24, 2, None);
        save(&mut p, "B", &[1, 2], 0);
        let mut a = turn(&mut p, "A", 0);
        assert!(a.capture(&mut p, 4, 4, || Ok::<_, io::Error>(Some((123, Words(vec![3, 4]))))).unwrap());
        assert!(!a.attach(&p, 9, |_| -> io::Result<bool> { panic!("must not evict a target") }).unwrap());
        assert!(a.attach(&p, 8, |meta| { *meta = 456; Ok::<_, io::Error>(true) }).unwrap());
        assert_eq!(p.ram_bytes(), 24);
        assert!(a.complete(&mut p, secs(1)));
        assert!(turn(&mut p, "B", 0).checkpoint().is_some());
        let held = turn(&mut p, "A", 0);
        assert_eq!(*held.checkpoint().unwrap().0, 456);
        p.expire(secs(2), |m| (*m == 456).then_some(secs(1)));
        assert!(turn(&mut p, "A", 0).checkpoint().is_none());
        assert_eq!(p.ram_bytes(), 24);
        drop(held);
        assert_eq!(p.ram_bytes(), 8);
    }

    #[test]
    fn flush_pending_ignores_delay_and_marks_persisted() {
        let mut p = cache(64, 4, Some(128));
        save(&mut p, "A", &[1, 2], 10);
        save(&mut p, "B", &[3, 4], 12);
        // Simulate an entry that already lives on disk (e.g. imported from store).
        let backing = PageBacking::temporary(&std::env::temp_dir(), 4).unwrap();
        assert!(p.insert_disk("D", 999, 4, backing, secs(13)));

        let mut pending = Vec::new();
        p.pending_ram(|k, _, _, w| pending.push((*k, w.bytes())));
        assert_eq!(pending, [("A", 4), ("B", 4)]);

        // persist_pending with a 300s delay skips both at t=20s.
        let mut seen = Vec::new();
        p.persist_pending(secs(20), secs(300), |k, _, _, _| {
            seen.push(*k);
            Ok::<_, ()>(true)
        }).unwrap();
        assert!(seen.is_empty());

        // flush_pending writes both immediately and skips the disk entry.
        p.flush_pending(|k, _, _, _| {
            seen.push(*k);
            Ok::<_, ()>(true)
        }).unwrap();
        assert_eq!(seen, ["A", "B"]);

        // Second flush is a no-op because both are marked persisted.
        seen.clear();
        p.flush_pending(|k, _, _, _| {
            seen.push(*k);
            Ok::<_, ()>(true)
        }).unwrap();
        assert!(seen.is_empty());

        // Claim::has_candidate reflects captured state.
        let mut c = turn(&mut p, "C", 0);
        assert!(!c.has_candidate());
        assert!(c.capture(&mut p, 4, 2, || Ok::<_, io::Error>(Some((7, Words(vec![5]))))).unwrap());
        assert!(c.has_candidate());
    }
}
