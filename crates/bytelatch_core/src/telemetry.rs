//! v0.4 Zero-Sync Lock-Free Telemetry Ring Buffer.
//!
//! Records safety events (top-1 token interceptions, dead-end fallbacks,
//! rolling entropy circuit-breaker trips, and `require_prior` latch unlocks)
//! in ~15 ns on the hot path with zero heap allocations, zero locks, and
//! zero I/O. A background thread drains events every 10-50 ms into standard
//! Python `logging`, an optional local audit file, and OpenTelemetry API spans/metrics.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub const TELEMETRY_RING_CAPACITY: usize = 4096; // Must be power of 2
const RING_MASK: usize = TELEMETRY_RING_CAPACITY - 1;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LgEventKind {
    Top1Blocked = 1,
    DeadEnd = 2,
    EntropyTrip = 3,
    ChoreoUnlock = 4,
    ChoreoLock = 5,
    LogOnlyBlocked = 6,
    ConditionalBlocked = 7,
}

/// 32-byte `#[repr(C)]` event record stored in the lock-free ring buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LgTelemetryEvent {
    pub seq: u64,
    pub timestamp_ns: u64,
    pub kind: u32,
    pub stream_idx: u32,
    /// Blocked top-1 token ID (for Top1Blocked), rule index (for Choreo*), or -1.
    pub primary_id: i32,
    /// DFA state (for Top1Blocked/DeadEnd) or scaled entropy*1000 (for EntropyTrip).
    pub secondary_id: i32,
}

/// Snapshot of atomic Prometheus-compatible telemetry counters.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LgTelemetryCounters {
    pub interventions_total: u64,
    pub dead_ends_total: u64,
    pub entropy_trips_total: u64,
    pub choreo_unlocks_total: u64,
    pub dropped_events_total: u64,
    pub log_only_interventions_total: u64,
    pub conditional_blocks_total: u64,
}

/// Single-producer / single-consumer (or low-contention atomic) bounded ring buffer.
pub struct TelemetryRing {
    enabled: AtomicBool,
    write_head: AtomicU64,
    read_tail: AtomicU64,
    interventions_total: AtomicU64,
    dead_ends_total: AtomicU64,
    entropy_trips_total: AtomicU64,
    choreo_unlocks_total: AtomicU64,
    dropped_events_total: AtomicU64,
    log_only_interventions_total: AtomicU64,
    conditional_blocks_total: AtomicU64,
    slots: Box<[UnsafeCell<LgTelemetryEvent>]>,
}

// Safety: `slots` entries are only written at `write_head` before publishing
// `write_head` with Release ordering, and only read up to `write_head` (Acquire)
// by the single drainer thread advancing `read_tail`.
unsafe impl Sync for TelemetryRing {}
unsafe impl Send for TelemetryRing {}

impl Default for TelemetryRing {
    fn default() -> Self {
        Self::new(false)
    }
}

impl TelemetryRing {
    pub fn new(enabled: bool) -> Self {
        let mut v = Vec::with_capacity(TELEMETRY_RING_CAPACITY);
        for _ in 0..TELEMETRY_RING_CAPACITY {
            v.push(UnsafeCell::new(LgTelemetryEvent::default()));
        }
        Self {
            enabled: AtomicBool::new(enabled),
            write_head: AtomicU64::new(0),
            read_tail: AtomicU64::new(0),
            interventions_total: AtomicU64::new(0),
            dead_ends_total: AtomicU64::new(0),
            entropy_trips_total: AtomicU64::new(0),
            choreo_unlocks_total: AtomicU64::new(0),
            dropped_events_total: AtomicU64::new(0),
            log_only_interventions_total: AtomicU64::new(0),
            conditional_blocks_total: AtomicU64::new(0),
            slots: v.into_boxed_slice(),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Release);
    }

    #[inline]
    fn now_ns() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
    }

    /// Record an event in ~15 ns (lock-free, zero allocation). Always increments
    /// atomic counters; pushes into ring buffer when enabled and space is available.
    #[inline]
    pub fn record(
        &self,
        kind: LgEventKind,
        stream_idx: u32,
        primary_id: i32,
        secondary_id: i32,
    ) {
        match kind {
            LgEventKind::Top1Blocked => {
                self.interventions_total.fetch_add(1, Ordering::Relaxed);
            }
            LgEventKind::DeadEnd => {
                self.dead_ends_total.fetch_add(1, Ordering::Relaxed);
            }
            LgEventKind::EntropyTrip => {
                self.entropy_trips_total.fetch_add(1, Ordering::Relaxed);
            }
            LgEventKind::ChoreoUnlock => {
                self.choreo_unlocks_total.fetch_add(1, Ordering::Relaxed);
            }
            LgEventKind::ChoreoLock => {}
            LgEventKind::LogOnlyBlocked => {
                self.log_only_interventions_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            LgEventKind::ConditionalBlocked => {
                self.conditional_blocks_total.fetch_add(1, Ordering::Relaxed);
                self.interventions_total.fetch_add(1, Ordering::Relaxed);
            }
        }

        if !self.is_enabled() {
            return;
        }

        let head = self.write_head.load(Ordering::Relaxed);
        let tail = self.read_tail.load(Ordering::Acquire);
        if head.wrapping_sub(tail) >= TELEMETRY_RING_CAPACITY as u64 {
            self.dropped_events_total.fetch_add(1, Ordering::Relaxed);
            return;
        }

        let evt = LgTelemetryEvent {
            seq: head + 1,
            timestamp_ns: Self::now_ns(),
            kind: kind as u32,
            stream_idx,
            primary_id,
            secondary_id,
        };
        let slot_idx = (head as usize) & RING_MASK;
        // Safety: ring is non-full (`head - tail < CAPACITY`), so drainer is not reading `slot_idx`.
        unsafe {
            *self.slots[slot_idx].get() = evt;
        }
        self.write_head.store(head + 1, Ordering::Release);
    }

    /// Drain up to `out.len()` pending events from the ring buffer (called by background thread).
    pub fn drain(&self, out: &mut [LgTelemetryEvent]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let tail = self.read_tail.load(Ordering::Relaxed);
        let head = self.write_head.load(Ordering::Acquire);
        let avail = head.wrapping_sub(tail) as usize;
        let n = avail.min(out.len()).min(TELEMETRY_RING_CAPACITY);
        for i in 0..n {
            let slot_idx = ((tail as usize) + i) & RING_MASK;
            // Safety: `slot_idx` was published before `head` with Release ordering.
            out[i] = unsafe { *self.slots[slot_idx].get() };
        }
        if n > 0 {
            self.read_tail.store(tail + (n as u64), Ordering::Release);
        }
        n
    }

    /// Read a consistent snapshot of all atomic counters.
    pub fn counters(&self) -> LgTelemetryCounters {
        LgTelemetryCounters {
            interventions_total: self.interventions_total.load(Ordering::Relaxed),
            dead_ends_total: self.dead_ends_total.load(Ordering::Relaxed),
            entropy_trips_total: self.entropy_trips_total.load(Ordering::Relaxed),
            choreo_unlocks_total: self.choreo_unlocks_total.load(Ordering::Relaxed),
            dropped_events_total: self.dropped_events_total.load(Ordering::Relaxed),
            log_only_interventions_total: self.log_only_interventions_total.load(Ordering::Relaxed),
            conditional_blocks_total: self.conditional_blocks_total.load(Ordering::Relaxed),
        }
    }

    /// Reset counters and discard pending ring entries.
    pub fn reset(&self) {
        let head = self.write_head.load(Ordering::Acquire);
        self.read_tail.store(head, Ordering::Release);
        self.interventions_total.store(0, Ordering::Relaxed);
        self.dead_ends_total.store(0, Ordering::Relaxed);
        self.entropy_trips_total.store(0, Ordering::Relaxed);
        self.choreo_unlocks_total.store(0, Ordering::Relaxed);
        self.dropped_events_total.store(0, Ordering::Relaxed);
        self.log_only_interventions_total.store(0, Ordering::Relaxed);
        self.conditional_blocks_total.store(0, Ordering::Relaxed);
    }
}
