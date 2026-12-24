//! Opt-in, inclusive release timing instrumentation. Timers are nested and
//! measured nanoseconds include instrumentation overhead. Never use this
//! build in fixed-time playing-strength comparisons.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum Area {
    FullMoves,
    AnyLegal,
    TacticalMoves,
    Sort,
    BoardClone,
    BoardPlay,
    BoardKey,
    DrawCheck,
    TtRead,
    TtWrite,
    EvalCache,
    Neural,
    DeltaRefresh,
    OutputDot,
}
#[cfg(feature = "hotpath")]
const AREAS: [Area; 14] = [
    Area::FullMoves,
    Area::AnyLegal,
    Area::TacticalMoves,
    Area::Sort,
    Area::BoardClone,
    Area::BoardPlay,
    Area::BoardKey,
    Area::DrawCheck,
    Area::TtRead,
    Area::TtWrite,
    Area::EvalCache,
    Area::Neural,
    Area::DeltaRefresh,
    Area::OutputDot,
];
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum Event {
    MainNode,
    QNode,
    EvalHit,
    EvalMiss,
    TtHit,
    DeltaRows,
    ReverseFutility,
    NullCutoff,
    StandCutoff,
}
#[cfg(feature = "hotpath")]
const EVENTS: [Event; 9] = [
    Event::MainNode,
    Event::QNode,
    Event::EvalHit,
    Event::EvalMiss,
    Event::TtHit,
    Event::DeltaRows,
    Event::ReverseFutility,
    Event::NullCutoff,
    Event::StandCutoff,
];

#[cfg(feature = "hotpath")]
mod enabled {
    use super::*;
    use std::{
        alloc::{GlobalAlloc, Layout, System},
        sync::atomic::{AtomicU64, Ordering},
        time::Instant,
    };
    const N: usize = AREAS.len();
    const E: usize = EVENTS.len();
    static CALLS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    static NANOS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    static EVENTS_COUNTS: [AtomicU64; E] = [const { AtomicU64::new(0) }; E];
    static ALLOCS: AtomicU64 = AtomicU64::new(0);
    static REALLOCS: AtomicU64 = AtomicU64::new(0);
    static BYTES: AtomicU64 = AtomicU64::new(0);
    static DEALLOCS: AtomicU64 = AtomicU64::new(0);

    pub struct Span {
        area: Area,
        clock: Instant,
    }
    impl Span {
        #[inline]
        pub fn new(area: Area) -> Self {
            Self {
                area,
                clock: Instant::now(),
            }
        }
    }
    impl Drop for Span {
        fn drop(&mut self) {
            let ix = self.area as usize;
            let ns = self.clock.elapsed().as_nanos() as u64;
            CALLS[ix].fetch_add(1, Ordering::Relaxed);
            NANOS[ix].fetch_add(ns, Ordering::Relaxed);
        }
    }
    #[inline]
    pub fn count(event: Event, n: u64) {
        EVENTS_COUNTS[event as usize].fetch_add(n, Ordering::Relaxed);
    }
    pub fn reset() {
        for a in CALLS
            .iter()
            .chain(NANOS.iter())
            .chain(EVENTS_COUNTS.iter())
            .chain([&ALLOCS, &REALLOCS, &BYTES, &DEALLOCS])
        {
            a.store(0, Ordering::Relaxed);
        }
    }
    pub fn print() {
        // Snapshot before formatting so println! allocations don't change the
        // observed search metrics.
        let counts = std::array::from_fn::<_, N, _>(|i| CALLS[i].load(Ordering::Relaxed));
        let nanos = std::array::from_fn::<_, N, _>(|i| NANOS[i].load(Ordering::Relaxed));
        let events = std::array::from_fn::<_, E, _>(|i| EVENTS_COUNTS[i].load(Ordering::Relaxed));
        let (allocs, reallocs, bytes, deallocs) = (
            ALLOCS.load(Ordering::Relaxed),
            REALLOCS.load(Ordering::Relaxed),
            BYTES.load(Ordering::Relaxed),
            DEALLOCS.load(Ordering::Relaxed),
        );
        for (i, area) in AREAS.iter().enumerate() {
            println!("profile area {area:?} calls {} ns {}", counts[i], nanos[i]);
        }
        for (i, event) in EVENTS.iter().enumerate() {
            println!("profile event {event:?} {}", events[i]);
        }
        println!("profile allocator allocs {allocs} reallocs {reallocs} bytes_requested {bytes} deallocs {deallocs}");
    }

    // Delegation to System is unchanged; only successful allocation/realloc
    // calls are counted. No pointer arithmetic or invalid layout creation.
    pub struct CountingAllocator;
    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let p = unsafe { System.alloc(layout) };
            if !p.is_null() {
                ALLOCS.fetch_add(1, Ordering::Relaxed);
                BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
            }
            p
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let p = unsafe { System.alloc_zeroed(layout) };
            if !p.is_null() {
                ALLOCS.fetch_add(1, Ordering::Relaxed);
                BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
            }
            p
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            DEALLOCS.fetch_add(1, Ordering::Relaxed);
            unsafe { System.dealloc(ptr, layout) }
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let p = unsafe { System.realloc(ptr, layout, new_size) };
            if !p.is_null() {
                REALLOCS.fetch_add(1, Ordering::Relaxed);
                BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
            }
            p
        }
    }
}
#[cfg(feature = "hotpath")]
pub use enabled::*;
#[cfg(not(feature = "hotpath"))]
pub struct Span;
#[cfg(not(feature = "hotpath"))]
impl Span {
    #[inline(always)]
    pub fn new(_: Area) -> Self {
        Self
    }
}
#[cfg(not(feature = "hotpath"))]
#[inline(always)]
pub fn count(_: Event, _: u64) {}
