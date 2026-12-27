//! Separate integration executable with one test. Count allocations only on
//! the calling test thread, after setup/warm-up, for real iterative q-search.
use meepo_board::{search, Limits, Position, START};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::AtomicBool;

struct Counter;
thread_local! { static COUNT: Cell<Option<usize>> = const { Cell::new(None) }; }
fn hit() {
    let _ = COUNT.try_with(|c| {
        if let Some(n) = c.get() {
            c.set(Some(n + 1));
        }
    });
}
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        hit();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        hit();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, n: usize) -> *mut u8 {
        hit();
        unsafe { System.realloc(ptr, layout, n) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
#[global_allocator]
static ALLOC: Counter = Counter;

#[test]
fn warmed_iterative_search_with_quiescence_and_history_allocates_nothing() {
    // A known allocation proves the ledger is live before relying on a zero.
    COUNT.with(|c| c.set(Some(0)));
    let probe = std::hint::black_box(Box::new(41u64));
    let calibration = COUNT.with(|c| c.replace(None).unwrap());
    assert!(*probe == 41 && calibration >= 1);
    drop(probe);
    let mut p = Position::from_fen(START).unwrap();
    let mut history = [0u64; 2];
    for (slot, mv) in history.iter_mut().zip(["e2e4", "e7e5"]) {
        *slot = p.key();
        assert!(p.apply_uci(mv));
    }
    let before = p.clone();
    let stop = AtomicBool::new(false);
    let l = Limits {
        depth: 3,
        nodes: None,
        deadline: None,
        quiescence: true,
    };
    let warm = search(&mut p, &history, l, &stop);
    COUNT.with(|c| c.set(Some(0)));
    let result = std::hint::black_box(search(&mut p, &history, l, &stop));
    let allocations = COUNT.with(|c| c.replace(None).unwrap());
    println!(
        "depth {} / {} searched nodes / {allocations} heap allocations",
        result.depth, result.nodes
    );
    assert_eq!(allocations, 0, "heap allocation in real search");
    assert_eq!(result, warm);
    assert_eq!(result.depth, 3);
    assert!(result.nodes > 100 && result.best_move.is_some());
    assert_eq!(before, p);
}

#[test]
fn stage3_preallocated_search_allocates_zero_including_first_miss() {
    let mut p = Position::from_fen(START).unwrap();
    let orig = p.clone();
    let stop = AtomicBool::new(false);
    let mut mem = meepo_board::SearchMemory::new(2);
    // Initialize the board's shared immutable sliding attack tables outside
    // the measured region, but leave every TT slot and ordering heuristic cold.
    let _ = p.legal_moves();
    let limits = Limits {
        depth: 4,
        ..Limits::default()
    };
    COUNT.with(|c| c.set(Some(0)));
    let result = std::hint::black_box(mem.search(&mut p, &[], limits, &stop, true, true));
    let count = COUNT.with(|c| c.replace(None).unwrap());
    println!(
        "Stage 3 cold TT + ordering: depth {}, {} nodes, {} allocations",
        result.depth, result.nodes, count
    );
    assert_eq!(count, 0);
    assert_eq!(result.depth, 4);
    assert!(result.nodes > 100);
    assert_eq!(orig, p);
}
