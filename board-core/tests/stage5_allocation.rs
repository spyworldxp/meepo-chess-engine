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

use meepo_board::{Limits, Position, SearchFeatures, SearchMemory, START};

#[test]
fn selective_search_allocates_nothing_and_restores_board_even_on_abort() {
    // Verify the sentinel, then exclude all initial table allocations and FEN parsing.
    COUNT.with(|c| c.set(Some(0)));
    let calibration = std::hint::black_box(Box::new(17u64));
    let calibrated = COUNT.with(|c| c.replace(None).unwrap());
    assert!(*calibration == 17 && calibrated > 0);
    drop(calibration);
    let mut memory = SearchMemory::new(2);
    memory.set_features(SearchFeatures {
        pvs: true,
        check_extension: true,
        null_move: true,
        lmr: true,
    });
    let mut p = Position::from_fen(START).unwrap();
    p.set_nnue(true);
    let history = [p.key()];
    assert!(p.apply_uci("e2e4"));
    let _ = p.legal_moves(); // initialize shared attacks, not search memory
    let saved = p.clone();
    let stop = AtomicBool::new(false);
    for (depth, nodes) in [(5, None), (12, Some(257))] {
        memory.clear();
        let l = Limits {
            depth,
            nodes,
            deadline: None,
            quiescence: true,
        };
        COUNT.with(|c| c.set(Some(0)));
        let result = std::hint::black_box(memory.search(&mut p, &history, l, &stop, true, true));
        let allocations = COUNT.with(|c| c.replace(None).unwrap());
        assert_eq!(
            allocations, 0,
            "heap allocations during real Stage 5 NNUE search"
        );
        assert_eq!(
            p, saved,
            "piece lists, keys, and irreversible state must survive search"
        );
        assert!(p
            .legal_moves()
            .as_slice()
            .contains(&result.best_move.unwrap()));
        if let Some(limit) = nodes {
            assert!(result.depth > 0 && result.depth < depth);
            assert_eq!(result.nodes, limit);
        } else {
            assert_eq!(result.depth, depth);
            assert!(result.nodes > 257);
        }
        println!(
            "Stage 5 NNUE all features: completed depth {} / {} nodes / {allocations} allocations",
            result.depth, result.nodes
        );
    }
}
