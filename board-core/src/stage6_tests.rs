//! Only compiled into the library's test executable. Track each Lazy SMP
//! worker's complete search kernel separately, after OS thread/TT setup.
use super::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counter;
thread_local! { static ALLOCS: Cell<Option<u64>> = const { Cell::new(None) }; }
fn hit() {
    let _ = ALLOCS.try_with(|cell| {
        if let Some(n) = cell.get() {
            cell.set(Some(n + 1));
        }
    });
}
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        hit();
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        hit();
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        hit();
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static COUNTER: Counter = Counter;
pub(super) struct HeapGuard;
impl HeapGuard {
    pub(super) fn start() -> Self {
        ALLOCS.with(|c| assert!(c.replace(Some(0)).is_none()));
        Self
    }
}
impl Drop for HeapGuard {
    fn drop(&mut self) {
        let n = ALLOCS.with(|c| c.replace(None).unwrap());
        if !std::thread::panicking() {
            assert_eq!(n, 0, "unexpected allocation inside an SMP worker's search");
        }
    }
}
pub(super) fn audit_position(p: &Position) {
    assert_eq!(p.key(), p.compute_key());
    if p.acc.enabled {
        let mut cold = p.clone();
        cold.set_nnue(false);
        cold.set_nnue(true);
        assert_eq!(cold.acc, p.acc);
        assert_eq!(evaluate(p), evaluate(&cold));
    }
}
#[test]
fn smp_workers_own_valid_nnue_arrays_restore_board_and_allocate_nothing_during_search() {
    ALLOCS.with(|c| c.set(Some(0)));
    let b = std::hint::black_box(Box::new(42));
    assert!(ALLOCS.with(|c| c.replace(None).unwrap()) > 0);
    drop(b);
    let stop = AtomicBool::new(false);
    let mut p =
        Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
            .unwrap();
    p.set_nnue(true);
    let original = p.clone();
    let _warm = p.legal_moves();
    let mut m = SearchMemory::new(1);
    m.set_threads(4);
    m.set_features(SearchFeatures {
        pvs: true,
        check_extension: true,
        null_move: true,
        lmr: true,
    });
    m.audit_workers = true;
    let r = m.search(
        &mut p,
        &[],
        Limits {
            depth: 16,
            nodes: Some(32_768),
            ..Default::default()
        },
        &stop,
        true,
        true,
    );
    assert!(r.depth > 0 && r.depth < 16);
    assert_eq!(r.nodes, 32_768);
    assert_eq!(p, original);
    if m.threads() > 1 {
        let counts: Vec<_> = std::iter::once(&m.primary)
            .chain(&m.helpers)
            .map(|w| w.audited_nodes)
            .collect();
        assert!(counts.iter().all(|&n| n > 0), "{counts:?}");
        assert_eq!(counts.iter().sum::<u64>(), r.nodes);
        println!("NNUE/hash full-refresh node checks per lane: {counts:?}, 0 kernel allocations on every lane.");
    }
}
#[test]
fn arbitrate_discards_shallow_results_counts_all_nodes_and_resolves_ties_by_worker_id() {
    let make = |depth, m, score| SearchResult {
        best_move: Some(Move(m)),
        score,
        depth,
        nodes: 10,
    };
    let a = make(5, 1, 42);
    let b = make(5, 2, 0);
    let shallow = make(4, 3, MATE - 1);
    assert_eq!(
        arbitrate(&[shallow, a, b, b]),
        SearchResult { nodes: 40, ..b }
    );
    assert_eq!(arbitrate(&[a, b, shallow]), SearchResult { nodes: 30, ..a });
}
#[test]
fn smp_warm_cache_cannot_override_repetition_rule50_or_mate() {
    let stop = AtomicBool::new(false);
    let mut mem = SearchMemory::new(1);
    mem.set_threads(4);
    let mut p = Position::from_fen("4k3/8/8/8/8/8/8/K3Q3 b - - 0 1").unwrap();
    let l = Limits {
        depth: 1,
        quiescence: false,
        ..Default::default()
    };
    let first = mem.search(&mut p, &[], l, &stop, true, true);
    assert!(first.score < 0);
    let k = p.key();
    p.halfmove = 10;
    let drawn = mem.search(&mut p, &[k, 32, k, 64], l, &stop, true, true);
    assert_eq!((drawn.score, drawn.depth, drawn.nodes), (0, 0, 0));
    p.halfmove = 99;
    assert_eq!(mem.search(&mut p, &[], l, &stop, true, true).score, 0);
    let mut mate = Position::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 100 50").unwrap();
    let r = mem.search(&mut mate, &[], l, &stop, true, true);
    assert_eq!((r.score, r.best_move), (-MATE, None));
}
#[test]
fn helpers_share_one_hash_at_all_thread_counts_but_not_mutable_history() {
    let mut m = SearchMemory::new(3);
    let original = Arc::as_ptr(&m.primary.tt);
    for n in [4, 1, 2, 16, 1, 4] {
        m.set_threads(n);
        assert_eq!(Arc::as_ptr(&m.primary.tt), original);
        let mut histories = std::collections::HashSet::new();
        for w in std::iter::once(&m.primary).chain(&m.helpers) {
            assert_eq!(Arc::as_ptr(&w.tt), original);
            assert!(histories.insert(&w.ordering as *const _));
        }
        assert_eq!(histories.len(), m.threads());
    }
}
