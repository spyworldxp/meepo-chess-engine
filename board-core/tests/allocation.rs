//! Single-test executable to isolate allocation accounting from other test threads.
use meepo_board::{Position, START};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}
#[global_allocator]
static A: Counting = Counting;
#[test]
fn no_allocation_after_board_setup() {
    let mut p = Position::from_fen(START).unwrap();
    let before = ALLOCS.load(Ordering::Relaxed);
    let n = std::hint::black_box(p.perft(3));
    let moves = p.legal_moves();
    let after = ALLOCS.load(Ordering::Relaxed);
    assert_eq!(before, after);
    assert_eq!(n, 8902);
    assert_eq!(moves.as_slice().len(), 20);
}
