//! Single-threaded, four-way transposition table. The payload is allocated once
//! at construction; lookup, replacement and clearing do not grow the table.
use crate::search::{MATE, MAX_PLY};
use crate::Move;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Bound {
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy, Default)]
struct Slot {
    key: u64,
    score: i16,
    best: Move,
    depth: u8,
    bound: Option<Bound>, // None means empty, including when the key is zero.
    score_safe: bool,
    quiescence: bool,
}

impl Slot {
    fn priority(self) -> (bool, u8, bool) {
        (
            self.score_safe,
            self.depth,
            self.bound == Some(Bound::Exact),
        )
    }
}

const WAYS: usize = 4;
type Bucket = [Slot; WAYS];
const MAX_MIB: usize = 256;
const MATE_BAND: i32 = MATE - MAX_PLY as i32;

fn to_node_score(score: i32, ply: usize) -> i16 {
    debug_assert!(ply <= MAX_PLY && score.abs() <= MATE);
    if score >= MATE_BAND {
        (score + ply as i32) as i16
    } else if score <= -MATE_BAND {
        (score - ply as i32) as i16
    } else {
        score as i16
    }
}

fn to_root_score(score: i16, ply: usize) -> i32 {
    let score = i32::from(score);
    if score >= MATE_BAND {
        score - ply as i32
    } else if score <= -MATE_BAND {
        score + ply as i32
    } else {
        score
    }
}

pub(crate) struct Table {
    buckets: Box<[Bucket]>,
}

impl Table {
    /// Size in MiB, clamped at 256. Zero is a real, allocation-free bypass.
    pub(crate) fn new(mb: usize) -> Self {
        let len = mb.min(MAX_MIB) * (1 << 20) / std::mem::size_of::<Bucket>();
        Self {
            buckets: vec![[Slot::default(); WAYS]; len].into_boxed_slice(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.buckets.fill([Slot::default(); WAYS]);
    }

    fn index(&self, key: u64) -> usize {
        // Full-range multiply-high indexing also works for non-power-of-two sizes.
        ((u128::from(key) * self.buckets.len() as u128) >> 64) as usize
    }

    /// Any hint (including the move accompanying a cutoff) must be verified
    /// against the legal move list by the caller. The position key is checked
    /// in full; sharing a bucket is not a hit. Deeper search results are NOT
    /// a substitute for the requested horizon in this exact fixed-depth engine.
    ///
    /// `score_safe` means halfmove clock == 0. The rule-50 horizon and
    /// repetition history then start fresh. At *all other* positions, either
    /// source or destination, we reuse moves only, never bounds. Equal clocks
    /// alone would not imply equal repetition histories.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn probe(
        &self,
        key: u64,
        depth: u8,
        ply: usize,
        score_safe: bool,
        quiescence: bool,
        alpha: i32,
        beta: i32,
    ) -> (Option<Move>, Option<i32>) {
        let Some(bucket) = self.buckets.get(self.index(key)) else {
            return (None, None);
        };
        let Some(slot) = bucket.iter().find(|s| s.bound.is_some() && s.key == key) else {
            return (None, None);
        };
        let hint = Some(slot.best);
        if !(score_safe && slot.score_safe && depth == slot.depth && quiescence == slot.quiescence)
        {
            return (hint, None);
        }
        // Do not carry a certified mate past the search's maximum ply and
        // accidentally report it as an ordinary centipawn score.
        let score = to_root_score(slot.score, ply);
        if i32::from(slot.score).abs() >= MATE_BAND && score.abs() < MATE_BAND {
            return (hint, None);
        }
        // Test bounds against the caller's window AFTER mate score conversion.
        let cutoff = match slot.bound {
            Some(Bound::Exact) => true,
            Some(Bound::Lower) => score >= beta,
            Some(Bound::Upper) => score <= alpha,
            None => false,
        };
        (hint, cutoff.then_some(score))
    }

    /// Keep one entry per key, with the move and its bound always written as
    /// a pair. Never substitute another history's move for an exact best move.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn store(
        &mut self,
        key: u64,
        depth: u8,
        ply: usize,
        score_safe: bool,
        quiescence: bool,
        bound: Bound,
        score: i32,
        best: Move,
    ) {
        let index = self.index(key);
        let Some(bucket) = self.buckets.get_mut(index) else {
            return;
        };
        let new = Slot {
            key,
            score: to_node_score(score, ply),
            best,
            depth,
            bound: Some(bound),
            score_safe,
            quiescence,
        };
        if let Some(slot) = bucket
            .iter_mut()
            .find(|s| s.bound.is_some() && s.key == key)
        {
            if (slot.score_safe && !new.score_safe)
                || (slot.quiescence == new.quiescence && slot.priority() > new.priority())
            {
                return;
            }
            *slot = new;
            return;
        }
        if let Some(slot) = bucket.iter_mut().find(|s| s.bound.is_none()) {
            *slot = new;
            return;
        }
        // Three depth-preferred slots plus one always-replace slot. Even a
        // shallow new position can enter a saturated bucket without evicting
        // its deepest principal results. On ties prefer the lowest index.
        let victim = (0..WAYS - 1).min_by_key(|&i| bucket[i].priority()).unwrap();
        let victim = if new.priority() >= bucket[victim].priority() {
            victim
        } else {
            WAYS - 1
        };
        bucket[victim] = new;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NORMAL;

    fn mv(n: u8) -> Move {
        Move::new(n, n + 8, NORMAL)
    }

    #[test]
    fn fixed_capacity_clear_disabled_and_complete_keys() {
        for size in [0, 1, 3] {
            let mut t = Table::new(size);
            assert_eq!(std::mem::size_of_val(&*t.buckets), size << 20);
            let addr = t.buckets.as_ptr();
            assert_eq!(t.probe(0, 1, 0, true, false, -100, 100), (None, None));
            t.store(0, 1, 0, true, false, Bound::Exact, -18, mv(0));
            assert_eq!(
                t.probe(0, 1, 0, true, false, -100, 100),
                if size == 0 {
                    (None, None)
                } else {
                    (Some(mv(0)), Some(-18))
                }
            );
            assert_eq!(t.probe(1, 1, 0, true, false, -100, 100), (None, None));
            t.clear();
            assert_eq!(addr, t.buckets.as_ptr());
            assert_eq!(t.probe(0, 1, 0, true, false, -100, 100), (None, None));
        }
    }

    #[test]
    fn depth_configuration_and_both_draw_contexts_gate_every_bound() {
        let mut t = Table::new(1);
        for bound in [Bound::Exact, Bound::Lower, Bound::Upper] {
            for saved_safe in [false, true] {
                t.clear();
                t.store(8, 4, 2, saved_safe, true, bound, -7, mv(2));
                for now_safe in [true, false] {
                    for depth in [3, 4, 5] {
                        for q in [false, true] {
                            let (alpha, beta) = if bound == Bound::Lower {
                                (-9, -8)
                            } else {
                                (-6, -5)
                            };
                            let want = saved_safe && now_safe && depth == 4 && q;
                            assert_eq!(
                                t.probe(8, depth, 0, now_safe, q, alpha, beta),
                                (Some(mv(2)), want.then_some(-7))
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn mate_scores_convert_both_signs_before_testing_bounds() {
        let mut t = Table::new(1);
        for (save_ply, load_ply) in [(3, 9), (12, 1), (17, 17)] {
            for sign in [1, -1] {
                let distance = 4;
                let old = sign * (MATE - save_ply as i32 - distance);
                let new = sign * (MATE - load_ply as i32 - distance);
                for bound in [Bound::Lower, Bound::Exact, Bound::Upper] {
                    t.clear();
                    t.store(7, 6, save_ply, true, true, bound, old, mv(3));
                    let get = |a, b| t.probe(7, 6, load_ply, true, true, a, b).1;
                    assert_eq!(get(new - 1, new), (bound != Bound::Upper).then_some(new));
                    assert_eq!(get(new, new + 1), (bound != Bound::Lower).then_some(new));
                    assert_eq!(
                        get(new - 1, new + 1),
                        (bound == Bound::Exact).then_some(new)
                    );
                }
            }
        }
        for raw in [0, MATE_BAND - 1, -MATE_BAND + 1] {
            assert_eq!(to_root_score(to_node_score(raw, 7), 19), raw);
        }
        t.clear();
        t.store(7, 6, 0, true, true, Bound::Exact, MATE - 6, mv(3));
        assert_eq!(
            t.probe(7, 6, MAX_PLY - 6, true, true, -MATE, MATE).1,
            Some(MATE_BAND)
        );
        assert_eq!(t.probe(7, 6, MAX_PLY - 5, true, true, -MATE, MATE).1, None);
    }

    #[test]
    fn replacement_keeps_safe_scores_and_the_move_they_proved() {
        let mut t = Table::new(1);
        t.store(1, 7, 0, true, true, Bound::Exact, 25, mv(1));
        t.store(1, 19, 0, false, false, Bound::Exact, 0, mv(2));
        t.store(1, 7, 0, true, true, Bound::Lower, 2, mv(3));
        t.store(1, 1, 0, true, true, Bound::Exact, 51, mv(4));
        assert_eq!(
            t.probe(1, 7, 0, true, true, -100, 100),
            (Some(mv(1)), Some(25))
        );
        for (k, depth) in [(2, 4), (3, 8), (4, 2), (5, 1), (6, 6)] {
            assert_eq!(t.index(1), t.index(k));
            t.store(
                k,
                depth,
                0,
                true,
                true,
                Bound::Exact,
                depth as i32,
                mv(k as u8),
            );
        }
        // 1,2,3 filled protected slots. 5 replaced 4 in the overflow slot,
        // then 6 displaced the weakest protected score, 2.
        for (k, want) in [
            (1, true),
            (2, false),
            (3, true),
            (4, false),
            (5, true),
            (6, true),
        ] {
            assert_eq!(t.probe(k, 1, 0, true, true, -100, 100).0.is_some(), want);
        }
    }
}
