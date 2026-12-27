//! Shared four-way transposition table. One separately locked cache-line bucket
//! publishes the complete 64-bit key, move, score, depth, and flags together;
//! replacement chooses a victim under the same lock (there are no torn hits).
//! Contention never locks unrelated buckets. All storage, including locks, is
//! allocated once within the configured Hash budget.
use crate::search::{MATE, MAX_PLY};
use crate::Move;
use std::sync::Mutex;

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
// Split columns so that four full keys and four complete payloads occupy 56
// bytes instead of 64. This leaves space for the inline Linux mutex without
// reducing the number of slots compared with the Stage 5 per-MiB table.
#[derive(Default)]
struct Entries {
    keys: [u64; WAYS],
    scores: [i16; WAYS],
    moves: [Move; WAYS],
    depths: [u8; WAYS],
    flags: [u8; WAYS],
}

impl Entries {
    fn get(&self, i: usize) -> Slot {
        let f = self.flags[i];
        Slot {
            key: self.keys[i],
            score: self.scores[i],
            best: self.moves[i],
            depth: self.depths[i],
            bound: match f & 3 {
                1 => Some(Bound::Exact),
                2 => Some(Bound::Lower),
                3 => Some(Bound::Upper),
                _ => None,
            },
            score_safe: f & 4 != 0,
            quiescence: f & 8 != 0,
        }
    }

    fn write(&mut self, i: usize, s: Slot) {
        self.keys[i] = s.key;
        self.scores[i] = s.score;
        self.moves[i] = s.best;
        self.depths[i] = s.depth;
        let tag = match s.bound {
            None => 0,
            Some(Bound::Exact) => 1,
            Some(Bound::Lower) => 2,
            Some(Bound::Upper) => 3,
        };
        self.flags[i] = tag | (u8::from(s.score_safe) << 2) | (u8::from(s.quiescence) << 3);
    }

    fn find(&self, key: u64) -> Option<usize> {
        (0..WAYS).find(|&i| self.flags[i] & 3 != 0 && self.keys[i] == key)
    }
}

#[repr(align(64))]
#[derive(Default)]
struct Bucket(Mutex<Entries>);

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
            buckets: (0..len).map(|_| Bucket::default()).collect(),
        }
    }

    /// The coordinator clears between searches, after every worker has joined.
    pub(crate) fn clear(&self) {
        for bucket in &self.buckets {
            // Invalidating the flags is sufficient; retaining old key bytes
            // cannot produce a hit, even for key zero.
            bucket.0.lock().unwrap().flags = [0; WAYS];
        }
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
        let slot = {
            let entries = bucket.0.lock().unwrap();
            let Some(i) = entries.find(key) else {
                return (None, None);
            };
            entries.get(i)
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
        &self,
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
        let Some(bucket) = self.buckets.get(index) else {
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
        let mut entries = bucket.0.lock().unwrap();
        if let Some(i) = entries.find(key) {
            let slot = entries.get(i);
            if (slot.score_safe && !new.score_safe)
                || (slot.quiescence == new.quiescence && slot.priority() > new.priority())
            {
                return;
            }
            entries.write(i, new);
            return;
        }
        if let Some(i) = (0..WAYS).find(|&i| entries.flags[i] & 3 == 0) {
            entries.write(i, new);
            return;
        }
        // Three depth-preferred slots plus one always-replace slot. Even a
        // shallow new position can enter a saturated bucket without evicting
        // its deepest principal results. On ties prefer the lowest index.
        let victim = (0..WAYS - 1)
            .min_by_key(|&i| entries.get(i).priority())
            .unwrap();
        let victim = if new.priority() >= entries.get(victim).priority() {
            victim
        } else {
            WAYS - 1
        };
        entries.write(victim, new);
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
        // The target's native mutex should not halve per-MiB capacity on Linux.
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        assert_eq!(std::mem::size_of::<Bucket>(), 64);
        for size in [0, 1, 3] {
            let t = Table::new(size);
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
        let t = Table::new(1);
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
        let t = Table::new(1);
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
        let t = Table::new(1);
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

    #[test]
    fn contending_writers_never_publish_a_torn_key_move_or_mate_score() {
        use std::sync::Barrier;
        let t = Table::new(1);
        let start = Barrier::new(8);
        // Eight distinct complete keys hash to the very same four-way bucket.
        // For each key the four writers supply different legal move encodings
        // and positive/negative mate distances. A miss or replacement is fine;
        // every hit must be a coherent result from exactly one writer.
        let key = |k: usize| 1 + k as u64;
        let code = |k: usize, writer: usize| (4 * k + writer) as u8;
        let mate = |n: u8, ply: usize| {
            let sign = if n % 2 == 0 { 1 } else { -1 };
            sign * (MATE - i32::from(n) - 2 - ply as i32)
        };
        for k in 0..8 {
            assert_eq!(t.index(key(0)), t.index(key(k)));
            let n = code(k, 0);
            t.store(key(k), 6, 0, true, true, Bound::Exact, mate(n, 0), mv(n));
        }
        std::thread::scope(|scope| {
            for id in 0..8 {
                let (t, start) = (&t, &start);
                scope.spawn(move || {
                    start.wait();
                    let mut hits = 0;
                    for j in 0..8192usize {
                        let k = (j + id) % 8;
                        let ply = (j >> 3) % 21;
                        if id < 4 {
                            let n = code(k, id);
                            t.store(
                                key(k),
                                6,
                                ply,
                                true,
                                true,
                                Bound::Exact,
                                mate(n, ply),
                                mv(n),
                            );
                        }
                        let (hint, score) = t.probe(key(k), 6, ply, true, true, -MATE, MATE);
                        if let Some(m) = hint {
                            let n = m.from();
                            assert_eq!(usize::from(n) / 4, k);
                            assert_eq!(mv(n), m);
                            assert_eq!(score, Some(mate(n, ply)));
                            hits += 1;
                        } else {
                            assert_eq!(score, None);
                        }
                    }
                    assert!(hits > 0);
                });
            }
        });
    }

    #[test]
    fn concurrent_rights_keys_and_history_sensitive_probes_are_not_interchangeable() {
        use crate::Position;
        let t = Table::new(1);
        let setup = |flags: &str| {
            Position::from_fen(&format!("r3k2r/8/8/8/8/8/8/R3K2R w {flags} - 0 1"))
                .unwrap()
                .key()
        };
        let keys = [setup("KQkq"), setup("Qkq"), setup("KQq"), setup("-")];
        for (id, k) in keys.iter().enumerate() {
            assert!(!keys[..id].contains(k));
        }
        let start = std::sync::Barrier::new(keys.len());
        std::thread::scope(|scope| {
            for (id, &key) in keys.iter().enumerate() {
                let (t, start) = (&t, &start);
                scope.spawn(move || {
                    let best = mv(id as u8);
                    t.store(key, 3, 0, true, false, Bound::Exact, 20 + id as i32, best);
                    start.wait();
                    for j in 0..1024 {
                        let other = (id + j) % keys.len();
                        let key = keys[other];
                        let want = Some(mv(other as u8));
                        // A reversible/repeating path must not import a bound
                        // or corrupt the safe position's previously proven move.
                        t.store(key, 8, 0, false, false, Bound::Exact, -90, mv(12));
                        assert_eq!(t.probe(key, 3, 0, false, false, -MATE, MATE), (want, None));
                        assert_eq!(
                            t.probe(key, 3, 0, true, false, -MATE, MATE),
                            (want, Some(20 + other as i32))
                        );
                    }
                });
            }
        });
    }
}
