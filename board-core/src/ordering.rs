//! Stage 3: legal hash move, non-losing tactics, two killers, quiet history,
//! losing tactics. SEE only orders moves: a negative result never prunes one.
use crate::{
    attacks, kind, Move, MoveList, Position, BISHOP, EMPTY, EN_PASSANT, KING, KNIGHT, PAWN, QUEEN,
    ROOK,
};

const VALUES: [i32; 7] = [0, 100, 320, 330, 500, 900, 0];
const HIST_MAX: i32 = 16_384;

pub(crate) struct OrderingState {
    killers: [[Move; 2]; 96],
    history: [[[i16; 64]; 64]; 2],
}
impl OrderingState {
    pub(crate) fn new() -> Self {
        Self {
            killers: [[Move::default(); 2]; 96],
            history: [[[0; 64]; 64]; 2],
        }
    }
    /// Train only on quiet full-search beta cutoffs, never on a qsearch/TT cutoff.
    pub(crate) fn cutoff(&mut self, side: u8, mv: Move, ply: usize, depth: u8) {
        if let Some(pair) = self.killers.get_mut(ply) {
            if pair[0] != mv {
                *pair = [mv, pair[0]];
            }
        }
        let cell = &mut self.history[side as usize][mv.from() as usize][mv.to() as usize];
        let h = i32::from(*cell);
        let bonus = (i32::from(depth).pow(2) * 16).min(1024);
        *cell = (h + bonus - h * bonus / HIST_MAX).min(HIST_MAX) as i16;
    }
}

#[inline]
fn captured(p: &Position, m: Move) -> u8 {
    if m.flag() == EN_PASSANT {
        PAWN
    } else {
        kind(p.squares[m.to() as usize])
    }
}
#[inline]
fn value(k: u8) -> i32 {
    VALUES[k as usize]
}
#[inline]
fn promo_gain(k: Option<u8>) -> i32 {
    k.map_or(0, |k| value(k) - value(PAWN))
}

/// All surviving pieces off the contested square remain on their original
/// squares. `live` masks those pieces; occupied also includes the (new) piece
/// on target. Keeping the two separate is essential for pins and x-rays.
#[inline]
fn attackers(p: &Position, sq: u8, by: u8, live: u64, occupied: u64) -> u64 {
    let b = &p.bb[by as usize];
    live & ((attacks::pawn(by ^ 1, sq) & b[PAWN as usize])
        | (attacks::knight(sq) & b[KNIGHT as usize])
        | (attacks::king(sq) & b[KING as usize])
        | (attacks::bishop(sq, occupied) & (b[BISHOP as usize] | b[QUEEN as usize]))
        | (attacks::rook(sq, occupied) & (b[ROOK as usize] | b[QUEEN as usize])))
}

// Poll a single shared budget for a complete ordering build, including SEE
// recursion. The number of recapture attempts can grow combinatorially even
// though any one line is short. Do not let ordering consume an uninterruptible
// interval between search-node polls.
struct CancelProbe<F> {
    cancelled: F,
    remaining: u8,
}
impl<F: FnMut() -> bool> CancelProbe<F> {
    #[inline]
    fn check(&mut self) -> Option<()> {
        self.remaining = 16;
        (!(self.cancelled)()).then_some(())
    }

    #[inline]
    fn tick(&mut self) -> Option<()> {
        self.remaining -= 1;
        if self.remaining == 0 {
            self.check()
        } else {
            Some(())
        }
    }
}

#[derive(Clone, Copy)]
struct Exchange<'a> {
    p: &'a Position,
    target: u8,
    bit: u64,
}
impl Exchange<'_> {
    /// Exact optional-capture minimax, restricted to one destination. Moving a
    /// piece may open a slider or change an absolute pin. Test king safety on
    /// the resulting occupancy, not on a precomputed pin mask. Strictly fewer
    /// original men survive each ply, so no repetition guard/heap is needed.
    fn replies(
        self,
        side: u8,
        live: u64,
        victim: u8,
        mut alpha: i32,
        beta: i32,
        probe: &mut CancelProbe<impl FnMut() -> bool>,
    ) -> Option<i32> {
        probe.tick()?;
        if victim == KING || beta <= 0 {
            return Some(0);
        }
        let p = self.p;
        let candidates = attackers(p, self.target, side, live, live | self.bit);
        if candidates == 0 {
            return Some(0);
        }
        let king = p.bb[side as usize][KING as usize].trailing_zeros() as u8;
        let promote = self.target >> 3 == if side == 0 { 7 } else { 0 };
        let ceiling = value(victim)
            + if promote && candidates & p.bb[side as usize][PAWN as usize] != 0 {
                value(QUEEN) - value(PAWN)
            } else {
                0
            };
        let mut best = 0; // Side may decline the local exchange (even if checked).
        alpha = alpha.max(0);
        for role in [PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING] {
            let mut sources = p.bb[side as usize][role as usize] & candidates;
            while sources != 0 {
                probe.tick()?;
                let bit = sources & sources.wrapping_neg();
                sources ^= bit;
                let next = live ^ bit;
                let ksq = if role == KING { self.target } else { king };
                if attackers(p, ksq, side ^ 1, next, next | self.bit) != 0 {
                    continue;
                }
                // A queen weakly dominates the other recapture-promotions here:
                // if captured next, the promotion gain and extra loss cancel;
                // if not, the maximum immediate material gain wins. The attacking
                // piece disappears before the next recapturing king is tested.
                let after = if promote && role == PAWN { QUEEN } else { role };
                let gain = value(victim) + value(after) - value(role);
                let score =
                    gain - self.replies(side ^ 1, next, after, gain - beta, gain - alpha, probe)?;
                best = best.max(score);
                if best >= beta || best == ceiling {
                    return Some(best);
                }
                alpha = alpha.max(best);
            }
        }
        Some(best)
    }
}

/// Centipawn exchange gain for a legal capture/promotion (zero for quiets).
/// Forced first move, then either player can stop or make any legal recapture
/// on that square; this is a material heuristic, not a checkmate/search score.
fn try_see(p: &Position, mv: Move, probe: &mut CancelProbe<impl FnMut() -> bool>) -> Option<i32> {
    let victim = captured(p, mv);
    if victim == EMPTY && mv.promoted().is_none() {
        return Some(0);
    }
    let bit = 1u64 << mv.to();
    let mut live = (p.occ[0] | p.occ[1]) & !bit & !(1u64 << mv.from());
    if mv.flag() == EN_PASSANT {
        live &= !(1u64 << (mv.to() ^ 8));
    }
    let role = mv
        .promoted()
        .unwrap_or_else(|| kind(p.squares[mv.from() as usize]));
    let gain = value(victim) + promo_gain(mv.promoted());
    Some(
        gain - Exchange {
            p,
            target: mv.to(),
            bit,
        }
        .replies(p.side ^ 1, live, role, -4096, 4096, probe)?,
    )
}

#[cfg(test)]
fn see(p: &Position, mv: Move) -> i32 {
    let mut probe = CancelProbe {
        cancelled: || false,
        remaining: 16,
    };
    try_see(p, mv, &mut probe).unwrap()
}

/// Owns its fixed storage. Neither the position nor mutable ordering state is
/// borrowed while the caller recursively searches a yielded move. Sort is in
/// place; equal priorities retain original legal generation order via ordinal.
pub(crate) struct OrderedMoves {
    keys: [u64; 512],
    len: usize,
}
impl OrderedMoves {
    pub(crate) fn try_new(
        p: &Position,
        moves: &MoveList,
        hint: Option<Move>,
        state: &OrderingState,
        ply: usize,
        noisy_only: bool,
        cancelled: impl FnMut() -> bool,
    ) -> Option<Self> {
        let mut probe = CancelProbe {
            cancelled,
            remaining: 16,
        };
        probe.check()?;
        let mut out = Self {
            keys: [0; 512],
            len: 0,
        };
        let killers = state.killers.get(ply).copied().unwrap_or_default();
        for (ordinal, &m) in moves.as_slice().iter().enumerate() {
            probe.tick()?;
            let victim = captured(p, m);
            let noisy = victim != EMPTY || m.promoted().is_some();
            if noisy_only && !noisy {
                continue;
            }
            let (class, detail): (u64, u64) = if Some(m) == hint {
                (5, 0) // trusted only because m was found in the legal list.
            } else if noisy {
                let gain = try_see(p, m, &mut probe)?;
                let attacker = kind(p.squares[m.from() as usize]);
                let mvv_lva =
                    (value(victim) + promo_gain(m.promoted())) as u64 * 8 + (6 - attacker) as u64;
                (
                    (if gain >= 0 { 4 } else { 0 }),
                    ((gain + 2048) as u64) * 16384 + mvv_lva,
                )
            } else if m == killers[0] {
                (3, 1)
            } else if m == killers[1] {
                (3, 0)
            } else {
                (
                    2,
                    state.history[p.side as usize][m.from() as usize][m.to() as usize] as u64,
                )
            };
            out.keys[out.len] =
                (class << 60) | (detail << 25) | ((511 - ordinal as u64) << 16) | u64::from(m.0);
            out.len += 1;
        }
        out.keys[..out.len].sort_unstable();
        probe.check()?;
        Some(out)
    }

    #[cfg(test)]
    pub(crate) fn new(
        p: &Position,
        moves: &MoveList,
        hint: Option<Move>,
        state: &OrderingState,
        ply: usize,
        noisy_only: bool,
    ) -> Self {
        Self::try_new(p, moves, hint, state, ply, noisy_only, || false).unwrap()
    }
}
impl Iterator for OrderedMoves {
    type Item = Move;
    #[inline]
    fn next(&mut self) -> Option<Move> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        Some(Move(self.keys[self.len] as u16))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn find(p: &mut Position, token: &str) -> Move {
        *p.legal_moves()
            .as_slice()
            .iter()
            .find(|m| m.to_string() == token)
            .unwrap_or_else(|| panic!("illegal fixture move {token}"))
    }
    // Reference uses whole-board make/unmake/legal generator, measures signed
    // material directly from square contents, and explores all four promotions.
    // It does not use production attackers, exchange recursion or SEE values.
    fn material(p: &Position, us: u8) -> i32 {
        p.squares
            .iter()
            .copied()
            .filter(|&v| v != EMPTY)
            .map(|v| {
                let points = match kind(v) {
                    PAWN => 100,
                    KNIGHT => 320,
                    BISHOP => 330,
                    ROOK => 500,
                    QUEEN => 900,
                    KING => 0,
                    _ => unreachable!(),
                };
                if crate::color(v) == us {
                    points
                } else {
                    -points
                }
            })
            .sum()
    }
    fn oracle_replies(p: &mut Position, dest: u8, us: u8) -> i32 {
        let maximize = p.side == us;
        let mut best = material(p, us);
        for &reply in p.legal_moves().as_slice() {
            if reply.to() != dest || p.squares[dest as usize] == EMPTY {
                continue;
            }
            let u = p.make(reply);
            let value = oracle_replies(p, dest, us);
            p.unmake(reply, u);
            best = if maximize {
                best.max(value)
            } else {
                best.min(value)
            };
        }
        best
    }
    fn oracle(p: &mut Position, m: Move) -> i32 {
        let us = p.side;
        let base = material(p, us);
        let u = p.make(m);
        let diff = oracle_replies(p, m.to(), us) - base;
        p.unmake(m, u);
        diff
    }
    #[test]
    fn legal_exchange_pins_kings_xrays_ep_and_promotions() {
        for (tag, fen, mv, expected) in [
            (
                "unpinned",
                "k7/8/4p3/3p4/3Q4/8/8/K3R3 w - - 0 1",
                "d4d5",
                -800,
            ),
            (
                "pinned pawn",
                "4k3/8/4p3/3p4/3Q4/8/8/K3R3 w - - 0 1",
                "d4d5",
                100,
            ),
            (
                "legal king",
                "4k3/4p3/8/8/8/8/8/K3R3 w - - 0 1",
                "e1e7",
                -400,
            ),
            (
                "king would enter check",
                "4k3/4p3/8/8/1B6/8/8/K3R3 w - - 0 1",
                "e1e7",
                100,
            ),
            (
                "x-ray behind aggressor",
                "7k/3r4/8/3p4/3R4/8/3R4/K7 w - - 0 1",
                "d4d5",
                100,
            ),
            (
                "no x-ray",
                "7k/3r4/8/3p4/3R4/8/8/K7 w - - 0 1",
                "d4d5",
                -400,
            ),
            (
                "ep opens rook file",
                "7k/8/8/2Pp4/3r4/8/8/K7 w - d6 0 1",
                "c5d6",
                0,
            ),
            ("ep safe", "7k/8/8/2Pp4/8/8/8/K7 w - d6 0 1", "c5d6", 100),
            (
                "quiet promotion",
                "7k/P7/8/8/8/8/8/K7 w - - 0 1",
                "a7a8q",
                800,
            ),
            (
                "underpromotion",
                "7k/P7/8/8/8/8/8/K7 w - - 0 1",
                "a7a8n",
                220,
            ),
            (
                "capture-promotion",
                "1r5k/P7/8/8/8/8/8/7K w - - 0 1",
                "a7b8q",
                1300,
            ),
            (
                "recapture promotes",
                "7k/8/8/8/8/Q7/1p6/r6K w - - 0 1",
                "a3a1",
                -1200,
            ),
        ] {
            let mut p = Position::from_fen(fen).unwrap();
            let orig = p.clone();
            let m = find(&mut p, mv);
            assert_eq!(oracle(&mut p, m), expected, "oracle: {tag}");
            assert_eq!(see(&p, m), expected, "bitboard: {tag}");
            assert_eq!(p, orig);
        }
    }

    #[test]
    fn bitboard_see_matches_full_legal_tree_across_seeded_games() {
        let mut rand = 0x4242_23d7_beef_f00du64;
        let mut checked = 0;
        for _ in 0..5 {
            let mut p = Position::from_fen(crate::START).unwrap();
            for _ in 0..40 {
                let moves = p.legal_moves();
                if moves.as_slice().is_empty() {
                    break;
                }
                for &m in moves.as_slice() {
                    if p.squares[m.to() as usize] != EMPTY
                        || m.flag() == EN_PASSANT
                        || m.promoted().is_some()
                    {
                        assert_eq!(
                            see(&p, m),
                            oracle(&mut p, m),
                            "key {:016x}, move {m}",
                            p.key()
                        );
                        checked += 1;
                    }
                }
                rand ^= rand << 13;
                rand ^= rand >> 7;
                rand ^= rand << 17;
                p.make(moves.as_slice()[rand as usize % moves.as_slice().len()]);
            }
        }
        eprintln!("legal-tree SEE differential: {checked} tactical moves checked");
        assert!(checked > 200);
    }
    #[test]
    fn complete_stage_order_quiet_filter_and_stale_hint() {
        let mut p = Position::from_fen("6k1/p7/4p3/3p4/3Q3q/8/8/K7 w - - 0 1").unwrap();
        let [large, small, loss, first, second, hist, tt] =
            ["d4h4", "d4a7", "d4d5", "d4d3", "a1b1", "d4c3", "d4b2"].map(|t| find(&mut p, t));
        let mut state = OrderingState::new();
        state.cutoff(p.side, hist, 7, 3);
        state.cutoff(p.side, second, 0, 1);
        state.cutoff(p.side, first, 0, 1);
        state.cutoff(p.side, first, 0, 1); // repeats do not evict second.
        let legal = p.legal_moves();
        let ordered =
            |hint, noisy| OrderedMoves::new(&p, &legal, hint, &state, 0, noisy).collect::<Vec<_>>();
        let mut expected = vec![tt, large, small, first, second, hist];
        expected.extend(
            legal
                .as_slice()
                .iter()
                .copied()
                .filter(|m| ![tt, large, small, loss, first, second, hist].contains(m)),
        );
        expected.push(loss);
        assert_eq!(ordered(Some(tt), false), expected);
        assert_eq!(ordered(Some(loss), true), [loss, large, small]);
        assert_eq!(ordered(Some(tt), true), [large, small, loss]);
        assert_eq!(ordered(Some(Move::default()), false), ordered(None, false));
        assert_eq!(
            ordered(Some(first), false)
                .iter()
                .filter(|&&m| m == first)
                .count(),
            1
        );
        let before = state.history[1][hist.from() as usize][hist.to() as usize];
        for _ in 0..100_000 {
            state.cutoff(0, hist, 2, 63);
        }
        assert_eq!(
            i32::from(state.history[0][hist.from() as usize][hist.to() as usize]),
            HIST_MAX
        );
        assert_eq!(
            state.history[1][hist.from() as usize][hist.to() as usize],
            before
        );
    }
    #[test]
    fn cancelled_mid_ordering_never_returns_a_partial_move_list() {
        let mut p = Position::from_fen(crate::START).unwrap();
        let original = p.clone();
        let legal = p.legal_moves();
        let state = OrderingState::new();
        assert_eq!(legal.as_slice().len(), 20);
        let mut checks = 0;
        assert!(
            OrderedMoves::try_new(&p, &legal, None, &state, 0, false, || {
                checks += 1;
                checks == 2 // initial check passes; abort partway through quiet moves.
            })
            .is_none()
        );
        assert_eq!(checks, 2);
        assert_eq!(p, original);
        assert!(OrderedMoves::try_new(&p, &legal, None, &state, 0, false, || true).is_none());
        let mut after_sort = 0;
        assert!(
            OrderedMoves::try_new(&p, &legal, None, &state, 0, false, || {
                after_sort += 1;
                after_sort == 3
            })
            .is_none()
        );
        assert_eq!(after_sort, 3);
        assert_eq!(
            OrderedMoves::try_new(&p, &legal, None, &state, 0, false, || false)
                .unwrap()
                .collect::<Vec<_>>(),
            legal.as_slice()
        );
    }

    #[test]
    fn cancellation_inside_see_recursion_propagates_without_score() {
        let mut p = Position::from_fen("7k/3r4/8/3p4/3R4/8/3R4/K7 w - - 0 1").unwrap();
        let m = find(&mut p, "d4d5");
        let original = p.clone();
        let mut checks = 0;
        let mut probe = CancelProbe {
            cancelled: || {
                checks += 1;
                true
            },
            remaining: 3, // first reply entry, first capture attempt, then child entry.
        };
        assert_eq!(try_see(&p, m, &mut probe), None);
        assert_eq!(checks, 1);
        assert_eq!(p, original);
        assert_eq!(see(&p, m), oracle(&mut p, m));
    }

    #[test]
    fn mvv_lva_breaks_equal_exchange_and_zero_exchanges_are_not_losers() {
        let mut p = Position::from_fen("7k/8/8/4q3/3P4/5N2/8/K7 w - - 0 1").unwrap();
        let pawn = find(&mut p, "d4e5");
        let knight = find(&mut p, "f3e5");
        assert_eq!(see(&p, pawn), 900);
        assert_eq!(see(&p, knight), 900);
        let moves = p.legal_moves();
        let state = OrderingState::new();
        assert_eq!(
            OrderedMoves::new(&p, &moves, None, &state, 0, true).collect::<Vec<_>>(),
            [pawn, knight]
        );
        let mut p = Position::from_fen("7k/8/8/2Pp4/3r4/8/8/K7 w - d6 0 1").unwrap();
        let ep = find(&mut p, "c5d6");
        let moves = p.legal_moves();
        assert_eq!(
            OrderedMoves::new(&p, &moves, None, &state, 0, false).next(),
            Some(ep)
        );
    }
}
