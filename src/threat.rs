//! Root-local threat-space verification. Heuristics select *attacker* moves;
//! nothing ever omits a defender. The only affirmative result is a real legal
//! checkmate against every legal defense. A pass only nominates a quiet move:
//! the pass and its position are never part of a proof, history or TT bound.
use crate::game;
use cozy_chess::{
    get_bishop_moves, get_bishop_rays, get_king_moves, get_knight_moves, get_pawn_attacks,
    get_rook_moves, get_rook_rays, BitBoard, Board, Color, Move, Piece, Square,
};

fn dist(a: Square, b: Square) -> u8 {
    (a.file() as u8)
        .abs_diff(b.file() as u8)
        .max((a.rank() as u8).abs_diff(b.rank() as u8))
}

fn attacks(pc: Piece, sq: Square, side: Color, occ: BitBoard) -> BitBoard {
    match pc {
        Piece::Pawn => get_pawn_attacks(sq, side),
        Piece::Knight => get_knight_moves(sq),
        Piece::Bishop => get_bishop_moves(sq, occ),
        Piece::Rook => get_rook_moves(sq, occ),
        Piece::Queen => get_bishop_moves(sq, occ) | get_rook_moves(sq, occ),
        Piece::King => get_king_moves(sq),
    }
}

/// Cheap activation, not an assessment of safety. Only spend a root's proof
/// budget near a hostile queen or two supporting attackers near the king.
pub(crate) fn exposed(b: &Board) -> bool {
    let who = b.side_to_move();
    let king = b.king(!who);
    let mut nearby = 0;
    for s in b.colors(who) & !b.pieces(Piece::King) {
        let d = dist(s, king);
        if d <= 3 && b.piece_on(s) == Some(Piece::Queen) {
            return true;
        }
        if d <= 2 {
            nearby += 1;
        }
    }
    nearby >= 2
}

fn drawn(b: &Board, h: &[u64]) -> bool {
    b.halfmove_clock() >= 100 || game::insufficient(b) || game::repeated(b, h)
}

// Checking-move superset. Actual check is validated after making the legal
// move. Include potential discovered/special checks. Missing an attacker
// cannot create a false positive; no defensive filter uses this function.
fn suspects(b: &Board, hint: Option<Move>) -> Vec<Move> {
    let king = b.king(!b.side_to_move());
    let occ = b.occupied();
    let blockers = get_bishop_moves(king, occ) | get_rook_moves(king, occ);
    let mut ms = Vec::with_capacity(16);
    b.generate_moves(|g| {
        let direct = match g.piece {
            Piece::Pawn => get_pawn_attacks(king, !b.side_to_move()),
            Piece::Knight => get_knight_moves(king),
            Piece::King => BitBoard::EMPTY,
            Piece::Rook => get_rook_rays(king),
            Piece::Bishop => get_bishop_rays(king),
            Piece::Queen => get_rook_rays(king) | get_bishop_rays(king),
        };
        for m in g {
            if blockers.has(m.from)
                || direct.has(m.to)
                || m.promotion.is_some()
                || (g.piece == Piece::King && b.colors(b.side_to_move()).has(m.to))
                || (g.piece == Piece::Pawn
                    && b.en_passant() == Some(m.to.file())
                    && m.to.file() != m.from.file())
            {
                ms.push(m);
            }
        }
        false
    });
    ms.sort_by_key(|&m| {
        (
            Some(m) != hint,
            dist(m.to, king),
            game::capture(b, m).is_none(),
        )
    });
    ms
}

fn seeds(b: &Board) -> Vec<Move> {
    let who = b.side_to_move();
    let king = b.king(!who);
    let ring = get_king_moves(king);
    let occ = b.occupied();
    let mut ranked = Vec::with_capacity(20);
    b.generate_moves(|g| {
        let pc = g.piece;
        let old = attacks(pc, g.from, who, occ) & ring;
        for m in g {
            if pc == Piece::King || game::capture(b, m).is_some() || m.promotion.is_some() {
                continue;
            }
            let new = attacks(pc, m.to, who, (occ ^ m.from.bitboard()) | m.to.bitboard()) & ring;
            let gain = (new & !old).len() as i16;
            if gain > 0 {
                // Attackers that restrict new escape squares without moving
                // the queen already poised to deliver mate are good seeds.
                let support = match pc {
                    Piece::Pawn => 8,
                    Piece::Knight | Piece::Bishop => 6,
                    Piece::Rook => 3,
                    _ => 0,
                };
                ranked.push((support + 3 * gain - i16::from(dist(m.to, king)), m));
            }
        }
        false
    });
    ranked.sort_by_key(|(v, _)| std::cmp::Reverse(*v));
    ranked.into_iter().take(6).map(|(_, m)| m).collect()
}

struct Solver<F> {
    visit: F,
}
impl<F: FnMut() -> bool> Solver<F> {
    fn make(&mut self, b: &Board, m: Move) -> Option<Board> {
        (self.visit)().then(|| game::after(b, m))
    }

    // This is an ordering oracle, so a synthetic pass cannot certify a threat.
    fn passing_mate(&mut self, b: &Board) -> Option<Option<Move>> {
        if !(self.visit)() {
            return None;
        }
        let Some(pass) = b.null_move() else {
            return Some(None);
        };
        for m in suspects(&pass, None) {
            let n = self.make(&pass, m)?;
            if !n.checkers().is_empty() && !game::has_legal(&n) {
                return Some(Some(m));
            }
        }
        Some(None)
    }

    // AND node. Each legal reply must lose within the remaining *attacking*
    // moves. Terminal precedence matches the game's draw claim policy.
    fn all(&mut self, b: &Board, h: &mut Vec<u64>, left: u8, hint: Option<Move>) -> Option<bool> {
        if !game::has_legal(b) {
            return Some(!b.checkers().is_empty());
        }
        if left == 0 || drawn(b, h) {
            return Some(false);
        }
        let mut replies = game::legal_moves(b);
        // Try evasions/captures first: one refutation suffices. All legal
        // replies (including quiet ones and underpromotions) remain mandatory.
        replies.sort_by_key(|&m| game::capture(b, m).is_none());
        for m in replies {
            let n = self.make(b, m)?;
            h.push(game::key(&n));
            let ok = self.checks(&n, h, left, hint);
            h.pop();
            if !ok? {
                return Some(false);
            }
        }
        Some(true)
    }

    // OR node. Try only real legal checks, giving mate-in-one priority even
    // when there is a longer horizon. A positive witness needs just one move.
    fn checks(
        &mut self,
        b: &Board,
        h: &mut Vec<u64>,
        left: u8,
        hint: Option<Move>,
    ) -> Option<bool> {
        if drawn(b, h) || left == 0 {
            return Some(false);
        }
        let mut further = Vec::with_capacity(6);
        for m in suspects(b, hint) {
            let n = self.make(b, m)?;
            if n.checkers().is_empty() {
                continue;
            }
            if !game::has_legal(&n) {
                return Some(true);
            }
            if left > 1 {
                further.push(n);
            }
        }
        for n in further {
            h.push(game::key(&n));
            let ok = self.all(&n, h, left - 1, None);
            h.pop();
            if ok? {
                return Some(true);
            }
        }
        Some(false)
    }
}

/// `b` is the real child of the proposed root move, with its key in history.
/// Unknown (including time, node or quota exhaustion) never means proved.
pub(crate) fn proves_mate(b: &Board, h: &mut Vec<u64>, visit: impl FnMut() -> bool) -> bool {
    let mut s = Solver { visit };
    if drawn(b, h) || !exposed(b) {
        return false;
    }
    let r = (|| {
        for m in seeds(b) {
            let n = s.make(b, m)?;
            if !n.checkers().is_empty() {
                continue;
            }
            if let Some(witness) = s.passing_mate(&n)? {
                h.push(game::key(&n));
                let ok = s.all(&n, h, 2, Some(witness));
                h.pop();
                if ok? {
                    return Some(true);
                }
            }
        }
        s.checks(b, h, 2, None)
    })();
    r == Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEV: &str = "fen r4rk1/4b1p1/bq2p3/1pppR1PQ/p7/2PP2P1/PP3PB1/R5K1 b - - 0 22";
    const MIRROR: &str = "fen r5k1/pp3pb1/2pp2p1/P7/1PPPr1pq/BQ2P3/4B1P1/R4RK1 w - - 0 22";

    fn probe(cmd: &str, n: usize) -> (bool, usize) {
        let (b, mut h) = game::position(cmd).unwrap();
        let initial = h.clone();
        let mut used = 0;
        let r = proves_mate(&b, &mut h, || {
            if used == n {
                false
            } else {
                used += 1;
                true
            }
        });
        assert_eq!(h, initial);
        (r, used)
    }

    #[test]
    fn quiet_witness_and_color_reversal_vetted_against_exhaustive_dev_oracle() {
        for (root, bad) in [(DEV, "a8a7"), (MIRROR, "a1a2")] {
            let (ok, used) = probe(&format!("{root} moves {bad}"), 1536);
            assert!(ok, "{bad}: {used} proof visits");
            assert!(used < 1536);
        }
        // V21's independent exhaustive solver excluded a mate in three
        // after each alternative. "false" here means unproved, not safe.
        for mv in ["c5c4", "e7f6", "e7g5"] {
            assert!(!probe(&format!("{DEV} moves {mv}"), 8192).0, "{mv}");
        }
    }

    #[test]
    fn interrupt_is_unknown_and_all_paths_restore_repetition_history() {
        let cmd = format!("{DEV} moves a8a7");
        let (_, required) = probe(&cmd, 8192);
        for n in [0, 1, 7, 18, 40, required - 1] {
            assert_eq!(probe(&cmd, n), (false, n));
        }
        assert_eq!(probe(&cmd, required), (true, required));
    }

    #[test]
    fn mate_precedes_a_draw_but_stalemate_and_real_claims_are_not_mates() {
        let mut solver = Solver { visit: || true };
        for (cmd, expect) in [
            ("fen 7k/6Q1/6K1/8/8/8/8/8 b - - 100 50", true),
            ("fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", false),
            ("fen 7k/8/6Q1/6K1/8/8/8/8 b - - 100 50", false),
        ] {
            let (b, mut h) = game::position(cmd).unwrap();
            assert_eq!(solver.all(&b, &mut h, 2, None), Some(expect));
        }
        let (b, _) = game::position("fen 7k/8/5KQ1/8/8/8/8/8 w - - 8 9").unwrap();
        let (mut a, mut f) = (
            vec![game::key(&b)],
            vec![game::key(&b), 1, game::key(&b), 1, game::key(&b)],
        );
        assert!(proves_mate(&b, &mut a, || true));
        assert!(!proves_mate(&b, &mut f, || true));
    }

    #[test]
    fn quiet_seed_is_never_itself_a_certificate() {
        // Scholar's-mate threat exists if Black passes; 3...g6 / ...Qe7
        // and other legal answers refute it. No unrestricted pass is played.
        let (b, mut h) = game::position("startpos moves e2e4 e7e5 d1h5 b8c6 f1c4").unwrap();
        let mut s = Solver { visit: || true };
        assert!(s.passing_mate(&b).unwrap().is_some());
        assert_eq!(s.all(&b, &mut h, 2, None), Some(false));
    }
}
