//! Target-square material exchanges for **ordering only**. Capturing is
//! optional on each turn. A strict material loss is not a tactical verdict:
//! zwischenzugs, initiative, and threats elsewhere are outside this game.
use crate::eval::ORDER_VALUE;
use cozy_chess::{
    get_bishop_moves, get_king_moves, get_knight_moves, get_pawn_attacks, get_rook_moves, BitBoard,
    Board, Color, Move, Piece, Rank, Square,
};

#[inline]
fn value(piece: Piece) -> i32 {
    ORDER_VALUE[piece as usize]
}

struct Exchange<'a> {
    b: &'a Board,
    target: Square,
    pawn: [BitBoard; 2],
    short: [BitBoard; 2],
    bishop_like: BitBoard,
    rook_like: BitBoard,
    // Hard work cap: ambiguity leaves the capture at its normal priority.
    remaining: u8,
}

impl Exchange<'_> {
    // live excludes pieces vacating their origin and the original victim.
    // occ includes the current occupant of the target as a sliding blocker.
    #[inline]
    fn king_safe(&self, square: Square, enemy: Color, live: BitBoard, occ: BitBoard) -> bool {
        let them = self.b.colors(enemy) & live;
        (get_pawn_attacks(square, !enemy) & self.b.pieces(Piece::Pawn) & them).is_empty()
            && (get_knight_moves(square) & self.b.pieces(Piece::Knight) & them).is_empty()
            && (get_king_moves(square) & self.b.pieces(Piece::King) & them).is_empty()
            && (get_bishop_moves(square, occ) & self.bishop_like & them).is_empty()
            && (get_rook_moves(square, occ) & self.rook_like & them).is_empty()
    }

    // Can this side secure >= need material by capturing on target? For
    // integer values gain - reply >= need iff reply < gain - need + 1.
    fn can_gain(
        &mut self,
        side: Color,
        live: BitBoard,
        occupant: Piece,
        need: i32,
    ) -> Option<bool> {
        debug_assert!(need > 0);
        let promotes = self.target.rank() == Rank::Eighth.relative_to(side)
            && !(self.pawn[side as usize] & live).is_empty();
        if need > value(occupant)
            && (!promotes || need > value(occupant) + value(Piece::Queen) - value(Piece::Pawn))
        {
            return Some(false);
        }
        let target_bit = self.target.bitboard();
        let occ = live | target_bit;
        let ours = live & self.b.colors(side);
        let attackers = ours
            & (self.short[side as usize]
                | (get_bishop_moves(self.target, occ) & self.bishop_like)
                | (get_rook_moves(self.target, occ) & self.rook_like));
        let mut uncertain = false;
        for piece in Piece::ALL {
            let origins = attackers & self.b.pieces(piece);
            if origins.is_empty() {
                continue;
            }
            let lands = if promotes && piece == Piece::Pawn {
                Piece::Queen
            } else {
                piece
            };
            // In this restricted game promoting to a queen weakly dominates
            // underpromotion: if it is retaken, its extra value cancels.
            let gain = value(occupant) + value(lands) - value(piece);
            if gain < need {
                continue;
            }
            for from in origins {
                if self.remaining == 0 {
                    return None;
                }
                self.remaining -= 1;
                let next_live = live - from.bitboard();
                let king = if piece == Piece::King {
                    self.target
                } else {
                    self.b.king(side)
                };
                if !self.king_safe(king, !side, next_live, next_live | target_bit) {
                    continue;
                }
                if piece == Piece::King {
                    return Some(true); // legal king capture can't be recaptured
                }
                match self.can_gain(!side, next_live, lands, gain - need + 1) {
                    Some(false) => return Some(true),
                    Some(true) => (),
                    None => uncertain = true,
                }
            }
        }
        (!uncertain).then_some(false)
    }
}

/// Input is a legal move. Quiet, castling, en-passant, promoting first moves
/// and uncertain exchanges are never labeled losing. No board copies or heap.
#[inline]
pub(crate) fn losing_capture(b: &Board, m: Move) -> bool {
    let side = b.side_to_move();
    if m.promotion.is_some() || !b.colors(!side).has(m.to) {
        return false;
    }
    let attacker = b.piece_on(m.from).unwrap();
    let victim = b.piece_on(m.to).unwrap();
    if attacker == Piece::King {
        return false;
    }
    let their_pawns = get_pawn_attacks(m.to, side) & b.colored_pieces(!side, Piece::Pawn);
    if value(victim) >= value(attacker)
        && (m.to.rank() != Rank::Eighth.relative_to(!side) || their_pawns.is_empty())
    {
        return false;
    }
    let mut pawn = [BitBoard::EMPTY; 2];
    pawn[!side as usize] = their_pawns;
    pawn[side as usize] = get_pawn_attacks(m.to, !side) & b.colored_pieces(side, Piece::Pawn);
    let both_short = (get_knight_moves(m.to) & b.pieces(Piece::Knight))
        | (get_king_moves(m.to) & b.pieces(Piece::King));
    let mut e = Exchange {
        b,
        target: m.to,
        pawn,
        short: [both_short | pawn[0], both_short | pawn[1]],
        bishop_like: b.pieces(Piece::Bishop) | b.pieces(Piece::Queen),
        rook_like: b.pieces(Piece::Rook) | b.pieces(Piece::Queen),
        remaining: 48,
    };
    let live = b.occupied() - m.to.bitboard() - m.from.bitboard();
    e.can_gain(!side, live, attacker, value(victim) + 1) == Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game;

    // Independent oracle: use the entire real move generator and full board
    // transitions; exhaust every legal recapture/promotion, including all
    // equal-value alternatives. No bitboard exchange helper used here.
    fn oracle(b: &Board, target: Square) -> i32 {
        let mut best = 0;
        for m in game::legal_moves(b) {
            if m.to != target {
                continue;
            }
            if let Some(taken) = game::capture(b, m) {
                let promotion = m.promotion.map_or(0, |pc| value(pc) - value(Piece::Pawn));
                best = best.max(value(taken) + promotion - oracle(&game::after(b, m), target));
            }
        }
        best
    }

    #[test]
    fn defended_pinned_xray_king_promotion_and_special_cases() {
        for (fen, coord, loses) in [
            ("4k3/8/2p5/3p4/8/8/8/3QK3 w - - 0 1", "d1d5", true),
            ("4k3/8/8/3p4/8/8/8/3QK3 w - - 0 1", "d1d5", false),
            ("2k5/8/2p5/3p4/8/8/8/2RQK3 w - - 0 1", "d1d5", false),
            ("8/8/4k3/3p4/8/8/6B1/3Q1K2 w - - 0 1", "d1d5", false),
            ("8/8/4k3/3p4/8/8/8/3Q1K2 w - - 0 1", "d1d5", true),
            ("3r2k1/3r4/8/R2p3R/8/8/8/6K1 w - - 0 1", "a5d5", true),
            ("6k1/3r4/8/R2p3R/8/8/8/6K1 w - - 0 1", "a5d5", false),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", "e5d6", false),
            ("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q", false),
            ("k7/8/8/8/8/2K5/4p3/3r2R1 w - - 0 1", "g1d1", true),
        ] {
            let b = Board::from_fen(fen, false).unwrap();
            let m = game::parse_move(&b, coord).unwrap();
            assert_eq!(losing_capture(&b, m), loses, "{fen} {coord}");
        }
    }

    #[test]
    fn seeded_legal_capture_oracle() {
        let mut rng = 0x2bac_8195_df93_5615u64;
        let mut checked = 0;
        let mut losers = 0;
        for _ in 0..9 {
            let mut b = Board::default();
            for _ in 0..64 {
                let moves = game::legal_moves(&b);
                if moves.is_empty() {
                    break;
                }
                for &m in &moves {
                    if m.promotion.is_some() || !b.colors(!b.side_to_move()).has(m.to) {
                        continue;
                    }
                    let truth =
                        oracle(&game::after(&b, m), m.to) > value(b.piece_on(m.to).unwrap());
                    assert_eq!(losing_capture(&b, m), truth, "{b} {m}");
                    checked += 1;
                    losers += usize::from(truth);
                }
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                b.play_unchecked(moves[rng as usize % moves.len()]);
            }
        }
        eprintln!("checks={checked}, negative={losers}");
        assert!(checked >= 600 && losers >= 100);
    }
}
