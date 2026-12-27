//! Opt-in V20 lightweight teacher correction of the frozen Akimbo evaluator.
//! Fixed integer features, fixed-point weights and a strict 32 cp bound.
//! No legal-move generation, allocation, network, clock or game-history input.
use cozy_chess::{get_king_moves, Board, Color, Piece};
pub const FEATURES: usize = 20;
pub const CAP: i32 = 32;
pub const SCALE: i32 = 256;
include!("residual_model.rs");

const CENTER: u64 = 0x00003c3c3c3c0000;
const CORE: u64 = 0x0000001818000000;
const FILE_A: u64 = 0x0101010101010101;
const FILE_H: u64 = 0x8080808080808080;
const RANK_1: u64 = 0xff;
const RANK_7: u64 = 0xff000000000000;

#[inline]
fn pawn_attack(pawns: u64, side: Color) -> u64 {
    if side == Color::White {
        ((pawns & !FILE_A) << 7) | ((pawns & !FILE_H) << 9)
    } else {
        ((pawns & !FILE_A) >> 9) | ((pawns & !FILE_H) >> 7)
    }
}

#[inline]
fn relative_count(b: &Board, side: Color, pc: Piece) -> i32 {
    b.colored_pieces(side, pc).len() as i32 - b.colored_pieces(!side, pc).len() as i32
}

// Side-relative features shared verbatim by the extractor and search.
#[inline]
pub fn features(b: &Board, base: i32) -> [i32; FEATURES] {
    let s = b.side_to_move();
    let w = b.colors(s).0;
    let z = b.colors(!s).0;
    let pawns = b.pieces(Piece::Pawn).0;
    let knights = b.pieces(Piece::Knight).0;
    let bishops = b.pieces(Piece::Bishop).0;
    let minors = knights | bishops;
    let rooks = b.pieces(Piece::Rook).0;
    let queens = b.pieces(Piece::Queen).0;
    let phase = minors.count_ones() + 2 * rooks.count_ones() + 4 * queens.count_ones();
    let base_bin = base.clamp(-768, 768) / 32;
    let own_pawns = w & pawns;
    let opp_pawns = z & pawns;
    let own_attacks = pawn_attack(own_pawns, s);
    let opp_attacks = pawn_attack(opp_pawns, !s);
    let own_ring = get_king_moves(b.king(s)).0;
    let opp_ring = get_king_moves(b.king(!s)).0;
    let own_back = if s == Color::White {
        RANK_1
    } else {
        RANK_1 << 56
    };
    let opp_back = own_back.reverse_bits();
    let own_seventh = if s == Color::White {
        RANK_7
    } else {
        RANK_7.reverse_bits()
    };
    let opp_seventh = own_seventh.reverse_bits();
    let diff = |a: u64, c: u64| a.count_ones() as i32 - c.count_ones() as i32;

    [
        1, // side-to-move tempo
        if phase >= 16 { base_bin } else { 0 },
        if (8..16).contains(&phase) {
            base_bin
        } else {
            0
        },
        if phase < 8 { base_bin } else { 0 },
        relative_count(b, s, Piece::Pawn),
        relative_count(b, s, Piece::Knight),
        relative_count(b, s, Piece::Bishop),
        relative_count(b, s, Piece::Rook),
        relative_count(b, s, Piece::Queen),
        i32::from((w & bishops).count_ones() >= 2) - i32::from((z & bishops).count_ones() >= 2),
        diff(w & minors & CENTER, z & minors & CENTER),
        diff(w & minors & own_back, z & minors & opp_back),
        diff(own_pawns & CORE, opp_pawns & CORE),
        diff(own_attacks & CORE, opp_attacks & CORE),
        diff(own_attacks & own_pawns, opp_attacks & opp_pawns),
        diff(own_attacks & z & minors, opp_attacks & w & minors),
        diff(w & rooks & own_seventh, z & rooks & opp_seventh),
        if phase >= 8 {
            diff(own_pawns & own_ring, opp_pawns & opp_ring)
        } else {
            0
        },
        if phase >= 8 {
            diff(own_attacks & opp_ring, opp_attacks & own_ring)
        } else {
            0
        },
        if phase >= 8 {
            diff(
                w & (minors | rooks | queens) & opp_ring,
                z & (minors | rooks | queens) & own_ring,
            )
        } else {
            0
        },
    ]
}

#[inline]
fn correction_with(f: &[i32; FEATURES], weights: &[i32; FEATURES]) -> i32 {
    let sum: i64 = f
        .iter()
        .zip(weights)
        .map(|(&x, &w)| i64::from(x) * i64::from(w))
        .sum();
    (sum / i64::from(SCALE)).clamp(-i64::from(CAP), i64::from(CAP)) as i32
}

#[inline]
pub fn correct(b: &Board, base: i32) -> i32 {
    (base + correction_with(&features(b, base), &WEIGHTS)).clamp(-29000, 29000)
}

/// Batch training extractor. Conversion endings are unmodified by design.
/// Returns frozen baseline, conversion skip flag, deployed correction, features.
pub fn inspect(
    b: &Board,
    cache: &mut crate::pretrained::Cache,
) -> (i32, bool, i32, [i32; FEATURES]) {
    if let Some(base) = crate::eval::conversion(b) {
        return (base, true, 0, [0; FEATURES]);
    }
    let base = cache.score(b);
    let f = features(b, base);
    (base, false, correct(b, base) - base, f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{eval, game};

    #[test]
    fn fixed_point_saturates_and_truncates_toward_zero() {
        assert_eq!(correction_with(&[64; FEATURES], &[i32::MAX; FEATURES]), CAP);
        assert_eq!(
            correction_with(&[64; FEATURES], &[i32::MIN; FEATURES]),
            -CAP
        );
        let mut x = [0; FEATURES];
        let mut w = [0; FEATURES];
        x[0] = 3;
        w[0] = -128;
        assert_eq!(correction_with(&x, &w), -1);
    }

    #[test]
    fn conversion_bypass_and_public_eval_agree() {
        let mut cache = crate::pretrained::Cache::default();
        for (fen, converted) in [
            ("8/8/8/8/8/3K4/4R3/7k w - - 0 1", true),
            (
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                false,
            ),
        ] {
            let b = game::position(&format!("fen {fen}")).unwrap().0;
            let (base, skip, delta, f) = inspect(&b, &mut cache);
            assert_eq!(skip, converted);
            assert!(delta.abs() <= CAP);
            if skip {
                assert_eq!(delta, 0);
                assert_eq!(f, [0; FEATURES]);
            }
            #[cfg(not(any(feature = "nnue", feature = "fitted")))]
            assert_eq!(eval::evaluate(&b), base + delta);
        }
    }

    #[test]
    fn color_rank_reflection_preserves_features() {
        let a = "r3k2r/pp2q1pp/2npbn2/2p1p3/3PP3/2N1BN2/PPQ2PPP/R3K2R w KQkq - 0 1";
        let b = "r3k2r/ppq2ppp/2n1bn2/3pp3/2P1P3/2NPBN2/PP2Q1PP/R3K2R b KQkq - 0 1";
        let a = game::position(&format!("fen {a}")).unwrap().0;
        let b = game::position(&format!("fen {b}")).unwrap().0;
        assert_eq!(features(&a, 123), features(&b, 123));
    }
}
