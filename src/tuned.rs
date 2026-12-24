//! Original sparse tapered evaluation feature map. The same map is used by
//! the Rust engine and the offline coefficient fitter; no external network
//! or runtime ML package is needed.
use cozy_chess::{
    get_bishop_moves, get_king_moves, get_knight_moves, get_pawn_attacks, get_rook_moves, BitBoard,
    Board, Color, Piece,
};
pub const FEATURE_COUNT: usize = 243;
const FILE: u64 = 0x0101010101010101;
const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];
mod weights {
    include!("weights.rs");
}

/// Feature signs are from White's perspective. The visitor sees a sparse
/// signed feature vector; terms not visited have count zero.
pub fn visit(b: &Board, mut add: impl FnMut(usize, i32)) -> i32 {
    let occ = b.occupied();
    let pawns = [
        b.colored_pieces(Color::White, Piece::Pawn),
        b.colored_pieces(Color::Black, Piece::Pawn),
    ];
    let pawn_att: [BitBoard; 2] = std::array::from_fn(|i| {
        let side = if i == 0 { Color::White } else { Color::Black };
        pawns[i]
            .into_iter()
            .fold(BitBoard::EMPTY, |a, s| a | get_pawn_attacks(s, side))
    });
    let mut phase = 0;
    for side in [Color::White, Color::Black] {
        let sign = if side == Color::White { 1 } else { -1 };
        let mut f = |i, v| {
            if v != 0 {
                add(i, sign * v)
            }
        };
        let own = b.colors(side);
        let enemy = b.colors(!side);
        let us = pawns[side as usize];
        let them = pawns[!side as usize];
        let their_pawn_attacks = pawn_att[!side as usize];
        let our_pawn_attacks = pawn_att[side as usize];
        let king = b.king(side);
        let enemy_king = b.king(!side);
        let our_ring = get_king_moves(king);
        let their_ring = get_king_moves(enemy_king) | enemy_king.bitboard();
        let safe = !own & !their_pawn_attacks;
        let mut attacks = our_pawn_attacks | get_king_moves(king);
        if b.colored_pieces(side, Piece::Bishop).len() >= 2 {
            f(198, 1);
        }
        for pc in Piece::ALL {
            let pieces = b.colored_pieces(side, pc);
            let n = pieces.len() as i32;
            phase += PHASE[pc as usize] * n;
            f(pc as usize, n);
            for sq in pieces {
                let file = sq.file() as usize;
                let rel = sq.relative_to(side).rank() as usize;
                let half = file.min(7 - file);
                f(6 + pc as usize * 32 + rel * 4 + half, 1);
                let file_bb = BitBoard(FILE << file);
                let adjacent = BitBoard(if file > 0 { file_bb.0 >> 1 } else { 0 })
                    | BitBoard(if file < 7 { file_bb.0 << 1 } else { 0 });
                let actual = sq.rank() as u32;
                let ahead = BitBoard(if side == Color::White {
                    u64::MAX.checked_shl((actual + 1) * 8).unwrap_or(0)
                } else {
                    (1u64 << (8 * actual)) - 1
                });
                let a = match pc {
                    Piece::Pawn => {
                        let passed = ((file_bb | adjacent) & them & ahead).is_empty();
                        if passed {
                            f(199 + rel, 1);
                        }
                        if (us & adjacent).is_empty() {
                            f(207, 1);
                        }
                        if (us & file_bb).len() > 1 {
                            f(208, 1);
                        }
                        if our_pawn_attacks.has(sq) {
                            f(209, 1);
                        }
                        if !(us & adjacent & sq.rank().bitboard()).is_empty() {
                            f(210, 1);
                        }
                        let front = if side == Color::White {
                            sq.bitboard().0 << 8
                        } else {
                            sq.bitboard().0 >> 8
                        };
                        if !(BitBoard(front) & occ).is_empty() {
                            f(211, 1);
                        }
                        if (2..=5).contains(&file) && (2..=5).contains(&rel) {
                            f(227, 1);
                        }
                        get_pawn_attacks(sq, side)
                    }
                    Piece::Knight => get_knight_moves(sq),
                    Piece::Bishop => get_bishop_moves(sq, occ),
                    Piece::Rook => {
                        if (file_bb & us).is_empty() {
                            f(
                                if (file_bb & them).is_empty() {
                                    212
                                } else {
                                    213
                                },
                                1,
                            );
                        }
                        if rel == 6 {
                            f(214, 1);
                        }
                        get_rook_moves(sq, occ)
                    }
                    Piece::Queen => get_rook_moves(sq, occ) | get_bishop_moves(sq, occ),
                    Piece::King => get_king_moves(sq),
                };
                if matches!(
                    pc,
                    Piece::Knight | Piece::Bishop | Piece::Rook | Piece::Queen
                ) {
                    f(215 + pc as usize - 1, (a & safe).len() as i32);
                    f(221 + pc as usize - 1, (a & their_ring).len() as i32);
                }
                if matches!(pc, Piece::Knight | Piece::Bishop)
                    && (3..=5).contains(&rel)
                    && our_pawn_attacks.has(sq)
                    && (adjacent & ahead & them).is_empty()
                {
                    f(if pc == Piece::Knight { 219 } else { 220 }, 1);
                }
                if pc != Piece::King && pc != Piece::Pawn && their_pawn_attacks.has(sq) {
                    f(229 + pc as usize, 1);
                }
                attacks |= a;
            }
        }
        f(225, (our_ring & us).len() as i32);
        let kf = king.file() as usize;
        for file in kf.saturating_sub(1)..=(kf + 1).min(7) {
            if (us & BitBoard(FILE << file)).is_empty() {
                f(226, 1);
            }
        }
        let enemy_half = BitBoard(if side == Color::White {
            0xffffffff00000000
        } else {
            0xffffffff
        });
        f(228, (attacks & enemy_half & safe).len() as i32);
        // A coarse undefended-target count. Search handles concrete tactics.
        for pc in [
            Piece::Pawn,
            Piece::Knight,
            Piece::Bishop,
            Piece::Rook,
            Piece::Queen,
        ] {
            f(
                235 + pc as usize,
                (attacks & enemy & b.pieces(pc) & !their_pawn_attacks).len() as i32,
            );
        }
        f(241, (attacks & our_ring).len() as i32);
    }
    add(
        242,
        if b.side_to_move() == Color::White {
            1
        } else {
            -1
        },
    );
    phase.min(24)
}

pub fn white_score(b: &Board) -> i32 {
    let (mut mg, mut eg) = (0i32, 0i32);
    let phase = visit(b, |idx, n| {
        mg += i32::from(weights::MG[idx]) * n;
        eg += i32::from(weights::EG[idx]) * n;
    });
    (mg * phase + eg * (24 - phase)) / 24
}
pub fn score(b: &Board) -> i32 {
    let w = white_score(b);
    if b.side_to_move() == Color::White {
        w
    } else {
        -w
    }
}

pub fn prior() -> ([i16; FEATURE_COUNT], [i16; FEATURE_COUNT]) {
    let (mut mg, mut eg) = ([0i16; FEATURE_COUNT], [0i16; FEATURE_COUNT]);
    mg[..6].copy_from_slice(&[100, 326, 344, 514, 990, 0]);
    eg[..6].copy_from_slice(&[122, 310, 344, 540, 938, 0]);
    for pc in 0..6 {
        for r in 0..8 {
            for f in 0..4 {
                let i = 6 + pc * 32 + r * 4 + f;
                let r = r as i16;
                let f = f as i16;
                let center = 14 - (2 * f - 7).abs() - (2 * r - 7).abs();
                let (a, z) = match pc {
                    0 => (r * 2 + center, 3 * r),
                    1 => (4 * center - 8 * i16::from(r == 0), 3 * center),
                    2 => (2 * center - 8 * i16::from(r == 0), center),
                    3 => (0, 0),
                    4 => (-3 * i16::from(r > 2), center),
                    _ => (-4 * center - 10 * r, 5 * center),
                };
                mg[i] = a;
                eg[i] = z;
            }
        }
    }
    mg[198] = 29;
    eg[198] = 44;
    for r in 0..8 {
        mg[199 + r] = 2 * (r * r) as i16;
        eg[199 + r] = 4 * (r * r) as i16;
    }
    for (i, a, z) in [
        (207, -12, -9),
        (208, -10, -14),
        (209, 7, 9),
        (210, 5, 6),
        (211, -6, -8),
        (212, 22, 8),
        (213, 12, 4),
        (214, 16, 20),
        (215, 4, 4),
        (216, 4, 4),
        (217, 2, 3),
        (218, 1, 2),
        (219, 18, 10),
        (220, 10, 8),
        (221, 3, 0),
        (222, 3, 0),
        (223, 4, 0),
        (224, 6, 0),
        (225, 10, 0),
        (226, -14, 0),
        (227, 8, 2),
        (228, 1, 0),
        (241, 2, 0),
        (242, 9, 9),
    ] {
        mg[i] = a;
        eg[i] = z;
    }
    for i in 230..234 {
        mg[i] = -20;
        eg[i] = -15;
    }
    (mg, eg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_feature_map_is_color_symmetric() {
        let a = Board::from_fen("8/3k4/2p5/8/4P3/3K4/2R5/8 w - - 0 1", false).unwrap();
        let b = Board::from_fen("8/2r5/3k4/4p3/8/2P5/3K4/8 b - - 0 1", false).unwrap();
        let (mut av, mut bv) = ([0; FEATURE_COUNT], [0; FEATURE_COUNT]);
        assert_eq!(visit(&a, |i, n| av[i] += n), visit(&b, |i, n| bv[i] += n));
        assert!(av.into_iter().zip(bv).all(|(x, y)| x == -y));
        assert_eq!(white_score(&a), -white_score(&b));
        assert_eq!(score(&a), score(&b));
    }
}
