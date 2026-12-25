//! Handcrafted, side-to-move evaluation in centipawns. All terms interpolate
//! between middlegame and ending; no network or external assets are required.
use cozy_chess::{
    get_bishop_moves, get_king_moves, get_knight_moves, get_pawn_attacks, get_rook_moves, BitBoard,
    Board, Color, Piece, Square,
};

const MG: [i32; 6] = [100, 326, 344, 514, 990, 0];
const EG: [i32; 6] = [122, 310, 344, 540, 938, 0];
const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];
pub(crate) const ORDER_VALUE: [i32; 6] = [100, 320, 340, 515, 970, 20000];

fn distance(a: Square, b: Square) -> i32 {
    (a.file() as i32 - b.file() as i32)
        .abs()
        .max((a.rank() as i32 - b.rank() as i32).abs())
}
/// Conversion terms only for elementary, theoretically winning bare-king
/// endings. This is guidance, not a tablebase or a fabricated mate score.
pub(crate) fn conversion(b: &Board) -> Option<i32> {
    if !b.pieces(Piece::Pawn).is_empty() {
        return None;
    }
    let strong = if b.colors(Color::Black).len() == 1 {
        Color::White
    } else if b.colors(Color::White).len() == 1 {
        Color::Black
    } else {
        return None;
    };
    let bishops = b.colored_pieces(strong, Piece::Bishop);
    let knights = b.colored_pieces(strong, Piece::Knight);
    let rooks = b.colored_pieces(strong, Piece::Rook);
    let queens = b.colored_pieces(strong, Piece::Queen);
    let dark = BitBoard(0xaa55aa55aa55aa55);
    let bishop_pair = !(bishops & dark).is_empty() && !(bishops & !dark).is_empty();
    let major = !(rooks | queens).is_empty();
    let bn = !bishops.is_empty() && !knights.is_empty();
    if !major && !bishop_pair && !bn {
        return None;
    }
    let defender = b.king(!strong);
    let attacker = b.king(strong);
    let file = defender.file() as i32;
    let rank = defender.rank() as i32;
    let edge = file.min(7 - file).min(rank.min(7 - rank));
    let drive = if bn && !major && !bishop_pair {
        let bishop = bishops.into_iter().next().unwrap();
        let parity = (bishop.file() as i32 + bishop.rank() as i32) % 2;
        let corners = if parity == 0 {
            [Square::A1, Square::H8]
        } else {
            [Square::H1, Square::A8]
        };
        32 * (7 - corners
            .into_iter()
            .map(|c| distance(c, defender))
            .min()
            .unwrap())
    } else {
        42 * (3 - edge)
            + 8 * (7 - [Square::A1, Square::H1, Square::A8, Square::H8]
                .into_iter()
                .map(|c| distance(c, defender))
                .min()
                .unwrap())
    };
    let material = EG[Piece::Queen as usize] * queens.len() as i32
        + EG[Piece::Rook as usize] * rooks.len() as i32
        + EG[Piece::Bishop as usize] * bishops.len() as i32
        + EG[Piece::Knight as usize] * knights.len() as i32;
    let score = material + drive + 16 * (7 - distance(attacker, defender));
    Some(if strong == b.side_to_move() {
        score + 9
    } else {
        -score + 9
    })
}

/// Preregistered, non-default experimental blend. No learned anchor
/// parameters or FEN-specific tuning. The correction is strictly bounded.
#[cfg(feature = "gpu-hybrid")]
pub(crate) fn blend_gpu(anchor: i32, independent: i32) -> i32 {
    (anchor + ((independent - anchor) / 8).clamp(-64, 64)).clamp(-29000, 29000)
}

pub fn evaluate(b: &Board) -> i32 {
    #[cfg(feature = "gpu-backbone")]
    {
        conversion(b).unwrap_or_else(|| {
            let independent = crate::gpu_body::Cache::default().score(b);
            #[cfg(feature = "gpu-hybrid")]
            {
                blend_gpu(crate::pretrained::Cache::default().score(b), independent)
            }
            #[cfg(not(feature = "gpu-hybrid"))]
            independent
        })
    }
    #[cfg(all(not(feature = "gpu-backbone"), feature = "nnue"))]
    {
        if let Some(s) = conversion(b) {
            return s;
        }
        crate::nnue::Accumulator::from_board(b).score(b)
    }
    #[cfg(all(
        not(feature = "gpu-backbone"),
        feature = "fitted",
        not(feature = "nnue")
    ))]
    {
        if let Some(s) = conversion(b) {
            return s;
        }
        crate::tuned::score(b)
    }
    #[cfg(all(
        not(feature = "gpu-backbone"),
        feature = "pretrained",
        not(any(feature = "fitted", feature = "nnue"))
    ))]
    {
        conversion(b).unwrap_or_else(|| crate::pretrained::Cache::default().score(b))
    }
    #[cfg(not(any(
        feature = "gpu-backbone",
        feature = "fitted",
        feature = "nnue",
        feature = "pretrained"
    )))]
    {
        evaluate_classical(b)
    }
}
pub fn evaluate_classical(b: &Board) -> i32 {
    if let Some(s) = conversion(b) {
        return s;
    }

    let occupied = b.occupied();
    let mut mg = 0;
    let mut eg = 0;
    let mut phase = 0;
    for side in [Color::White, Color::Black] {
        let sign = if side == b.side_to_move() { 1 } else { -1 };
        let own = b.colors(side);
        let pawns = b.colored_pieces(side, Piece::Pawn);
        let enemy_pawns = b.colored_pieces(!side, Piece::Pawn);
        let king = b.king(side);
        let ring = get_king_moves(b.king(!side));
        let (mut m, mut e) = (0, 0);
        let mut pressure = 0;
        if b.colored_pieces(side, Piece::Bishop).len() >= 2 {
            m += 29;
            e += 44;
        }
        for pc in Piece::ALL {
            for sq in b.colored_pieces(side, pc) {
                let f = sq.file() as i32;
                let r = sq.relative_to(side).rank() as i32;
                let center = 14 - (2 * f - 7).abs() - (2 * r - 7).abs();
                let file = BitBoard(0x0101010101010101u64 << f);
                phase += PHASE[pc as usize];
                m += MG[pc as usize];
                e += EG[pc as usize];
                let attacks = match pc {
                    Piece::Pawn => {
                        let left = if f > 0 { file.0 >> 1 } else { 0 };
                        let right = if f < 7 { file.0 << 1 } else { 0 };
                        let adjacent = BitBoard(left | right);
                        let actual = sq.rank() as u32;
                        let ahead = if side == Color::White {
                            u64::MAX.checked_shl((actual + 1) * 8).unwrap_or(0)
                        } else {
                            (1u64 << (8 * actual)) - 1
                        };
                        if ((adjacent | file) & enemy_pawns & BitBoard(ahead)).is_empty() {
                            m += 2 * r * r;
                            e += 4 * r * r;
                        }
                        if (pawns & adjacent).is_empty() {
                            m -= 12;
                            e -= 9;
                        }
                        if (pawns & file).len() > 1 {
                            m -= 10;
                            e -= 14;
                        }
                        if !(get_pawn_attacks(sq, !side) & pawns).is_empty() {
                            m += 7;
                            e += 9;
                        }
                        m += r * 2 + center;
                        e += 3 * r;
                        get_pawn_attacks(sq, side)
                    }
                    Piece::Knight => {
                        m += 4 * center - 8 * (r == 0) as i32;
                        e += 3 * center;
                        get_knight_moves(sq)
                    }
                    Piece::Bishop => {
                        m += 2 * center - 8 * (r == 0) as i32;
                        e += center;
                        get_bishop_moves(sq, occupied)
                    }
                    Piece::Rook => {
                        if (file & pawns).is_empty() {
                            m += if (file & enemy_pawns).is_empty() {
                                22
                            } else {
                                12
                            };
                        }
                        if r == 6 {
                            m += 16;
                            e += 20;
                        }
                        get_rook_moves(sq, occupied)
                    }
                    Piece::Queen => {
                        m -= 3 * (r > 2) as i32;
                        e += center;
                        get_bishop_moves(sq, occupied) | get_rook_moves(sq, occupied)
                    }
                    Piece::King => {
                        let shield = (get_king_moves(king) & pawns).len() as i32;
                        m += 10 * shield - 4 * center - 10 * r;
                        e += 5 * center;
                        BitBoard(0)
                    }
                };
                let mob = (attacks & !own).len() as i32;
                let weight = match pc {
                    Piece::Knight => 4,
                    Piece::Bishop => 4,
                    Piece::Rook => 2,
                    Piece::Queen => 1,
                    _ => 0,
                };
                m += weight * mob;
                e += (weight + 1) * mob;
                pressure += (attacks & ring).len() as i32
                    * match pc {
                        Piece::Queen => 4,
                        Piece::Rook => 3,
                        Piece::Bishop | Piece::Knight => 2,
                        _ => 1,
                    };
            }
        }
        m += pressure.min(24) * pressure.min(24) / 7;
        mg += sign * m;
        eg += sign * e;
    }
    let p = phase.min(24);
    (mg * p + eg * (24 - p)) / 24 + 9
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_king_conversion_prefers_edge_and_friendly_king_proximity() {
        let b = |f: &str| Board::from_fen(f, false).unwrap();
        let middle = b("8/8/8/4k3/8/8/R7/K7 w - - 0 1");
        let edge = b("7k/8/8/8/8/8/R7/K7 w - - 0 1");
        let close = b("7k/8/5K2/8/8/8/R7/8 w - - 0 1");
        assert!(conversion(&edge).unwrap() > conversion(&middle).unwrap());
        assert!(conversion(&close).unwrap() > conversion(&edge).unwrap());
        assert!(conversion(&Board::default()).is_none());
    }

    #[test]
    fn bare_king_guidance_never_scores_unwinnable_knight_material_as_mate() {
        let b = Board::from_fen("7k/8/8/8/8/8/1N6/1N5K w - - 0 1", false).unwrap();
        assert!(conversion(&b).is_none());
        let b = Board::from_fen("7k/8/8/8/8/8/R7/K7 w - - 0 1", false).unwrap();
        assert!(conversion(&b).unwrap().abs() < crate::search::MATE_RANGE);
    }
}
