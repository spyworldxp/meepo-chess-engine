//! Handcrafted, side-to-move evaluation in centipawns. All terms interpolate
//! between middlegame and ending; no network or external assets are required.
use cozy_chess::{
    get_bishop_moves, get_king_moves, get_knight_moves, get_pawn_attacks, get_rook_moves, BitBoard,
    Board, Color, Piece,
};

const MG: [i32; 6] = [100, 326, 344, 514, 990, 0];
const EG: [i32; 6] = [122, 310, 344, 540, 938, 0];
const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];
pub(crate) const ORDER_VALUE: [i32; 6] = [100, 320, 340, 515, 970, 20000];

pub fn evaluate(b: &Board) -> i32 {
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
