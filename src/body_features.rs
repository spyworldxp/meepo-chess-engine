//! Original v11 geometry shared by both independent backbone and body.
use cozy_chess::{get_king_moves, Board, Color, Piece};
pub const PER_COLOR: usize = 21;
pub const MAPS: usize = 2 * PER_COLOR;
pub const F: usize = MAPS * 64;
pub const BUCKETS: usize = 8;
pub const INPUT: usize = BUCKETS * F;
const FILE_A: u64 = 0x0101010101010101;
const FILE_H: u64 = FILE_A << 7;
const FILE_AB: u64 = FILE_A | (FILE_A << 1);
const FILE_GH: u64 = FILE_H | (FILE_H >> 1);
fn pawn_attacks(p: u64, c: Color) -> u64 {
    if c == Color::White {
        ((p & !FILE_A) << 7) | ((p & !FILE_H) << 9)
    } else {
        ((p & !FILE_A) >> 9) | ((p & !FILE_H) >> 7)
    }
}
fn knight_attacks(p: u64) -> u64 {
    ((p & !FILE_H) << 17)
        | ((p & !FILE_A) << 15)
        | ((p & !FILE_GH) << 10)
        | ((p & !FILE_AB) << 6)
        | ((p & !FILE_H) >> 15)
        | ((p & !FILE_A) >> 17)
        | ((p & !FILE_GH) >> 6)
        | ((p & !FILE_AB) >> 10)
}
fn front(p: u64, c: Color) -> u64 {
    if c == Color::White {
        p << 8
    } else {
        p >> 8
    }
}
fn spread(mut p: u64, c: Color) -> u64 {
    p |= front(p, c);
    if c == Color::White {
        p |= p << 16;
        p |= p << 32;
    } else {
        p |= p >> 16;
        p |= p >> 32;
    }
    p
}
fn neighbors(p: u64) -> u64 {
    ((p & !FILE_A) >> 1) | ((p & !FILE_H) << 1)
}
fn files(p: u64) -> u64 {
    spread(p, Color::White) | spread(p, Color::Black)
}

/// Absolute color order, six piece maps then 15 derived interaction maps.
/// These maps use position geometry only, not arbitrary search or teacher data.
pub fn maps(b: &Board) -> [u64; MAPS] {
    let mut z = [0; MAPS];
    let mut pawns = [0; 2];
    let mut knights = [0; 2];
    let mut pa = [0; 2];
    let mut na = [0; 2];
    let mut pf = [0; 2];
    for c in Color::ALL {
        let i = c as usize;
        let o = i * PER_COLOR;
        for p in Piece::ALL {
            z[o + p as usize] = b.colored_pieces(c, p).0;
        }
        pawns[i] = z[o];
        knights[i] = z[o + 1];
        pa[i] = pawn_attacks(pawns[i], c);
        na[i] = knight_attacks(knights[i]);
        pf[i] = files(pawns[i]);
    }
    for c in Color::ALL {
        let i = c as usize;
        let j = (!c) as usize;
        let o = i * PER_COLOR;
        let p = pawns[i];
        let minor = z[o + 1] | z[o + 2];
        let heavy = z[o + 3] | z[o + 4];
        let opponent_span = spread(front(pawns[j], !c), !c);
        let pass = p & !(opponent_span | neighbors(opponent_span));
        let ring = get_king_moves(b.king(c)).0;
        z[o + 6] = pass;
        z[o + 7] = p & !neighbors(pf[i]); // isolated
        z[o + 8] = p & (spread(p << 8, Color::White) | spread(p >> 8, Color::Black)); // doubled
        z[o + 9] = p & pa[i]; // pawn chain
        z[o + 10] = minor & pa[j]; // pawn pressure on minor
        z[o + 11] = heavy & pa[j]; // pawn pressure on heavy
        z[o + 12] = minor & na[j]; // knight pressure on minor
        z[o + 13] = heavy & na[j]; // knight pressure on heavy
        z[o + 14] = p & pa[j]; // contested pawns
        z[o + 15] = (minor | heavy) & pa[i]; // pawn defended pieces
        z[o + 16] = heavy & !(pf[i] | pf[j]); // open file
        z[o + 17] = heavy & !pf[i] & pf[j]; // semi-open file
        z[o + 18] = ring & pa[j]; // king ring pawn pressure
        z[o + 19] = ring & na[j]; // king ring knight pressure
        z[o + 20] = ring & p; // pawn shield
    }
    z
}
pub(crate) fn canonical(b: &Board, side: Color) -> (usize, usize, usize) {
    let rank_xor = 56 * side as usize;
    let king = b.king(side) as usize ^ rank_xor;
    let wing = usize::from(king % 8 >= 4);
    let flip = rank_xor ^ (wing * 7);
    let k = b.king(side) as usize ^ flip;
    let rank_group = match k / 8 {
        0 => 0,
        1 => 1,
        2 | 3 => 2,
        _ => 3,
    };
    let bucket = rank_group * 2 + usize::from(k % 8 >= 2);
    (wing, bucket, flip)
}
pub(crate) fn normalized_map(m: usize, side: Color) -> usize {
    ((m / PER_COLOR) ^ side as usize) * PER_COLOR + m % PER_COLOR
}
pub fn ids(b: &Board, m: &[u64; MAPS], side: Color) -> Vec<u16> {
    let (_, bucket, flip) = canonical(b, side);
    let mut out = Vec::with_capacity(100);
    for (i, &bits) in m.iter().enumerate() {
        let start = bucket * F + normalized_map(i, side) * 64;
        let mut bb = bits;
        while bb != 0 {
            let s = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            out.push((start + (s ^ flip)) as u16);
        }
    }
    out
}
pub fn phase(b: &Board) -> i32 {
    (b.pieces(Piece::Knight).len()
        + b.pieces(Piece::Bishop).len()
        + 2 * b.pieces(Piece::Rook).len()
        + 4 * b.pieces(Piece::Queen).len())
    .min(24) as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use cozy_chess::{get_knight_moves, Square};
    #[test]
    fn knight_bitboard_matches_reference() {
        for s in Square::ALL {
            assert_eq!(knight_attacks(1u64 << (s as usize)), get_knight_moves(s).0);
        }
    }
}
