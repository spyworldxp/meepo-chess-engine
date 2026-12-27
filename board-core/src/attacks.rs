//! a1 = bit 0, h8 = bit 63. Sliding attacks include the first occupied
//! square in each direction. Leaper and pawn attacks ignore occupancy.
use std::sync::OnceLock;

include!("generated_magics.rs");

const ROOK_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (-1, 1), (1, -1), (-1, -1)];
const KNIGHT_DIRS: [(i8, i8); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];
const KING_DIRS: [(i8, i8); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];

const fn on_board(x: i8, y: i8) -> bool {
    x >= 0 && x < 8 && y >= 0 && y < 8
}

const fn bit(x: i8, y: i8) -> u64 {
    1 << (y * 8 + x)
}

const fn leaps(directions: &[(i8, i8)]) -> [u64; 64] {
    let mut out = [0; 64];
    let mut sq = 0;
    while sq < 64 {
        let (x, y) = ((sq % 8) as i8, (sq / 8) as i8);
        let mut d = 0;
        while d < directions.len() {
            let (dx, dy) = directions[d];
            if on_board(x + dx, y + dy) {
                out[sq] |= bit(x + dx, y + dy);
            }
            d += 1;
        }
        sq += 1;
    }
    out
}

static KNIGHT: [u64; 64] = leaps(&KNIGHT_DIRS);
static KING: [u64; 64] = leaps(&KING_DIRS);
static PAWN: [[u64; 64]; 2] = [leaps(&[(1, 1), (-1, 1)]), leaps(&[(1, -1), (-1, -1)])];

#[inline]
pub fn knight(sq: u8) -> u64 {
    KNIGHT[sq as usize]
}

#[inline]
pub fn king(sq: u8) -> u64 {
    KING[sq as usize]
}

#[inline]
pub fn pawn(color: u8, sq: u8) -> u64 {
    PAWN[color as usize][sq as usize]
}

#[derive(Clone, Copy)]
struct Entry {
    mask: u64,
    magic: u64,
    start: u32,
    shift: u32,
}

impl Entry {
    #[inline(always)]
    fn index(&self, occ: u64) -> usize {
        self.start as usize + (((occ & self.mask).wrapping_mul(self.magic)) >> self.shift) as usize
    }
}

const fn masks(directions: &[(i8, i8)], magics: &[u64; 64]) -> [Entry; 64] {
    let mut out = [Entry {
        mask: 0,
        magic: 0,
        start: 0,
        shift: 0,
    }; 64];
    let mut sq = 0;
    let mut start = 0;
    while sq < 64 {
        let mut d = 0;
        let mut mask = 0u64;
        while d < directions.len() {
            let (dx, dy) = directions[d];
            let (mut x, mut y) = ((sq % 8) as i8 + dx, (sq / 8) as i8 + dy);
            // A blocker on the last square of a ray cannot affect the attack.
            while on_board(x, y) && on_board(x + dx, y + dy) {
                mask |= bit(x, y);
                x += dx;
                y += dy;
            }
            d += 1;
        }
        let n = mask.count_ones();
        out[sq] = Entry {
            mask,
            magic: magics[sq],
            start,
            shift: 64 - n,
        };
        start += 1 << n;
        sq += 1;
    }
    out
}

static ROOK_ENTRY: [Entry; 64] = masks(&ROOK_DIRS, &ROOK_MAGICS);
static BISHOP_ENTRY: [Entry; 64] = masks(&BISHOP_DIRS, &BISHOP_MAGICS);

fn build(entries: &[Entry; 64], directions: &[(i8, i8)]) -> Box<[u64]> {
    let last = entries[63];
    let mut out = vec![0; last.start as usize + (1usize << (64 - last.shift))].into_boxed_slice();
    for (sq, e) in entries.iter().enumerate() {
        let mut occ = 0u64;
        loop {
            let mut a = 0u64;
            for &(dx, dy) in directions {
                let (mut x, mut y) = ((sq % 8) as i8 + dx, (sq / 8) as i8 + dy);
                while on_board(x, y) {
                    let b = bit(x, y);
                    a |= b;
                    if occ & b != 0 {
                        break;
                    }
                    x += dx;
                    y += dy;
                }
            }
            let i = e.index(occ);
            debug_assert_eq!(out[i], 0, "unexpected magic collision");
            out[i] = a;
            occ = occ.wrapping_sub(e.mask) & e.mask;
            if occ == 0 {
                break;
            }
        }
    }
    out
}

struct SliderTables {
    rook: Box<[u64]>,
    bishop: Box<[u64]>,
}

#[inline]
fn tables() -> &'static SliderTables {
    static TABLES: OnceLock<SliderTables> = OnceLock::new();
    TABLES.get_or_init(|| SliderTables {
        rook: build(&ROOK_ENTRY, &ROOK_DIRS),
        bishop: build(&BISHOP_ENTRY, &BISHOP_DIRS),
    })
}

/// Prewarm both attack tables once. Calls after the first do not allocate.
pub fn init() {
    let _ = tables();
}

#[inline]
pub fn rook(sq: u8, occ: u64) -> u64 {
    tables().rook[ROOK_ENTRY[sq as usize].index(occ)]
}

#[inline]
pub fn bishop(sq: u8, occ: u64) -> u64 {
    tables().bishop[BISHOP_ENTRY[sq as usize].index(occ)]
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent oracle: decide reachability of each destination by constructing
    // its intervening segment, not by using table masks or the table builder.
    fn oracle_masks(from: usize, diagonal: bool) -> Vec<(u64, u64)> {
        let (x, y) = ((from % 8) as i8, (from / 8) as i8);
        let mut destinations = Vec::new();
        for to in 0..64 {
            let (dx, dy) = ((to % 8) as i8 - x, (to / 8) as i8 - y);
            if to == from
                || if diagonal {
                    dx.abs() != dy.abs()
                } else {
                    dx != 0 && dy != 0
                }
            {
                continue;
            }
            let mut between = 0;
            for d in 1..dx.abs().max(dy.abs()) {
                let f = x + dx.signum() * d;
                let r = y + dy.signum() * d;
                between |= 1u64 << (r * 8 + f);
            }
            destinations.push((1u64 << to, between));
        }
        destinations
    }

    fn exhaustive(diag: bool, attacks: fn(u8, u64) -> u64, entries: &[Entry; 64]) -> usize {
        let mut count = 0;
        for (sq, entry) in entries.iter().enumerate() {
            let destinations = oracle_masks(sq, diag);
            let mask = destinations.iter().fold(0, |m, &(_, b)| m | b);
            assert_eq!(entry.mask, mask);
            let mut blockers = 0u64;
            loop {
                let expected =
                    destinations.iter().fold(
                        0,
                        |a, &(dest, between)| {
                            if between & blockers == 0 {
                                a | dest
                            } else {
                                a
                            }
                        },
                    );
                assert_eq!(attacks(sq as u8, blockers), expected);
                // Also set *every* irrelevant blocker: edges, origin, off-ray bits.
                assert_eq!(attacks(sq as u8, blockers | !mask), expected);
                count += 1;
                blockers = blockers.wrapping_sub(mask) & mask;
                if blockers == 0 {
                    break;
                }
            }
        }
        count
    }

    #[test]
    fn every_relevant_slider_occupancy() {
        init();
        assert_eq!(exhaustive(false, rook, &ROOK_ENTRY), 102400);
        assert_eq!(exhaustive(true, bishop, &BISHOP_ENTRY), 5248);
    }

    #[test]
    fn all_leaper_pairs() {
        for a in 0u8..64 {
            for b in 0u8..64 {
                let dx = ((a % 8) as i8 - (b % 8) as i8).abs();
                let dy = (b / 8) as i8 - (a / 8) as i8;
                let dst = 1u64 << b;
                assert_eq!(knight(a) & dst != 0, dx * dy.abs() == 2);
                assert_eq!(king(a) & dst != 0, dx.max(dy.abs()) == 1);
                assert_eq!(pawn(0, a) & dst != 0, dx == 1 && dy == 1);
                assert_eq!(pawn(1, a) & dst != 0, dx == 1 && dy == -1);
            }
        }
    }
}
