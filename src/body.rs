//! Original compact king-bucketed incremental neural evaluation body.
//! Independent trainable embeddings for piece-square and pawn/knight
//! interaction maps. No sliding attack enumeration on the evaluation path.
//! Akimbo remains an attributed fixed anchor; all weights here are original.
use cozy_chess::{get_king_moves, Board, Color, Piece};
use std::sync::OnceLock;

pub const H: usize = 128;
pub const PER_COLOR: usize = 21;
pub const MAPS: usize = 2 * PER_COLOR;
pub const F: usize = MAPS * 64;
pub const BUCKETS: usize = 8;
pub const INPUT: usize = BUCKETS * F;
pub const QA: i32 = 64;
pub const QO: i32 = 256;
const FILE_A: u64 = 0x0101010101010101;
const FILE_H: u64 = FILE_A << 7;
const FILE_AB: u64 = FILE_A | (FILE_A << 1);
const FILE_GH: u64 = FILE_H | (FILE_H >> 1);
const NET: &[u8] = include_bytes!("body-model.bin");
type Row = [i16; H];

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
fn canonical(b: &Board, side: Color) -> (usize, usize, usize) {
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
fn normalized_map(m: usize, side: Color) -> usize {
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

struct Weights {
    rows: Box<[Row]>,
    bias: Row,
    output: [Row; 2],
    tempo: [i16; 2],
}
fn weights() -> &'static Weights {
    static W: OnceLock<Weights> = OnceLock::new();
    W.get_or_init(|| {
        assert_eq!(&NET[..8], b"MBODY001");
        assert_eq!(NET.len(), 8 + (INPUT * H + H + 2 * H + 2) * 2);
        let mut p = 8;
        let mut next = || {
            let v = i16::from_le_bytes([NET[p], NET[p + 1]]);
            p += 2;
            v
        };
        let rows = (0..INPUT)
            .map(|_| std::array::from_fn(|_| next()))
            .collect::<Vec<Row>>()
            .into_boxed_slice();
        let bias = std::array::from_fn(|_| next());
        let output = std::array::from_fn(|_| std::array::from_fn(|_| next()));
        let tempo = std::array::from_fn(|_| next());
        assert_eq!(p, NET.len());
        assert!(rows.iter().flatten().all(|x| x.abs() <= 64));
        assert!(bias.iter().all(|x| x.abs() <= 128));
        assert!(output.iter().flatten().all(|x| x.abs() <= 512));
        assert!(tempo.iter().all(|x| x.abs() <= 512));
        Weights {
            rows,
            bias,
            output,
            tempo,
        }
    })
}
struct Cell {
    prev: [u64; MAPS],
    acc: Row,
}
pub struct Cache {
    cells: Box<[Cell]>,
}
impl Default for Cache {
    fn default() -> Self {
        let bias = weights().bias;
        Self {
            cells: (0..4 * BUCKETS)
                .map(|_| Cell {
                    prev: [0; MAPS],
                    acc: bias,
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        }
    }
}
#[inline]
fn add(acc: &mut Row, row: &Row) {
    for (a, &r) in acc.iter_mut().zip(row) {
        *a = a.wrapping_add(r);
    }
}
#[inline]
fn sub(acc: &mut Row, row: &Row) {
    for (a, &r) in acc.iter_mut().zip(row) {
        *a = a.wrapping_sub(r);
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn refresh_direct_avx2(
    c: &mut Cell,
    rows: &[Row],
    m: &[u64; MAPS],
    base: usize,
    flip: usize,
    side: Color,
) {
    use std::arch::x86_64::*;
    for (i, &new) in m.iter().enumerate() {
        let old = std::mem::replace(&mut c.prev[i], new);
        if old == new {
            continue;
        }
        let start = base + normalized_map(i, side) * 64;
        let mut gone = old & !new;
        while gone != 0 {
            let sq = gone.trailing_zeros() as usize;
            gone &= gone - 1;
            let row = &rows[start + (sq ^ flip)];
            for j in (0..H).step_by(16) {
                let x = _mm256_loadu_si256(c.acc.as_ptr().add(j).cast());
                let y = _mm256_loadu_si256(row.as_ptr().add(j).cast());
                _mm256_storeu_si256(c.acc.as_mut_ptr().add(j).cast(), _mm256_sub_epi16(x, y));
            }
        }
        let mut plus = new & !old;
        while plus != 0 {
            let sq = plus.trailing_zeros() as usize;
            plus &= plus - 1;
            let row = &rows[start + (sq ^ flip)];
            for j in (0..H).step_by(16) {
                let x = _mm256_loadu_si256(c.acc.as_ptr().add(j).cast());
                let y = _mm256_loadu_si256(row.as_ptr().add(j).cast());
                _mm256_storeu_si256(c.acc.as_mut_ptr().add(j).cast(), _mm256_add_epi16(x, y));
            }
        }
    }
}
impl Cache {
    fn refresh(&mut self, b: &Board, m: &[u64; MAPS], side: Color) -> usize {
        let (wing, bucket, flip) = canonical(b, side);
        let index = side as usize * 2 * BUCKETS + wing * BUCKETS + bucket;
        let w = weights();
        let c = &mut self.cells[index];
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: run-time feature check; all indexed rows are in the
            // checked feature domain and fixed-width arrays are 128 lanes.
            unsafe {
                refresh_direct_avx2(c, &w.rows, m, bucket * F, flip, side);
            }
            return index;
        }
        for (i, &new) in m.iter().enumerate() {
            let old = std::mem::replace(&mut c.prev[i], new);
            if old == new {
                continue;
            }
            let start = bucket * F + normalized_map(i, side) * 64;
            let mut gone = old & !new;
            while gone != 0 {
                let s = gone.trailing_zeros() as usize;
                gone &= gone - 1;
                sub(&mut c.acc, &w.rows[start + (s ^ flip)]);
            }
            let mut plus = new & !old;
            while plus != 0 {
                let s = plus.trailing_zeros() as usize;
                plus &= plus - 1;
                add(&mut c.acc, &w.rows[start + (s ^ flip)]);
            }
        }
        index
    }
    pub fn correction(&mut self, b: &Board, base: i32) -> i32 {
        if base.abs() >= 1200 {
            return 0;
        }
        let m = maps(b);
        let side = b.side_to_move();
        let own = self.refresh(b, &m, side);
        let other = self.refresh(b, &m, !side);
        correction(&self.cells[own].acc, &self.cells[other].acc, phase(b), base)
    }
}
#[inline]
fn heads_scalar(own: &Row, other: &Row, output: &[Row; 2]) -> [i32; 2] {
    let mut sum = [0i32; 2];
    for i in 0..H {
        let a = i32::from(own[i].clamp(0, QA as i16));
        let b = i32::from(other[i].clamp(0, QA as i16));
        let d = a * a - b * b;
        sum[0] += d * i32::from(output[0][i]);
        sum[1] += d * i32::from(output[1][i]);
    }
    sum
}
#[inline]
fn heads(own: &Row, other: &Row, output: &[Row; 2]) -> [i32; 2] {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 detected. 128 i16 lanes; squared clipped values fit
        // i16 (QA=64), differences fit, and every full dot fits i32.
        return unsafe { heads_avx2(own, other, output) };
    }
    heads_scalar(own, other, output)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn heads_avx2(own: &Row, other: &Row, output: &[Row; 2]) -> [i32; 2] {
    use std::arch::x86_64::*;
    let z = _mm256_setzero_si256();
    let max = _mm256_set1_epi16(QA as i16);
    let mut sum = [z; 2];
    for i in (0..H).step_by(16) {
        let a = _mm256_max_epi16(
            z,
            _mm256_min_epi16(max, _mm256_loadu_si256(own.as_ptr().add(i).cast())),
        );
        let b = _mm256_max_epi16(
            z,
            _mm256_min_epi16(max, _mm256_loadu_si256(other.as_ptr().add(i).cast())),
        );
        let diff = _mm256_sub_epi16(_mm256_mullo_epi16(a, a), _mm256_mullo_epi16(b, b));
        for (k, s) in sum.iter_mut().enumerate() {
            let o = _mm256_loadu_si256(output[k].as_ptr().add(i).cast());
            *s = _mm256_add_epi32(*s, _mm256_madd_epi16(diff, o));
        }
    }
    sum.map(|v| {
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), v);
        lanes.iter().sum()
    })
}
fn correction(own: &Row, other: &Row, p: i32, base: i32) -> i32 {
    let w = weights();
    let mut sum = heads(own, other, &w.output);
    for (i, s) in sum.iter_mut().enumerate() {
        *s += QA * QA * i32::from(w.tempo[i]);
    }
    let raw = ((i64::from(sum[0]) * i64::from(p) + i64::from(sum[1]) * i64::from(24 - p)) * 400
        / i64::from(24 * QA * QA * QO)) as i32;
    raw.clamp(-180, 180) * (1200 - base.abs()).max(0) / 1200
}
/// Independent cache-free reconstruction, used only for parity diagnostics.
pub fn full_correction(b: &Board, base: i32) -> i32 {
    if base.abs() >= 1200 {
        return 0;
    }
    let m = maps(b);
    let w = weights();
    let side = b.side_to_move();
    let a = std::array::from_fn::<_, 2, _>(|n| {
        let mut v = w.bias;
        for i in ids(b, &m, if n == 0 { side } else { !side }) {
            add(&mut v, &w.rows[i as usize]);
        }
        v
    });
    correction(&a[0], &a[1], phase(b), base)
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
    #[test]
    fn vectorized_head_matches_scalar() {
        for k in [1, 7, 29, 63, 127, 511] {
            let a = std::array::from_fn(|i| ((i * k) % 155) as i16 - 45);
            let b = std::array::from_fn(|i| ((i * (k + 3)) % 257) as i16 - 100);
            let o = std::array::from_fn(|p| {
                std::array::from_fn(|i| ((i * (k + p + 1)) % 1025) as i16 - 512)
            });
            assert_eq!(heads(&a, &b, &o), heads_scalar(&a, &b, &o));
        }
    }
    #[test]
    fn cache_delta_matches_refresh_across_legal_games() {
        let mut b = Board::default();
        let mut cache = Cache::default();
        let mut rng = 734891u64;
        for i in 0..2000 {
            let base = (i * 117 % 2200) - 1100;
            assert_eq!(cache.correction(&b, base), full_correction(&b, base));
            let mut moves = Vec::new();
            b.generate_moves(|m| {
                moves.extend(m);
                false
            });
            if moves.is_empty() || i % 77 == 76 {
                b = Board::default();
                continue;
            }
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            b.play(moves[((rng >> 32) as usize) % moves.len()]);
        }
    }
}
