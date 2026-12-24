//! Original, opt-in interaction residual for the frozen Akimbo evaluator.
//! Counts are relative to side-to-move. Pseudo-attacks are deliberately
//! geometric; pins and recapture legality belong to search, not the encoder.
use cozy_chess::{
    get_bishop_moves, get_king_moves, get_knight_moves, get_rook_moves, Board, Color, Piece,
};
pub const SIDE: usize = 96;
pub const N: usize = SIDE * 2;
pub const H: usize = 24;
#[cfg(not(feature = "threat-conditioned"))]
const NET: &[u8] = include_bytes!("threat-model.bin");
#[cfg(feature = "threat-conditioned")]
const NET: &[u8] = include_bytes!("threat-conditioned.bin");
const FILE_A: u64 = 0x0101010101010101;
const FILE_H: u64 = FILE_A << 7;
fn pawn_attack(p: u64, c: Color) -> u64 {
    if c == Color::White {
        (p & !FILE_A) << 7 | (p & !FILE_H) << 9
    } else {
        (p & !FILE_A) >> 9 | (p & !FILE_H) >> 7
    }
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
fn n(x: u64) -> i16 {
    x.count_ones() as i16
}
pub fn features(b: &Board, base: i32) -> [i16; N] {
    let mut a = [[0u64; 6]; 2];
    let mut union = [0u64; 2];
    let mut twice = [0u64; 2];
    let mut pcs = [[0u64; 6]; 2];
    let mut f = [0; N];
    let occ = b.occupied();
    for color in Color::ALL {
        let c = color as usize;
        for piece in Piece::ALL {
            let p = piece as usize;
            let bb = b.colored_pieces(color, piece);
            pcs[c][p] = bb.0;
            if piece == Piece::Pawn {
                let p1 = if color == Color::White {
                    (bb.0 & !FILE_A) << 7
                } else {
                    (bb.0 & !FILE_A) >> 9
                };
                let p2 = if color == Color::White {
                    (bb.0 & !FILE_H) << 9
                } else {
                    (bb.0 & !FILE_H) >> 7
                };
                a[c][p] = p1 | p2;
                twice[c] |= p1 & p2;
                union[c] |= p1 | p2;
            } else {
                for s in bb {
                    let m = match piece {
                        Piece::Knight => get_knight_moves(s),
                        Piece::Bishop => get_bishop_moves(s, occ),
                        Piece::Rook => get_rook_moves(s, occ),
                        Piece::Queen => get_bishop_moves(s, occ) | get_rook_moves(s, occ),
                        Piece::King => get_king_moves(s),
                        _ => unreachable!(),
                    }
                    .0;
                    twice[c] |= union[c] & m;
                    union[c] |= m;
                    a[c][p] |= m;
                }
            }
        }
    }
    for color in Color::ALL {
        let c = color as usize;
        let e = (!color) as usize;
        let t = usize::from(color != b.side_to_move()) * SIDE;
        let s = &mut f[t..t + SIDE];
        for p in 0..6 {
            for v in 0..6 {
                s[6 * p + v] = n(a[c][p] & pcs[e][v]);
            }
            s[36 + p] = n(union[e] & pcs[c][p] & !union[c]);
            s[42 + p] = n(twice[e] & pcs[c][p] & !twice[c]);
            s[48 + p] = n(a[c][p] & !b.colors(color).0 & !a[e][0]);
            s[54 + p] = n(a[c][p] & get_king_moves(b.king(!color)).0);
            s[60 + p] = n(pcs[c][p]);
        }
        let own = pcs[c][0];
        let enemy = pcs[e][0];
        let neighbors = ((own & !FILE_A) >> 1) | ((own & !FILE_H) << 1);
        let enemy_span = spread(front(enemy, !color), !color);
        let passed =
            own & !(enemy_span | ((enemy_span & !FILE_A) >> 1) | ((enemy_span & !FILE_H) << 1));
        let files = spread(own, Color::White) | spread(own, Color::Black);
        let nearfiles = ((files & !FILE_A) >> 1) | ((files & !FILE_H) << 1);
        s[66] = n(own & !nearfiles);
        s[67] = n(own & spread(front(own, color), color));
        s[68] = n(own & neighbors);
        s[69] = n(own & a[c][0]);
        s[70] = n(passed);
        s[71] = n(passed & a[c][0]);
        s[72] = n(front(own, color) & occ.0);
        s[73] = n(front(passed, color) & union[e]);
        let adv = if color == Color::White {
            passed
        } else {
            passed.swap_bytes()
        };
        for r in 1..7 {
            s[73 + r] = n(adv & (0xffu64 << (r * 8)))
        }
        let ring = get_king_moves(b.king(color)).0;
        s[80] = n(ring & own);
        s[81] = n(ring & union[e]);
        s[82] = n(ring & twice[e]);
        s[83] = n(ring & !union[e] & !b.colors(color).0);
        s[84] = n(pcs[c][3] & !files);
        s[85] = n(pcs[c][1]
            & a[c][0]
            & !(enemy_span | ((enemy_span & !FILE_A) >> 1) | ((enemy_span & !FILE_H) << 1)));
        s[86] = n(union[c] & !union[e] & 0x00003c3c3c3c0000);
        s[87] = n(twice[c] & !twice[e] & 0x00003c3c3c3c0000);
        s[88] = n(union[c] & pcs[e][4] & !a[e][0]);
        s[89] = n(pcs[c][1] | pcs[c][2]);
        s[90] = n(own & pawn_attack(enemy, !color));
        s[91] = n(pcs[c][2]).min(2) / 2;
        s[92] = n(b.colors(color).0);
        s[93] = n(pcs[c][3] | pcs[c][4]);
        s[94] = i16::try_from((if t == 0 { base } else { -base }).clamp(-1200, 1200) / 40).unwrap();
        s[95] = n(occ.0) / 2;
    }
    f
}
struct Model {
    w: [[i16; N]; H],
    b: [i32; H],
    o: [i16; H],
    bias: i32,
    gain: i16,
}
fn model() -> &'static Model {
    static M: std::sync::OnceLock<Model> = std::sync::OnceLock::new();
    M.get_or_init(|| {
        assert_eq!(&NET[..8], b"MTHR0001");
        let mut p = 8;
        let mut next = || {
            let v = i16::from_le_bytes([NET[p], NET[p + 1]]);
            p += 2;
            v
        };
        let w = std::array::from_fn(|_| std::array::from_fn(|_| next()));
        let b = std::array::from_fn(|_| i32::from(next()));
        let o = std::array::from_fn(|_| next());
        let bias = i32::from(next());
        let gain = next();
        assert_eq!(p, NET.len());
        Model {
            w,
            b,
            o,
            bias,
            gain,
        }
    })
}
#[inline]
fn linear(w: &[i16; N], f: &[i16; N]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is detected and N is divisible by 16.
        return unsafe { simd_linear(w, f) };
    }
    w.iter()
        .zip(f)
        .map(|(&a, &x)| i32::from(a) * i32::from(x))
        .sum()
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn simd_linear(w: &[i16; N], f: &[i16; N]) -> i32 {
    use std::arch::x86_64::*;
    let mut sum = _mm256_setzero_si256();
    for i in (0..N).step_by(16) {
        let a = _mm256_loadu_si256(w.as_ptr().add(i).cast());
        let x = _mm256_loadu_si256(f.as_ptr().add(i).cast());
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(a, x));
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum);
    lanes.iter().sum()
}
pub fn delta(f: &[i16; N]) -> i32 {
    let m = model();
    let mut out = 0i64;
    for h in 0..H {
        let acc = m.b[h] + linear(&m.w[h], f);
        out += i64::from(acc.clamp(0, 8192)) * i64::from(m.o[h]);
    }
    let cp = (out / 8192 + i64::from(m.bias)).clamp(-240, 240);
    (cp * i64::from(m.gain) / 256) as i32
}
pub fn corrected(b: &Board, base: i32) -> i32 {
    (base + delta(&features(b, base))).clamp(-29000, 29000)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn simd_matches_reference() {
        let f = std::array::from_fn(|i| (i % 67) as i16 - 30);
        let w = std::array::from_fn(|i| (i % 99) as i16 - 44);
        let expected: i32 = w
            .iter()
            .zip(f)
            .map(|(&a, b)| i32::from(a) * i32::from(b))
            .sum();
        assert_eq!(linear(&w, &f), expected);
    }
    #[test]
    fn relations_and_flipped_color() {
        let w: Board = "4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1".parse().unwrap();
        let b: Board = "4k3/8/8/4p3/3Q4/8/8/4K3 b - - 0 1".parse().unwrap();
        let fw = features(&w, 82);
        let fb = features(&b, 82);
        assert_eq!(fw, fb);
        assert_eq!(fw[4], 1);
        assert_eq!(fw[SIDE + 36 + 4], 1);
    }
}
