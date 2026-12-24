//! King-bucketed, incrementally refreshed evaluation for the MIT-licensed
//! Akimbo v1.0.0 network by Jamie Whiting. Meepo implements its own feature
//! cache and search. See third_party/akimbo for the model's provenance.
use cozy_chess::{Board, Color, Piece};
use std::sync::OnceLock;

const WIDTH: usize = 1024;
const INPUT: usize = 4 * 768;
const BYTES: &[u8; 6_297_664] = include_bytes!("../third_party/akimbo/akimbo-v1.0.0.bin");
type Row = [i16; WIDTH];

struct Weights {
    rows: Box<[Row]>,
    offset: i16,
    #[cfg(feature = "ranking-q4")]
    wide: Box<[[Row; 2]; 3]>,
    #[cfg(feature = "ranking-q4")]
    center: [[i64; 2]; 3],
}

fn weights() -> &'static Weights {
    static NET: OnceLock<Weights> = OnceLock::new();
    NET.get_or_init(|| {
        // LE decode is portable and keeps even deliberately unaligned resource
        // bytes out of unsafe casts; decoding is performed once, outside search.
        let end = (INPUT + 3) * WIDTH * 2;
        let rows = BYTES[..end]
            .chunks_exact(WIDTH * 2)
            .map(|bytes| {
                std::array::from_fn(|i| i16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]))
            })
            .collect::<Vec<Row>>()
            .into_boxed_slice();
        #[cfg(all(feature = "teacher-head", not(feature = "ranking-q4")))]
        let rows = {
            let mut rows = rows;
            #[cfg(not(any(feature = "teacher-head-uncapped", feature = "ranking-head")))]
            let d = include_bytes!("teacher-head.bin");
            #[cfg(all(feature = "teacher-head-uncapped", not(feature = "ranking-head")))]
            let d = include_bytes!("teacher-head-uncapped.bin");
            #[cfg(feature = "ranking-head")]
            let d = include_bytes!("ranking-head.bin");
            assert_eq!(&d[..8], b"MHEAD001");
            assert_eq!(d.len(), 8 + WIDTH * 2);
            for i in 0..WIDTH * 2 {
                rows[INPUT + 1 + i / WIDTH][i % WIDTH] += (d[8 + i] as i8) as i16;
            }
            rows
        };
        assert!(
            rows[INPUT + 1..]
                .iter()
                .flatten()
                .all(|&v| (-128..=128).contains(&v)),
            "output weights exceed SIMD range"
        );
        #[cfg(feature = "ranking-q4")]
        let wide = {
            #[cfg(feature = "scale-ranking-phase")]
            let delta: &[u8] = include_bytes!("scale-ranking-phase.bin");
            #[cfg(all(feature = "scale-ranking-global", not(feature = "scale-ranking-phase")))]
            let delta: &[u8] = include_bytes!("scale-ranking-global.bin");
            #[cfg(not(any(feature = "scale-ranking-global", feature = "scale-ranking-phase")))]
            let delta: &[u8] = include_bytes!("ranking-q4.bin");
            let phase_model = cfg!(feature = "scale-ranking-phase");
            assert_eq!(
                &delta[..8],
                if phase_model {
                    b"MHSCALE1"
                } else {
                    b"MHQ40001"
                }
            );
            assert_eq!(
                delta.len(),
                8 + if phase_model { 6 * WIDTH } else { 2 * WIDTH }
            );
            Box::new(std::array::from_fn(|phase| {
                std::array::from_fn(|k| {
                    std::array::from_fn(|i| {
                        let group = if phase_model { phase } else { 0 };
                        4 * rows[INPUT + 1 + k][i]
                            + i16::from(delta[8 + (2 * group + k) * WIDTH + i] as i8)
                    })
                })
            }))
        };
        #[cfg(feature = "ranking-q4")]
        let center = std::array::from_fn(|phase| {
            std::array::from_fn(|k| wide[phase][k].iter().map(|&w| i64::from(w) * 32768).sum())
        });
        Weights {
            #[cfg(feature = "ranking-q4")]
            wide,
            #[cfg(feature = "ranking-q4")]
            center,
            rows,
            offset: i16::from_le_bytes([BYTES[end], BYTES[end + 1]]),
        }
    })
}

struct Cell {
    prev: [u64; 12],
    acc: Row,
}

pub struct Cache {
    // One accumulator per side, mirror orientation and king bucket; avoids
    // copying a large accumulator for every explored move or null move.
    cells: Box<[Cell]>,
    #[cfg(feature = "body-nnue")]
    body: crate::body::Cache,
}

impl Default for Cache {
    fn default() -> Self {
        let bias = &weights().rows[INPUT];
        Self {
            #[cfg(feature = "body-nnue")]
            body: crate::body::Cache::default(),
            cells: (0..16)
                .map(|_| Cell {
                    prev: [0; 12],
                    acc: *bias,
                })
                .collect(),
        }
    }
}

impl Cache {
    pub fn score(&mut self, b: &Board) -> i32 {
        let base = self.base_score(b);
        #[cfg(feature = "body-nnue")]
        {
            (base + self.body.correction(b, base)).clamp(-29000, 29000)
        }
        #[cfg(all(
            not(feature = "body-nnue"),
            feature = "threat-residual",
            not(feature = "teacher-head")
        ))]
        {
            crate::threat::corrected(b, base)
        }
        #[cfg(all(
            not(feature = "body-nnue"),
            any(not(feature = "threat-residual"), feature = "teacher-head")
        ))]
        {
            base
        }
    }
    /// Reproducible developer-only export of frozen, quantized hidden activations.
    /// No extra operations in the ordinary score/search path.
    #[cfg(feature = "head-export")]
    pub fn export_head(&mut self, b: &Board) -> (i32, i32, i16, u16, [u8; WIDTH * 2]) {
        let base = self.base_score(b);
        let w = weights();
        let mut x = [0u8; WIDTH * 2];
        let mut sum = 0i32;
        for side in Color::ALL {
            let king = b.king(side) as usize ^ (56 * side as usize);
            let wing = usize::from(king % 8 >= 4);
            let file = (king % 8) ^ (wing * 7);
            let bucket = match king / 8 {
                0 => usize::from(file >= 2),
                1 => 2,
                _ => 3,
            };
            let c = &self.cells[8 * side as usize + wing * 4 + bucket];
            let half = usize::from(side != b.side_to_move());
            sum = sum.wrapping_add(dot(&c.acc, &w.rows[INPUT + 1 + half]));
            for (i, &v) in c.acc.iter().enumerate() {
                x[half * WIDTH + i] = v.clamp(0, 255) as u8;
            }
        }
        let mat = 450 * (b.pieces(Piece::Knight) | b.pieces(Piece::Bishop)).len()
            + 650 * b.pieces(Piece::Rook).len()
            + 1250 * b.pieces(Piece::Queen).len();
        (base, sum, w.offset, (700 + mat / 32) as u16, x)
    }
    pub fn base_score(&mut self, b: &Board) -> i32 {
        let w = weights();
        let mat = 450 * (b.pieces(Piece::Knight) | b.pieces(Piece::Bishop)).len()
            + 650 * b.pieces(Piece::Rook).len()
            + 1250 * b.pieces(Piece::Queen).len();
        #[cfg(feature = "ranking-q4")]
        let phase = if cfg!(feature = "scale-ranking-phase") {
            let scaled = 700 + mat / 32;
            usize::from(scaled >= 811) + usize::from(scaled >= 901)
        } else {
            0
        };
        #[cfg(not(feature = "ranking-q4"))]
        let mut halves = [0; 2];
        #[cfg(feature = "ranking-q4")]
        let mut wide_sum = 0i64;
        for side in Color::ALL {
            let king = b.king(side) as usize ^ (56 * side as usize);
            let wing = usize::from(king % 8 >= 4);
            let file = (king % 8) ^ (wing * 7);
            let bucket = match king / 8 {
                0 => usize::from(file >= 2),
                1 => 2,
                _ => 3,
            };
            let cell = &mut self.cells[8 * side as usize + wing * 4 + bucket];
            let flip = (wing * 7) ^ (side as usize * 56);
            for col in Color::ALL {
                for pc in Piece::ALL {
                    let slot = col as usize * 6 + pc as usize;
                    let new = b.colored_pieces(col, pc).0;
                    let old = std::mem::replace(&mut cell.prev[slot], new);
                    let base = bucket * 768 + usize::from(side != col) * 384 + pc as usize * 64;
                    let mut gone = old & !new;
                    while gone != 0 {
                        let row = &w.rows[base + (gone.trailing_zeros() as usize ^ flip)];
                        gone &= gone - 1;
                        for (a, &v) in cell.acc.iter_mut().zip(row) {
                            *a = a.wrapping_sub(v);
                        }
                    }
                    let mut added = new & !old;
                    while added != 0 {
                        let row = &w.rows[base + (added.trailing_zeros() as usize ^ flip)];
                        added &= added - 1;
                        for (a, &v) in cell.acc.iter_mut().zip(row) {
                            *a = a.wrapping_add(v);
                        }
                    }
                }
            }
            let k = usize::from(side != b.side_to_move());
            #[cfg(not(feature = "ranking-q4"))]
            {
                halves[side as usize] = dot(&cell.acc, &w.rows[INPUT + 1 + k]);
            }
            #[cfg(feature = "ranking-q4")]
            {
                wide_sum += wide_dot(&cell.acc, &w.wide[phase][k], w.center[phase][k]);
            }
        }
        #[cfg(not(feature = "ranking-q4"))]
        let sum = i64::from(halves[0].wrapping_add(halves[1]));
        #[cfg(feature = "ranking-q4")]
        let sum = i64::from((wide_sum / 4) as i32);
        let raw = ((sum / 255 + i64::from(w.offset)) * 400) / (255 * 64);
        ((raw * i64::from(700 + mat / 32) / 1024) as i32).clamp(-29000, 29000)
    }
}

#[cfg(feature = "ranking-q4")]
fn wide_scalar(acc: &Row, w: &Row) -> i64 {
    acc.iter()
        .zip(w)
        .map(|(&a, &b)| {
            let x = i64::from(a.clamp(0, 255));
            x * x * i64::from(b)
        })
        .sum()
}
#[cfg(feature = "ranking-q4")]
fn wide_dot(acc: &Row, w: &Row, center: i64) -> i64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is detected, WIDTH is 1024; original |weight|<=128
        // plus at most 127 quarter-units bounds every 512-feature partial.
        return unsafe { wide_avx2(acc, w, center) };
    }
    let _ = center;
    wide_scalar(acc, w)
}
#[cfg(all(feature = "ranking-q4", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn wide_avx2(acc: &Row, w: &Row, center: i64) -> i64 {
    use std::arch::x86_64::*;
    let mut total = center;
    for start in [0, 512] {
        let mut sum = _mm256_setzero_si256();
        for i in (start..start + 512).step_by(16) {
            let v = _mm256_loadu_si256(acc.as_ptr().add(i).cast());
            let v = _mm256_max_epi16(
                _mm256_setzero_si256(),
                _mm256_min_epi16(v, _mm256_set1_epi16(255)),
            );
            let x = _mm256_xor_si256(_mm256_mullo_epi16(v, v), _mm256_set1_epi16(i16::MIN));
            let r = _mm256_loadu_si256(w.as_ptr().add(i).cast());
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(x, r));
        }
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum);
        total += lanes.into_iter().map(i64::from).sum::<i64>();
    }
    total
}
#[cfg(all(test, feature = "ranking-q4"))]
#[test]
fn quarter_kernel_agrees_with_wide_oracle() {
    for b in [0, 1, 4, 8, 31, 255, 377] {
        let a = std::array::from_fn(|i| ((i * b) % 700) as i16 - 150);
        let w = std::array::from_fn(|i| if i % 7 == 0 { -636 } else { 633 });
        let center = w.iter().map(|&x| i64::from(x) * 32768).sum();
        assert_eq!(wide_dot(&a, &w, center), wide_scalar(&a, &w));
    }
}

#[cfg(any(not(feature = "ranking-q4"), test, feature = "head-export"))]
#[inline]
fn scalar_dot(acc: &Row, out: &Row) -> i32 {
    acc.iter()
        .zip(out)
        .map(|(&x, &w)| {
            let x = i32::from(x.clamp(0, 255));
            (x * x).wrapping_mul(i32::from(w))
        })
        .fold(0, i32::wrapping_add)
}

#[cfg(any(not(feature = "ranking-q4"), test, feature = "head-export"))]
#[inline]
fn dot(acc: &Row, out: &Row) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: detected on this host; the function reads exactly WIDTH lanes.
        return unsafe { avx2_dot(acc, out) };
    }
    scalar_dot(acc, out)
}

#[cfg(all(
    target_arch = "x86_64",
    any(not(feature = "ranking-q4"), test, feature = "head-export")
))]
#[target_feature(enable = "avx2")]
unsafe fn avx2_dot(acc: &Row, out: &Row) -> i32 {
    use std::arch::x86_64::*;
    let mut sum = _mm256_setzero_si256();
    for i in (0..WIDTH).step_by(16) {
        let x = _mm256_loadu_si256(acc.as_ptr().add(i).cast());
        let w = _mm256_loadu_si256(out.as_ptr().add(i).cast());
        let x = _mm256_max_epi16(
            _mm256_setzero_si256(),
            _mm256_min_epi16(x, _mm256_set1_epi16(255)),
        );
        // Checked model invariant: maximum absolute output weight is 126.
        // x*w therefore fits an i16, and madd sums adjacent i32 products.
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(x, _mm256_mullo_epi16(x, w)));
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum);
    lanes.into_iter().fold(0, i32::wrapping_add)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn output_kernel_matches_scalar_and_weights_fit() {
        for output in &weights().rows[INPUT + 1..] {
            assert!(output.iter().all(|&w| (-128..=128).contains(&w)));
            for scale in [0, 3, 13, 127, 479] {
                let a = std::array::from_fn(|i| ((i * scale) % 1024) as i16 - 300);
                assert_eq!(dot(&a, output), scalar_dot(&a, output));
            }
        }
    }
    #[test]
    fn cache_across_moves_and_unrelated_positions_matches_fresh() {
        let mut c = Cache::default();
        let mut b = Board::default();
        for i in 0..192 {
            assert_eq!(c.score(&b), Cache::default().score(&b));
            let m = crate::game::legal_moves(&b);
            if m.is_empty() || i % 48 == 47 {
                b = Board::default()
            } else {
                b.play_unchecked(m[(i * 71 + 31) % m.len()]);
            }
        }
    }
}
