//! King-bucketed, incrementally refreshed evaluation for the MIT-licensed
//! Akimbo v1.0.0 network by Jamie Whiting. Meepo implements its own feature
//! cache and search. See third_party/akimbo for the model's provenance.
use crate::hotpath::{count, Area, Event, Span};
use cozy_chess::{Board, Color, Piece};
use std::sync::OnceLock;

const WIDTH: usize = 1024;
const INPUT: usize = 4 * 768;
const BYTES: &[u8; 6_297_664] = include_bytes!("../third_party/akimbo/akimbo-v1.0.0.bin");
type Row = [i16; WIDTH];

struct Weights {
    rows: Box<[Row]>,
    offset: i16,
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
        assert!(
            rows[INPUT + 1..]
                .iter()
                .flatten()
                .all(|&v| (-128..=128).contains(&v)),
            "output weights exceed SIMD range"
        );
        Weights {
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
    #[cfg(all(feature = "avx2-row", target_arch = "x86_64"))]
    use_avx2: bool,
}

impl Default for Cache {
    fn default() -> Self {
        let bias = &weights().rows[INPUT];
        Self {
            #[cfg(all(feature = "avx2-row", target_arch = "x86_64"))]
            use_avx2: std::is_x86_feature_detected!("avx2"),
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
        let _scope = Span::new(Area::Neural);
        let w = weights();
        #[cfg(all(feature = "avx2-row", target_arch = "x86_64"))]
        let fast = self.use_avx2;
        #[cfg(not(all(feature = "avx2-row", target_arch = "x86_64")))]
        let fast = false;
        let mut halves = [0; 2];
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
            {
                let _delta = Span::new(Area::DeltaRefresh);
                let mut rows = 0;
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
                            rows += 1;
                            apply_row::<true>(&mut cell.acc, row, fast);
                        }
                        let mut added = new & !old;
                        while added != 0 {
                            let row = &w.rows[base + (added.trailing_zeros() as usize ^ flip)];
                            added &= added - 1;
                            rows += 1;
                            apply_row::<false>(&mut cell.acc, row, fast);
                        }
                    }
                }
                count(Event::DeltaRows, rows);
            }
            let out = &w.rows[INPUT + 1 + usize::from(side != b.side_to_move())];
            {
                let _dot = Span::new(Area::OutputDot);
                halves[side as usize] = dot(&cell.acc, out);
            }
        }
        let sum = i64::from(halves[0].wrapping_add(halves[1]));
        let raw = ((sum / 255 + i64::from(w.offset)) * 400) / (255 * 64);
        let mat = 450 * (b.pieces(Piece::Knight) | b.pieces(Piece::Bishop)).len()
            + 650 * b.pieces(Piece::Rook).len()
            + 1250 * b.pieces(Piece::Queen).len();
        ((raw * i64::from(700 + mat / 32) / 1024) as i32).clamp(-29000, 29000)
    }
}

#[inline(always)]
fn apply_row<const SUBTRACT: bool>(acc: &mut Row, row: &Row, fast: bool) {
    #[cfg(all(feature = "avx2-row", target_arch = "x86_64"))]
    if fast {
        // CPU feature selected once when constructing Cache; body uses
        // ordinary fixed-array Rust arithmetic and no unchecked indexing.
        unsafe {
            apply_avx2::<SUBTRACT>(acc, row);
        }
        return;
    }
    let _ = fast;
    apply_scalar::<SUBTRACT>(acc, row);
}
#[inline(always)]
fn apply_scalar<const SUBTRACT: bool>(acc: &mut Row, row: &Row) {
    for (a, &v) in acc.iter_mut().zip(row) {
        *a = if SUBTRACT {
            a.wrapping_sub(v)
        } else {
            a.wrapping_add(v)
        };
    }
}
#[cfg(all(feature = "avx2-row", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn apply_avx2<const SUBTRACT: bool>(acc: &mut Row, row: &Row) {
    // Let LLVM vectorize the original arithmetic for this CPU target.
    apply_scalar::<SUBTRACT>(acc, row)
}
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

#[inline]
fn dot(acc: &Row, out: &Row) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: detected on this host; the function reads exactly WIDTH lanes.
        return unsafe { avx2_dot(acc, out) };
    }
    scalar_dot(acc, out)
}

#[cfg(target_arch = "x86_64")]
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
    fn accelerated_row_math_matches_wrapping_reference() {
        #[cfg(all(feature = "avx2-row", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            let w = weights();
            let mut a = w.rows[INPUT];
            let mut b = a;
            for i in 0..100 {
                let row = &w.rows[(i * 157) % INPUT];
                apply_row::<false>(&mut a, row, true);
                apply_scalar::<false>(&mut b, row);
                assert_eq!(a, b);
                let row = &w.rows[(i * 71) % INPUT];
                apply_row::<true>(&mut a, row, true);
                apply_scalar::<true>(&mut b, row);
                assert_eq!(a, b);
            }
        }
    }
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
