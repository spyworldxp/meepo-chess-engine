//! Independent dynamic-width NNUE backbone trained outside the engine.
//! Runtime load uses a checked immutable model file, not an embedded teacher
//! network. The original v11 geometry is shared, and all inference is Rust.
use crate::body_features::{self as body, BUCKETS, F, INPUT, MAPS};
use cozy_chess::{Board, Color, Piece};
use std::{path::Path, sync::OnceLock};

pub const QA: i32 = 64;
pub const QO: i32 = 256;
const MAGIC: &[u8; 8] = b"MGPU0001";
const MG: [i32; 6] = [100, 326, 344, 514, 990, 0];
const EG: [i32; 6] = [122, 310, 344, 540, 938, 0];

pub fn material(b: &Board) -> i32 {
    let mut mg = 0;
    let mut eg = 0;
    for color in Color::ALL {
        let sign = if color == b.side_to_move() { 1 } else { -1 };
        for p in Piece::ALL {
            let n = b.colored_pieces(color, p).len() as i32 * sign;
            mg += n * MG[p as usize];
            eg += n * EG[p as usize];
        }
    }
    let phase = body::phase(b);
    (mg * phase + eg * (24 - phase)) / 24
}
struct Weights {
    width: usize,
    rows: Box<[i16]>,
    bias: Box<[i16]>,
    output: Box<[i16]>,
    tempo: [i16; 2],
}
impl Weights {
    fn load(path: &Path) -> Result<Self, String> {
        let len = std::fs::metadata(path)
            .map_err(|e| format!("Cannot stat MEEPO_NNUE_MODEL: {e}"))?
            .len();
        if len > (20 + 2 * (INPUT * 1024 + 3 * 1024 + 2)) as u64 || len < 20 {
            return Err("Invalid or oversized model file".into());
        }
        let bytes = std::fs::read(path)
            .map_err(|e| format!("Cannot read MEEPO_NNUE_MODEL {}: {e}", path.display()))?;
        if bytes.len() < 20 || &bytes[..8] != MAGIC {
            return Err("Invalid MGPU0001 model magic/header".into());
        }
        let u = |i: usize| u16::from_le_bytes([bytes[8 + 2 * i], bytes[9 + 2 * i]]) as usize;
        let width = u(0);
        if !(32..=1024).contains(&width)
            || width % 16 != 0
            || [u(1), u(2), u(3), u(4), u(5)] != [MAPS, BUCKETS, QA as usize, QO as usize, 0]
        {
            return Err("Model dimension or quantization mismatch".into());
        }
        let n = INPUT.checked_mul(width).ok_or("Model size overflow")?;
        let expected = 20 + 2 * (n + 3 * width + 2);
        if bytes.len() != expected {
            return Err(format!(
                "Invalid model length: expected {expected}, got {}",
                bytes.len()
            ));
        }
        let v = bytes[20..]
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect::<Vec<_>>();
        let (rows, a) = v.split_at(n);
        let (bias, a) = a.split_at(width);
        let (output, t) = a.split_at(2 * width);
        if rows.iter().any(|&x| !(-64..=64).contains(&x))
            || bias.iter().any(|&x| !(-128..=128).contains(&x))
            || output.iter().chain(t).any(|&x| !(-512..=512).contains(&x))
        {
            return Err("Model weight outside proved integer bounds".into());
        }
        Ok(Self {
            width,
            rows: rows.into(),
            bias: bias.into(),
            output: output.into(),
            tempo: [t[0], t[1]],
        })
    }
    fn row(&self, i: usize) -> &[i16] {
        &self.rows[i * self.width..(i + 1) * self.width]
    }
}
static MODEL: OnceLock<Result<Weights, String>> = OnceLock::new();
fn get() -> Result<&'static Weights, String> {
    MODEL.get_or_init(|| {
        let p=std::env::var_os("MEEPO_NNUE_MODEL").ok_or("Set MEEPO_NNUE_MODEL to a verified MGPU0001 model file; no implicit model is loaded")?;
        Weights::load(Path::new(&p))
    }).as_ref().map_err(Clone::clone)
}
pub fn model_width() -> Result<usize, String> {
    get().map(|w| w.width)
}
struct Cell {
    prev: [u64; MAPS],
    acc: Box<[i16]>,
}
pub struct Cache {
    cells: Box<[Cell]>,
}
impl Default for Cache {
    fn default() -> Self {
        let w = get().expect("GPU-backbone feature requires a valid MEEPO_NNUE_MODEL");
        Self {
            cells: (0..4 * BUCKETS)
                .map(|_| Cell {
                    prev: [0; MAPS],
                    acc: w.bias.clone(),
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        }
    }
}
fn change_scalar(acc: &mut [i16], row: &[i16], add: bool) {
    if add {
        for (a, &r) in acc.iter_mut().zip(row) {
            *a = a.wrapping_add(r)
        }
    } else {
        for (a, &r) in acc.iter_mut().zip(row) {
            *a = a.wrapping_sub(r)
        }
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn change_avx(acc: &mut [i16], row: &[i16], add: bool) {
    use std::arch::x86_64::*;
    for i in (0..acc.len()).step_by(16) {
        let a = _mm256_loadu_si256(acc.as_ptr().add(i).cast());
        let r = _mm256_loadu_si256(row.as_ptr().add(i).cast());
        let v = if add {
            _mm256_add_epi16(a, r)
        } else {
            _mm256_sub_epi16(a, r)
        };
        _mm256_storeu_si256(acc.as_mut_ptr().add(i).cast(), v);
    }
}
fn change(acc: &mut [i16], row: &[i16], add: bool) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        unsafe { change_avx(acc, row, add) };
        return;
    }
    change_scalar(acc, row, add)
}
impl Cache {
    fn refresh(&mut self, b: &Board, m: &[u64; MAPS], side: Color) -> usize {
        let (wing, bucket, flip) = body::canonical(b, side);
        let idx = side as usize * 2 * BUCKETS + wing * BUCKETS + bucket;
        let w = get().expect("model");
        let c = &mut self.cells[idx];
        for (i, &new) in m.iter().enumerate() {
            let old = std::mem::replace(&mut c.prev[i], new);
            if old == new {
                continue;
            }
            let base = bucket * F + body::normalized_map(i, side) * 64;
            let mut gone = old & !new;
            while gone != 0 {
                let sq = gone.trailing_zeros() as usize;
                gone &= gone - 1;
                change(&mut c.acc, w.row(base + (sq ^ flip)), false);
            }
            let mut plus = new & !old;
            while plus != 0 {
                let sq = plus.trailing_zeros() as usize;
                plus &= plus - 1;
                change(&mut c.acc, w.row(base + (sq ^ flip)), true);
            }
        }
        idx
    }
    pub fn score(&mut self, b: &Board) -> i32 {
        let m = body::maps(b);
        let side = b.side_to_move();
        let a = self.refresh(b, &m, side);
        let c = self.refresh(b, &m, !side);
        score_rows(
            &self.cells[a].acc,
            &self.cells[c].acc,
            body::phase(b),
            material(b),
            get().expect("model"),
        )
    }
}
fn heads_scalar(a: &[i16], b: &[i16], w: &Weights) -> [i64; 2] {
    let mut s = [0i64; 2];
    for i in 0..w.width {
        let x = i64::from(a[i].clamp(0, QA as i16));
        let y = i64::from(b[i].clamp(0, QA as i16));
        let d = x * x - y * y;
        s[0] += d * i64::from(w.output[i]);
        s[1] += d * i64::from(w.output[w.width + i]);
    }
    s
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn heads_avx(a: &[i16], b: &[i16], w: &Weights) -> [i64; 2] {
    use std::arch::x86_64::*;
    let z = _mm256_setzero_si256();
    let hi = _mm256_set1_epi16(QA as i16);
    let mut s = [z; 2];
    for i in (0..w.width).step_by(16) {
        let x = _mm256_max_epi16(
            z,
            _mm256_min_epi16(hi, _mm256_loadu_si256(a.as_ptr().add(i).cast())),
        );
        let y = _mm256_max_epi16(
            z,
            _mm256_min_epi16(hi, _mm256_loadu_si256(b.as_ptr().add(i).cast())),
        );
        let d = _mm256_sub_epi16(_mm256_mullo_epi16(x, x), _mm256_mullo_epi16(y, y));
        for (k, v) in s.iter_mut().enumerate() {
            let q = _mm256_loadu_si256(w.output.as_ptr().add(k * w.width + i).cast());
            *v = _mm256_add_epi32(*v, _mm256_madd_epi16(d, q));
        }
    }
    // Individual AVX2 lanes fit i32 at width <=1024, but the total can
    // exceed it; widen each lane before reduction.
    s.map(|v| {
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), v);
        lanes.iter().map(|&x| i64::from(x)).sum()
    })
}
fn score_rows(a: &[i16], b: &[i16], p: i32, mat: i32, w: &Weights) -> i32 {
    #[cfg(target_arch = "x86_64")]
    let mut sums = if std::is_x86_feature_detected!("avx2") {
        unsafe { heads_avx(a, b, w) }
    } else {
        heads_scalar(a, b, w)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let mut sums = heads_scalar(a, b, w);
    for (k, v) in sums.iter_mut().enumerate() {
        *v += i64::from(QA * QA) * i64::from(w.tempo[k]);
    }
    let res =
        (sums[0] * i64::from(p) + sums[1] * i64::from(24 - p)) * 400 / i64::from(24 * QA * QA * QO);
    (i64::from(mat) + res).clamp(-29000, 29000) as i32
}
pub fn full_score(b: &Board) -> i32 {
    let w = get().expect("model");
    let m = body::maps(b);
    let side = b.side_to_move();
    let rows = [side, !side].map(|c| {
        let mut a = w.bias.to_vec();
        for i in body::ids(b, &m, c) {
            change_scalar(&mut a, w.row(i as usize), true);
        }
        a
    });
    score_rows(&rows[0], &rows[1], body::phase(b), material(b), w)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wide_dot_extremes() {
        for width in [32, 64, 512, 1024] {
            let w = Weights {
                width,
                rows: Vec::new().into_boxed_slice(),
                bias: vec![0; width].into_boxed_slice(),
                output: (0..2 * width)
                    .map(|i| if i < width { 512 } else { -512 })
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
                tempo: [0; 2],
            };
            let a = vec![64; width];
            let b = vec![0; width];
            let s = heads_scalar(&a, &b, &w);
            assert_eq!(s[0], width as i64 * 4096 * 512);
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                assert_eq!(s, unsafe { heads_avx(&a, &b, &w) });
            }
        }
    }
}
