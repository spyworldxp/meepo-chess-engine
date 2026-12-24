//! Independently ablated selective-search research policies. No upstream
//! engine code or tuned constants are included.
use cozy_chess::{Board, Color, Piece};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
pub enum Refinement {
    #[default]
    Classic,
    Singular,
    Adaptive,
    Correction,
}
impl Refinement {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "classic" => Some(Self::Classic),
            "singular" => Some(Self::Singular),
            "adaptive" => Some(Self::Adaptive),
            "correction" => Some(Self::Correction),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RefinementStats {
    pub singular_tests: u64,
    pub singular_extensions: u64,
    pub singular_nodes: u64,
    pub adaptive_more: u64,
    pub adaptive_less: u64,
    pub adaptive_verifications: u64,
    pub correction_hits: u64,
    pub correction_updates: u64,
}

// Pawn and king structure fingerprint; a correction intentionally generalizes
// across nearby pieces while key validation prevents hash-index aliasing.
#[derive(Clone, Copy, Default)]
struct Cell {
    key: u64,
    value: i16,
    valid: bool,
}
pub(crate) struct Corrections {
    cells: Vec<Cell>,
}
impl Corrections {
    pub(crate) fn new() -> Self {
        Self { cells: Vec::new() }
    }
    pub(crate) fn configure(&mut self, enabled: bool) {
        self.cells = if enabled {
            vec![Cell::default(); 8192]
        } else {
            Vec::new()
        };
    }
    pub(crate) fn clear(&mut self) {
        self.cells.fill(Cell::default());
    }
    pub(crate) fn key(b: &Board) -> u64 {
        let mut v = b
            .colored_pieces(Color::White, Piece::Pawn)
            .0
            .wrapping_mul(0x9e3779b97f4a7c15);
        v ^= b
            .colored_pieces(Color::Black, Piece::Pawn)
            .0
            .rotate_left(17)
            .wrapping_mul(0xbf58476d1ce4e5b9);
        v ^= (b.king(Color::White) as u64
            + 64 * b.king(Color::Black) as u64
            + 4096 * b.side_to_move() as u64)
            .wrapping_mul(0x94d049bb133111eb);
        v ^= v >> 29;
        v = v.wrapping_mul(0xd6e8feb86659fd93);
        v ^ (v >> 32)
    }
    pub(crate) fn read(&self, key: u64) -> (i32, bool) {
        if self.cells.is_empty() {
            return (0, false);
        }
        let c = self.cells[key as usize & (self.cells.len() - 1)];
        if c.valid && c.key == key {
            (i32::from(c.value), true)
        } else {
            (0, false)
        }
    }
    pub(crate) fn learn(&mut self, key: u64, target: i32, depth: i32) -> bool {
        if self.cells.is_empty() {
            return false;
        }
        let i = key as usize & (self.cells.len() - 1);
        let old = self.cells[i];
        let prior = if old.valid && old.key == key {
            i32::from(old.value)
        } else {
            0
        };
        // Modest, depth-weighted online residual; do not chase tactical spikes.
        let value =
            (prior + (target.clamp(-240, 240) - prior) * depth.clamp(2, 12) / 48).clamp(-160, 160);
        self.cells[i] = Cell {
            key,
            value: value as i16,
            valid: true,
        };
        value != prior
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn correction_bounded_and_reset() {
        let b = Board::default();
        let k = Corrections::key(&b);
        let mut c = Corrections::new();
        assert_eq!(c.read(k), (0, false));
        c.configure(true);
        for _ in 0..100 {
            c.learn(k, 5000, 12);
        }
        assert_eq!(c.read(k), (160, true));
        let same_index = k ^ 8192;
        assert_eq!(c.read(same_index), (0, false));
        for _ in 0..100 {
            c.learn(k, -5000, 12);
        }
        assert_eq!(c.read(k), (-160, true));
        c.clear();
        assert_eq!(c.read(k), (0, false));
    }
}
