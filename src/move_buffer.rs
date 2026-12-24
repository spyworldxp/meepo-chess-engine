//! Fixed-capacity legal move storage for normal nodes, with a safe heap fallback
//! for unusual synthetic positions. The generator order is unchanged.
use cozy_chess::{Move, Square};
use std::ops::{Deref, DerefMut};

const INLINE: usize = 64;
const EMPTY: Move = Move {
    from: Square::A1,
    to: Square::A1,
    promotion: None,
};
pub(crate) struct MoveBuffer {
    inline: [Move; INLINE],
    len: usize,
    overflow: Option<Vec<Move>>,
}
impl MoveBuffer {
    pub(crate) fn with_capacity(_: usize) -> Self {
        Self {
            inline: [EMPTY; INLINE],
            len: 0,
            overflow: None,
        }
    }
    fn push(&mut self, m: Move) {
        if let Some(data) = &mut self.overflow {
            data.push(m);
        } else if self.len < INLINE {
            self.inline[self.len] = m;
        } else {
            let mut data = Vec::with_capacity(INLINE * 2);
            data.extend_from_slice(&self.inline);
            data.push(m);
            self.overflow = Some(data);
        }
        self.len += 1;
    }
}
impl Extend<Move> for MoveBuffer {
    fn extend<T: IntoIterator<Item = Move>>(&mut self, items: T) {
        for m in items {
            self.push(m);
        }
    }
}
impl Deref for MoveBuffer {
    type Target = [Move];
    fn deref(&self) -> &[Move] {
        match &self.overflow {
            Some(data) => data.as_slice(),
            None => &self.inline[..self.len],
        }
    }
}
impl DerefMut for MoveBuffer {
    fn deref_mut(&mut self) -> &mut [Move] {
        match &mut self.overflow {
            Some(data) => data.as_mut_slice(),
            None => &mut self.inline[..self.len],
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_all_ordered_data_across_heap_fallback() {
        let expected = (0..220)
            .map(|i| Move {
                from: Square::ALL[i % 64],
                to: Square::ALL[(i * 5 + 3) % 64],
                promotion: None,
            })
            .collect::<Vec<_>>();
        let mut b = MoveBuffer::with_capacity(8);
        b.extend(expected.iter().copied());
        assert_eq!(&*b, expected.as_slice());
        b.reverse();
        assert_eq!(
            b.iter().copied().collect::<Vec<_>>(),
            expected.into_iter().rev().collect::<Vec<_>>()
        );
    }
}
