//! Standard-chess rules adapters, position evaluator, and interruptible search.
//! Applications can own separate Boards and search Tables for independent games.
pub mod eval;
pub mod game;
pub mod hotpath;
#[cfg(feature = "move-stack")]
mod move_buffer;
pub mod search;
pub mod tuned;
pub use cozy_chess::{Board, Color, Move, Piece, Square};

#[cfg(feature = "nnue")]
pub mod nnue;

#[cfg(feature = "pretrained")]
pub mod pretrained;
