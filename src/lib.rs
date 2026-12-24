//! Standard-chess rules adapters, position evaluator, and interruptible search.
//! Applications can own separate Boards and search Tables for independent games.
pub mod eval;
pub mod game;
pub mod search;
pub mod tuned;
pub use cozy_chess::{Board, Color, Move, Piece, Square};

#[cfg(feature = "nnue")]
pub mod nnue;

#[cfg(feature = "pretrained")]
pub mod pretrained;

#[cfg(feature = "threat-residual")]
pub mod threat;

#[cfg(feature = "body-export")]
pub mod body;

#[cfg(feature = "gpu-export")]
pub mod gpu_body;

#[cfg(feature = "body-geometry")]
pub mod body_features;
