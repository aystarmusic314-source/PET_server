//! A Rust (candle) port of the Awiros PET crowd-counting and head-localization
//! model (`https://huggingface.co/Awiros/crowd-counting-and-localization`).
//!
//! The module mirrors the PyTorch reference implementation op-for-op so that the
//! predicted count matches the original weights exactly.

pub mod backbone;
pub mod ops;
pub mod pet;
pub mod pos_encoding;
pub mod transformer;
pub mod weights;
pub mod window;
