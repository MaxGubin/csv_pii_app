//! CSV PII filter: finds personal data in CSV files with the GLiNER2 PII model (Candle, CPU or
//! CUDA) and writes a filtered copy.

pub mod analysis;
pub mod csvio;
pub mod engine;
pub mod filter;
pub mod labels;
