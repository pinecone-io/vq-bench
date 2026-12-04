//! TieredQ: PCA rotation and variance-aware per-dimension scalar quantization.

use anyhow::{ensure, Result};
use ndarray::{Array2, ArrayView2};
use tieredq::Codec;

use super::catalog::get;
use crate::{Params, Quantizer};

fn load(model: &[u8]) -> Codec {
    Codec::from_bytes(model).expect("invalid TieredQ model")
}

fn flatten(codec: &Codec, codes: &[&[u8]]) -> Vec<u8> {
    assert!(codes.iter().all(|c| c.len() == codec.bytes_per_vector()), "invalid TieredQ code width");
    codes.concat()
}

/// The `tieredq` family using the native C++ codec.
pub struct TieredQ { dim: usize, bits: u32, seed: u64 }

impl Quantizer for TieredQ {
    fn name() -> &'static str { "tieredq" }
    fn display_name() -> &'static str { "TieredQ" }
    fn params() -> &'static [&'static str] { &["b"] }
    fn describe() -> &'static str { "PCA and variance-aware scalar quantization" }
    fn build(p: &Params, seed: u64, dim: usize) -> Result<Self> {
        let b: u8 = get(p, "b")?;
        ensure!((1..=8).contains(&b), "b must be in 1..=8");
        ensure!(dim > 0 && dim <= u32::MAX as usize / b as usize, "invalid dimension");
        Ok(Self { dim, bits: u32::from(b) * dim as u32, seed })
    }
    fn fit(&self, vectors: ArrayView2<f32>, _queries: Option<ArrayView2<f32>>) -> Vec<u8> {
        assert_eq!(vectors.ncols(), self.dim);
        let rows = vectors.as_standard_layout();
        Codec::train(rows.as_slice().unwrap(), self.dim as u32, self.bits, self.seed)
            .and_then(|codec| codec.to_bytes()).expect("TieredQ training failed")
    }
    fn encode(&self, model: &[u8], vectors: ArrayView2<f32>) -> Vec<Vec<u8>> {
        assert_eq!(vectors.ncols(), self.dim);
        let codec = load(model);
        let rows = vectors.as_standard_layout();
        let width = codec.bytes_per_vector();
        let out = codec.encode(rows.as_slice().unwrap()).expect("TieredQ encode failed");
        out.chunks_exact(width).map(<[u8]>::to_vec).collect()
    }
    fn reconstruct(&self, model: &[u8], codes: &[&[u8]]) -> Array2<f32> {
        let codec = load(model);
        let codes_flat = flatten(&codec, codes);
        let out = codec.decode(&codes_flat).expect("TieredQ decode failed");
        Array2::from_shape_vec((codes.len(), self.dim), out).expect("TieredQ decode shape")
    }
    fn score(&self, model: &[u8], queries: ArrayView2<f32>, codes: &[&[u8]]) -> Array2<f32> {
        assert_eq!(queries.ncols(), self.dim);
        let codec = load(model);
        let codes_flat = flatten(&codec, codes);
        let queries = queries.as_standard_layout();
        let out = codec.score(queries.as_slice().unwrap(), &codes_flat).expect("TieredQ score failed");
        Array2::from_shape_vec((queries.nrows(), codes.len()), out).expect("TieredQ score shape")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::testing::params;
    use serde_json::json;

    #[test]
    fn rejects_invalid_budget() {
        assert!(TieredQ::build(&params(&[("b", json!(0))]), 1, 8).is_err());
        assert!(TieredQ::build(&params(&[("b", json!(9))]), 1, 8).is_err());
    }

    #[test]
    fn codec_round_trip_and_score() {
        let codec = TieredQ::build(&params(&[("b", json!(4))]), 7, 8).unwrap();
        let rows = Array2::from_shape_fn((32, 8), |(i, j)| ((i * 13 + j * 7) as f32).sin());
        let model = codec.fit(rows.view(), None);
        let codes = codec.encode(&model, rows.view());
        let refs: Vec<_> = codes.iter().map(Vec::as_slice).collect();
        let recon = codec.reconstruct(&model, &refs);
        let scores = codec.score(&model, rows.view(), &refs);
        assert_eq!(recon.dim(), rows.dim());
        assert_eq!(scores.dim(), (32, 32));
        assert!(recon.iter().chain(scores.iter()).all(|x| x.is_finite()));
        let diagonal: f32 = (0..32).map(|i| scores[(i, i)]).sum();
        assert!(diagonal > 0.0);
        assert_eq!(model, codec.fit(rows.view(), None));
        assert_eq!(codes, codec.encode(&model, rows.view()));
    }
}
