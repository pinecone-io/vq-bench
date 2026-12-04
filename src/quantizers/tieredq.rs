//! TieredQ: PCA rotation and variance-aware per-dimension scalar quantization.

use std::ffi::{c_char, c_void, CStr};
use std::ptr;

use anyhow::{ensure, Result};
use ndarray::{Array2, ArrayView2};

use super::catalog::get;
use crate::{Params, Quantizer};

extern "C" {
    fn tq_error() -> *const c_char;
    fn tq_train(rows: *const f32, count: usize, dim: u32, bits: u32, seed: u64,
        out: *mut *mut c_void) -> i32;
    fn tq_load(data: *const u8, size: usize, out: *mut *mut c_void) -> i32;
    fn tq_free(p: *mut c_void);
    fn tq_save(p: *mut c_void, out: *mut *mut c_void) -> i32;
    fn tq_blob_len(p: *mut c_void) -> usize;
    fn tq_blob_data(p: *mut c_void) -> *const u8;
    fn tq_blob_free(p: *mut c_void);
    fn tq_width(p: *mut c_void) -> usize;
    fn tq_encode(p: *mut c_void, rows: *const f32, count: usize, out: *mut u8) -> i32;
    fn tq_decode(p: *mut c_void, codes: *const u8, count: usize, out: *mut f32) -> i32;
    fn tq_score(p: *mut c_void, queries: *const f32, nq: usize, dim: usize,
        codes: *const u8, count: usize, out: *mut f32) -> i32;
}

fn check(result: i32) {
    if result != 0 {
        let error = unsafe { CStr::from_ptr(tq_error()) }.to_string_lossy();
        panic!("TieredQ: {error}");
    }
}

struct Model(*mut c_void);
impl Drop for Model {
    fn drop(&mut self) { unsafe { tq_free(self.0) } }
}
impl Model {
    fn load(bytes: &[u8]) -> Self {
        let mut p = ptr::null_mut();
        check(unsafe { tq_load(bytes.as_ptr(), bytes.len(), &mut p) });
        Self(p)
    }
    fn width(&self) -> usize { unsafe { tq_width(self.0) } }
    fn bytes(&self) -> Vec<u8> {
        let mut p = ptr::null_mut();
        check(unsafe { tq_save(self.0, &mut p) });
        let bytes = unsafe { std::slice::from_raw_parts(tq_blob_data(p), tq_blob_len(p)) }.to_vec();
        unsafe { tq_blob_free(p) };
        bytes
    }
    fn flatten(&self, codes: &[&[u8]]) -> Vec<u8> {
        let width = self.width();
        assert!(codes.iter().all(|c| c.len() == width), "invalid TieredQ code width");
        codes.concat()
    }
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
        let mut p = ptr::null_mut();
        check(unsafe { tq_train(rows.as_ptr(), rows.nrows(), self.dim as u32, self.bits,
            self.seed, &mut p) });
        Model(p).bytes()
    }
    fn encode(&self, model: &[u8], vectors: ArrayView2<f32>) -> Vec<Vec<u8>> {
        assert_eq!(vectors.ncols(), self.dim);
        let codec = Model::load(model);
        let rows = vectors.as_standard_layout();
        let width = codec.width();
        let mut out = vec![0; rows.nrows() * width];
        check(unsafe { tq_encode(codec.0, rows.as_ptr(), rows.nrows(), out.as_mut_ptr()) });
        out.chunks_exact(width).map(<[u8]>::to_vec).collect()
    }
    fn reconstruct(&self, model: &[u8], codes: &[&[u8]]) -> Array2<f32> {
        let codec = Model::load(model);
        let codes_flat = codec.flatten(codes);
        let mut out = Array2::zeros((codes.len(), self.dim));
        check(unsafe { tq_decode(codec.0, codes_flat.as_ptr(), codes.len(), out.as_mut_ptr()) });
        out
    }
    fn score(&self, model: &[u8], queries: ArrayView2<f32>, codes: &[&[u8]]) -> Array2<f32> {
        assert_eq!(queries.ncols(), self.dim);
        let codec = Model::load(model);
        let codes_flat = codec.flatten(codes);
        let queries = queries.as_standard_layout();
        let mut out = Array2::zeros((queries.nrows(), codes.len()));
        check(unsafe { tq_score(codec.0, queries.as_ptr(), queries.nrows(), self.dim,
            codes_flat.as_ptr(), codes.len(), out.as_mut_ptr()) });
        out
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
