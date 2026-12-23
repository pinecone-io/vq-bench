//! Test-only helpers shared across primitive and quantizer unit tests.

use ndarray::{Array2, ArrayView2};

use crate::{math, AsQuantizer, Params, Pipeline, Primitive, Quantizer};

/// Borrow a slice of owned codes as the `&[&[u8]]` the trait methods expect.
pub(crate) fn refs(codes: &[Vec<u8>]) -> Vec<&[u8]> {
    codes.iter().map(Vec::as_slice).collect()
}

/// Build a `Params` map from JSON `(key, value)` pairs, as a config would supply.
pub(crate) fn params(pairs: &[(&str, serde_json::Value)]) -> Params {
    pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
}

/// Assert two batches match elementwise within `tol`.
pub(crate) fn assert_close(a: &Array2<f32>, b: &Array2<f32>, tol: f32) {
    assert_eq!(a.dim(), b.dim());
    for (x, y) in a.iter().zip(b.iter()) {
        assert!((x - y).abs() < tol, "{x} vs {y} (tol {tol})");
    }
}

/// Fit `stages` as a pipeline over `v`, then assert its asymmetric `score` equals
/// the exact dot with the pipeline's own reconstruction (within `score_tol`), and --
/// when `recon_tol` is given -- that the reconstruction is within it of `v`.
pub(crate) fn assert_pipeline_scores(
    stages: Vec<Box<dyn Primitive>>,
    v: ArrayView2<f32>,
    q: ArrayView2<f32>,
    recon_tol: Option<f32>,
    score_tol: f32,
) {
    let codec = AsQuantizer(Pipeline::new(v.ncols(), stages).unwrap());
    let model = codec.fit(v, None);
    let codes = codec.encode(&model, v);
    let r = refs(&codes);
    let recon = codec.reconstruct(&model, &r);
    if let Some(tol) = recon_tol {
        assert_close(&recon, &v.to_owned(), tol);
    }
    assert_close(&codec.score(&model, q, &r), &q.dot(&recon.t()), score_tol);
}

/// Low-rank (strongly correlated) data, where a decorrelating rotation helps PQ.
pub(crate) fn correlated(n: usize, d: usize, seed: u64) -> Array2<f32> {
    let g = math::gaussian(&mut math::seed(seed), (n, d / 4));
    let mix = math::gaussian(&mut math::seed(seed ^ 0xabc), (d / 4, d));
    math::matmul(g.view(), mix.view())
}

/// Independent Gaussian columns scaled to the prescribed variances -- i.e. data whose
/// principal axes are already the coordinate axes, in the given order.
pub(crate) fn with_variances(n: usize, variances: &[f32], seed: u64) -> Array2<f32> {
    let mut x = math::gaussian(&mut math::seed(seed), (n, variances.len()));
    for (j, &v) in variances.iter().enumerate() {
        x.column_mut(j).mapv_inplace(|e| e * v.sqrt());
    }
    x
}

/// Four far-apart clusters, each spreading along its own quarter of the `d` coordinates.
pub(crate) fn local_subspaces(n: usize, d: usize, seed: u64) -> Array2<f32> {
    let mut variances = vec![0.001f32; d];
    variances[..d / 4].fill(1.0);
    let mut v = with_variances(n, &variances, seed);
    for (i, mut row) in v.rows_mut().into_iter().enumerate() {
        let cluster = i % 4;
        row.as_slice_mut().unwrap().rotate_right(cluster * d / 4);
        row[cluster] += 40.0;
    }
    v
}
