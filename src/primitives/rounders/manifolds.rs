//! Manifolds: route each vector to the nearest of M regions, each coded by its own pipeline.
//! ---
//! Model: the M routing centroids mu_1..mu_M (k-means), then one child model per region
//! Code for vector x: m = argmin_i |x - mu_i|, then child m's code of x
//! Apply: x --> x - x_hat_m
//! Reconstruct: x_hat_m, child m's reconstruction
//! Score: <q, x_hat_m>, child m's score
//!
//! Every child fits only its own region, so a child with a PCA gets local axes. `m` takes a byte
//! of its own, unless the children's codes open with a small index it can be nested with.

use ndarray::{Array2, ArrayView2, Axis};
use rayon::prelude::*;

use crate::coding::{put_len, take, take_len};
use crate::{coding, math, Pipeline, Primitive};

/// Routes each vector to one of its child pipelines, each fitted on its own region.
pub struct Manifolds {
    children: Vec<Pipeline>,
    seed: u64,
    nested_index: bool,
}

/// Lloyd iterations for the routing centroids.
const ITERS: usize = 20;
/// Regions with fewer fit rows are dropped, their rows going to the nearest one kept.
const MIN_ROWS: usize = 4;
/// Values a code's leading byte can hold.
const BYTE_VALUES: usize = 256;

impl Manifolds {
    /// One region per child (`2..=128`), all over the same input dim.
    pub fn new(seed: u64, children: Vec<Pipeline>) -> Self {
        let allowed = 2..=BYTE_VALUES / 2;
        assert!(allowed.contains(&children.len()), "Manifolds takes 2..=128 regions");
        Self { children, seed, nested_index: false }
    }

    /// Store `m` in the children's leading byte, which must hold an index below `256 / count`
    /// (a `Kmeans` of at most that many centroids): routing then costs no bytes per vector.
    pub fn with_nested_index(mut self) -> Self {
        self.nested_index = true;
        self
    }

    /// Leading-byte values each region owns when the index is nested.
    fn stride(&self) -> usize {
        BYTE_VALUES / self.children.len()
    }

    /// The routing centroids and the child model of each region kept at fit.
    fn unpack_model(model: &[u8]) -> (Array2<f32>, Vec<&[u8]>) {
        let mut cur = model;
        let len = take_len(&mut cur);
        let centroids: Array2<f32> = coding::unpack_model(take(&mut cur, len));
        let children = (0..centroids.nrows())
            .map(|_| {
                let len = take_len(&mut cur);
                take(&mut cur, len)
            })
            .collect();
        (centroids, children)
    }

    /// Rows of each region, by nearest centroid.
    fn route(vectors: ArrayView2<f32>, centroids: ArrayView2<f32>) -> Vec<Vec<usize>> {
        let mut rows = vec![Vec::new(); centroids.nrows()];
        for (i, &m) in math::nearest_centroid(vectors, centroids).iter().enumerate() {
            rows[m as usize].push(i);
        }
        rows
    }

    /// Routing centroids over `vectors`, without the regions too small to fit.
    fn fit_centroids(&self, vectors: ArrayView2<f32>) -> Array2<f32> {
        let centroids = math::lloyd_kmeans(vectors, self.children.len(), ITERS, self.seed);
        let rows = Self::route(vectors, centroids.view());
        let kept: Vec<usize> = (0..rows.len()).filter(|&m| rows[m].len() >= MIN_ROWS).collect();
        assert!(!kept.is_empty(), "Manifolds needs {MIN_ROWS} fit rows in some region");
        centroids.select(Axis(0), &kept)
    }

    /// Region `m`'s code: the child's, with `m` nested in its leading byte or ahead of it.
    fn join_code(&self, m: usize, mut child: Vec<u8>) -> Vec<u8> {
        if self.nested_index {
            coding::nest_index(&mut child, m, self.stride());
            return child;
        }
        [&coding::index_byte(m)[..], &child].concat()
    }

    /// Split each code into its region and the child's own code, grouped by region.
    fn split_codes(&self, codes: &[&[u8]], regions: usize) -> Vec<Region> {
        let mut out: Vec<Region> = (0..regions).map(|_| Region::default()).collect();
        for (i, code) in codes.iter().enumerate() {
            let (m, child) = if self.nested_index {
                coding::unnest_index(code, self.stride())
            } else {
                (coding::unnest_index(&code[..1], 1).0, code[1..].to_vec())
            };
            out[m].rows.push(i);
            out[m].codes.push(child);
        }
        out
    }

    /// The reconstruction this stage owns: each row from its own region's child.
    fn dequant(&self, model: &[u8], codes: &[&[u8]]) -> Array2<f32> {
        let (centroids, child_models) = Self::unpack_model(model);
        let mut out = Array2::zeros((codes.len(), centroids.ncols()));
        let regions = self.split_codes(codes, child_models.len());
        for ((region, child), child_model) in regions.iter().zip(&self.children).zip(child_models) {
            if region.rows.is_empty() {
                continue;
            }
            let recon = child.reconstruct(child_model, &region.refs(), None);
            for (&i, row) in region.rows.iter().zip(recon.rows()) {
                out.row_mut(i).assign(&row);
            }
        }
        out
    }
}

/// The rows routed to one region and their child codes.
#[derive(Default)]
struct Region {
    rows: Vec<usize>,
    codes: Vec<Vec<u8>>,
}

impl Region {
    fn refs(&self) -> Vec<&[u8]> {
        self.codes.iter().map(Vec::as_slice).collect()
    }
}

impl Primitive for Manifolds {
    fn describe() -> &'static str {
        "route to the nearest of M regions, each coded by its own child pipeline"
    }

    fn fit(&self, vectors: ArrayView2<f32>, queries: Option<ArrayView2<f32>>) -> Vec<u8> {
        let centroids = self.fit_centroids(vectors);
        let rows = Self::route(vectors, centroids.view());
        let child_models: Vec<Vec<u8>> = rows
            .par_iter()
            .zip(&self.children)
            .map(|(rows, child)| child.fit(vectors.select(Axis(0), rows).view(), queries))
            .collect();
        let mut out = Vec::new();
        for part in std::iter::once(&coding::pack_model(centroids)).chain(&child_models) {
            put_len(&mut out, part.len());
            out.extend_from_slice(part);
        }
        out
    }

    fn encode(&self, model: &[u8], vectors: ArrayView2<f32>) -> Vec<Vec<u8>> {
        let (centroids, child_models) = Self::unpack_model(model);
        let mut out = vec![Vec::new(); vectors.nrows()];
        for (m, rows) in Self::route(vectors, centroids.view()).iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let codes = self.children[m]
                .encode(child_models[m], vectors.select(Axis(0), rows).view());
            for (&i, code) in rows.iter().zip(codes) {
                out[i] = self.join_code(m, code);
            }
        }
        out
    }

    fn apply(&self, model: &[u8], vectors: &mut Array2<f32>, codes: &[&[u8]]) {
        *vectors -= &self.dequant(model, codes); // residual
    }

    fn reconstruct(
        &self,
        model: &[u8],
        codes: &[&[u8]],
        child_recons: Option<ArrayView2<f32>>,
    ) -> Array2<f32> {
        let mut out = self.dequant(model, codes);
        if let Some(child) = child_recons {
            out += &child;
        }
        out
    }

    fn score(
        &self,
        model: &[u8],
        queries: ArrayView2<f32>,
        codes: &[&[u8]],
        child_scores: Option<ArrayView2<f32>>,
    ) -> Array2<f32> {
        let (_, child_models) = Self::unpack_model(model);
        let mut out = Array2::zeros((queries.nrows(), codes.len()));
        let regions = self.split_codes(codes, child_models.len());
        for ((region, child), child_model) in regions.iter().zip(&self.children).zip(child_models) {
            if region.rows.is_empty() {
                continue; // no candidate here, so skip preparing the queries for it
            }
            let scores = child.score(child_model, queries, &region.refs(), None);
            for (&i, column) in region.rows.iter().zip(scores.columns()) {
                out.column_mut(i).assign(&column);
            }
        }
        if let Some(child) = child_scores {
            out += &child;
        }
        out
    }

    fn in_dim(&self) -> Option<usize> {
        self.children[0].in_dim()
    }

    fn code_bytes(&self, model: &[u8], in_dim: usize) -> Option<usize> {
        if model.is_empty() {
            return None; // the children's layouts are learned at fit
        }
        let (_, child_models) = Self::unpack_model(model);
        let children = self.children.iter().zip(child_models);
        let mut widths = children.map(|(child, m)| child.code_bytes(m, in_dim));
        let first = widths.next()??;
        // Regions that disagree on width leave the code variable, and the caller frames it.
        widths.all(|w| w == Some(first)).then_some(first + usize::from(!self.nested_index))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::testing::{assert_pipeline_scores, refs, with_variances};
    use crate::{AllocCodebook, CastAlloc, CastUint, Center, Kmeans, PcaRotate};
    use ndarray::s;

    const DIM: usize = 8;

    /// Two far-apart clusters whose variance lies along different coordinates.
    fn two_regions(n: usize, seed: u64) -> Array2<f32> {
        let mut variances = [0.01f32; DIM];
        variances[..2].fill(4.0);
        let mut v = with_variances(n, &variances, seed);
        for (i, mut row) in v.rows_mut().into_iter().enumerate() {
            if i % 2 == 0 {
                row.as_slice_mut().unwrap().reverse();
                row += 20.0;
            }
        }
        v
    }

    fn tc(bits: f32) -> Pipeline {
        let cast = CastAlloc::new(bits, AllocCodebook::Normal, 8);
        Pipeline::new(DIM, vec![Box::new(Center), Box::new(PcaRotate::default()), Box::new(cast)])
            .unwrap()
    }

    fn kmeans_tc(centroids: usize, bits: f32) -> Pipeline {
        Pipeline::new(DIM, vec![Box::new(Kmeans::new(centroids, 1)), Box::new(tc(bits))]).unwrap()
    }

    fn manifolds(count: usize, child: impl Fn() -> Pipeline) -> Manifolds {
        Manifolds::new(1, (0..count).map(|_| child()).collect())
    }

    fn mse(stage: &dyn Primitive, v: &Array2<f32>) -> f32 {
        let model = stage.fit(v.view(), None);
        let codes = stage.encode(&model, v.view());
        (&stage.reconstruct(&model, &refs(&codes), None) - v).mapv(|e| e * e).mean().unwrap()
    }

    #[test]
    fn scores_match_the_reconstruction_alone_and_mid_pipeline() {
        let v = two_regions(400, 1);
        let q = math::gaussian(&mut math::seed(2), (5, DIM));
        let own = || manifolds(3, || tc(2.0));
        let nested = || manifolds(4, || kmeans_tc(64, 2.0)).with_nested_index();
        assert_pipeline_scores(vec![Box::new(own())], v.view(), q.view(), None, 2e-2);
        assert_pipeline_scores(vec![Box::new(nested())], v.view(), q.view(), None, 2e-2);
        let refined: Vec<Box<dyn Primitive>> = vec![Box::new(own()), Box::new(CastUint::new(8))];
        assert_pipeline_scores(refined, v.view(), q.view(), None, 2e-2);
    }

    #[test]
    fn local_axes_beat_global_axes_at_the_same_rate() {
        let v = two_regions(1000, 3);
        let local = mse(&manifolds(2, || tc(1.0)), &v);
        let global = mse(&tc(1.0), &v);
        assert!(local < 0.5 * global, "local {local} vs global {global}");
    }

    #[test]
    fn a_nested_index_costs_no_bytes_and_an_own_index_one() {
        let v = two_regions(400, 4);
        let len = |stage: &Manifolds| {
            let model = stage.fit(v.view(), None);
            let codes = stage.encode(&model, v.view());
            assert!(codes.iter().all(|c| Some(c.len()) == stage.code_bytes(&model, DIM)));
            codes[0].len()
        };
        let child = 1 + 2; // centroid byte and 16 bits
        assert_eq!(len(&manifolds(2, || kmeans_tc(16, 2.0)).with_nested_index()), child);
        assert_eq!(len(&manifolds(2, || kmeans_tc(16, 2.0))), child + 1);
    }

    /// Encoding is neighbor-blind: rows come out in order and equal to being encoded alone.
    #[test]
    fn codes_do_not_depend_on_the_batch() {
        let v = two_regions(300, 5);
        let stage = manifolds(4, || kmeans_tc(8, 2.0)).with_nested_index();
        let model = stage.fit(v.view(), None);
        assert_eq!(model, stage.fit(v.view(), None));
        let codes = stage.encode(&model, v.view());
        for (i, code) in codes.iter().enumerate().take(20) {
            assert_eq!(&stage.encode(&model, v.slice(s![i..=i, ..]))[0], code);
        }
    }

    /// Three outliers form a region of their own, which is too small to fit and is dropped.
    #[test]
    fn regions_too_small_to_fit_are_dropped() {
        let mut v = two_regions(300, 6);
        v.slice_mut(s![..3, ..]).fill(1000.0);
        let stage = manifolds(2, || tc(2.0));
        let model = stage.fit(v.view(), None);
        assert_eq!(Manifolds::unpack_model(&model).1.len(), 1);
        assert_eq!(stage.encode(&model, v.view()).len(), 300);
    }
}
