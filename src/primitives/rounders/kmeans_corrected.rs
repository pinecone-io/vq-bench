//! KMEANS-CORRECTED(k, child): k-means coarse code, a child pipeline on the residual, and the
//! child's error along the centroid
//! -
//! Model: the k-means model, then the child's model
//! Code for vector x: centroid index (c), e = <r - r_hat, c>, then the child's code of r = x - c
//! Apply: x --> x - (c (1 + e / |c|^2) + r_hat)
//! Reconstruct: y --> c (1 + e / |c|^2) + r_hat + y
//! Score: s --> <q, c> (1 + e / |c|^2) + <q, r_hat> + s
//!
//! The correction puts back the residual's exact component along its centroid, which the
//! child's rounding loses; for queries that follow the data <q, c> is large, so that is the
//! direction whose error costs most (TieredQ's per-row centroid correction). The stage owns
//! its child because e needs the child's reconstruction at encode time.

use ndarray::{Array1, Array2, ArrayView2, Axis};

use crate::coding::{put_len, take, take_len, CodeLayout};
use crate::{math, Kmeans, Pipeline, Primitive};

/// `Kmeans` followed by `child` on the residual, plus the per-vector centroid correction.
pub struct KmeansCorrected {
    kmeans: Kmeans,
    child: Pipeline,
}

/// The correction's code layout: one per-vector scalar.
fn layout() -> CodeLayout {
    CodeLayout::new().scalars(1)
}

/// `e / |c|^2` per vector; 0 for a zero centroid, which has no direction to correct.
fn weights(e: &Array1<f32>, sq_norms: &Array1<f32>) -> Array1<f32> {
    e.iter()
        .zip(sq_norms)
        .map(|(&e, &n)| if n > 0.0 { e / n } else { 0.0 })
        .collect()
}

/// One vector's code, cut into its three parts.
struct Parts<'a> {
    kmeans: Vec<&'a [u8]>,
    correction: Array1<f32>,
    child: Vec<&'a [u8]>,
}

impl KmeansCorrected {
    /// `kmeans` as the coarse stage, `child` (over the same dim) quantizing its residual.
    pub fn new(kmeans: Kmeans, child: Pipeline) -> Self {
        Self { kmeans, child }
    }

    /// The k-means model and the child's model.
    fn models(model: &[u8]) -> (&[u8], &[u8]) {
        let mut cur = model;
        let len = take_len(&mut cur);
        (take(&mut cur, len), cur)
    }

    /// Cut each code into the centroid index, the correction, and the child's code.
    fn parts<'a>(&self, kmeans_model: &[u8], codes: &[&'a [u8]]) -> Parts<'a> {
        let index_len = self.kmeans.code_bytes(kmeans_model, 0).expect("fixed index width");
        let at = index_len + layout().byte_len();
        let own: Vec<&[u8]> = codes.iter().map(|c| &c[index_len..at]).collect();
        let (_, [correction]) = layout().unpack::<1>(&own);
        Parts {
            kmeans: codes.iter().map(|c| &c[..index_len]).collect(),
            correction,
            child: codes.iter().map(|c| &c[at..]).collect(),
        }
    }

    /// The reconstruction this stage owns: corrected centroid plus the child's residual.
    fn dequant(&self, model: &[u8], codes: &[&[u8]]) -> Array2<f32> {
        let (kmeans_model, child_model) = Self::models(model);
        let parts = self.parts(kmeans_model, codes);
        let mut out = self.kmeans.reconstruct(kmeans_model, &parts.kmeans, None);
        let gain = weights(&parts.correction, &self.kmeans.sq_norms(kmeans_model, &parts.kmeans));
        math::scale_rows(&mut out, gain.mapv(|w| 1.0 + w).view());
        out += &self.child.reconstruct(child_model, &parts.child, None);
        out
    }
}

impl Primitive for KmeansCorrected {
    fn describe() -> &'static str {
        "k-means, a child pipeline on the residual, and the child's error along the centroid"
    }

    fn fit(&self, vectors: ArrayView2<f32>, queries: Option<ArrayView2<f32>>) -> Vec<u8> {
        let kmeans_model = self.kmeans.fit(vectors, queries);
        let codes = self.kmeans.encode(&kmeans_model, vectors);
        let mut residual = vectors.to_owned();
        let refs: Vec<&[u8]> = codes.iter().map(Vec::as_slice).collect();
        self.kmeans.apply(&kmeans_model, &mut residual, &refs);
        let child_model = self.child.fit(residual.view(), queries); // Kmeans leaves queries as is
        let mut out = Vec::new();
        put_len(&mut out, kmeans_model.len());
        out.extend_from_slice(&kmeans_model);
        out.extend_from_slice(&child_model);
        out
    }

    fn encode(&self, model: &[u8], vectors: ArrayView2<f32>) -> Vec<Vec<u8>> {
        let (kmeans_model, child_model) = Self::models(model);
        let index_codes = self.kmeans.encode(kmeans_model, vectors);
        let index_refs: Vec<&[u8]> = index_codes.iter().map(Vec::as_slice).collect();
        let centroids = self.kmeans.reconstruct(kmeans_model, &index_refs, None);
        let residual = &vectors - &centroids;
        let child_codes = self.child.encode(child_model, residual.view());
        let child_refs: Vec<&[u8]> = child_codes.iter().map(Vec::as_slice).collect();
        let error = residual - self.child.reconstruct(child_model, &child_refs, None);
        let correction = (error * &centroids).sum_axis(Axis(1));
        let correction_codes = layout().pack_scalars(&[correction.view()]);
        index_codes
            .into_iter()
            .zip(correction_codes)
            .zip(child_codes)
            .map(|((index, e), child)| [index, e, child].concat())
            .collect()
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
        let (kmeans_model, child_model) = Self::models(model);
        let parts = self.parts(kmeans_model, codes);
        let mut out = self.kmeans.score(kmeans_model, queries, &parts.kmeans, None); // <q, c>
        let gain = weights(&parts.correction, &self.kmeans.sq_norms(kmeans_model, &parts.kmeans));
        math::scale_cols(&mut out, gain.mapv(|w| 1.0 + w).view());
        out += &self.child.score(child_model, queries, &parts.child, None);
        if let Some(child) = child_scores {
            out += &child;
        }
        out
    }

    fn in_dim(&self) -> Option<usize> {
        self.child.in_dim()
    }

    fn code_bytes(&self, model: &[u8], in_dim: usize) -> Option<usize> {
        if model.is_empty() {
            return None; // the child's layout is learned at fit
        }
        let (kmeans_model, child_model) = Self::models(model);
        let own = self.kmeans.code_bytes(kmeans_model, in_dim)? + layout().byte_len();
        Some(own + self.child.code_bytes(child_model, in_dim)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::testing::{assert_pipeline_scores, refs, with_variances};
    use crate::{AllocCodebook, CastAlloc, Center, PcaRotate};

    /// Clustered data: four offset blobs, so centroids carry real direction.
    fn blobs(n: usize, seed: u64) -> Array2<f32> {
        let mut v = with_variances(n, &[1.0, 0.8, 0.5, 0.4, 0.2, 0.1], seed);
        for (i, mut row) in v.rows_mut().into_iter().enumerate() {
            row[i % 4] += 6.0;
        }
        v
    }

    fn corrected(dim: usize) -> KmeansCorrected {
        let child = Pipeline::new(
            dim,
            vec![
                Box::new(Center),
                Box::new(PcaRotate::default()),
                Box::new(CastAlloc::new(1.0, AllocCodebook::Normal, 8)),
            ],
        )
        .unwrap();
        KmeansCorrected::new(Kmeans::new(4, 1), child)
    }

    #[test]
    fn score_matches_reconstruction() {
        let v = blobs(200, 2);
        let q = math::gaussian(&mut math::seed(3), (6, 6));
        assert_pipeline_scores(vec![Box::new(corrected(6)) as Box<dyn Primitive>], v.view(), q.view(), None, 1e-3);
    }

    /// The reconstruction's component along each centroid is exact.
    #[test]
    fn centroid_component_is_exact() {
        let v = blobs(200, 4);
        let stage = corrected(6);
        let model = stage.fit(v.view(), None);
        let codes = stage.encode(&model, v.view());
        assert_eq!(stage.code_bytes(&model, 6), Some(codes[0].len()));
        let r = refs(&codes);
        let recon = stage.reconstruct(&model, &r, None);
        let (kmeans_model, _) = KmeansCorrected::models(&model);
        let parts = stage.parts(kmeans_model, &r);
        let centroids = stage.kmeans.reconstruct(kmeans_model, &parts.kmeans, None);
        for ((x, y), c) in v.rows().into_iter().zip(recon.rows()).zip(centroids.rows()) {
            let (want, got) = (x.dot(&c), y.dot(&c));
            assert!((want - got).abs() < 1e-3 * want.abs().max(1.0), "{want} vs {got}");
        }
    }
}
