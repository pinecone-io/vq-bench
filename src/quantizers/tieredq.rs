//! `tieredq`: TieredQ (Pedersen 2026) as TC with Lloyd-Max allocation and codebooks plus four
//! switchable ideas: k-means centroids with the residual coded by TC, a correction of the
//! residual's error along its centroid, a random rotation inside each bit-width group, and a
//! per-vector gain search with a stored factor. Every switch on is the native codec's
//! inner-product model; turning them off one at a time is the ablation. `manifolds` gives each
//! region of the space such a model of its own. Without a `power`, `fit`
//! picks the codec's default from the spread of the rows' norms (TieredQ #76).

use anyhow::{ensure, Result};
use ndarray::{Array2, ArrayView2, Axis};

use super::catalog::{get, get_or};
use super::tc::Tc;
use crate::coding::{put_len, take_len, CodeLayout};
use crate::util::manifold_gate::{self, ManifoldGate};
use crate::{
    AllocCodebook, AllocRule, Kmeans, KmeansCorrected, Manifolds, Params, Pipeline, Primitive,
    Quantizer,
};

/// The `tieredq` family. `power` defaults to TieredQ's weighting for the rate and the rows' norms,
/// and `manifolds` to the count that saves the most bytes per vector net of its model.
pub struct TieredQ {
    /// Serves encode, score and reconstruct, by manifold count (several only when `fit` picks it).
    /// They read the fitted widths, whatever power chose them.
    serving: Vec<(usize, Pipeline)>,
    /// The configuration `fit` rebuilds with what it picks.
    refit: Refit,
}

/// What `fit` needs to rebuild the pipeline at the power the rows call for.
struct Refit {
    bits: f32,
    max_bits: u8,
    ideas: Ideas,
    seed: u64,
    dim: usize,
    /// Pick the power from the rows' norms.
    auto_power: bool,
    /// Rows the model will serve, for picking the manifold count; 0 = as many as `fit` sees.
    expected_rows: usize,
}

impl Refit {
    /// The manifold count whose saved code bytes best outweigh its model bytes over the database.
    fn pick_manifolds(&self, vectors: ArrayView2<f32>) -> usize {
        let dim = self.dim;
        let fit_rows = vectors.nrows();
        let gate = ManifoldGate {
            bits_per_vector: (self.bits * dim as f32).round() as usize,
            max_bits: self.max_bits,
            database_rows: if self.expected_rows == 0 { fit_rows } else { self.expected_rows },
            seed: self.seed,
        };
        // Floats per model: routing centroids, centroids, and each region's mean, PCA axes,
        // sigmas and width-group rotations.
        gate.select(vectors, |regions| {
            let count = regions.len();
            let routing = if count > 1 { count * dim } else { 0 };
            let centroids = count * TieredQ::local_centroids(self.ideas.centroids, count) * dim;
            let local: usize = regions
                .iter()
                .map(|widths| {
                    let mut group = [0usize; CodeLayout::MAX_BITS as usize + 1];
                    widths.iter().for_each(|&b| group[b as usize] += 1);
                    let coded: usize = group[1..].iter().sum();
                    let rotations: usize = group[1..].iter().map(|g| g * g).sum();
                    dim + dim * dim + coded + if self.ideas.rotate { rotations } else { 0 }
                })
                .sum();
            (routing + centroids + local) * size_of::<f32>()
        })
    }
}

/// TieredQ's ideas beyond TC with Lloyd-Max allocation and codebooks.
#[derive(Clone, Copy)]
pub struct Ideas {
    /// Allocate on `variance^power`.
    pub power: f32,
    /// k-means centroids coded ahead of TC on the residual; 0 = none.
    pub centroids: usize,
    /// Store the residual's error along its centroid (needs centroids).
    pub correct: bool,
    /// Rotate each bit-width group by a random rotation.
    pub rotate: bool,
    /// Search a per-vector gain and store the unbiasing factor.
    pub rescale: bool,
    /// Regions with their own centroids, PCA and bit widths; 1 = one global model, 0 = pick at fit.
    pub manifolds: usize,
}

/// The most centroids a one-byte index addresses (`Kmeans`' cap).
const MAX_CENTROIDS: usize = 256;
/// The most manifolds sharing the centroid byte (each keeps at least 16 centroids).
const MAX_MANIFOLDS: usize = 16;
/// TieredQ's default power: `FLAT_POWER` at `FLAT_BELOW` bits per dim and below, rising
/// linearly to `FULL_POWER` half a bit later and staying there.
const FLAT_POWER: f32 = 1.0;
const FULL_POWER: f32 = 1.5;
const FLAT_BELOW: f32 = 0.5;
/// The power on rows of varying norm, whose queries TieredQ assumes do not follow the data.
const VARYING_NORM_POWER: f32 = 0.5;
/// Rows vary in norm above this spread (standard deviation over mean); unit-norm rows sit at 0.
const MIN_NORM_CV: f64 = 0.01;

/// Whether the rows' norms vary: raw inner-product sets, as opposed to normalized embeddings.
fn varying_norms(vectors: ArrayView2<f32>) -> bool {
    let squares = vectors.mapv(|v| f64::from(v) * f64::from(v)).sum_axis(Axis(1));
    let average_norm = squares.mapv(f64::sqrt).mean().unwrap_or(0.0);
    let energy = squares.mean().unwrap_or(0.0);
    average_norm > 0.0 && (energy - average_norm * average_norm).max(0.0).sqrt() / average_norm > MIN_NORM_CV
}

impl TieredQ {
    /// `[Kmeans(centroids) ->] Center -> PcaRotate -> CastAlloc(bits, normal, normal)` with
    /// `ideas` switched on, over input dim `dim`; one such chain per region under `manifolds`,
    /// which then split the centroid byte between them.
    pub fn pipeline(bits: f32, max_bits: u8, ideas: Ideas, seed: u64, dim: usize) -> Result<Pipeline> {
        ensure!(
            ideas.centroids == 0 || (2..=MAX_CENTROIDS).contains(&ideas.centroids),
            "centroids must be 0 or in 2..={MAX_CENTROIDS}, got {}",
            ideas.centroids
        );
        ensure!(!ideas.correct || ideas.centroids > 0, "correct needs centroids");
        ensure!(
            (1..=MAX_MANIFOLDS).contains(&ideas.manifolds),
            "manifolds must be in 1..={MAX_MANIFOLDS} (or 0 to pick at fit), got {}",
            ideas.manifolds
        );
        if ideas.manifolds > 1 {
            let centroids = Self::local_centroids(ideas.centroids, ideas.manifolds);
            let local = Ideas { centroids, manifolds: 1, ..ideas };
            let children: Vec<Pipeline> = (0..ideas.manifolds as u64)
                .map(|m| Self::pipeline(bits, max_bits, local, seed.wrapping_add(m), dim))
                .collect::<Result<_>>()?;
            let manifolds = Manifolds::new(seed, children);
            let manifolds = if centroids > 0 { manifolds.with_nested_index() } else { manifolds };
            return Pipeline::new(dim, vec![Box::new(manifolds)]);
        }
        let mut cast = Tc::cast(bits, AllocRule::Normal, AllocCodebook::Normal, max_bits, ideas.power)?;
        if ideas.rotate {
            cast = cast.with_rotation(seed);
        }
        if ideas.rescale {
            cast = cast.with_rescale();
        }
        let residual = Tc::pipeline(cast, dim)?;
        if ideas.centroids == 0 {
            return Ok(residual);
        }
        let kmeans = Kmeans::new(ideas.centroids, seed);
        let stages: Vec<Box<dyn Primitive>> = if ideas.correct {
            vec![Box::new(KmeansCorrected::new(kmeans, residual))]
        } else {
            vec![Box::new(kmeans), Box::new(residual)]
        };
        Pipeline::new(dim, stages)
    }

    /// Centroids each of `manifolds` regions gets out of the shared byte.
    fn local_centroids(centroids: usize, manifolds: usize) -> usize {
        centroids.min(MAX_CENTROIDS / manifolds)
    }

    /// The pipeline that fitted `model` and its own model: a picked count leads the bytes.
    fn serving<'m>(&self, model: &'m [u8]) -> (usize, &Pipeline, &'m [u8]) {
        if let [(count, pipeline)] = &self.serving[..] {
            return (*count, pipeline, model);
        }
        let mut cur = model;
        let picked = take_len(&mut cur);
        let (count, pipeline) =
            self.serving.iter().find(|(m, _)| *m == picked).expect("a candidate manifold count");
        (*count, pipeline, cur)
    }

    /// TieredQ's default allocation power at `bits` per dim for rows whose norms do, or do not, vary.
    pub fn default_power(bits: f32, varying_norms: bool) -> f32 {
        if varying_norms {
            return VARYING_NORM_POWER;
        }
        FLAT_POWER + (bits - FLAT_BELOW).clamp(0.0, FULL_POWER - FLAT_POWER)
    }
}

impl Quantizer for TieredQ {
    fn name() -> &'static str {
        "tieredq"
    }

    fn display_name() -> &'static str {
        "TieredQ"
    }

    fn params() -> &'static [&'static str] {
        &["bits", "max_bits", "power", "centroids", "correct", "rotate", "rescale",
            "manifolds", "expected_rows"]
    }

    fn describe() -> &'static str {
        "KmeansCorrected(Kmeans(256), Center -> PcaRotate -> CastAlloc(bits; normal, power, rotate, rescale))"
    }

    fn build(p: &Params, seed: u64, dim: usize) -> Result<Self> {
        let bits: f32 = get(p, "bits")?;
        let given: Option<f32> = p.get("power").map(|_| get(p, "power")).transpose()?;
        let ideas = Ideas {
            power: given.unwrap_or(Self::default_power(bits, false)),
            centroids: get_or(p, "centroids", MAX_CENTROIDS)?,
            correct: get_or(p, "correct", true)?,
            rotate: get_or(p, "rotate", true)?,
            rescale: get_or(p, "rescale", true)?,
            manifolds: get_or(p, "manifolds", 0)?,
        };
        let max_bits = get_or(p, "max_bits", CodeLayout::MAX_BITS)?;
        let expected_rows = get_or(p, "expected_rows", 0)?;
        let picked = [1].into_iter().chain(manifold_gate::COUNTS);
        let counts = if ideas.manifolds == 0 { picked.collect() } else { vec![ideas.manifolds] };
        let serving = counts
            .into_iter()
            .map(|manifolds| {
                let ideas = Ideas { manifolds, ..ideas };
                Ok((manifolds, Self::pipeline(bits, max_bits, ideas, seed, dim)?))
            })
            .collect::<Result<_>>()?;
        let auto_power = given.is_none();
        let refit = Refit { bits, max_bits, ideas, seed, dim, auto_power, expected_rows };
        Ok(Self { serving, refit })
    }

    fn fit(&self, vectors: ArrayView2<f32>, queries: Option<ArrayView2<f32>>) -> Vec<u8> {
        let r = &self.refit;
        let mut ideas = r.ideas;
        if r.auto_power {
            ideas.power = Self::default_power(r.bits, varying_norms(vectors));
        }
        let mut model = Vec::new();
        if ideas.manifolds == 0 {
            ideas.manifolds = r.pick_manifolds(vectors);
            put_len(&mut model, ideas.manifolds);
        }
        let pipeline = Self::pipeline(r.bits, r.max_bits, ideas, r.seed, r.dim)
            .expect("checked at build");
        model.extend(pipeline.fit(vectors, queries));
        model
    }

    fn encode(&self, model: &[u8], vectors: ArrayView2<f32>) -> Vec<Vec<u8>> {
        let (_, pipeline, model) = self.serving(model);
        pipeline.encode(model, vectors)
    }

    fn reconstruct(&self, model: &[u8], codes: &[&[u8]]) -> Array2<f32> {
        let (_, pipeline, model) = self.serving(model);
        pipeline.reconstruct(model, codes, None)
    }

    fn score(&self, model: &[u8], queries: ArrayView2<f32>, codes: &[&[u8]]) -> Array2<f32> {
        let (_, pipeline, model) = self.serving(model);
        pipeline.score(model, queries, codes, None)
    }

    /// `manifolds 4`, when `fit` picked the count.
    fn fit_note(&self, model: &[u8]) -> Option<String> {
        (self.serving.len() > 1).then(|| format!("manifolds {}", self.serving(model).0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math;
    use crate::util::testing::{assert_close, local_subspaces, params, refs, with_variances};
    use ndarray::Array2;
    use serde_json::{json, Value};

    fn tieredq(pairs: &[(&str, Value)], dim: usize) -> Result<TieredQ> {
        TieredQ::build(&params(pairs), 1, dim)
    }

    /// Clustered data: eight offset blobs over a decaying spectrum.
    fn blobs(n: usize, seed: u64) -> Array2<f32> {
        let variances: Vec<f32> = (0..12).map(|j| 0.7f32.powi(j)).collect();
        let mut v = with_variances(n, &variances, seed);
        for (i, mut row) in v.rows_mut().into_iter().enumerate() {
            row[i % 8] += 4.0;
        }
        v
    }

    /// The ablation ladder, all ideas off to all on.
    const LADDER: [&[(&str, bool)]; 5] = [
        &[("correct", false), ("rotate", false), ("rescale", false)],
        &[("rotate", false), ("rescale", false)],
        &[("rescale", false)],
        &[("rotate", false)],
        &[],
    ];

    fn rung(bits: f32, switches: &[(&'static str, bool)], centroids: usize) -> Vec<(&'static str, Value)> {
        let mut out = vec![("bits", json!(bits)), ("centroids", json!(centroids))];
        out.extend(switches.iter().map(|&(k, on)| (k, json!(on))));
        out
    }

    #[test]
    fn rejects_bad_params() {
        assert!(tieredq(&[("bits", json!(0))], 8).is_err());
        assert!(tieredq(&[("bits", json!(2)), ("centroids", json!(1))], 8).is_err());
        assert!(tieredq(&[("bits", json!(2)), ("centroids", json!(257))], 8).is_err());
        assert!(tieredq(&[("bits", json!(2)), ("centroids", json!(0))], 8).is_err()); // correct needs them
        assert!(tieredq(&[("bits", json!(2)), ("centroids", json!(0)), ("correct", json!(false))], 8).is_ok());
        assert!(tieredq(&[("bits", json!(2)), ("power", json!(-1))], 8).is_err());
        assert!(tieredq(&[("bits", json!(2))], 8).is_ok());
    }

    #[test]
    fn default_power_follows_the_rate_and_the_rows() {
        assert_eq!(TieredQ::default_power(0.25, false), 1.0);
        assert_eq!(TieredQ::default_power(0.75, false), 1.25);
        assert_eq!(TieredQ::default_power(4.0, false), 1.5);
        for bits in [0.5, 1.0, 4.0] {
            assert_eq!(TieredQ::default_power(bits, true), 0.5);
        }
    }

    /// Rows scaled by varying factors vary in norm; the same rows at unit norm do not.
    #[test]
    fn varying_norms_are_detected() {
        let mut v = blobs(500, 7);
        for (i, mut row) in v.rows_mut().into_iter().enumerate() {
            row *= 0.5 + (i % 7) as f32 * 0.25;
        }
        assert!(varying_norms(v.view()));
        for mut row in v.rows_mut() {
            let norm = row.dot(&row).sqrt();
            row /= norm;
        }
        assert!(!varying_norms(v.view()));
    }

    /// Without a `power`, fit picks the rows' power: the model is the one fitted at that power
    /// given explicitly, and the serving pipeline decodes it.
    #[test]
    fn automatic_power_fits_the_rows_power() {
        let mut v = blobs(600, 8);
        for (i, mut row) in v.rows_mut().into_iter().enumerate() {
            row *= 0.5 + (i % 7) as f32 * 0.25;
        }
        assert!(varying_norms(v.view()));
        let auto = tieredq(&[("bits", json!(4)), ("centroids", json!(8))], 12).unwrap();
        let given = tieredq(&[("bits", json!(4)), ("centroids", json!(8)), ("power", json!(0.5))], 12).unwrap();
        let default = tieredq(&[("bits", json!(4)), ("centroids", json!(8)), ("power", json!(1.5))], 12).unwrap();
        let model = auto.fit(v.view(), None);
        assert_eq!(model, given.fit(v.view(), None));
        assert_ne!(model, default.fit(v.view(), None));
        assert_eq!(auto.encode(&model, v.view()), given.encode(&model, v.view()));
    }

    /// Every rung of the ladder scores exactly against its own reconstruction.
    #[test]
    fn every_rung_scores_against_its_reconstruction() {
        let v = blobs(400, 2);
        let q: Array2<f32> = math::gaussian(&mut math::seed(3), (6, 12));
        for switches in LADDER {
            let codec = tieredq(&rung(2.0, switches, 8), 12).unwrap();
            let model = codec.fit(v.view(), None);
            let codes = codec.encode(&model, v.view());
            let r = refs(&codes);
            let recon = codec.reconstruct(&model, &r);
            assert_close(&codec.score(&model, q.view(), &r), &q.dot(&recon.t()), 1e-3);
        }
    }

    /// The code is the centroid byte, the correction, the 2-bit budget, and the factor.
    #[test]
    fn code_size_adds_the_per_vector_fields() {
        let v = blobs(400, 4);
        let codec = tieredq(&[("bits", json!(2)), ("centroids", json!(8))], 12).unwrap();
        let model = codec.fit(v.view(), None);
        assert_eq!(codec.encode(&model, v.view())[0].len(), 1 + 4 + 24 / 8 + 4);
    }

    /// On clustered data with queries that follow it, the centroid correction cuts the
    /// inner-product error.
    #[test]
    fn correction_cuts_score_error_on_clustered_data() {
        let v = blobs(2000, 5);
        let q = blobs(50, 6);
        let exact = q.dot(&v.t());
        let err = |correct: bool| {
            let pairs = rung(1.0, &[("correct", correct), ("rotate", false), ("rescale", false)], 8);
            let codec = tieredq(&pairs, 12).unwrap();
            let model = codec.fit(v.view(), None);
            let codes = codec.encode(&model, v.view());
            (&codec.score(&model, q.view(), &refs(&codes)) - &exact).mapv(|x| x * x).mean().unwrap()
        };
        let (plain, corrected) = (err(false), err(true));
        assert!(corrected < plain, "corrected {corrected} vs plain {plain}");
    }

    #[test]
    fn rejects_bad_manifold_counts() {
        assert!(tieredq(&[("bits", json!(2)), ("manifolds", json!(17))], 8).is_err());
        assert!(tieredq(&[("bits", json!(2)), ("manifolds", json!(16))], 8).is_ok());
        assert!(tieredq(&[("bits", json!(2)), ("manifolds", json!(0))], 8).is_ok());
    }

    /// Manifolds share the centroid byte, so they add none to a row; without centroids they
    /// take one. Either way the scores match the reconstruction.
    #[test]
    fn manifolds_share_the_centroid_byte() {
        let v = blobs(800, 9);
        let q: Array2<f32> = math::gaussian(&mut math::seed(3), (6, 12));
        let row_bytes = |centroids: usize, manifolds: usize| {
            let codec = tieredq(&[("bits", json!(2)), ("centroids", json!(centroids)),
                ("correct", json!(centroids > 0)), ("manifolds", json!(manifolds))], 12).unwrap();
            let model = codec.fit(v.view(), None);
            let codes = codec.encode(&model, v.view());
            let r = refs(&codes);
            let recon = codec.reconstruct(&model, &r);
            assert_close(&codec.score(&model, q.view(), &r), &q.dot(&recon.t()), 1e-3);
            codes[0].len()
        };
        assert_eq!(row_bytes(16, 4), row_bytes(16, 1));
        assert_eq!(row_bytes(0, 4), row_bytes(0, 1) + 1);
    }

    /// A picked count is stored with the model, which then serves like one fitted at that count.
    #[test]
    fn automatic_manifolds_serve_the_picked_count() {
        let v = local_subspaces(8192, 12, 10);
        for (expected_rows, picks_several) in [(1_000, false), (100_000_000, true)] {
            let auto = tieredq(&[("bits", json!(2)), ("manifolds", json!(0)),
                ("expected_rows", json!(expected_rows))], 12).unwrap();
            let model = auto.fit(v.view(), None);
            let (picked, _, inner) = auto.serving(&model);
            assert_eq!(picked > 1, picks_several, "picked {picked}");
            assert_eq!(auto.fit_note(&model), Some(format!("manifolds {picked}")));
            let given = tieredq(&[("bits", json!(2)), ("manifolds", json!(picked))], 12).unwrap();
            assert_eq!(inner, given.fit(v.view(), None));
            assert_eq!(auto.encode(&model, v.view()), given.encode(inner, v.view()));
        }
    }
}
