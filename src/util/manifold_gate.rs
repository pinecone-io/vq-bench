//! How many local PCA models pay for themselves: the bytes per vector they save, against the
//! model bytes they add (TieredQ's `select_auto_manifolds`, TieredQ #85).
//!
//! Local axes are fitted on one part of the sample and judged on the other, since each extra
//! PCA overfits its smaller share of rows. The held-out distortion they reach at the bit budget
//! is then read off the single model's own rate-distortion curve as an equivalent budget.

use ndarray::{Array2, ArrayView2, Axis};

use crate::math;
use crate::primitives::LM_GAIN;

/// Candidate counts, tried in order.
pub(crate) const COUNTS: [usize; 3] = [2, 4, 8];
/// Below this many database rows no extra model is worth its bytes.
const MIN_DATABASE_ROWS: usize = 32_768;
const MIN_FIT_ROWS_PER_MANIFOLD: usize = 1024;
/// Rows the gate looks at, and those its k-means trains on.
const MAX_ROWS: usize = 32_768;
const MAX_KMEANS_ROWS: usize = 2048;
/// One row in this many is held out.
const HELD_OUT_DIVISOR: usize = 4;
/// Centroids shared by every candidate; candidates group them into regions.
const CENTROIDS: usize = 32;
/// A count must save at least this many net bytes per vector to replace a smaller one.
const MIN_NET_BYTES: f64 = 0.25;
/// Data saving no more than this at one count is locally isotropic: stop looking.
const ISOTROPIC_BYTES: f64 = 0.15;

/// The rate the manifolds would serve, and the database that shares their model bytes.
pub(crate) struct ManifoldGate {
    pub(crate) bits_per_vector: usize,
    pub(crate) max_bits: u8,
    pub(crate) database_rows: usize,
    pub(crate) seed: u64,
}

/// A PCA of some fit rows, as the gate needs it.
struct Spectrum {
    /// Bit-allocation steps `(coordinate, bits before the step)`, best first.
    steps: Vec<(usize, usize)>,
    /// Held-out energy along each axis, summed over rows.
    held_energy: Vec<f64>,
}

impl Spectrum {
    fn new(fit: ArrayView2<f32>, held: ArrayView2<f32>, max_bits: u8) -> Self {
        let mean = fit.mean_axis(Axis(0)).expect("fit rows");
        let covariance = math::second_moment((&fit - &mean).view());
        let (variances, axes) = math::symmetric_eigen(covariance.view());
        let projected = math::matmul((&held - &mean).view(), axes.view());
        let held_energy = projected
            .columns()
            .into_iter()
            .map(|c| c.iter().map(|&x| f64::from(x).powi(2)).sum())
            .collect();
        // Gains fall with the bits already spent, so sorting all of them is the greedy order.
        let mut gains: Vec<(f32, (usize, usize))> = variances
            .iter()
            .enumerate()
            .filter(|(_, &v)| v > 0.0)
            .flat_map(|(j, &v)| (0..max_bits as usize).map(move |b| (v * LM_GAIN[b], (j, b))))
            .collect();
        gains.sort_by(|a, b| b.0.total_cmp(&a.0));
        Self { steps: gains.into_iter().map(|(_, step)| step).collect(), held_energy }
    }

    /// Held-out distortion after `0..=steps` bits.
    fn curve(&self) -> Vec<f64> {
        let mut left: f64 = self.held_energy.iter().sum();
        let mut curve = vec![left];
        for &(j, b) in &self.steps {
            left = (left - self.held_energy[j] * f64::from(LM_GAIN[b])).max(0.0);
            curve.push(left);
        }
        curve
    }

    fn distortion(&self, bits: usize) -> f64 {
        let curve = self.curve();
        curve[bits.min(curve.len() - 1)]
    }

    /// Bits each axis gets under a budget of `bits`.
    fn widths(&self, bits: usize) -> Vec<u8> {
        let mut widths = vec![0; self.held_energy.len()];
        for &(j, _) in self.steps.iter().take(bits) {
            widths[j] += 1;
        }
        widths
    }
}

/// The (fractional) budget at which the falling `curve` reaches `distortion`.
fn equivalent_bits(curve: &[f64], distortion: f64) -> f64 {
    let at = curve.partition_point(|&d| d > distortion);
    if at == 0 || at == curve.len() {
        return at.min(curve.len() - 1) as f64;
    }
    let (before, after) = (curve[at - 1], curve[at]);
    (at - 1) as f64 + (before - distortion) / (before - after)
}

/// The ids of `0..labels.len()` holding each label.
fn members(labels: impl Iterator<Item = usize>, count: usize) -> Vec<Vec<usize>> {
    let mut out = vec![Vec::new(); count];
    for (i, label) in labels.enumerate() {
        out[label].push(i);
    }
    out
}

impl ManifoldGate {
    /// The count in `1, 2, 4, 8` with the fewest total bytes per vector at the distortion a
    /// single model reaches. `model_bytes` sizes a whole model from its regions' bit widths.
    pub(crate) fn select(
        &self,
        vectors: ArrayView2<f32>,
        model_bytes: impl Fn(&[Vec<u8>]) -> usize,
    ) -> usize {
        let fit_rows = vectors.nrows();
        if self.database_rows < MIN_DATABASE_ROWS || fit_rows < 2 * MIN_FIT_ROWS_PER_MANIFOLD {
            return 1;
        }
        let order = math::permutation(&mut math::seed(self.seed), vectors.nrows());
        let sample = vectors.select(Axis(0), &order[..order.len().min(MAX_ROWS)]);
        let (held, fit) = sample.view().split_at(Axis(0), sample.nrows() / HELD_OUT_DIVISOR);
        let kmeans_rows = fit.nrows().min(MAX_KMEANS_ROWS);
        let (kmeans_fit, _) = fit.split_at(Axis(0), kmeans_rows);
        let centroids = math::lloyd_kmeans(kmeans_fit, CENTROIDS, 10, self.seed);
        let residual = |rows: ArrayView2<f32>| -> (Vec<usize>, Array2<f32>) {
            let nearest = math::nearest_centroid(rows, centroids.view());
            let labels: Vec<usize> = nearest.iter().map(|&c| c as usize).collect();
            let residual = &rows - &centroids.select(Axis(0), &labels);
            (labels, residual)
        };
        let (fit_labels, fit) = residual(fit);
        let (held_labels, held) = residual(held);

        let single = Spectrum::new(fit.view(), held.view(), self.max_bits);
        let single_curve = single.curve();
        let single_bytes = model_bytes(&[single.widths(self.bits_per_vector)]) as f64;
        let (mut best_count, mut best_net) = (1, MIN_NET_BYTES);
        for count in COUNTS {
            if vectors.nrows() < count * MIN_FIT_ROWS_PER_MANIFOLD {
                break;
            }
            let regions = math::lloyd_kmeans(centroids.view(), count, 15, self.seed);
            let region_of = math::nearest_centroid(centroids.view(), regions.view());
            let fit_rows = members(fit_labels.iter().map(|&c| region_of[c] as usize), count);
            let held_rows = members(held_labels.iter().map(|&c| region_of[c] as usize), count);
            if fit_rows.iter().any(|rows| rows.len() < 2) {
                continue;
            }
            let local: Vec<Spectrum> = fit_rows
                .iter()
                .zip(&held_rows)
                .map(|(f, h)| {
                    let (f, h) = (fit.select(Axis(0), f), held.select(Axis(0), h));
                    Spectrum::new(f.view(), h.view(), self.max_bits)
                })
                .collect();
            let distortion: f64 = local.iter().map(|s| s.distortion(self.bits_per_vector)).sum();
            let bits = equivalent_bits(&single_curve, distortion);
            let saved = (bits - self.bits_per_vector as f64) / 8.0;
            let widths: Vec<Vec<u8>> =
                local.iter().map(|s| s.widths(self.bits_per_vector)).collect();
            let added = (model_bytes(&widths) as f64 - single_bytes) / self.database_rows as f64;
            if saved - added > best_net {
                (best_count, best_net) = (count, saved - added);
            }
            if saved <= ISOTROPIC_BYTES {
                break;
            }
        }
        best_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::testing::local_subspaces;

    const DIM: usize = 16;

    fn gate(database_rows: usize) -> ManifoldGate {
        ManifoldGate { bits_per_vector: 2 * DIM, max_bits: 8, database_rows, seed: 1 }
    }

    fn pca_bytes(widths: &[Vec<u8>]) -> usize {
        widths.len() * 4 * DIM * DIM
    }

    #[test]
    fn local_subspaces_are_worth_several_models() {
        assert!(gate(1_000_000).select(local_subspaces(8192, DIM, 3).view(), pca_bytes) >= 4);
    }

    #[test]
    fn isotropic_rows_small_databases_and_costly_models_keep_one() {
        let isotropic = math::gaussian(&mut math::seed(4), (8192, DIM));
        assert_eq!(gate(1_000_000).select(isotropic.view(), pca_bytes), 1);
        let v = local_subspaces(8192, DIM, 3);
        assert_eq!(gate(10_000).select(v.view(), pca_bytes), 1);
        assert_eq!(gate(1_000_000).select(v.view(), |w| w.len() * 100_000_000), 1);
    }

    #[test]
    fn equivalent_bits_inverts_the_curve() {
        let curve = [8.0, 4.0, 2.0, 1.0];
        assert_eq!(equivalent_bits(&curve, 9.0), 0.0);
        assert_eq!(equivalent_bits(&curve, 4.0), 1.0);
        assert_eq!(equivalent_bits(&curve, 3.0), 1.5);
        assert_eq!(equivalent_bits(&curve, 0.5), 3.0);
    }
}
