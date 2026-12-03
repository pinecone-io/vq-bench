//! k-means clustering for learned-codebook rounders. Training is delegated to
//! linfa-clustering (k-means++ init, Lloyd iterations); assignment stays in-house.

use linfa::traits::Fit;
use linfa::DatasetBase;
use linfa_clustering::{KMeans, KMeansInit};
use ndarray::{Array1, Array2, ArrayView2};
use rand_xoshiro::rand_core::{RngCore, SeedableRng};
use rand_xoshiro::Xoshiro256Plus;

use super::linalg::matmul;

/// Index of the nearest centroid (squared L2) for each point. Uses
/// `‖p−c‖² = ‖p‖² − 2⟨p,c⟩ + ‖c‖²` and drops the per-point `‖p‖²` (constant in `c`),
/// so the argmin is over `‖c‖² − 2⟨p,c⟩`.
pub fn nearest_centroid(points: ArrayView2<f32>, centroids: ArrayView2<f32>) -> Array1<u32> {
    let dots = matmul(points, centroids.t()); // (n × k)
    let cnorm: Array1<f32> = centroids.rows().into_iter().map(|c| c.dot(&c)).collect();
    dots.outer_iter()
        .map(|row| {
            let mut best = 0usize;
            let mut best_val = f32::INFINITY;
            for (k, &d) in row.iter().enumerate() {
                let val = cnorm[k] - 2.0 * d;
                if val < best_val {
                    best_val = val;
                    best = k;
                }
            }
            best as u32
        })
        .collect()
}

/// `k`-centroid codebook (`k × d`) over `points`, trained by linfa-clustering from a
/// k-means++ init with up to `iters` Lloyd rounds. Deterministic given `seed_val`.
/// Random-point init left 256-centroid 1-d codebooks at ~7.6x the Lloyd-Max distortion
/// (clumped centroids that Lloyd rounds cannot pull apart); k-means++ brings that to ~1.3x.
pub fn lloyd_kmeans(points: ArrayView2<f32>, k: usize, iters: usize, seed_val: u64) -> Array2<f32> {
    let mut rng = Xoshiro256Plus::seed_from_u64(seed_val); // determinism from the harness seed
    let init = kmeans_plusplus(points, k, &mut rng);
    let data = DatasetBase::from(points.to_owned()); // unsupervised: records only
    let model = KMeans::params_with_rng(k, rng)
        .init_method(KMeansInit::Precomputed(init))
        .max_n_iterations(iters as u64)
        .n_runs(1) // single run, matching the old one-shot behavior
        .fit(&data)
        .expect("k-means fit");
    model.centroids().to_owned()
}

/// k-means++ seeding in O(n k d): each point keeps its squared distance to the nearest
/// chosen centroid, updated against the newest one only. (linfa's own k-means++ rescans
/// every chosen centroid per step, O(n k^2 d).)
fn kmeans_plusplus(points: ArrayView2<f32>, k: usize, rng: &mut Xoshiro256Plus) -> Array2<f32> {
    let n = points.nrows();
    let uniform = |rng: &mut Xoshiro256Plus| (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let mut centroids = Array2::zeros((k, points.ncols()));
    let mut pick = ((uniform(rng) * n as f64) as usize).min(n - 1);
    let mut dists = Array1::from_elem(n, f64::INFINITY);
    for c in 0..k {
        centroids.row_mut(c).assign(&points.row(pick));
        let new = points.row(pick);
        for (d, p) in dists.iter_mut().zip(points.rows()) {
            let e: f64 = p.iter().zip(new.iter()).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            *d = d.min(e);
        }
        let total: f64 = dists.sum();
        if total <= 0.0 {
            pick = ((uniform(rng) * n as f64) as usize).min(n - 1);
            continue;
        }
        let mut r = uniform(rng) * total;
        pick = n - 1;
        for (i, &d) in dists.iter().enumerate() {
            if r < d {
                pick = i;
                break;
            }
            r -= d;
        }
    }
    centroids
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math;

    /// Held-out distortion of a 256-centroid codebook on a 1-d standard normal, as a
    /// ratio to the Panter-Dite (high-rate Lloyd-Max) value sqrt(3) pi / 2 * 4^-8.
    fn ratio_1d(seed: u64) -> f64 {
        let train = math::gaussian(&mut math::seed(1), (12_500, 1));
        let test = math::gaussian(&mut math::seed(2), (12_500, 1));
        let centroids = lloyd_kmeans(train.view(), 256, 25, seed);
        let assign = nearest_centroid(test.view(), centroids.view());
        let mse: f64 = test
            .column(0)
            .iter()
            .zip(&assign)
            .map(|(&x, &a)| ((x - centroids[[a as usize, 0]]) as f64).powi(2))
            .sum::<f64>()
            / test.nrows() as f64;
        let lloyd_max = 3f64.sqrt() * std::f64::consts::PI / 2.0 / 4f64.powi(8);
        mse / lloyd_max
    }

    #[test]
    fn one_dim_codebook_is_near_lloyd_max() {
        let r = ratio_1d(7);
        assert!(r < 2.5, "1-d codebook at {r:.2}x Lloyd-Max (random init gives ~5.5x)");
    }

    #[test]
    fn same_seed_same_codebook() {
        let x = math::gaussian(&mut math::seed(3), (2_000, 4));
        assert_eq!(lloyd_kmeans(x.view(), 16, 10, 5), lloyd_kmeans(x.view(), 16, 10, 5));
    }
}
