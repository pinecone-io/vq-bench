//! k-means clustering for learned-codebook rounders. Training is delegated to
//! linfa-clustering (k-means++ init, Lloyd iterations); assignment stays in-house.

use linfa::traits::Fit;
use linfa::DatasetBase;
use linfa_clustering::{KMeans, KMeansInit};
use ndarray::{s, Array1, Array2, ArrayView2, Axis};
use rayon::prelude::*;
use rand_xoshiro::rand_core::{RngCore, SeedableRng};
use rand_xoshiro::Xoshiro256Plus;

use super::linalg::matmul;

/// Index of the nearest centroid (squared L2) for each point. Uses
/// `‖p−c‖² = ‖p‖² − 2⟨p,c⟩ + ‖c‖²` and drops the per-point `‖p‖²` (constant in `c`),
/// so the argmin is over `‖c‖² − 2⟨p,c⟩`.
pub fn nearest_centroid(points: ArrayView2<f32>, centroids: ArrayView2<f32>) -> Array1<u32> {
    let norms: Vec<f32> = centroids.rows().into_iter().map(|c| c.dot(&c)).collect();
    Array1::from(assign(points, centroids.t(), &norms))
}

/// Nearest-centroid assignment via one matrix multiplication over a bounded row block.
fn assign(points: ArrayView2<f32>, transposed: ArrayView2<f32>, norms: &[f32]) -> Vec<u32> {
    let dots = matmul(points, transposed);
    dots.outer_iter().map(|row| {
        let mut best = 0usize;
        let mut best_val = f32::INFINITY;
        for (k, &dot) in row.iter().enumerate() {
            let val = norms[k] - 2.0 * dot;
            if val < best_val {
                best_val = val;
                best = k;
            }
        }
        best as u32
    }).collect()
}

/// Lloyd training with bounded, parallel GEMM assignment and input-order centroid sums.
/// Seeded distinct-row init, one restart; the codebook is the same for every thread count.
pub fn lloyd_kmeans_blocked(
    points: ArrayView2<f32>, k: usize, iters: usize, seed_val: u64,
) -> Array2<f32> {
    const BLOCK_ROWS: usize = 256;
    let n = points.nrows();
    let d = points.ncols();
    assert!(n > 0 && k > 0);
    let order = super::permutation(&mut super::seed(seed_val), n);
    let initial: Vec<usize> = (0..k).map(|i| order[i % n]).collect();
    let mut centroids = points.select(Axis(0), &initial);
    let mut previous = Vec::new();
    let starts: Vec<usize> = (0..n).step_by(BLOCK_ROWS).collect();
    for _ in 0..iters {
        let norms: Vec<f32> = centroids.rows().into_iter().map(|c| c.dot(&c)).collect();
        let transposed = centroids.t().as_standard_layout().to_owned();
        let blocks: Vec<Vec<u32>> = starts.par_iter().map(|&start| {
            assign(points.slice(s![start..(start + BLOCK_ROWS).min(n), ..]),
                transposed.view(), &norms)
        }).collect();
        let ids: Vec<u32> = blocks.into_iter().flatten().collect();
        if ids == previous { break; }
        let mut members = vec![Vec::new(); k];
        for (i, &id) in ids.iter().enumerate() {
            members[id as usize].push(i);
        }
        // Independent clusters preserve the summation order for every worker count.
        let updated: Vec<Vec<f32>> = members.par_iter().enumerate().map(|(c, rows)| {
            if rows.is_empty() { return centroids.row(c).to_vec(); }
            let mut sums = vec![0.0f64; d];
            for &i in rows {
                for (sum, &value) in sums.iter_mut().zip(points.row(i)) {
                    *sum += f64::from(value);
                }
            }
            sums.into_iter().map(|sum| (sum / rows.len() as f64) as f32).collect()
        }).collect();
        centroids = Array2::from_shape_vec((k, d), updated.into_iter().flatten().collect()).unwrap();
        previous = ids;
    }
    centroids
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
    fn blocked_lloyd_is_independent_of_thread_count() {
        let x = math::gaussian(&mut math::seed(7), (1500, 64));
        let train = |threads| rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
            .install(|| lloyd_kmeans_blocked(x.view(), 16, 10, 5));
        assert_eq!(train(1), train(4));
    }

    #[test]
    fn same_seed_same_codebook() {
        let x = math::gaussian(&mut math::seed(3), (2_000, 4));
        assert_eq!(lloyd_kmeans(x.view(), 16, 10, 5), lloyd_kmeans(x.view(), 16, 10, 5));
    }
}

/// Scalar Lloyd-Max codebook of `k` sorted levels for `values`, iterated on sorted data
/// (cells are contiguous runs, so each step is exact) until the levels move less than
/// `1e-7` of the spread or `iters` steps pass.
///
/// Lloyd cannot move levels past each other in 1-d, so the start decides the optimum it
/// reaches. It starts from the Gaussian optimum at the sample's mean and std (the caller's
/// input is principal components): the Lloyd-Max table up to 256 levels, and beyond it the
/// high-rate optimum, whose level density `f^(1/3)` is the density of `N(mu, 3 sigma^2)`.
/// Equal-mass quantiles, the obvious distribution-free start, leave 256-level codebooks
/// 3-6x above the optimum: their density `f` starves the tails, which Lloyd refills only
/// over ~1e5 steps.
pub fn lloyd_1d(values: &[f32], k: usize, iters: usize) -> Vec<f32> {
    assert!(k >= 1 && !values.is_empty(), "lloyd_1d needs k >= 1 and data");
    let mut x: Vec<f64> = values.iter().map(|&v| v as f64).collect();
    x.sort_by(f64::total_cmp);
    let n = x.len();
    let mut prefix = vec![0.0f64; n + 1];
    for (i, &v) in x.iter().enumerate() {
        prefix[i + 1] = prefix[i] + v;
    }
    let mean = |lo: usize, hi: usize| (prefix[hi] - prefix[lo]) / (hi - lo) as f64;
    let mu = prefix[n] / n as f64;
    let sigma = (x.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / n as f64).sqrt();
    let mut levels: Vec<f64> = if k.is_power_of_two() && k <= 256 {
        crate::codebooks::lloyd_max_normal(k)
            .iter()
            .map(|&l| mu + sigma * l as f64)
            .collect()
    } else {
        let spread = 3f64.sqrt() * sigma;
        (0..k)
            .map(|c| mu + spread * normal_quantile((c as f64 + 0.5) / k as f64))
            .collect()
    };
    let mut bounds = vec![0usize; k + 1];
    bounds[k] = n;
    let tol = 1e-7 * (x[n - 1] - x[0]).max(f64::MIN_POSITIVE);
    for _ in 0..iters {
        for c in 1..k {
            let cut = 0.5 * (levels[c - 1] + levels[c]);
            bounds[c] = x.partition_point(|&v| v < cut);
        }
        let mut moved = 0.0f64;
        for c in 0..k {
            if bounds[c + 1] > bounds[c] {
                let next = mean(bounds[c], bounds[c + 1]);
                moved = moved.max((next - levels[c]).abs());
                levels[c] = next;
            }
        }
        if moved < tol {
            break;
        }
    }
    levels.iter().map(|&v| v as f32).collect()
}

/// Inverse standard normal CDF for `p` in (0, 1) (Acklam's rational approximation,
/// relative error below 1.2e-9).
#[allow(clippy::excessive_precision)]
fn normal_quantile(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.383577518672690e2,
        -3.066479806614716e1,
        2.506628277459239,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996,
        3.754408661907416,
    ];
    let tail = |q: f64| {
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    if p < 0.02425 {
        tail((-2.0 * p.ln()).sqrt())
    } else if p > 1.0 - 0.02425 {
        -tail((-2.0 * (1.0 - p).ln()).sqrt())
    } else {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    }
}

#[cfg(test)]
mod lloyd_1d_tests {
    use super::*;

    /// On a large N(0,1) sample the fitted levels approach the canonical Lloyd-Max table.
    #[test]
    fn matches_the_gaussian_lloyd_max_levels() {
        let g = crate::math::gaussian(&mut crate::math::seed(1), (200_000, 1));
        let v: Vec<f32> = g.iter().copied().collect();
        for b in 1..=4 {
            let got = lloyd_1d(&v, 1 << b, 500);
            let want = crate::codebooks::lloyd_max_normal(1 << b);
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 0.02, "b={b}: {got:?} vs {want:?}");
            }
        }
    }

    /// Held-out distortion of sorted `levels` on `test`.
    fn mse(levels: &[f32], test: &[f32]) -> f64 {
        let q = |z: f32| levels[crate::codebooks::nearest(levels, z)];
        test.iter()
            .map(|&z| ((z - q(z)) as f64).powi(2))
            .sum::<f64>()
            / test.len() as f64
    }

    /// At 8 bits the fitted codebook is within a few percent of the Lloyd-Max optimum on
    /// held-out data, at the iteration budget `CastAlloc` uses. An equal-mass quantile
    /// start left it 3-6x above.
    #[test]
    fn eight_bit_codebook_is_near_lloyd_max() {
        let normal = |s, n| {
            crate::math::gaussian(&mut crate::math::seed(s), (n, 1))
                .into_raw_vec_and_offset()
                .0
        };
        let (train, test): (Vec<f32>, Vec<f32>) = (normal(1, 100_000), normal(2, 500_000));
        let opt = mse(&crate::codebooks::lloyd_max_normal(256), &test);
        let r = mse(&lloyd_1d(&train, 256, 200), &test) / opt;
        assert!(r < 1.05, "256-level codebook at {r:.3}x Lloyd-Max");
    }

    /// Past the table (here 10 bits), the start is the high-rate optimum; the codebook
    /// lands near the Panter-Dite distortion `sqrt(3) pi / 2 / k^2`.
    #[test]
    fn ten_bit_codebook_is_near_panter_dite() {
        let normal = |s, n| {
            crate::math::gaussian(&mut crate::math::seed(s), (n, 1))
                .into_raw_vec_and_offset()
                .0
        };
        let (train, test): (Vec<f32>, Vec<f32>) = (normal(3, 400_000), normal(4, 500_000));
        let k = 1024;
        let l = lloyd_1d(&train, k, 200);
        assert_eq!(l.len(), k);
        assert!(l.windows(2).all(|w| w[0] <= w[1]));
        let pd = 3f64.sqrt() * std::f64::consts::PI / 2.0 / (k * k) as f64;
        let r = mse(&l, &test) / pd;
        assert!(r < 1.05, "1024-level codebook at {r:.3}x Panter-Dite");
    }

    #[test]
    fn normal_quantile_inverts_known_points() {
        for (p, z) in [
            (0.5, 0.0),
            (0.975, 1.959963984540054),
            (0.001, -3.090232306167813),
        ] {
            assert!(
                (normal_quantile(p) - z).abs() < 1e-8,
                "{p}: {}",
                normal_quantile(p)
            );
        }
    }

    #[test]
    fn levels_are_sorted_and_count_is_k() {
        let v = [3.0f32, 1.0, 2.0, 2.0, 9.0, -4.0];
        let l = lloyd_1d(&v, 4, 100);
        assert_eq!(l.len(), 4);
        assert!(l.windows(2).all(|w| w[0] <= w[1]), "{l:?}");
    }
}
