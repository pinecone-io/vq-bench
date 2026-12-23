//! faer-backed linear algebra over ndarray matrices.

use faer::{Mat, MatRef, Side};
use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2, Axis};
use rayon::prelude::*;

/// Borrow a contiguous row-major slice as a faer matrix view.
fn as_faer(data: &[f32], nrows: usize, ncols: usize) -> MatRef<'_, f32> {
    MatRef::from_row_major_slice(data, nrows, ncols)
}

/// Copy a faer matrix into an ndarray.
fn from_faer(m: MatRef<'_, f32>) -> Array2<f32> {
    Array2::from_shape_fn((m.nrows(), m.ncols()), |(i, j)| m[(i, j)])
}

/// `(1 x cols)` product of one row with `b`, walking `b` along its contiguous axis: a single
/// query skips the packing (and, for a transposed `b`, the copy) a GEMM would spend on it.
fn row_matmul(row: ArrayView1<f32>, b: ArrayView2<f32>) -> Array2<f32> {
    if b.t().is_standard_layout() {
        let row = row.as_standard_layout();
        return b.columns().into_iter().map(|column| row.dot(&column)).collect::<Array1<f32>>()
            .insert_axis(Axis(0));
    }
    let mut out = Array1::zeros(b.ncols());
    for (&weight, b_row) in row.iter().zip(b.rows()) {
        out.scaled_add(weight, &b_row);
    }
    out.insert_axis(Axis(0))
}

/// Matrix product `a · b`.
pub fn matmul(a: ArrayView2<f32>, b: ArrayView2<f32>) -> Array2<f32> {
    if a.nrows() == 1 {
        return row_matmul(a.row(0), b);
    }
    let a = a.as_standard_layout();
    let b = b.as_standard_layout();
    let fa = as_faer(a.as_slice().unwrap(), a.nrows(), a.ncols());
    let fb = as_faer(b.as_slice().unwrap(), b.nrows(), b.ncols());
    let c: Mat<f32> = fa * fb;
    from_faer(c.as_ref())
}

/// Gram matrix `a^T · a`, `(cols × cols)`. Large batches sum fixed row-block Grams
/// in block order so multi-threaded `fit` stays deterministic across thread counts.
pub fn gram(a: ArrayView2<f32>) -> Array2<f32> {
    const BLOCK_ROWS: usize = 1024;
    let n = a.nrows();
    if n < 2 * BLOCK_ROWS {
        let a = a.as_standard_layout();
        let fa = as_faer(a.as_slice().unwrap(), a.nrows(), a.ncols());
        let c: Mat<f32> = fa.transpose() * fa;
        return from_faer(c.as_ref());
    }
    let starts: Vec<usize> = (0..n).step_by(BLOCK_ROWS).collect();
    let partials: Vec<Array2<f32>> = starts
        .par_iter()
        .map(|&start| {
            let slice = a.slice(s![start..(start + BLOCK_ROWS).min(n), ..]);
            let block = slice.as_standard_layout();
            let fa = as_faer(block.as_slice().unwrap(), block.nrows(), block.ncols());
            let c: Mat<f32> = fa.transpose() * fa;
            from_faer(c.as_ref())
        })
        .collect();
    let mut out = Array2::zeros((a.ncols(), a.ncols()));
    for part in partials {
        out += &part;
    }
    out
}

/// Orthogonal factor `Q` of the QR decomposition of `a`.
pub fn qr_q(a: ArrayView2<f32>) -> Array2<f32> {
    let a = a.as_standard_layout();
    let fa = as_faer(a.as_slice().unwrap(), a.nrows(), a.ncols());
    let q = fa.qr().compute_Q();
    from_faer(q.as_ref())
}

/// Thin SVD `a = U * diag(s) * V^T`. Returns `(U, s, V^T)` with `U` (m x k),
/// `s` (k, descending), `V^T` (k x n), `k = min(m, n)`.
pub fn svd(a: ArrayView2<f32>) -> (Array2<f32>, Array1<f32>, Array2<f32>) {
    let a = a.as_standard_layout();
    let fa = as_faer(a.as_slice().unwrap(), a.nrows(), a.ncols());
    let svd = fa.thin_svd().expect("SVD failed to converge");
    let u = from_faer(svd.U());
    let vt = from_faer(svd.V().transpose());
    let s_diag = svd.S();
    let s = Array1::from_shape_fn(s_diag.dim(), |i| s_diag[i]);
    (u, s, vt)
}

/// Nearest orthogonal matrix to `cross` (orthogonal Procrustes): `U * V^T` from
/// `svd(cross)`, i.e. `argmax_R tr(R^T * cross)` over orthogonal R.
pub fn orthogonal_procrustes(cross: ArrayView2<f32>) -> Array2<f32> {
    let (u, _, vt) = svd(cross);
    matmul(u.view(), vt.view())
}

/// Eigenvalues (descending) and matching eigenvector columns of a symmetric matrix.
pub fn symmetric_eigen(sym: ArrayView2<f32>) -> (Array1<f32>, Array2<f32>) {
    let sym = sym.as_standard_layout();
    let fa = as_faer(sym.as_slice().unwrap(), sym.nrows(), sym.ncols());
    let evd = fa
        .self_adjoint_eigen(Side::Lower)
        .expect("eigendecomposition failed to converge");
    let s = evd.S();
    // faer documents its eigenvalue order as unspecified, so sort rather than reverse.
    let mut order: Vec<usize> = (0..s.dim()).collect();
    order.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
    (
        Array1::from_iter(order.iter().map(|&i| s[i])),
        from_faer(evd.U()).select(Axis(1), &order),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn matmul_matches_hand_product() {
        let a = array![[1., 2., 3.], [4., 5., 6.]];
        let b = array![[1., 0.], [0., 1.], [1., 1.]];
        let c = matmul(a.view(), b.view());
        assert_eq!(c, array![[4., 5.], [10., 11.]]);
    }

    /// `gram` skips the transpose copy `matmul` would make, so it must still agree with it.
    #[test]
    fn gram_matches_matmul_of_the_transpose() {
        let a = array![[1., 2., 3.], [4., 5., 6.]];
        assert_eq!(gram(a.view()), matmul(a.t(), a.view()));
    }

    #[test]
    fn single_row_matmul_matches_the_batch_in_both_layouts() {
        let a = crate::math::gaussian(&mut crate::math::seed(5), (3, 40));
        let b = crate::math::gaussian(&mut crate::math::seed(6), (40, 17));
        let transposed = b.t().as_standard_layout().to_owned();
        let batch = matmul(a.view(), b.view());
        for i in 0..a.nrows() {
            let row = a.slice(s![i..=i, ..]);
            for product in [matmul(row, b.view()), matmul(row, transposed.t())] {
                for (x, y) in product.iter().zip(batch.row(i)) {
                    assert!((x - y).abs() < 1e-4, "{x} vs {y}");
                }
            }
        }
    }

    #[test]
    fn parallel_gram_matches_sequential_and_is_thread_independent() {
        let a = crate::math::gaussian(&mut crate::math::seed(9), (2500, 16));
        let run = |threads| rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
            .install(|| gram(a.view()));
        let g1 = run(1);
        let g4 = run(4);
        assert_eq!(g1, g4);
        let direct = matmul(a.t(), a.view());
        for (x, y) in g4.iter().zip(direct.iter()) {
            assert!((x - y).abs() < 1e-2, "{x} vs {y}");
        }
    }

    /// An indefinite symmetric matrix: descending eigenvalues, orthonormal eigenvectors,
    /// and `U * diag(lambda) * U^T` back to the input.
    #[test]
    fn symmetric_eigen_reconstructs_indefinite_input() {
        let a = array![[2., 1., 0.], [1., -3., 1.], [0., 1., 1.]];
        let (vals, vecs) = symmetric_eigen(a.view());
        assert!(vals[0] >= vals[1] && vals[1] >= vals[2], "descending: {vals}");
        assert!(vals[2] < 0.0, "input is indefinite: {vals}");
        let vtv = matmul(vecs.t(), vecs.view());
        for i in 0..3 {
            for j in 0..3 {
                let expect = if i == j { 1.0 } else { 0.0 };
                assert!((vtv[[i, j]] - expect).abs() < 1e-5, "UᵀU[{i},{j}] = {}", vtv[[i, j]]);
            }
        }
        let scaled = &vecs * &vals.broadcast((3, 3)).unwrap();
        let rebuilt = matmul(scaled.view(), vecs.t());
        for i in 0..3 {
            for j in 0..3 {
                assert!((rebuilt[[i, j]] - a[[i, j]]).abs() < 1e-4, "[{i},{j}] = {}", rebuilt[[i, j]]);
            }
        }
    }

    /// The minimal `±lambda` case: one degenerate singular value, so recovering the signs
    /// from an SVD mixed the two eigenspaces and satisfied no `A * v = lambda * v`.
    #[test]
    fn symmetric_eigen_separates_opposite_eigenvalues() {
        let a = array![[0., 1.], [1., 0.]];
        let (vals, vecs) = symmetric_eigen(a.view());
        assert!((vals[0] - 1.0).abs() < 1e-6, "vals = {vals}");
        assert!((vals[1] + 1.0).abs() < 1e-6, "vals = {vals}");
        let av = matmul(a.view(), vecs.view());
        for j in 0..2 {
            for i in 0..2 {
                let expect = vals[j] * vecs[[i, j]];
                assert!(
                    (av[[i, j]] - expect).abs() < 1e-6,
                    "A*v[{i},{j}] = {}, lambda*v = {expect}",
                    av[[i, j]]
                );
            }
        }
    }

    #[test]
    fn qr_q_is_orthogonal() {
        let a = array![[1., 2., 0.], [0., 1., 1.], [1., 0., 1.]];
        let q = qr_q(a.view());
        let qtq = matmul(q.t(), q.view());
        for i in 0..3 {
            for j in 0..3 {
                let expect = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (qtq[[i, j]] - expect).abs() < 1e-5,
                    "QᵀQ[{i},{j}] = {}",
                    qtq[[i, j]]
                );
            }
        }
    }
}
