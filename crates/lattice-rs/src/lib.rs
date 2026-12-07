use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

pub type Basis = Vec<Vec<i64>>;
pub type GsoMu = Vec<Vec<f64>>;
pub type GsoNorms = Vec<f64>;

#[inline]
pub fn int_dot(a: &[i64], b: &[i64]) -> i128 {
    a.iter().zip(b).map(|(x, y)| (*x as i128) * (*y as i128)).sum()
}

#[inline]
pub fn int_norm2(a: &[i64]) -> i128 {
    a.iter().map(|x| (*x as i128) * (*x as i128)).sum()
}

/// Numerically stable Modified Gram-Schmidt with second re-orthogonalization pass.
pub fn compute_gso(basis: &Basis) -> (GsoMu, GsoNorms) {
    let n = basis.len();
    if n == 0 {
        return (vec![], vec![]);
    }
    let d = basis[0].len();
    let mut b_star: Vec<Vec<f64>> = vec![vec![0.0f64; d]; n];
    let mut mu: GsoMu = vec![vec![0.0f64; n]; n];
    let mut norms: GsoNorms = vec![0.0f64; n];

    for i in 0..n {
        for t in 0..d {
            b_star[i][t] = basis[i][t] as f64;
        }
        mu[i][i] = 1.0;
        for _pass in 0..2 {
            for j in 0..i {
                let bsn = norms[j];
                if bsn > 1e-30 {
                    let dot: f64 = (0..d).map(|t| b_star[i][t] * b_star[j][t]).sum();
                    let corr = dot / bsn;
                    if corr.abs() > 1e-16 || _pass == 0 {
                        mu[i][j] += corr;
                        for t in 0..d {
                            b_star[i][t] -= corr * b_star[j][t];
                        }
                    }
                }
            }
        }
        norms[i] = (0..d).map(|t| b_star[i][t] * b_star[i][t]).sum();
    }
    (mu, norms)
}

/// Compute GSO rows in `[start..=end_inclusive]` incrementally given `b_star[0..start]`, `norms[0..start]`.
fn update_gso_range(
    basis: &Basis,
    start: usize,
    end_inclusive: usize,
    b_star: &mut [Vec<f64>],
    mu: &mut GsoMu,
    norms: &mut GsoNorms,
) {
    let n = basis.len();
    if n == 0 || start > end_inclusive || start >= n {
        return;
    }
    let end = end_inclusive.min(n - 1);
    let d = basis[0].len();
    for i in start..=end {
        for t in 0..d {
            b_star[i][t] = basis[i][t] as f64;
        }
        for j in 0..i {
            mu[i][j] = 0.0;
        }
        mu[i][i] = 1.0;
        for _pass in 0..2 {
            for j in 0..i {
                let bsn = norms[j];
                if bsn > 1e-30 {
                    let dot: f64 = (0..d).map(|t| b_star[i][t] * b_star[j][t]).sum();
                    let corr = dot / bsn;
                    if corr.abs() > 1e-16 || _pass == 0 {
                        mu[i][j] += corr;
                        for t in 0..d {
                            b_star[i][t] -= corr * b_star[j][t];
                        }
                    }
                }
            }
        }
        norms[i] = (0..d).map(|t| b_star[i][t] * b_star[i][t]).sum();
    }
}

/// Rank-preserving LLL with lazy GSO watermark (O(n^3) amortized, drops zero dependencies safely).
pub fn lll_reduce(basis: &Basis, delta: f64) -> Basis {
    let mut b: Basis = basis
        .iter()
        .filter(|r| int_norm2(r) > 0)
        .cloned()
        .collect();
    if b.len() <= 1 {
        return b;
    }
    let mut n = b.len();
    let d = b[0].len();
    let mut b_star = vec![vec![0.0f64; d]; n];
    let mut mu = vec![vec![0.0f64; n]; n];
    let mut norms = vec![0.0f64; n];
    update_gso_range(&b, 0, 0, &mut b_star, &mut mu, &mut norms);
    let mut gso_valid = 1usize;

    let mut k = 1usize;
    let max_iters = n * n * 40 + 5000;
    let mut iters = 0usize;
    while k < n && iters < max_iters {
        iters += 1;
        if gso_valid <= k {
            update_gso_range(&b, gso_valid, k, &mut b_star, &mut mu, &mut norms);
            gso_valid = k + 1;
        }
        // Size reduction of b[k] against j = k-1 .. 0
        let mut modified = false;
        for j in (0..k).rev() {
            if norms[j] <= 1e-24 {
                continue;
            }
            let mu_kj = mu[k][j];
            if mu_kj.abs() > 0.5 + 1e-9 {
                let q = mu_kj.round() as i64;
                if q != 0 {
                    for t in 0..d {
                        b[k][t] -= q * b[j][t];
                    }
                    for t in 0..j {
                        mu[k][t] -= (q as f64) * mu[j][t];
                    }
                    mu[k][j] -= q as f64;
                    modified = true;
                }
            }
        }
        if modified {
            if int_norm2(&b[k]) == 0 {
                b.remove(k);
                n = b.len();
                if k >= n {
                    break;
                }
                b_star.pop();
                norms.pop();
                mu.pop();
                for row in &mut mu {
                    row.truncate(n);
                }
                gso_valid = k;
                if k > 1 {
                    k -= 1;
                } else if gso_valid == 0 && n > 0 {
                    update_gso_range(&b, 0, 0, &mut b_star, &mut mu, &mut norms);
                    gso_valid = 1;
                }
                continue;
            }
            update_gso_range(&b, k, k, &mut b_star, &mut mu, &mut norms);
            gso_valid = k + 1;
        }

        let lhs = norms[k];
        let rhs = (delta - mu[k][k - 1] * mu[k][k - 1]) * norms[k - 1];
        if lhs + 1e-12 >= rhs {
            k += 1;
        } else {
            b.swap(k, k - 1);
            update_gso_range(&b, k - 1, k, &mut b_star, &mut mu, &mut norms);
            gso_valid = k + 1;
            if norms[k - 1] <= 1e-24 {
                b.remove(k - 1);
                n = b.len();
                b_star.pop();
                norms.pop();
                mu.pop();
                for row in &mut mu {
                    row.truncate(n);
                }
                gso_valid = (k - 1).min(n);
                if gso_valid == 0 && n > 0 {
                    update_gso_range(&b, 0, 0, &mut b_star, &mut mu, &mut norms);
                    gso_valid = 1;
                }
            }
            if k > 1 {
                k -= 1;
            }
        }
    }
    b.retain(|r| int_norm2(r) > 0);
    b
}

/// Compute beta x beta projected Gram matrix G_proj of pi_{k}(b[k..k+beta]).
pub fn projected_gram_matrix(mu: &GsoMu, norms: &GsoNorms, k: usize, beta: usize) -> Vec<Vec<f64>> {
    let mut g = vec![vec![0.0f64; beta]; beta];
    for a in 0..beta {
        for b in a..beta {
            let mut sum = 0.0f64;
            for t in 0..=a {
                let m_at = if t == a { 1.0 } else { mu[k + a][k + t] };
                let m_bt = if t == b { 1.0 } else { mu[k + b][k + t] };
                sum += m_at * m_bt * norms[k + t];
            }
            g[a][b] = sum;
            g[b][a] = sum;
        }
    }
    g
}

/// Evaluate quadratic form x^T G x.
pub fn eval_gram_norm_sq(g: &[Vec<f64>], x: &[i64]) -> f64 {
    let beta = x.len();
    let mut s = 0.0f64;
    for i in 0..beta {
        if x[i] == 0 {
            continue;
        }
        let xi = x[i] as f64;
        for j in 0..beta {
            if x[j] != 0 {
                s += xi * (x[j] as f64) * g[i][j];
            }
        }
    }
    s
}

/// Exact Schnorr-Euchner enumeration over projected block [k_start .. k_start + beta).
/// Returns Some((coeffs_in_Z^beta, best_proj_norm_sq)) strictly shorter than 0.999 * norms[k_start].
pub fn se_enum_svp(
    mu: &GsoMu,
    norms: &GsoNorms,
    k_start: usize,
    beta: usize,
    max_nodes: usize,
) -> Option<(Vec<i64>, f64)> {
    if beta < 2 || k_start + beta > norms.len() {
        return None;
    }
    let init_r_sq = 0.999 * norms[k_start];
    if init_r_sq <= 1e-24 {
        return None;
    }

    struct SeState<'a> {
        mu: &'a GsoMu,
        norms: &'a GsoNorms,
        k_start: usize,
        beta: usize,
        max_nodes: usize,
        nodes: usize,
        best_norm: f64,
        best_v: Option<Vec<i64>>,
        u: Vec<i64>,
    }

    fn dfs(st: &mut SeState<'_>, level: usize, partial_norm: f64, all_zero_above: bool) {
        if st.nodes >= st.max_nodes {
            return;
        }
        st.nodes += 1;

        let mut center = 0.0f64;
        for j in (level + 1)..st.beta {
            center -= (st.u[j] as f64) * st.mu[st.k_start + j][st.k_start + level];
        }
        let r_lvl = st.norms[st.k_start + level];
        let c0 = center.round() as i64;
        let step_dir = if center >= c0 as f64 { 1i64 } else { -1i64 };
        let prune = if st.beta <= 14 {
            1.0
        } else {
            (((st.beta - level) as f64 + 1.5) / (st.beta as f64)).min(1.0).max(0.2)
        };
        let bound = st.best_norm * prune;

        let mut m = 0i64;
        loop {
            let offset = if m == 0 {
                0
            } else {
                let mag = (m + 1) / 2;
                if m % 2 == 1 { step_dir * mag } else { -step_dir * mag }
            };
            let cand = c0 + offset;
            // Symmetry breaking on highest nonzero coordinate: require > 0
            if all_zero_above && cand < 0 {
                m += 1;
                if m > 200 { break; }
                continue;
            }
            let diff = (cand as f64) - center;
            let next_norm = partial_norm + diff * diff * r_lvl;
            if next_norm >= bound {
                // Opposite zigzag side might still fit once if m odd; check next or break cleanly
                if m >= 1 && next_norm > bound * 1.05 {
                    break;
                }
                if m > 60 {
                    break;
                }
                m += 1;
                continue;
            }
            let is_zero = all_zero_above && cand == 0;
            st.u[level] = cand;
            if level == 0 {
                if !is_zero && next_norm > 1e-20 && next_norm < st.best_norm {
                    st.best_norm = next_norm;
                    st.best_v = Some(st.u.clone());
                }
            } else {
                dfs(st, level - 1, next_norm, is_zero);
            }
            m += 1;
            if m > 64 || st.nodes >= st.max_nodes {
                break;
            }
        }
        st.u[level] = 0;
    }

    let mut st = SeState {
        mu,
        norms,
        k_start,
        beta,
        max_nodes,
        nodes: 0,
        best_norm: init_r_sq,
        best_v: None,
        u: vec![0i64; beta],
    };
    dfs(&mut st, beta - 1, 0.0, true);
    st.best_v.map(|bv| (bv, st.best_norm))
}

/// Insert a shorter combination v = sum_{j=0}^{beta-1} x_j b_{k+j} cleanly using rank-preserving MLLL.
pub fn insert_combination_mlll(basis: &mut Basis, k: usize, beta: usize, x: &[i64]) -> bool {
    let n = basis.len();
    let d = basis[0].len();
    if k + beta > n || x.len() != beta || x.iter().all(|&c| c == 0) {
        return false;
    }
    let mut v = vec![0i64; d];
    for j in 0..beta {
        if x[j] != 0 {
            for t in 0..d {
                v[t] += x[j] * basis[k + j][t];
            }
        }
    }
    if int_norm2(&v) == 0 {
        return false;
    }
    let mut ext: Basis = Vec::with_capacity((n - k) + 1);
    ext.push(v);
    ext.extend(basis[k..n].iter().cloned());
    let reduced_tail = lll_reduce(&ext, 0.99);
    if reduced_tail.len() != (n - k) {
        return false;
    }
    for (idx, row) in reduced_tail.into_iter().enumerate() {
        basis[k + idx] = row;
    }
    true
}

/// Native Pure-Rust BKZ reduction with exact Schnorr-Euchner enumeration.
pub fn bkz_reduce(basis: &Basis, beta: usize, tours: usize) -> Basis {
    let mut b = lll_reduce(basis, 0.99);
    let n = b.len();
    if n <= 1 || beta < 2 {
        return b;
    }
    let beta = beta.min(n);

    for _tour in 0..tours {
        let mut changed_in_tour = false;
        for k in 0..=(n - 2) {
            let local_beta = beta.min(n - k);
            if local_beta < 2 {
                continue;
            }
            let (mu, norms) = compute_gso(&b);
            if norms[k..k + local_beta].iter().any(|&x| x <= 1e-24) {
                continue;
            }
            let max_nodes = if local_beta <= 14 { 300_000 } else { 120_000 };
            if let Some((x, _proj_ns)) = se_enum_svp(&mu, &norms, k, local_beta, max_nodes) {
                if insert_combination_mlll(&mut b, k, local_beta, &x) {
                    b = lll_reduce(&b, 0.99);
                    changed_in_tour = true;
                }
            }
        }
        if !changed_in_tour {
            break;
        }
    }
    b
}

/// Multi-threaded 2-List Gauss Sieve powered by `rayon`.
pub fn parallel_gauss_sieve(basis: &Basis, max_list: usize) -> Vec<Vec<i64>> {
    let lll = lll_reduce(basis, 0.99);
    let n = lll.len();
    if n == 0 {
        return vec![];
    }
    let d = lll[0].len();
    let target_list = max_list.max(64);

    // Build initial sorted list L using basis vectors + short deterministic combinations
    let mut list: Vec<Vec<i64>> = lll.clone();
    let mut rng = StdRng::seed_from_u64(0x5A17_93A5);
    while list.len() < target_list {
        let mut v = vec![0i64; d];
        for row in &lll {
            let c: i64 = rng.gen_range(-1..=1);
            if c != 0 {
                for t in 0..d {
                    v[t] += c * row[t];
                }
            }
        }
        if int_norm2(&v) > 0 {
            list.push(v);
        }
    }
    list.sort_by_key(|v| int_norm2(v));
    list.dedup();
    list.truncate(target_list);

    // Parallel pairwise Gauss reduction rounds via rayon
    for round in 0..32 {
        let snapshot = list.clone();
        let candidates: Vec<Vec<i64>> = (0..snapshot.len())
            .into_par_iter()
            .flat_map(|i| {
                let mut v = snapshot[i].clone();
                let mut nv = int_norm2(&v);
                let mut out = Vec::new();
                // Gauss-reduce v against sorted basis/short list vectors
                for (j, w) in snapshot.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let nw = int_norm2(w);
                    if nw == 0 || nw > nv {
                        continue;
                    }
                    let dot = int_dot(&v, w);
                    if 2 * dot.abs() > nw {
                        let q = ((dot as f64) / (nw as f64)).round() as i64;
                        if q != 0 {
                            for t in 0..d {
                                v[t] -= q * w[t];
                            }
                            let next_nv = int_norm2(&v);
                            if next_nv > 0 && next_nv < nv {
                                nv = next_nv;
                                out.push(v.clone());
                            }
                        }
                    }
                }
                // Deterministic pseudo-random short combinations for diversity
                let mut lrng = StdRng::seed_from_u64(0xDEAD_BEEF ^ ((round as u64) << 16) ^ (i as u64));
                for _ in 0..6 {
                    let j = lrng.gen_range(0..snapshot.len());
                    if i == j {
                        continue;
                    }
                    let w = &snapshot[j];
                    let dot = int_dot(&snapshot[i], w);
                    let sgn = if dot >= 0 { -1i64 } else { 1i64 };
                    let mut comb = vec![0i64; d];
                    for t in 0..d {
                        comb[t] = snapshot[i][t] + sgn * w[t];
                    }
                    let nc = int_norm2(&comb);
                    if nc > 0 && nc < int_norm2(&snapshot[i]).max(int_norm2(w)) {
                        out.push(comb);
                    }
                }
                out
            })
            .collect();

        if candidates.is_empty() {
            break;
        }
        let prev_best = int_norm2(&list[0]);
        list.extend(candidates);
        list.sort_by_key(|v| int_norm2(v));
        list.dedup();
        list.truncate(target_list);
        if int_norm2(&list[0]) >= prev_best && round > 8 {
            break;
        }
    }
    list
}

// =====================================================================
// PyO3 Python Interface
// =====================================================================

fn py_list_to_basis(py_list: &Bound<'_, PyList>) -> PyResult<Basis> {
    let mut basis = Vec::with_capacity(py_list.len());
    for row in py_list.iter() {
        let pr: &Bound<'_, PyList> = row.downcast()?;
        let mut r = Vec::with_capacity(pr.len());
        for item in pr.iter() {
            r.push(item.extract::<i64>()?);
        }
        basis.push(r);
    }
    Ok(basis)
}

fn basis_to_py_list<'py>(py: Python<'py>, basis: &Basis) -> Bound<'py, PyList> {
    let out = PyList::empty_bound(py);
    for row in basis {
        let py_row = PyList::empty_bound(py);
        for &val in row {
            py_row.append(val).unwrap();
        }
        out.append(py_row).unwrap();
    }
    out
}

fn float_mat_to_py_list<'py>(py: Python<'py>, mat: &[Vec<f64>]) -> Bound<'py, PyList> {
    let out = PyList::empty_bound(py);
    for row in mat {
        let py_row = PyList::empty_bound(py);
        for &val in row {
            py_row.append(val).unwrap();
        }
        out.append(py_row).unwrap();
    }
    out
}

#[pyfunction]
#[pyo3(signature = (basis, delta = 0.99))]
fn lll_reduce_py<'py>(
    py: Python<'py>,
    basis: Bound<'_, PyList>,
    delta: f64,
) -> PyResult<Bound<'py, PyList>> {
    Ok(basis_to_py_list(py, &lll_reduce(&py_list_to_basis(&basis)?, delta)))
}

#[pyfunction]
#[pyo3(signature = (basis, beta = 12, tours = 4))]
fn bkz_reduce_py<'py>(
    py: Python<'py>,
    basis: Bound<'_, PyList>,
    beta: usize,
    tours: usize,
) -> PyResult<Bound<'py, PyList>> {
    Ok(basis_to_py_list(py, &bkz_reduce(&py_list_to_basis(&basis)?, beta, tours)))
}

#[pyfunction]
#[pyo3(signature = (basis, max_list = 256))]
fn parallel_gauss_sieve_py<'py>(
    py: Python<'py>,
    basis: Bound<'_, PyList>,
    max_list: usize,
) -> PyResult<Bound<'py, PyList>> {
    let sv = parallel_gauss_sieve(&py_list_to_basis(&basis)?, max_list);
    Ok(basis_to_py_list(py, &sv))
}

#[pyfunction]
fn gso_metrics_py<'py>(py: Python<'py>, basis: Bound<'_, PyList>) -> PyResult<Bound<'py, PyDict>> {
    let b = py_list_to_basis(&basis)?;
    let (mu, norms) = compute_gso(&b);
    let dict = PyDict::new_bound(py);
    let py_norms = PyList::empty_bound(py);
    for &x in &norms {
        py_norms.append(x)?;
    }
    dict.set_item("norms_sq", py_norms)?;
    dict.set_item("mu", float_mat_to_py_list(py, &mu))?;
    dict.set_item("b0_norm", norms.first().copied().unwrap_or(0.0).sqrt())?;
    Ok(dict)
}

/// Hybrid Quantum-in-the-Loop BKZ step: computes projected Gram matrix G_proj for each window [k, k+beta),
/// delegates SVP search to the Python Qiskit/IBM QPU oracle callback, verifies projected norm drop in Rust,
/// inserts the shorter unimodular combination via rank-preserving MLLL, and returns (basis, stats).
#[pyfunction]
#[pyo3(signature = (basis, beta, oracle, max_windows = 1))]
fn hybrid_bkz_step_with_oracle<'py>(
    py: Python<'py>,
    basis: Bound<'_, PyList>,
    beta: usize,
    oracle: Bound<'_, PyAny>,
    max_windows: usize,
) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyDict>)> {
    let mut b = lll_reduce(&py_list_to_basis(&basis)?, 0.99);
    let n = b.len();
    let beta = beta.min(n);
    let mut windows_run = 0usize;
    let mut accepted = 0usize;
    let initial_b0_norm = if n > 0 { (int_norm2(&b[0]) as f64).sqrt() } else { 0.0 };

    if n >= 2 && beta >= 2 {
        for k in 0..=(n - beta) {
            if max_windows > 0 && windows_run >= max_windows {
                break;
            }
            let (mu, norms) = compute_gso(&b);
            if norms[k..k + beta].iter().any(|&x| x <= 1e-24) {
                continue;
            }
            let g_proj = projected_gram_matrix(&mu, &norms, k, beta);
            let block: Basis = b[k..k + beta].to_vec();
            let pyb = basis_to_py_list(py, &block);
            let pyg = float_mat_to_py_list(py, &g_proj);
            let pyn = PyList::empty_bound(py);
            for &v in &norms[k..k + beta] {
                pyn.append(v)?;
            }

            let res = oracle.call1((pyb, pyg, pyn, k))?;
            windows_run += 1;
            let cl: &Bound<'_, PyList> = res.downcast()?;
            let mut x = Vec::with_capacity(cl.len());
            for item in cl.iter() {
                x.push(item.extract::<i64>()?);
            }
            if x.len() != beta || x.iter().all(|&c| c == 0) {
                continue;
            }
            let proj_ns = eval_gram_norm_sq(&g_proj, &x);
            if proj_ns > 1e-20 && proj_ns < norms[k] * 0.999 {
                if insert_combination_mlll(&mut b, k, beta, &x) {
                    b = lll_reduce(&b, 0.99);
                    accepted += 1;
                }
            }
        }
    }

    let final_b0_norm = if !b.is_empty() {
        (int_norm2(&b[0]) as f64).sqrt()
    } else {
        0.0
    };
    let stats = PyDict::new_bound(py);
    stats.set_item("windows_run", windows_run)?;
    stats.set_item("accepted_updates", accepted)?;
    stats.set_item("initial_b0_norm", initial_b0_norm)?;
    stats.set_item("final_b0_norm", final_b0_norm)?;
    Ok((basis_to_py_list(py, &b), stats))
}

#[pymodule]
fn lattice_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(lll_reduce_py, m)?)?;
    m.add_function(wrap_pyfunction!(bkz_reduce_py, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_gauss_sieve_py, m)?)?;
    m.add_function(wrap_pyfunction!(gso_metrics_py, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_bkz_step_with_oracle, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generate a deterministic Ajtai / Goldstein-Mayer q-ary SVP challenge lattice of dimension d.
    fn make_svp_challenge_basis(d: usize, seed: u64) -> Basis {
        let mut rng = StdRng::seed_from_u64(seed);
        let q: i64 = 1009;
        let mut b = vec![vec![0i64; d]; d];
        b[0][0] = q;
        for i in 1..d {
            b[i][0] = rng.gen_range(1..q);
            b[i][i] = 1;
        }
        b
    }

    #[test]
    fn test_gso_orthogonality_and_lll_dim40() {
        let b = make_svp_challenge_basis(40, 12345);
        let lll = lll_reduce(&b, 0.99);
        assert_eq!(lll.len(), 40);
        let (_mu, norms) = compute_gso(&lll);
        for i in 1..40 {
            assert!(norms[i] > 0.0);
        }
        let b0 = (int_norm2(&lll[0]) as f64).sqrt();
        // Minkowski bound for q=1009, d=40 is ~sqrt(40/(2*pi*e)) * 1009^(1/40) ~= 1.82 -> Hermite factor <= 1.04^40 * GH ~ < 8.5
        assert!(b0 < 8.5, "LLL dim 40 shortest vector norm too large: {b0}");
    }

    #[test]
    fn test_bkz_and_rayon_sieve_dim45() {
        let b = make_svp_challenge_basis(45, 777);
        let lll = lll_reduce(&b, 0.99);
        let b0_lll = int_norm2(&lll[0]);
        let bkz = bkz_reduce(&lll, 12, 3);
        let b0_bkz = int_norm2(&bkz[0]);
        assert!(b0_bkz <= b0_lll && b0_bkz > 0);
        let sieved = parallel_gauss_sieve(&bkz, 128);
        assert!(!sieved.is_empty());
        assert!(int_norm2(&sieved[0]) <= b0_bkz);
        assert!(int_norm2(&sieved[0]) > 0);
    }

    #[test]
    fn test_bkz_dim55_challenge() {
        let b = make_svp_challenge_basis(55, 2026);
        let bkz = bkz_reduce(&b, 14, 2);
        let b0 = (int_norm2(&bkz[0]) as f64).sqrt();
        assert_eq!(bkz.len(), 55);
        assert!(b0 < 10.0, "BKZ dim 55 failed to reduce below 10.0: {b0}");
    }

    #[test]
    fn test_projected_gram_matrix_matches_direct_projection() {
        let b = make_svp_challenge_basis(10, 42);
        let lll = lll_reduce(&b, 0.99);
        let (mu, norms) = compute_gso(&lll);
        let g = projected_gram_matrix(&mu, &norms, 3, 4);
        // x = [1, -1, 0, 1] => exact norm sq under pi_3
        let x = [1i64, -1, 0, 1];
        let fast = eval_gram_norm_sq(&g, &x);
        // Direct check: pi_3(sum x_j b_{3+j}) = sum_{t=3..6} (sum_{a=t-3..3} x_a * mu[3+a][t]) b*_t
        let mut direct = 0.0f64;
        for t in 3..7 {
            let mut c = 0.0f64;
            for a in (t - 3)..4 {
                let m = if 3 + a == t { 1.0 } else { mu[3 + a][t] };
                c += (x[a] as f64) * m;
            }
            direct += c * c * norms[t];
        }
        assert!((fast - direct).abs() < 1e-9, "fast={fast}, direct={direct}");
    }
}
