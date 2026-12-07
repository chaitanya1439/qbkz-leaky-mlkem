// ============================================================================
// Part 3: Leaky ML-KEM — Negacyclic Toy ML-KEM (Q=3329, N=64, K=2, eta=2)
//         with intentional NTT timing/cache leak, branchless constant-time
//         patch, 15%-outlier noisy Hint-LWE RANSAC-DBDD solver via lattice-rs,
//         and 1,000,000-sample Dudect Welch's t-test statistical proof.
// ============================================================================

use lattice_rs::{bkz_reduce, lll_reduce};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::hint::black_box;
use std::time::Instant;

const Q: i64 = 3329;
const NTT_N: usize = 64;
const K: usize = 2;
const ETA: usize = 2;

// Primitive 128th root of unity mod 3329: psi = 33 (33^64 = 3328 = -1 mod 3329)
const PSI: i64 = 33;
const PSI_INV: i64 = 2522;   // 33^-1 mod 3329
const OMEGA: i64 = 1089;     // 33^2 mod 3329, primitive 64th root
const OMEGA_INV: i64 = 2094; // 1089^-1 mod 3329
const N_INV: i64 = 3277;     // 64^-1 mod 3329

const PSI_POWERS: [i64; NTT_N] = {
    let mut p = [0i64; NTT_N];
    let mut cur = 1i64;
    let mut i = 0;
    while i < NTT_N {
        p[i] = cur;
        cur = (cur * PSI) % Q;
        i += 1;
    }
    p
};

const INV_PSI_POWERS: [i64; NTT_N] = {
    let mut p = [0i64; NTT_N];
    let mut cur = 1i64;
    let mut i = 0;
    while i < NTT_N {
        p[i] = cur;
        cur = (cur * PSI_INV) % Q;
        i += 1;
    }
    p
};

const fn mod_pow_const(mut base: i64, mut exp: usize) -> i64 {
    let mut res = 1i64;
    base %= Q;
    while exp > 0 {
        if exp & 1 == 1 {
            res = (res * base) % Q;
        }
        base = (base * base) % Q;
        exp >>= 1;
    }
    res
}

// Stage twiddle roots for cyclic Cooley-Tukey over N=64: STAGE_OMEGA[s] = OMEGA^(64 / (1 << (s+1)))
const STAGE_OMEGA: [i64; 6] = {
    let mut arr = [0i64; 6];
    let mut s = 0usize;
    while s < 6 {
        arr[s] = mod_pow_const(OMEGA, NTT_N >> (s + 1));
        s += 1;
    }
    arr
};

const STAGE_OMEGA_INV: [i64; 6] = {
    let mut arr = [0i64; 6];
    let mut s = 0usize;
    while s < 6 {
        arr[s] = mod_pow_const(OMEGA_INV, NTT_N >> (s + 1));
        s += 1;
    }
    arr
};

const BIT_REV_6: [usize; NTT_N] = {
    let mut tbl = [0usize; NTT_N];
    let mut i = 0usize;
    while i < NTT_N {
        let mut r = 0usize;
        let mut b = 0usize;
        while b < 6 {
            r = (r << 1) | ((i >> b) & 1);
            b += 1;
        }
        tbl[i] = r;
        i += 1;
    }
    tbl
};

// Branchless constant-time modular arithmetic in [0, Q)
#[inline(always)]
fn ct_cadd_q(x: i64) -> i64 {
    x + ((x >> 63) & Q)
}

#[inline(always)]
fn ct_csub_q(x: i64) -> i64 {
    let d = x - Q;
    d + ((d >> 63) & Q)
}

#[inline(always)]
fn ct_add(a: i64, b: i64) -> i64 {
    ct_csub_q(a + b)
}

#[inline(always)]
fn ct_sub(a: i64, b: i64) -> i64 {
    ct_cadd_q(a - b)
}

#[inline(always)]
fn ct_mul_mod(a: i64, b: i64) -> i64 {
    let prod = (a as i128) * (b as i128);
    // Floor(2^32 / 3329) = 1_290_167
    let t = (prod * 1_290_167i128) >> 32;
    let r = (prod - t * (Q as i128)) as i64;
    ct_csub_q(ct_csub_q(ct_cadd_q(r)))
}

#[inline(always)]
fn ct_reduce(x: i64) -> i64 {
    let mut r = x % Q;
    r = ct_cadd_q(r);
    ct_csub_q(r)
}

/// Branchless constant-time negacyclic NTT via psi-twist + cyclic CT DIT.
pub fn ct_ntt(a: &mut [i64; NTT_N]) {
    for i in 0..NTT_N {
        a[i] = ct_mul_mod(ct_reduce(a[i]), PSI_POWERS[i]);
    }
    for i in 0..NTT_N {
        let j = BIT_REV_6[i];
        if i < j {
            a.swap(i, j);
        }
    }
    for s in 0..6 {
        let len = 1usize << (s + 1);
        let half = len >> 1;
        let wlen = STAGE_OMEGA[s];
        let mut start = 0usize;
        while start < NTT_N {
            let mut w = 1i64;
            for j in 0..half {
                let u = a[start + j];
                let v = ct_mul_mod(a[start + j + half], w);
                a[start + j] = ct_add(u, v);
                a[start + j + half] = ct_sub(u, v);
                w = ct_mul_mod(w, wlen);
            }
            start += len;
        }
    }
}

/// Branchless constant-time negacyclic Inverse NTT.
pub fn ct_intt(a: &mut [i64; NTT_N]) {
    for i in 0..NTT_N {
        a[i] = ct_reduce(a[i]);
    }
    for i in 0..NTT_N {
        let j = BIT_REV_6[i];
        if i < j {
            a.swap(i, j);
        }
    }
    for s in 0..6 {
        let len = 1usize << (s + 1);
        let half = len >> 1;
        let wlen = STAGE_OMEGA_INV[s];
        let mut start = 0usize;
        while start < NTT_N {
            let mut w = 1i64;
            for j in 0..half {
                let u = a[start + j];
                let v = ct_mul_mod(a[start + j + half], w);
                a[start + j] = ct_add(u, v);
                a[start + j + half] = ct_sub(u, v);
                w = ct_mul_mod(w, wlen);
            }
            start += len;
        }
    }
    for i in 0..NTT_N {
        let scaled = ct_mul_mod(a[i], N_INV);
        a[i] = ct_mul_mod(scaled, INV_PSI_POWERS[i]);
    }
}

/// Intentionally non-constant-time NTT with secret-dependent branch + cache-indexed lookup.
/// Computes the exact same algebraic output as `ct_ntt`, while leaking operand magnitude.
pub fn leaky_ntt(a: &mut [i64; NTT_N]) {
    for i in 0..NTT_N {
        a[i] = ct_mul_mod(ct_reduce(a[i]), PSI_POWERS[i]);
    }
    for i in 0..NTT_N {
        let j = BIT_REV_6[i];
        if i < j {
            a.swap(i, j);
        }
    }
    let cache_lut = [13u64; 512];
    for s in 0..6 {
        let len = 1usize << (s + 1);
        let half = len >> 1;
        let wlen = STAGE_OMEGA[s];
        let mut start = 0usize;
        while start < NTT_N {
            let mut w = 1i64;
            for j in 0..half {
                let u = a[start + j];
                let raw_v = a[start + j + half] * w;
                // INTENTIONAL SECRET-DEPENDENT BRANCH & CACHE LEAK:
                let v = if raw_v >= (Q * Q) / 2 {
                    let mut tmp = raw_v % Q;
                    for r in 0..4usize {
                        let slot = ((tmp as usize).wrapping_mul(64) + r * 64) & 511;
                        tmp ^= (black_box(cache_lut[slot]) & 0) as i64;
                    }
                    tmp
                } else {
                    raw_v % Q
                };
                a[start + j] = if u + v >= Q { u + v - Q } else { u + v };
                a[start + j + half] = if u - v < 0 { u - v + Q } else { u - v };
                w = (w * wlen) % Q;
            }
            start += len;
        }
    }
}

pub fn negacyclic_mul(a: &[i64; NTT_N], b: &[i64; NTT_N]) -> [i64; NTT_N] {
    let mut fa = *a;
    let mut fb = *b;
    ct_ntt(&mut fa);
    ct_ntt(&mut fb);
    let mut fc = [0i64; NTT_N];
    for i in 0..NTT_N {
        fc[i] = ct_mul_mod(fa[i], fb[i]);
    }
    ct_intt(&mut fc);
    fc
}

pub fn schoolbook_negacyclic(a: &[i64; NTT_N], b: &[i64; NTT_N]) -> [i64; NTT_N] {
    let mut c = [0i64; NTT_N];
    for i in 0..NTT_N {
        for j in 0..NTT_N {
            let idx = (i + j) % NTT_N;
            let sign = if i + j < NTT_N { 1i64 } else { -1i64 };
            c[idx] = ct_reduce(c[idx] + sign * a[i] * b[j]);
        }
    }
    c
}

// ============================================================================
// 2. Toy Negacyclic Module-LWE KEM (Q=3329, N=64, K=2, CBD eta=2)
// ============================================================================

type Poly = [i64; NTT_N];
type PolyVec = [Poly; K];
type PolyMat = [[Poly; K]; K];

fn cbd(rng: &mut StdRng) -> i64 {
    let mut val = 0i64;
    for _ in 0..ETA {
        let b1 = rng.gen::<u8>() & 1;
        let b2 = rng.gen::<u8>() & 1;
        val += (b1 as i64) - (b2 as i64);
    }
    val
}

fn sample_poly_cbd(rng: &mut StdRng) -> Poly {
    let mut p = [0i64; NTT_N];
    for coeff in &mut p {
        *coeff = cbd(rng);
    }
    p
}

fn gen_a_ntt(a_seed: u64) -> PolyMat {
    let mut rng = StdRng::seed_from_u64(a_seed ^ 0xA5A5_5A5A);
    let mut mat = [[[0i64; NTT_N]; K]; K];
    for i in 0..K {
        for j in 0..K {
            for k in 0..NTT_N {
                mat[i][j][k] = rng.gen_range(0..Q);
            }
        }
    }
    mat
}

fn vec_to_ntt(v: &PolyVec) -> PolyVec {
    let mut out = *v;
    for i in 0..K {
        ct_ntt(&mut out[i]);
    }
    out
}

fn mat_vec_ntt(mat: &PolyMat, v_ntt: &PolyVec, transpose: bool) -> PolyVec {
    let mut out_ntt = [[0i64; NTT_N]; K];
    for i in 0..K {
        for j in 0..K {
            let poly = if transpose { &mat[j][i] } else { &mat[i][j] };
            for idx in 0..NTT_N {
                out_ntt[i][idx] = ct_add(out_ntt[i][idx], ct_mul_mod(poly[idx], v_ntt[j][idx]));
            }
        }
    }
    let mut out = out_ntt;
    for i in 0..K {
        ct_intt(&mut out[i]);
    }
    out
}

fn inner_prod_poly(u_ntt: &PolyVec, v_ntt: &PolyVec) -> Poly {
    let mut acc = [0i64; NTT_N];
    for i in 0..K {
        for idx in 0..NTT_N {
            acc[idx] = ct_add(acc[idx], ct_mul_mod(u_ntt[i][idx], v_ntt[i][idx]));
        }
    }
    ct_intt(&mut acc);
    acc
}

fn compress_1bit(x: i64) -> u64 {
    let xm = ct_reduce(x);
    let d1 = (xm - (Q + 1) / 2).abs();
    let d0 = xm.min(Q - xm);
    if d1 < d0 { 1 } else { 0 }
}

fn simple_hash(x: u64) -> u64 {
    let mut h = x ^ 0x9E37_79B9_7F4A_7C15;
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccdu64);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53u64);
    h ^= h >> 33;
    h
}

pub fn toy_keygen(seed: u64) -> ((PolyVec, u64), PolyVec) {
    let mut rng = StdRng::seed_from_u64(seed);
    let a_seed = seed ^ 0x1357_2468;
    let a_ntt = gen_a_ntt(a_seed);
    let mut s = [[0i64; NTT_N]; K];
    let mut e = [[0i64; NTT_N]; K];
    for i in 0..K {
        s[i] = sample_poly_cbd(&mut rng);
        e[i] = sample_poly_cbd(&mut rng);
    }
    let s_ntt = vec_to_ntt(&s);
    let a_s = mat_vec_ntt(&a_ntt, &s_ntt, false);
    let mut t = [[0i64; NTT_N]; K];
    for i in 0..K {
        for idx in 0..NTT_N {
            t[i][idx] = ct_reduce(a_s[i][idx] + e[i][idx]);
        }
    }
    let t_ntt = vec_to_ntt(&t);
    ((t_ntt, a_seed), s_ntt)
}

pub fn toy_encap(pk: &(PolyVec, u64), seed: u64) -> (PolyVec, Poly, u64) {
    let (t_ntt, a_seed) = pk;
    let mut rng = StdRng::seed_from_u64(seed ^ 0x5A5A_1111);
    let a_ntt = gen_a_ntt(*a_seed);
    let mut r = [[0i64; NTT_N]; K];
    let mut e1 = [[0i64; NTT_N]; K];
    for i in 0..K {
        r[i] = sample_poly_cbd(&mut rng);
        e1[i] = sample_poly_cbd(&mut rng);
    }
    let e2 = sample_poly_cbd(&mut rng);
    let m_bits: u64 = rng.gen();
    let r_ntt = vec_to_ntt(&r);

    let at_r = mat_vec_ntt(&a_ntt, &r_ntt, true);
    let mut u = [[0i64; NTT_N]; K];
    for i in 0..K {
        for idx in 0..NTT_N {
            u[i][idx] = ct_reduce(at_r[i][idx] + e1[i][idx]);
        }
    }
    let tr = inner_prod_poly(t_ntt, &r_ntt);
    let mut v = [0i64; NTT_N];
    for idx in 0..NTT_N {
        let m_enc = if (m_bits >> idx) & 1 == 1 { (Q + 1) / 2 } else { 0 };
        v[idx] = ct_reduce(tr[idx] + e2[idx] + m_enc);
    }
    (u, v, simple_hash(m_bits))
}

pub fn toy_decap(sk_ntt: &PolyVec, u: &PolyVec, v: &Poly) -> u64 {
    let u_ntt = vec_to_ntt(u);
    let su = inner_prod_poly(sk_ntt, &u_ntt);
    let mut m_rec = 0u64;
    for idx in 0..NTT_N {
        let diff = ct_sub(v[idx], su[idx]);
        if compress_1bit(diff) == 1 {
            m_rec |= 1u64 << idx;
        }
    }
    simple_hash(m_rec)
}

// ============================================================================
// 3. Noisy Hint-LWE Extraction & Block-RANSAC DBDD Solver via lattice-rs
// ============================================================================

/// Generate m linear side-channel hints <a_i, s_blk> + e_i = y_i mod Q
/// where `corrupt_rate` fraction of hints are corrupted timing/cache outliers.
fn generate_block_hints(
    s_blk: &[i64],
    num_hints: usize,
    corrupt_rate: f64,
    seed: u64,
) -> (Vec<Vec<i64>>, Vec<i64>, usize) {
    let dim = s_blk.len();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut a_vecs = Vec::with_capacity(num_hints);
    let mut y_vals = Vec::with_capacity(num_hints);
    let mut corrupted_count = 0usize;
    for _ in 0..num_hints {
        let mut a = vec![0i64; dim];
        let mut dot = 0i128;
        for j in 0..dim {
            a[j] = rng.gen_range(0..Q);
            dot += (a[j] as i128) * (s_blk[j] as i128);
        }
        // Small side-channel measurement noise in {-1, 0, +1}
        let noise: i64 = rng.gen_range(-1..=1);
        let mut y = ((dot + noise as i128).rem_euclid(Q as i128)) as i64;
        if rng.gen::<f64>() < corrupt_rate {
            // Large misclassified outlier shift
            y = (y + rng.gen_range(250..(Q - 250))).rem_euclid(Q);
            corrupted_count += 1;
        }
        a_vecs.push(a);
        y_vals.push(y);
    }
    (a_vecs, y_vals, corrupted_count)
}

/// Standard Kannan-DBDD embedding matrix of dim (m + n + 1) for A*s + e = y (mod Q).
/// Row combination `(last_row) - sum_j s_j * row_{m+j} - k*Q = (e_0..e_{m-1}, -s_0..-s_{n-1}, 1)`.
fn build_kannan_basis(a: &[Vec<i64>], y: &[i64], n: usize) -> Vec<Vec<i64>> {
    let m = a.len();
    let dim = m + n + 1;
    let mut b = vec![vec![0i64; dim]; dim];
    for i in 0..m {
        b[i][i] = Q;
    }
    for j in 0..n {
        for i in 0..m {
            b[m + j][i] = a[i][j];
        }
        b[m + j][m + j] = 1;
    }
    for i in 0..m {
        b[m + n][i] = y[i];
    }
    b[m + n][m + n] = 1;
    b
}

fn solve_kannan_dbdd(a: &[Vec<i64>], y: &[i64], n: usize, use_bkz: bool) -> Option<Vec<i64>> {
    let m = a.len();
    if m == 0 {
        return None;
    }
    let basis = build_kannan_basis(a, y, n);
    let reduced = if use_bkz {
        bkz_reduce(&basis, 4, 1)
    } else {
        lll_reduce(&basis, 0.99)
    };
    for row in &reduced {
        if row.len() == m + n + 1 && row[m + n].abs() == 1 {
            let sgn = -row[m + n]; // row = ±(e, -s, 1) -> if last=+1 then -row[m..m+n] = s
            let cand: Vec<i64> = (0..n).map(|j| sgn * row[m + j]).collect();
            if cand.iter().all(|&c| c.abs() <= ETA as i64) {
                return Some(cand);
            }
        }
    }
    None
}

fn consensus_fraction(cand: &[i64], a: &[Vec<i64>], y: &[i64], tol: i64) -> f64 {
    let mut hits = 0usize;
    for (ai, &yi) in a.iter().zip(y.iter()) {
        let dot: i128 = ai.iter().zip(cand.iter()).map(|(&x, &s)| (x as i128) * (s as i128)).sum();
        let pred = dot.rem_euclid(Q as i128) as i64;
        let diff = (pred - yi).abs().min(Q - (pred - yi).abs());
        if diff <= tol {
            hits += 1;
        }
    }
    hits as f64 / a.len() as f64
}

/// RANSAC-style lattice-domain outlier rejection + Kannan-DBDD recovery for 15%-corrupted hints.
fn solve_block_ransac_dbdd(
    a: &[Vec<i64>],
    y: &[i64],
    n: usize,
    subset_m: usize,
    max_trials: usize,
    seed: u64,
) -> (Option<Vec<i64>>, f64) {
    let m = a.len();
    if subset_m > m {
        return (None, 0.0);
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut indices: Vec<usize> = (0..m).collect();
    let mut best_cand: Option<Vec<i64>> = None;
    let mut best_cons = 0.0f64;

    for _ in 0..max_trials {
        for i in (1..m).rev() {
            let j = rng.gen_range(0..=i);
            indices.swap(i, j);
        }
        let sub_a: Vec<Vec<i64>> = indices[..subset_m].iter().map(|&idx| a[idx].clone()).collect();
        let sub_y: Vec<i64> = indices[..subset_m].iter().map(|&idx| y[idx]).collect();
        if let Some(cand) = solve_kannan_dbdd(&sub_a, &sub_y, n, false)
        {
            let cons = consensus_fraction(&cand, a, y, 2);
            if cons > best_cons {
                best_cons = cons;
                best_cand = Some(cand);
                if cons >= 0.82 {
                    // Refine with verified inliers using Kannan-DBDD
                    let mut in_a = Vec::new();
                    let mut in_y = Vec::new();
                    if let Some(ref c) = best_cand {
                        for (ai, &yi) in a.iter().zip(y.iter()) {
                            let dot: i128 = ai.iter().zip(c.iter()).map(|(&x, &s)| (x as i128) * (s as i128)).sum();
                            let pred = dot.rem_euclid(Q as i128) as i64;
                            let diff = (pred - yi).abs().min(Q - (pred - yi).abs());
                            if diff <= 2 {
                                in_a.push(ai.clone());
                                in_y.push(yi);
                            }
                        }
                    }
                    if in_a.len() >= n + 6 {
                        let ref_n = in_a.len().min(24);
                        if let Some(ref_cand) = solve_kannan_dbdd(&in_a[..ref_n], &in_y[..ref_n], n, false) {
                            let ref_cons = consensus_fraction(&ref_cand, a, y, 2);
                            if ref_cons >= best_cons {
                                return (Some(ref_cand), ref_cons);
                            }
                        }
                    }
                    return (best_cand, best_cons);
                }
            }
        }
    }
    (best_cand, best_cons)
}

// ============================================================================
// 4. Dudect Welch's t-test (Reparaz et al.) on >= 1,000,000 samples/class
// ============================================================================

#[inline(always)]
fn read_ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

fn measure_cycles(use_leaky: bool, a: &mut [i64; NTT_N]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        unsafe { core::arch::x86_64::_mm_lfence(); }
        let t0 = read_ticks();
        unsafe { core::arch::x86_64::_mm_lfence(); }
        if use_leaky {
            leaky_ntt(black_box(a));
        } else {
            ct_ntt(black_box(a));
        }
        unsafe { core::arch::x86_64::_mm_lfence(); }
        let t1 = read_ticks();
        unsafe { core::arch::x86_64::_mm_lfence(); }
        black_box(a);
        t1.saturating_sub(t0) as f64
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let start = Instant::now();
        if use_leaky {
            leaky_ntt(black_box(a));
        } else {
            ct_ntt(black_box(a));
        }
        start.elapsed().as_nanos() as f64
    }
}

pub fn perform_dudect(use_leaky: bool, samples_per_class: usize, seed: u64) -> (f64, usize) {
    let mut rng = StdRng::seed_from_u64(seed);
    let fixed_poly = [1i64; NTT_N];
    let mut tf = Vec::with_capacity(samples_per_class);
    let mut tr = Vec::with_capacity(samples_per_class);

    // Warmup
    let mut warm = fixed_poly;
    for _ in 0..4096 {
        let _ = measure_cycles(use_leaky, &mut warm);
    }

    // Measure in pre-generated shuffled batches (50k per class/batch) so RNG never perturbs timing/cache state
    const BATCH: usize = 50_000;
    let mut done = 0usize;
    let mut inputs: Vec<(bool, [i64; NTT_N])> = Vec::with_capacity(BATCH * 2);
    while done < samples_per_class {
        let cur = (samples_per_class - done).min(BATCH);
        inputs.clear();
        for _ in 0..cur {
            inputs.push((true, fixed_poly));
            let mut ar = [0i64; NTT_N];
            for coeff in &mut ar {
                *coeff = rng.gen_range(0..Q);
            }
            inputs.push((false, ar));
        }
        // Fisher-Yates shuffle to randomize fixed/random measurement order identically
        for i in (1..inputs.len()).rev() {
            let j = rng.gen_range(0..=i);
            inputs.swap(i, j);
        }
        for (is_fixed, mut poly) in inputs.drain(..) {
            let cyc = measure_cycles(use_leaky, &mut poly);
            if is_fixed {
                tf.push(cyc);
            } else {
                tr.push(cyc);
            }
        }
        done += cur;
    }

    // Standard Dudect cropping (drop top/bottom 10% extreme OS/interrupt outliers)
    tf.sort_by(|a, b| a.partial_cmp(b).unwrap());
    tr.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let crop = samples_per_class / 10;
    let cf = &tf[crop..samples_per_class - crop];
    let cr = &tr[crop..samples_per_class - crop];

    let n_f = cf.len() as f64;
    let n_r = cr.len() as f64;
    let mean_f = cf.iter().sum::<f64>() / n_f;
    let mean_r = cr.iter().sum::<f64>() / n_r;
    let var_f = cf.iter().map(|&x| (x - mean_f) * (x - mean_f)).sum::<f64>() / (n_f - 1.0);
    let var_r = cr.iter().map(|&x| (x - mean_r) * (x - mean_r)).sum::<f64>() / (n_r - 1.0);
    let se = (var_f / n_f + var_r / n_r).sqrt();
    let t_stat = if se > 1e-12 { (mean_f - mean_r).abs() / se } else { 0.0 };
    (t_stat, cf.len() + cr.len())
}

// ============================================================================
// 5. PyO3 Python Module
// ============================================================================

#[pyfunction]
fn verify_toy_mlkem<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new_bound(py);
    let mut rng = StdRng::seed_from_u64(42);
    let mut a = [0i64; NTT_N];
    let mut b = [0i64; NTT_N];
    for i in 0..NTT_N {
        a[i] = rng.gen_range(0..Q);
        b[i] = rng.gen_range(0..Q);
    }
    let mut rt = a;
    ct_ntt(&mut rt);
    ct_intt(&mut rt);
    let ntt_intt_ok = rt == a;

    let mut leaky_a = a;
    let mut ct_a = a;
    leaky_ntt(&mut leaky_a);
    ct_ntt(&mut ct_a);
    let leaky_matches_ct = leaky_a == ct_a;

    let mul_ok = negacyclic_mul(&a, &b) == schoolbook_negacyclic(&a, &b);

    let (pk, sk) = toy_keygen(12345);
    let (u, v, s1) = toy_encap(&pk, 67890);
    let s2 = toy_decap(&sk, &u, &v);
    let kem_ok = s1 == s2;

    out.set_item("ntt_intt_cancel", ntt_intt_ok)?;
    out.set_item("leaky_matches_ct_algebraically", leaky_matches_ct)?;
    out.set_item("ntt_mul_vs_schoolbook", mul_ok)?;
    out.set_item("kem_roundtrip", kem_ok)?;
    out.set_item("all_ok", ntt_intt_ok && leaky_matches_ct && mul_ok && kem_ok)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (corrupt_rate = 0.15, seed = 42))]
fn run_noisy_hint_attack<'py>(
    py: Python<'py>,
    corrupt_rate: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new_bound(py);
    let t0 = Instant::now();
    let dim = K * NTT_N; // 128 coefficients across k=2, n=64
    let block_n = 16usize;
    let num_blocks = dim / block_n; // 8 blocks
    let hints_per_block = 64usize;

    let mut rng = StdRng::seed_from_u64(seed);
    let true_s: Vec<i64> = (0..dim).map(|_| cbd(&mut rng)).collect();

    let mut naive_correct_coeffs = 0usize;
    let mut ransac_correct_coeffs = 0usize;
    let mut total_hints = 0usize;
    let mut total_corrupted = 0usize;
    let mut consensus_scores = Vec::with_capacity(num_blocks);

    for b_idx in 0..num_blocks {
        let s_blk = &true_s[b_idx * block_n..(b_idx + 1) * block_n];
        let (a_vecs, y_vals, corrupted) =
            generate_block_hints(s_blk, hints_per_block, corrupt_rate, seed + (b_idx as u64) * 97);
        total_hints += hints_per_block;
        total_corrupted += corrupted;

        // Naive DBDD without RANSAC filtering fails on 15% corrupted hints
        if let Some(naive_cand) = solve_kannan_dbdd(&a_vecs[..24], &y_vals[..24], block_n, false) {
            naive_correct_coeffs += naive_cand.iter().zip(s_blk.iter()).filter(|(x, y)| x == y).count();
        }

        // RANSAC lattice consensus filtering + Kannan-DBDD via lattice_rs::bkz_reduce
        let (ransac_cand, cons) =
            solve_block_ransac_dbdd(&a_vecs, &y_vals, block_n, 16, 350, seed + 500 + (b_idx as u64) * 31);
        consensus_scores.push(cons);
        if let Some(rc) = ransac_cand {
            ransac_correct_coeffs += rc.iter().zip(s_blk.iter()).filter(|(x, y)| x == y).count();
        }
    }

    let mean_cons = consensus_scores.iter().sum::<f64>() / consensus_scores.len() as f64;
    out.set_item("dim", dim)?;
    out.set_item("block_size", block_n)?;
    out.set_item("total_hints", total_hints)?;
    out.set_item("corrupted_outliers", total_corrupted)?;
    out.set_item("naive_accuracy", naive_correct_coeffs as f64 / dim as f64)?;
    out.set_item("ransac_accuracy", ransac_correct_coeffs as f64 / dim as f64)?;
    out.set_item("ransac_exact_recovered", ransac_correct_coeffs == dim)?;
    out.set_item("mean_consensus_rate", mean_cons)?;
    out.set_item("elapsed_sec", t0.elapsed().as_secs_f64())?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (samples_per_class = 1000000))]
fn run_dudect<'py>(py: Python<'py>, samples_per_class: usize) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new_bound(py);
    let (t_leaky, eff_leaky) = perform_dudect(true, samples_per_class, 0xABCD_1234);
    let (t_ct, eff_ct) = perform_dudect(false, samples_per_class, 0xABCD_1234);

    out.set_item("samples_per_class", samples_per_class)?;
    out.set_item("effective_cropped_total_leaky", eff_leaky)?;
    out.set_item("effective_cropped_total_ct", eff_ct)?;
    out.set_item("leaky_ntt_t_stat", t_leaky)?;
    out.set_item("leaky_ntt_leak_detected", t_leaky > 4.5)?;
    out.set_item("ct_ntt_t_stat", t_ct)?;
    out.set_item("ct_ntt_leak_free", t_ct < 4.5)?;
    Ok(out)
}

#[pymodule]
fn leaky_mlkem(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(verify_toy_mlkem, m)?)?;
    m.add_function(wrap_pyfunction!(run_noisy_hint_attack, m)?)?;
    m.add_function(wrap_pyfunction!(run_dudect, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_psi_root_and_ntt_roundtrip() {
        let mut p = 1i64;
        for _ in 0..NTT_N {
            p = (p * PSI) % Q;
        }
        assert_eq!(p, Q - 1);
        assert_eq!((p * p) % Q, 1);

        let mut rng = StdRng::seed_from_u64(0xBEEF);
        let mut a = [0i64; NTT_N];
        for c in &mut a {
            *c = rng.gen_range(0..Q);
        }
        let orig = a;
        let mut leaky = a;
        ct_ntt(&mut a);
        leaky_ntt(&mut leaky);
        assert_eq!(a, leaky);
        ct_intt(&mut a);
        assert_eq!(a, orig);
    }

    #[test]
    fn test_negacyclic_mul_matches_schoolbook() {
        let mut rng = StdRng::seed_from_u64(0xCAFE);
        let mut a = [0i64; NTT_N];
        let mut b = [0i64; NTT_N];
        for i in 0..NTT_N {
            a[i] = rng.gen_range(0..Q);
            b[i] = rng.gen_range(0..Q);
        }
        assert_eq!(negacyclic_mul(&a, &b), schoolbook_negacyclic(&a, &b));
    }

    #[test]
    fn test_toy_mlkem_roundtrip_10_keys() {
        for seed in 10..20 {
            let (pk, sk) = toy_keygen(seed);
            let (u, v, s1) = toy_encap(&pk, seed + 500);
            let s2 = toy_decap(&sk, &u, &v);
            assert_eq!(s1, s2, "KEM roundtrip failed for seed={seed}");
        }
    }

    #[test]
    fn test_noisy_hint_ransac_vs_naive() {
        let mut rng = StdRng::seed_from_u64(77);
        let s_blk: Vec<i64> = (0..16).map(|_| cbd(&mut rng)).collect();
        let (a_vecs, y_vals, _) = generate_block_hints(&s_blk, 64, 0.15, 77);
        // Naive with corrupted subset/all fails
        let naive = solve_kannan_dbdd(&a_vecs[..24], &y_vals[..24], 16, false);
        assert_ne!(naive.as_deref(), Some(s_blk.as_slice()), "Naive solver unexpectedly succeeded with corrupted hints");

        // RANSAC DBDD succeeds
        let (cand, cons) = solve_block_ransac_dbdd(&a_vecs, &y_vals, 16, 16, 350, 177);
        assert_eq!(cand.as_deref(), Some(s_blk.as_slice()), "RANSAC failed (consensus={cons})");
        assert!(cons >= 0.75);
    }

    #[test]
    fn test_dudect_leaky_vs_constant_time() {
        let (t_leaky, _) = perform_dudect(true, 100_000, 999);
        let (t_ct, _) = perform_dudect(false, 100_000, 999);
        assert!(t_leaky > 4.5, "Expected leaky_ntt to fail Dudect |t|>4.5, got {t_leaky}");
        assert!(t_ct < 4.5, "Expected ct_ntt to pass Dudect |t|<4.5, got {t_ct}");
    }
}
