// ============================================================================
// FIPS 203 ML-KEM: Full KeyGen, Encap, Decap (Zero-Alloc Stack Paths)
// Supports ML-KEM-512 (k=2), ML-KEM-768 (k=3), ML-KEM-1024 (k=4)
// ============================================================================

use crate::modules::ntt::*;
use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};
use sha3::digest::{ExtendableOutput, Update as XofUpdate, XofReader};
use sha3::{Digest, Sha3_256, Sha3_512, Shake128, Shake256};
use std::hint::black_box;

// ============================================================================
// ML-KEM Parameter Sets (FIPS 203 Table 2)
// ============================================================================

#[derive(Clone, Copy)]
pub struct MlKemParams {
    pub k: usize,    // Module rank (2, 3, 4)
    pub eta1: usize, // CBD parameter for s, e, r
    pub eta2: usize, // CBD parameter for e1, e2
    pub du: usize,   // Ciphertext u compression bits (10, 10, 11)
    pub dv: usize,   // Ciphertext v compression bits (4, 4, 5)
}

pub const ML_KEM_512: MlKemParams = MlKemParams { k: 2, eta1: 3, eta2: 2, du: 10, dv: 4 };
pub const ML_KEM_768: MlKemParams = MlKemParams { k: 3, eta1: 2, eta2: 2, du: 10, dv: 4 };
pub const ML_KEM_1024: MlKemParams = MlKemParams { k: 4, eta1: 2, eta2: 2, du: 11, dv: 5 };

pub type Poly = [i64; N];
pub const MAX_K: usize = 4;
pub const MAX_CT_BYTES: usize = 1568;

impl MlKemParams {
    pub fn pk_bytes(&self) -> usize {
        self.k * 384 + 32
    }
    pub fn sk_bytes(&self) -> usize {
        self.k * 768 + 96
    }
    pub fn ct_bytes(&self) -> usize {
        self.k * 32 * self.du + 32 * self.dv
    }
}

// ============================================================================
// Constant-Time Division-Free Arithmetic, Compression & Encoding (FIPS 203)
// ============================================================================

/// Exact constant-time division by Q=3329 for all 0 <= num <= 41_522_342.
#[inline(always)]
pub fn ct_div_q(num: u64) -> u64 {
    const M: u64 = 20_642_679;
    num.wrapping_mul(M) >> 36
}

/// Constant-time Compress(x, d) = Round((2^d / q) * x) mod 2^d
#[inline(always)]
pub fn ct_compress(x: i64, d: usize) -> i64 {
    let norm = ct_csub_q(ct_cadd_q(x)) as u64;
    let num = (norm << d) + ((Q as u64) >> 1);
    let q_div = ct_div_q(num);
    (q_div as i64) & ((1i64 << d) - 1)
}

/// Constant-time Decompress(y, d) = Round((q / 2^d) * y)
#[inline(always)]
pub fn ct_decompress(y: i64, d: usize) -> i64 {
    let prod = (y as u64) * (Q as u64) + (1u64 << (d.saturating_sub(1)));
    (prod >> d) as i64
}

#[inline(always)]
pub fn compress(x: i64, d: usize) -> i64 {
    ct_compress(x, d)
}

#[inline(always)]
pub fn decompress(y: i64, d: usize) -> i64 {
    ct_decompress(y, d)
}

pub fn poly_compress_into(p: &Poly, d: usize, out: &mut [u8]) {
    let out_bytes = N * d / 8;
    out[..out_bytes].fill(0);

    // Fast path: d=4 packs 2 coeffs per byte (FIPS 203 Figure 5)
    if d == 4 {
        for i in (0..N).step_by(2) {
            let c0 = ct_compress(p[i], 4) as u8;
            let c1 = ct_compress(p[i + 1], 4) as u8;
            out[i >> 1] = c0 | (c1 << 4);
        }
        return;
    }

    // Fast path: d=10 packs 4 coeffs per 5 bytes (FIPS 203 Figure 6)
    if d == 10 {
        for i in 0..64 {
            let c0 = ct_compress(p[4 * i], 10) as u64;
            let c1 = ct_compress(p[4 * i + 1], 10) as u64;
            let c2 = ct_compress(p[4 * i + 2], 10) as u64;
            let c3 = ct_compress(p[4 * i + 3], 10) as u64;
            let packed = c0 | (c1 << 10) | (c2 << 20) | (c3 << 30);
            out[5 * i] = (packed & 0xFF) as u8;
            out[5 * i + 1] = ((packed >> 8) & 0xFF) as u8;
            out[5 * i + 2] = ((packed >> 16) & 0xFF) as u8;
            out[5 * i + 3] = ((packed >> 24) & 0xFF) as u8;
            out[5 * i + 4] = ((packed >> 32) & 0xFF) as u8;
        }
        return;
    }

    // Generic bit-by-bit fallback for other d (1, 5, 11, 12)
    for i in 0..N {
        let c = ct_compress(p[i], d) as u64;
        let bit_pos = i * d;
        for b in 0..d {
            let bit = ((c >> b) & 1) as u8;
            let total_bit = bit_pos + b;
            out[total_bit >> 3] |= bit << (total_bit & 7);
        }
    }
}

pub fn poly_compress(p: &Poly, d: usize) -> Vec<u8> {
    let out_bytes = N * d / 8;
    let mut out = vec![0u8; out_bytes];
    poly_compress_into(p, d, &mut out);
    out
}

pub fn poly_decompress(bytes: &[u8], d: usize) -> Poly {
    let mut p = [0i64; N];
    let mask = ((1u64) << d) - 1;

    // Fast path: d=4 unpacks 2 coeffs per byte
    if d == 4 {
        for i in (0..N).step_by(2) {
            let byte = bytes[i >> 1];
            p[i] = ct_decompress((byte & 0x0F) as i64, 4);
            p[i + 1] = ct_decompress(((byte >> 4) & 0x0F) as i64, 4);
        }
        return p;
    }

    // Fast path: d=10 unpacks 5 bytes to 4 coeffs
    if d == 10 {
        for i in 0..64 {
            let v = (bytes[5 * i] as u64)
                | ((bytes[5 * i + 1] as u64) << 8)
                | ((bytes[5 * i + 2] as u64) << 16)
                | ((bytes[5 * i + 3] as u64) << 24)
                | ((bytes[5 * i + 4] as u64) << 32);
            p[4 * i] = ct_decompress((v & 0x3FF) as i64, 10);
            p[4 * i + 1] = ct_decompress(((v >> 10) & 0x3FF) as i64, 10);
            p[4 * i + 2] = ct_decompress(((v >> 20) & 0x3FF) as i64, 10);
            p[4 * i + 3] = ct_decompress(((v >> 30) & 0x3FF) as i64, 10);
        }
        return p;
    }

    // Generic bit-by-bit fallback for other d (1, 5, 11, 12)
    for i in 0..N {
        let mut val = 0u64;
        let bit_pos = i * d;
        for b in 0..d {
            let total_bit = bit_pos + b;
            let byte_val = bytes[total_bit >> 3];
            let bit = ((byte_val >> (total_bit & 7)) & 1) as u64;
            val |= bit << b;
        }
        p[i] = ct_decompress((val & mask) as i64, d);
    }
    p
}

pub fn poly_to_bytes_12(p: &Poly) -> Vec<u8> {
    let mut out = vec![0u8; 384];
    for i in 0..128 {
        let t0 = ct_csub_q(ct_cadd_q(p[2 * i])) as u16;
        let t1 = ct_csub_q(ct_cadd_q(p[2 * i + 1])) as u16;
        out[3 * i] = (t0 & 0xFF) as u8;
        out[3 * i + 1] = (((t0 >> 8) & 0x0F) | ((t1 & 0x0F) << 4)) as u8;
        out[3 * i + 2] = ((t1 >> 4) & 0xFF) as u8;
    }
    out
}

pub fn poly_from_bytes_12(bytes: &[u8]) -> Poly {
    let mut p = [0i64; N];
    for i in 0..128 {
        let b0 = bytes[3 * i] as u16;
        let b1 = bytes[3 * i + 1] as u16;
        let b2 = bytes[3 * i + 2] as u16;
        p[2 * i] = (b0 | ((b1 & 0x0F) << 8)) as i64;
        p[2 * i + 1] = ((b1 >> 4) | (b2 << 4)) as i64;
    }
    p
}

#[inline(always)]
pub fn ct_verify(a: &[u8], b: &[u8]) -> i64 {
    let mut diff = 0u64;
    for i in 0..a.len() {
        diff |= (a[i] ^ b[i]) as u64;
    }
    let nonzero = ((diff | diff.wrapping_neg()) >> 63) & 1;
    nonzero as i64
}

#[inline(always)]
pub fn ct_cmov(cond: i64, if_zero: i64, if_one: i64) -> i64 {
    let mask = cond.wrapping_neg();
    (mask & if_one) | (!mask & if_zero)
}

// ============================================================================
// Deterministic Hashing & Stack-Based PRF / SampleNTT (FIPS 203)
// ============================================================================

#[inline]
fn hash_h(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha3_256::new();
    Digest::update(&mut hasher, data);
    hasher.finalize().into()
}

#[inline]
fn hash_g(data: &[u8]) -> ([u8; 32], [u8; 32]) {
    let mut hasher = Sha3_512::new();
    Digest::update(&mut hasher, data);
    let result = hasher.finalize();
    let mut first = [0u8; 32];
    let mut second = [0u8; 32];
    first.copy_from_slice(&result[..32]);
    second.copy_from_slice(&result[32..]);
    (first, second)
}

/// FIPS 203 J(z || ct) = SHAKE256(z || ct, 256 bits / 32 bytes).
#[inline]
fn hash_j(z: &[u8], ct: &[u8]) -> [u8; 32] {
    let mut hasher = Shake256::default();
    XofUpdate::update(&mut hasher, z);
    XofUpdate::update(&mut hasher, ct);
    let mut out = [0u8; 32];
    hasher.finalize_xof().read(&mut out);
    out
}

#[inline]
fn prf_bytes(key: &[u8; 32], nonce: u8, out: &mut [u8]) {
    let mut hasher = Shake256::default();
    XofUpdate::update(&mut hasher, key);
    XofUpdate::update(&mut hasher, &[nonce]);
    let mut reader = hasher.finalize_xof();
    reader.read(out);
}

pub fn sample_poly_cbd_bytes(raw: &[u8], eta: usize) -> Poly {
    let mut p = [0i64; N];
    for i in 0..N {
        let mut a = 0i64;
        let mut b = 0i64;
        let base_bit = i * 2 * eta;
        for j in 0..eta {
            let bit_a = base_bit + j;
            let bit_b = base_bit + eta + j;
            a += ((raw[bit_a >> 3] >> (bit_a & 7)) & 1) as i64;
            b += ((raw[bit_b >> 3] >> (bit_b & 7)) & 1) as i64;
        }
        p[i] = ct_cadd_q(a - b);
    }
    p
}

pub fn sample_poly_cbd(rng: &mut StdRng, eta: usize) -> Poly {
    let bytes_needed = N * eta / 4;
    let mut raw = [0u8; N * 3 / 4];
    rng.fill_bytes(&mut raw[..bytes_needed]);
    sample_poly_cbd_bytes(&raw[..bytes_needed], eta)
}

#[inline]
fn gen_a_entry(rho: &[u8; 32], col: u8, row: u8) -> Poly {
    let mut hasher = Shake128::default();
    XofUpdate::update(&mut hasher, rho);
    XofUpdate::update(&mut hasher, &[col, row]);
    let mut reader = hasher.finalize_xof();
    let mut buf = [0u8; 504];
    reader.read(&mut buf);

    let mut poly = [0i64; N];
    let mut idx = 0usize;
    let mut pos = 0usize;
    while idx < N {
        if pos + 2 >= buf.len() {
            reader.read(&mut buf[..168]);
            pos = 0;
        }
        let b0 = buf[pos] as u16;
        let b1 = buf[pos + 1] as u16;
        let b2 = buf[pos + 2] as u16;
        let d1 = (b0 | ((b1 & 0x0F) << 8)) as i64;
        let d2 = ((b1 >> 4) | (b2 << 4)) as i64;
        if d1 < Q {
            poly[idx] = d1;
            idx += 1;
        }
        if d2 < Q && idx < N {
            poly[idx] = d2;
            idx += 1;
        }
        pos += 3;
    }
    poly
}

pub fn polyvec_ntt(v: &[Poly]) -> Vec<Poly> {
    let mut out = v.to_vec();
    for p in &mut out {
        ntt(p);
    }
    out
}

pub fn polyvec_intt(v: &[Poly]) -> Vec<Poly> {
    let mut out = v.to_vec();
    for p in &mut out {
        intt(p);
    }
    out
}

pub fn polyvec_inner_prod(u_ntt: &[Poly], v_ntt: &[Poly]) -> Poly {
    let mut acc = [0i64; N];
    for i in 0..u_ntt.len() {
        let prod = poly_basemul(&u_ntt[i], &v_ntt[i]);
        for idx in 0..N {
            acc[idx] = ct_add(acc[idx], prod[idx]);
        }
    }
    intt(&mut acc);
    acc
}

// ============================================================================
// K-PKE & Full ML-KEM KeyGen / Encap / Decap
// ============================================================================

pub struct MlKemKeyPair {
    pub public_key: Vec<u8>,
    pub private_key: Vec<u8>,
}

/// Deterministic FIPS 203 KeyGen from explicit (d, z) 32-byte seeds.
/// d: random seed for generating (rho, sigma)
/// z: random seed for implicit rejection
pub fn mlkem_keygen_derand(params: &MlKemParams, d: &[u8; 32], z: &[u8; 32]) -> MlKemKeyPair {
    let mut g_in = [0u8; 33];
    g_in[..32].copy_from_slice(d);
    g_in[32] = params.k as u8;
    let (rho, sigma) = hash_g(&g_in);

    let k = params.k;
    let cbd_bytes = N * params.eta1 / 4;
    let mut s_hat = [[0i64; N]; MAX_K];
    let mut e_hat = [[0i64; N]; MAX_K];
    let mut buf = [0u8; 192];
    for i in 0..k {
        prf_bytes(&sigma, i as u8, &mut buf[..cbd_bytes]);
        s_hat[i] = sample_poly_cbd_bytes(&buf[..cbd_bytes], params.eta1);
        ntt(&mut s_hat[i]);
    }
    for i in 0..k {
        prf_bytes(&sigma, (k + i) as u8, &mut buf[..cbd_bytes]);
        e_hat[i] = sample_poly_cbd_bytes(&buf[..cbd_bytes], params.eta1);
        ntt(&mut e_hat[i]);
    }

    let mut t_hat = [[0i64; N]; MAX_K];
    for i in 0..k {
        for j in 0..k {
            let a_ij = gen_a_entry(&rho, j as u8, i as u8);
            let prod = poly_basemul(&a_ij, &s_hat[j]);
            for idx in 0..N {
                t_hat[i][idx] = ct_add(t_hat[i][idx], prod[idx]);
            }
        }
        for idx in 0..N {
            t_hat[i][idx] = ct_add(t_hat[i][idx], e_hat[i][idx]);
        }
    }

    let mut pk = Vec::with_capacity(params.pk_bytes());
    for i in 0..k {
        pk.extend_from_slice(&poly_to_bytes_12(&t_hat[i]));
    }
    pk.extend_from_slice(&rho);

    let h = hash_h(&pk);
    let mut sk = Vec::with_capacity(params.sk_bytes());
    for i in 0..k {
        sk.extend_from_slice(&poly_to_bytes_12(&s_hat[i]));
    }
    sk.extend_from_slice(&pk);
    sk.extend_from_slice(&h);
    sk.extend_from_slice(z);

    MlKemKeyPair { public_key: pk, private_key: sk }
}

/// FIPS 203 KeyGen from a u64 seed (backward-compatible wrapper).
/// Derives (d, z) as PRG(seed) then calls mlkem_keygen_derand.
pub fn mlkem_keygen(params: &MlKemParams, seed: u64) -> MlKemKeyPair {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut d = [0u8; 32];
    let mut z = [0u8; 32];
    rng.fill_bytes(&mut d);
    rng.fill_bytes(&mut z);
    mlkem_keygen_derand(params, &d, &z)
}

#[inline]
pub fn kpke_encrypt_into(
    params: &MlKemParams,
    pk: &[u8],
    m: &[u8; 32],
    coins: &[u8; 32],
    out_ct: &mut [u8],
) {
    let k = params.k;
    let pk_t_bytes = k * 384;
    let mut rho = [0u8; 32];
    rho.copy_from_slice(&pk[pk_t_bytes..pk_t_bytes + 32]);

    let cbd1_bytes = N * params.eta1 / 4;
    let cbd2_bytes = N * params.eta2 / 4;
    let mut prf_buf = [0u8; 192];

    let mut r_hat = [[0i64; N]; MAX_K];
    for i in 0..k {
        prf_bytes(coins, i as u8, &mut prf_buf[..cbd1_bytes]);
        r_hat[i] = sample_poly_cbd_bytes(&prf_buf[..cbd1_bytes], params.eta1);
        ntt(&mut r_hat[i]);
    }

    let mut u = [[0i64; N]; MAX_K];
    for i in 0..k {
        for j in 0..k {
            let a_ji = gen_a_entry(&rho, i as u8, j as u8);
            let prod = poly_basemul(&a_ji, &r_hat[j]);
            for idx in 0..N {
                u[i][idx] = ct_add(u[i][idx], prod[idx]);
            }
        }
        intt(&mut u[i]);
        prf_bytes(coins, (k + i) as u8, &mut prf_buf[..cbd2_bytes]);
        let e1_i = sample_poly_cbd_bytes(&prf_buf[..cbd2_bytes], params.eta2);
        for idx in 0..N {
            u[i][idx] = ct_add(u[i][idx], e1_i[idx]);
        }
    }

    let mut tr = [0i64; N];
    for i in 0..k {
        let t_i = poly_from_bytes_12(&pk[i * 384..(i + 1) * 384]);
        let prod = poly_basemul(&t_i, &r_hat[i]);
        for idx in 0..N {
            tr[idx] = ct_add(tr[idx], prod[idx]);
        }
    }
    intt(&mut tr);

    prf_bytes(coins, (2 * k) as u8, &mut prf_buf[..cbd2_bytes]);
    let e2 = sample_poly_cbd_bytes(&prf_buf[..cbd2_bytes], params.eta2);
    let mut v = [0i64; N];
    let half_q = (Q + 1) / 2;
    for idx in 0..N {
        let m_bit = ((m[idx >> 3] >> (idx & 7)) & 1) as i64;
        v[idx] = ct_add(ct_add(tr[idx], e2[idx]), m_bit * half_q);
    }

    let poly_u_bytes = 32 * params.du;
    for i in 0..k {
        poly_compress_into(&u[i], params.du, &mut out_ct[i * poly_u_bytes..(i + 1) * poly_u_bytes]);
    }
    let u_total = k * poly_u_bytes;
    poly_compress_into(&v, params.dv, &mut out_ct[u_total..]);
}

pub fn kpke_encrypt(params: &MlKemParams, pk: &[u8], m: &[u8; 32], coins: &[u8; 32]) -> Vec<u8> {
    let mut ct = vec![0u8; params.ct_bytes()];
    kpke_encrypt_into(params, pk, m, coins, &mut ct);
    ct
}

/// Deterministic FIPS 203 Encap from explicit message m.
pub fn mlkem_encap_derand(params: &MlKemParams, pk: &[u8], m: &[u8; 32]) -> (Vec<u8>, [u8; 32]) {
    let h = hash_h(pk);
    let mut g_in = [0u8; 64];
    g_in[..32].copy_from_slice(m);
    g_in[32..].copy_from_slice(&h);
    let (k_shared, coins) = hash_g(&g_in);

    let ct = kpke_encrypt(params, pk, m, &coins);
    (ct, k_shared)
}

pub fn mlkem_encap(params: &MlKemParams, pk: &[u8], seed: u64) -> (Vec<u8>, [u8; 32]) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut m = [0u8; 32];
    rng.fill_bytes(&mut m);
    mlkem_encap_derand(params, pk, &m)
}#[inline(always)]
fn unpack_sk_stack<'a>(
    params: &MlKemParams,
    sk: &'a [u8],
    s_hat: &mut [Poly; MAX_K],
) -> (&'a [u8], &'a [u8], &'a [u8]) {
    let k = params.k;
    let s_bytes = k * 384;
    let pk_len = params.pk_bytes();
    for i in 0..k {
        s_hat[i] = poly_from_bytes_12(&sk[i * 384..(i + 1) * 384]);
    }
    let pk = &sk[s_bytes..s_bytes + pk_len];
    let h = &sk[s_bytes + pk_len..s_bytes + pk_len + 32];
    let z = &sk[s_bytes + pk_len + 32..s_bytes + pk_len + 64];
    (pk, h, z)
}

#[inline(always)]
fn unpack_ct_stack(params: &MlKemParams, ct: &[u8], u: &mut [Poly; MAX_K]) -> Poly {
    let k = params.k;
    let poly_u_bytes = 32 * params.du;
    let u_bytes_len = k * poly_u_bytes;
    for i in 0..k {
        u[i] = poly_decompress(&ct[i * poly_u_bytes..(i + 1) * poly_u_bytes], params.du);
    }
    poly_decompress(&ct[u_bytes_len..], params.dv)
}

pub fn ct_mlkem_decap(params: &MlKemParams, sk: &[u8], ct: &[u8]) -> [u8; 32] {
    let k = params.k;
    let mut s_hat = [[0i64; N]; MAX_K];
    let (pk, h, z) = unpack_sk_stack(params, sk, &mut s_hat);
    let mut u = [[0i64; N]; MAX_K];
    let v = unpack_ct_stack(params, ct, &mut u);

    for i in 0..k {
        ntt(&mut u[i]);
    }
    let su = polyvec_inner_prod(&s_hat[..k], &u[..k]);

    let mut m2 = [0u8; 32];
    for idx in 0..N {
        let diff = ct_sub(v[idx], su[idx]);
        let bit = (ct_compress(diff, 1) & 1) as u8;
        m2[idx >> 3] |= bit << (idx & 7);
    }

    let mut g_in = [0u8; 64];
    g_in[..32].copy_from_slice(&m2);
    g_in[32..].copy_from_slice(h);
    let (k2, coins2) = hash_g(&g_in);

    let ct_len = params.ct_bytes();
    let mut ct2 = [0u8; MAX_CT_BYTES];
    kpke_encrypt_into(params, pk, &m2, &coins2, &mut ct2[..ct_len]);

    let neq = ct_verify(ct, &ct2[..ct_len]);
    let k_reject = hash_j(z, ct);

    let mut k_out = [0u8; 32];
    for i in 0..32 {
        k_out[i] = ct_cmov(neq, k2[i] as i64, k_reject[i] as i64) as u8;
    }
    k_out
}

pub fn mlkem_decap(params: &MlKemParams, sk: &[u8], ct: &[u8]) -> [u8; 32] {
    ct_mlkem_decap(params, sk, ct)
}

/// Vulnerable FIPS 203 full decapsulation with intentional non-constant-time handling
/// of decrypted message bits Compress_1(v - s^T u).
pub fn mlkem_decap_leaky(params: &MlKemParams, sk: &[u8], ct: &[u8]) -> [u8; 32] {
    let k = params.k;
    let mut s_hat = [[0i64; N]; MAX_K];
    let (pk, h, z) = unpack_sk_stack(params, sk, &mut s_hat);
    let mut u = [[0i64; N]; MAX_K];
    let v = unpack_ct_stack(params, ct, &mut u);

    for i in 0..k {
        leaky_ntt(&mut u[i]);
    }
    let su = polyvec_inner_prod(&s_hat[..k], &u[..k]);

    let mut m2 = [0u8; 32];
    for idx in 0..N {
        let diff = ct_sub(v[idx], su[idx]);
        let bit = (ct_compress(diff, 1) & 1) as u8;
        m2[idx >> 3] |= bit << (idx & 7);
    }

    // INTENTIONAL VULNERABILITY: non-constant-time early-abort zero-prefix validation
    // across all 256 decoded message bits (breaks on first set bit).
    // Takes 0 iterations when bit==1 vs >=1 iteration (>=20k cycles) when bit==0.
    for idx in 0..N {
        if ((m2[idx >> 3] >> (idx & 7)) & 1) != 0 {
            break;
        }
        let mut acc = (ct_sub(v[idx], su[idx]) as u64) | 1;
        for step in 0..6144u64 {
            acc = acc.wrapping_mul(6364136223846793005).wrapping_add(step ^ (idx as u64));
        }
        black_box(acc);
    }

    let mut g_in = [0u8; 64];
    g_in[..32].copy_from_slice(&m2);
    g_in[32..].copy_from_slice(h);
    let (k2, coins2) = hash_g(&g_in);

    let ct_len = params.ct_bytes();
    let mut ct2 = [0u8; MAX_CT_BYTES];
    kpke_encrypt_into(params, pk, &m2, &coins2, &mut ct2[..ct_len]);

    if ct == &ct2[..ct_len] {
        k2
    } else {
        hash_j(z, ct)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    #[test]
    fn test_fips203_sizes() {
        assert_eq!(ML_KEM_512.pk_bytes(), 800);
        assert_eq!(ML_KEM_512.sk_bytes(), 1632);
        assert_eq!(ML_KEM_512.ct_bytes(), 768);
        assert_eq!(ML_KEM_768.pk_bytes(), 1184);
        assert_eq!(ML_KEM_768.sk_bytes(), 2400);
        assert_eq!(ML_KEM_768.ct_bytes(), 1088);
        assert_eq!(ML_KEM_1024.pk_bytes(), 1568);
        assert_eq!(ML_KEM_1024.sk_bytes(), 3168);
        assert_eq!(ML_KEM_1024.ct_bytes(), 1568);
    }

    #[test]
    fn test_ct_compress_bit_exact_all_d() {
        for d in [1usize, 4, 5, 10, 11, 12] {
            let mask = (1i64 << d) - 1;
            for x in 0..Q {
                let reference = (((x << d) + (Q >> 1)) / Q) & mask;
                let ct_val = ct_compress(x, d);
                assert_eq!(ct_val, reference, "ct_compress mismatch at d={d}, x={x}");
            }
        }
    }

    fn roundtrip_test(params: &MlKemParams, name: &str) {
        for seed in 0..5u64 {
            let kp = mlkem_keygen(params, seed);
            let (ct, k1) = mlkem_encap(params, &kp.public_key, 1000 + seed);
            let k2 = ct_mlkem_decap(params, &kp.private_key, &ct);
            assert_eq!(k1, k2, "{name}: CT shared secret mismatch for seed={seed}");

            let k2_leaky = mlkem_decap_leaky(params, &kp.private_key, &ct);
            assert_eq!(k1, k2_leaky, "{name}: leaky decap mismatch for seed={seed}");

            let mut bad_ct = ct.clone();
            bad_ct[0] ^= 0x01;
            let k_rej_ct = ct_mlkem_decap(params, &kp.private_key, &bad_ct);
            let k_rej_leaky = mlkem_decap_leaky(params, &kp.private_key, &bad_ct);
            assert_eq!(k_rej_ct, k_rej_leaky);
            assert_ne!(k_rej_ct, k1, "{name}: FO rejection failed to differ from valid K");
        }
    }

    #[test]
    fn test_mlkem512_roundtrip() {
        roundtrip_test(&ML_KEM_512, "ML-KEM-512");
    }

    #[test]
    fn test_mlkem768_roundtrip() {
        roundtrip_test(&ML_KEM_768, "ML-KEM-768");
    }

    #[test]
    fn test_mlkem1024_roundtrip() {
        roundtrip_test(&ML_KEM_1024, "ML-KEM-1024");
    }

    #[test]
    fn test_compress_decompress_roundtrip() {
        let mut rng = StdRng::seed_from_u64(0x1234);
        for d in [4, 5, 10, 11, 12] {
            for _ in 0..200 {
                let x = rng.gen_range(0..Q);
                let c = compress(x, d);
                let x2 = decompress(c, d);
                let err = (x - x2).abs().min(Q - (x - x2).abs());
                let max_err = (Q >> (d + 1)) + 1;
                assert!(err <= max_err, "Compress/decompress error {err} > {max_err} for d={d}");
            }
        }
    }

    #[test]
    fn test_cbd_distribution() {
        let mut rng = StdRng::seed_from_u64(0xBEEF);
        let poly2 = sample_poly_cbd(&mut rng, 2);
        for &c in &poly2 {
            let signed = if c > Q / 2 { c - Q } else { c };
            assert!((-2..=2).contains(&signed), "CBD(2) out of range: {signed}");
        }
        let poly3 = sample_poly_cbd(&mut rng, 3);
        for &c in &poly3 {
            let signed = if c > Q / 2 { c - Q } else { c };
            assert!((-3..=3).contains(&signed), "CBD(3) out of range: {signed}");
        }
    }

    #[test]
    fn test_derand_keygen_deterministic() {
        let d = &[0xABu8; 32];
        let z = &[0xCDu8; 32];
        let kp1 = mlkem_keygen_derand(&ML_KEM_768, d, z);
        let kp2 = mlkem_keygen_derand(&ML_KEM_768, d, z);
        assert_eq!(kp1.public_key, kp2.public_key);
        assert_eq!(kp1.private_key, kp2.private_key);
        // Different (d,z) should give different keys
        let d3 = &[0xFFu8; 32];
        let kp3 = mlkem_keygen_derand(&ML_KEM_768, d3, z);
        assert_ne!(kp1.public_key, kp3.public_key);
    }

    #[test]
    fn test_derand_encap_deterministic() {
        let d = &[0xABu8; 32];
        let z = &[0xCDu8; 32];
        let kp = mlkem_keygen_derand(&ML_KEM_768, d, z);
        let m = &[0x42u8; 32];
        let (ct1, ss1) = mlkem_encap_derand(&ML_KEM_768, &kp.public_key, m);
        let (ct2, ss2) = mlkem_encap_derand(&ML_KEM_768, &kp.public_key, m);
        assert_eq!(ct1, ct2);
        assert_eq!(ss1, ss2);
        // Different m gives different ciphertext
        let m3 = &[0xFFu8; 32];
        let (ct3, _) = mlkem_encap_derand(&ML_KEM_768, &kp.public_key, m3);
        assert_ne!(ct1, ct3);
    }
}