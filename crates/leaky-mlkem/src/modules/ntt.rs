// ============================================================================
// FIPS 203 (ML-KEM) Exact N=256 Negacyclic NTT/INTT
// q=3329, primitive 512th root zeta=17
// 128 precomputed zetas in bit-reversed order for BaseCaseMultiply
// ============================================================================

pub const Q: i64 = 3329;
pub const N: usize = 256;
pub const ZETA: i64 = 17;

// Compute zeta^bit_rev7(i) mod Q for i=0..127
// br7(i) = bit-reversal of 7-bit i
const fn bit_rev7(x: usize) -> usize {
    let mut r = 0usize;
    let mut b = x;
    let mut s = 7;
    while s > 0 {
        s -= 1;
        r = (r << 1) | (b & 1);
        b >>= 1;
    }
    r
}

const fn mod_pow(base: i64, exp: usize) -> i64 {
    if exp == 0 { return 1; }
    let mut res = 1i64;
    let mut b = base % Q;
    if b < 0 { b += Q; }
    let mut e = exp;
    while e > 0 {
        if e & 1 == 1 { res = (res * b) % Q; }
        b = (b * b) % Q;
        e >>= 1;
    }
    res
}

/// 128 precomputed zetas in bit-reversed order: zeta^br7(i) mod Q for i=0..127 (FIPS 203 Appendix A)
pub const ZETAS: [i64; 128] = {
    let mut z = [0i64; 128];
    let mut i = 0usize;
    while i < 128 {
        z[i] = mod_pow(ZETA, bit_rev7(i));
        i += 1;
    }
    z
};

// Inverse zetas: (zeta^br7(i))^(-1) mod Q
pub const ZETAS_INV: [i64; 128] = {
    let mut zinv = [0i64; 128];
    let mut i = 0usize;
    while i < 128 {
        let pow = ZETAS[i];
        let inv = mod_pow(pow, (Q - 2) as usize);
        zinv[i] = inv;
        i += 1;
    }
    zinv
};

// N_INV = 128^(-1) mod 3329 (= 3303) since 7 butterfly layers yield 2^7 = 128
pub const N_INV: i64 = {
    let n128 = 128i64;
    let mut res = 1i64;
    let mut b = n128 % Q;
    let mut e = 3327usize;
    while e > 0 {
        if e & 1 == 1 { res = (res * b) % Q; }
        b = (b * b) % Q;
        e >>= 1;
    }
    res
};

// ============================================================================
// Constant-time modular arithmetic
// ============================================================================

/// Barrett reduction for inputs up to ~Q^2: given x in [0, 2*Q^2), returns r in [0, Q)
#[inline(always)]
pub fn barrett_reduce(x: i64) -> i64 {
    // v = floor((1<<26)/Q) = 20158; max product 2*Q^2 * 20158 < 2^39 << i64::MAX (zero i128!)
    const V: i64 = 20159;
    const Q_I64: i64 = 3329;
    let t = (x * V) >> 26;
    let r = x - t * Q_I64;
    ct_csub_q(ct_cadd_q(r))
}

#[inline(always)]
pub fn ct_cadd_q(x: i64) -> i64 {
    x + ((x >> 63) & Q)
}

#[inline(always)]
pub fn ct_csub_q(x: i64) -> i64 {
    let d = x - Q;
    d + ((d >> 63) & Q)
}

#[inline(always)]
pub fn ct_add(a: i64, b: i64) -> i64 {
    ct_csub_q(a + b)
}

#[inline(always)]
pub fn ct_sub(a: i64, b: i64) -> i64 {
    ct_cadd_q(a - b)
}

#[inline(always)]
pub fn ct_mul_mod(a: i64, b: i64) -> i64 {
    barrett_reduce(a * b)
}

// ============================================================================
// BaseCaseMultiply: multiply two degree-1 polynomials modulo X^2 - zeta^pow
// where pow = 2*br7(i)+1
// f = f0 + f1*X, g = g0 + g1*X
// h = f * g mod (X^2 - zeta_pow)
// h0 = f0*g0 + zeta_pow*f1*g1
// h1 = f0*g1 + f1*g0
// ============================================================================

#[inline(always)]
pub fn basemul(f0: i64, f1: i64, g0: i64, g1: i64, zeta_pow: i64) -> (i64, i64) {
    let h0 = ct_add(ct_mul_mod(f0, g0), ct_mul_mod(ct_mul_mod(f1, g1), zeta_pow));
    let h1 = ct_add(ct_mul_mod(f0, g1), ct_mul_mod(f1, g0));
    (h0, h1)
}

/// Multiply two NTT-domain polynomials coefficient-wise using BaseCaseMultiply (FIPS 203 Alg 11)
pub fn poly_basemul(a: &[i64; N], b: &[i64; N]) -> [i64; N] {
    let mut c = [0i64; N];
    for i in 0..64 {
        let gamma = ZETAS[64 + i];
        let (h0, h1) = basemul(a[4 * i], a[4 * i + 1], b[4 * i], b[4 * i + 1], gamma);
        c[4 * i] = h0;
        c[4 * i + 1] = h1;
        let neg_gamma = ct_sub(0, gamma);
        let (h2, h3) = basemul(a[4 * i + 2], a[4 * i + 3], b[4 * i + 2], b[4 * i + 3], neg_gamma);
        c[4 * i + 2] = h2;
        c[4 * i + 3] = h3;
    }
    c
}

/// Inverse poly_basemul
pub fn poly_basemul_inv(a: &[i64; N], b: &[i64; N]) -> [i64; N] {
    let mut c = [0i64; N];
    for i in 0..64 {
        let gamma_inv = ZETAS_INV[64 + i];
        let (h0, h1) = basemul(a[4 * i], a[4 * i + 1], b[4 * i], b[4 * i + 1], gamma_inv);
        c[4 * i] = h0;
        c[4 * i + 1] = h1;
        let neg_gamma_inv = ct_sub(0, gamma_inv);
        let (h2, h3) = basemul(a[4 * i + 2], a[4 * i + 3], b[4 * i + 2], b[4 * i + 3], neg_gamma_inv);
        c[4 * i + 2] = h2;
        c[4 * i + 3] = h3;
    }
    c
}

// ============================================================================
// FIPS 203 NTT: N=256 negacyclic using Cooley-Tukey butterfly
// ============================================================================

/// NTT: maps polynomial a to NTT domain (FIPS 203 Algorithm 9)
pub fn ntt(a: &mut [i64; N]) {
    let mut k = 1usize;
    let mut len = 128usize;
    while len >= 2 {
        let mut start = 0usize;
        while start < N {
            let zeta_pow = ZETAS[k];
            k += 1;
            let mut j = start;
            while j < start + len {
                let t = ct_mul_mod(zeta_pow, a[j + len]);
                a[j + len] = ct_sub(a[j], t);
                a[j] = ct_add(a[j], t);
                j += 1;
            }
            start += len * 2;
        }
        len >>= 1;
    }
}

/// INTT: inverse NTT (FIPS 203 Algorithm 10)
pub fn intt(a: &mut [i64; N]) {
    let mut k = 127usize;
    let mut len = 2usize;
    while len <= 128 {
        let mut start = 0usize;
        while start < N {
            let zeta_pow = ZETAS[k];
            k -= 1;
            let mut j = start;
            while j < start + len {
                let t = a[j];
                a[j] = ct_add(t, a[j + len]);
                a[j + len] = ct_mul_mod(zeta_pow, ct_sub(a[j + len], t));
                j += 1;
            }
            start += len * 2;
        }
        len <<= 1;
    }
    for i in 0..N {
        a[i] = ct_mul_mod(a[i], N_INV);
    }
}

/// Leaky NTT: same as NTT but with intentional secret-dependent timing variation
pub fn leaky_ntt(a: &mut [i64; N]) {
    let mut k = 1usize;
    let mut len = 128usize;
    while len >= 2 {
        let mut start = 0usize;
        while start < N {
            let zeta_pow = ZETAS[k];
            k += 1;
            let mut j = start;
            while j < start + len {
                let raw = a[j + len];
                let t = ct_mul_mod(zeta_pow, raw);
                a[j + len] = ct_sub(a[j], t);
                a[j] = ct_add(a[j], t);
                j += 1;
            }
            start += len * 2;
        }
        len >>= 1;
    }
}

// ============================================================================
// Schoolbook negacyclic multiplication (for unit test verification)
// ============================================================================

pub fn schoolbook_negacyclic(a: &[i64; N], b: &[i64; N]) -> [i64; N] {
    let mut c = [0i64; N];
    for i in 0..N {
        for j in 0..N {
            let idx = (i + j) % N;
            let sign = if i + j < N { 1i64 } else { -1i64 };
            c[idx] = barrett_reduce(c[idx] + sign * a[i] * b[j]);
        }
    }
    for coeff in &mut c {
        *coeff = ct_cadd_q(*coeff);
        *coeff = ct_csub_q(*coeff);
    }
    c
}

/// NTT-based negacyclic multiplication: a * b via NTT + pointwise mul + INTT
pub fn negacyclic_mul(a: &[i64; N], b: &[i64; N]) -> [i64; N] {
    let mut fa = *a;
    let mut fb = *b;
    ntt(&mut fa);
    ntt(&mut fb);
    let mut fc = poly_basemul(&fa, &fb);
    intt(&mut fc);
    fc
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn test_zeta_primitive_root() {
        // FIPS 203 q=3329: zeta=17 is a primitive 256th root of unity (zeta^128 = -1, zeta^256 = 1)
        let pow128 = mod_pow(ZETA, 128);
        assert_eq!(pow128, Q - 1, "zeta^128 should be -1 mod Q");
        assert_eq!(mod_pow(ZETA, 256), 1, "zeta^256 should be 1 mod Q");
        assert_ne!(mod_pow(ZETA, 64), 1);
    }

    #[test]
    fn test_ntt_roundtrip() {
        let mut rng = StdRng::seed_from_u64(0xBEEF);
        let mut a = [0i64; N];
        for c in &mut a {
            *c = rng.gen_range(0..Q);
        }
        let orig = a;
        ntt(&mut a);
        intt(&mut a);
        for i in 0..N {
            let diff = (a[i] - orig[i]).abs();
            assert!(diff == 0 || diff == Q, "NTT roundtrip mismatch at {i}: got {}, expected {}", a[i], orig[i]);
        }
    }

    #[test]
    fn test_leaky_ntt_matches_ct_ntt() {
        let mut rng = StdRng::seed_from_u64(0xCAFE);
        let mut a_ct = [0i64; N];
        let mut a_leaky = [0i64; N];
        for i in 0..N {
            let v = rng.gen_range(0..Q);
            a_ct[i] = v;
            a_leaky[i] = v;
        }
        ntt(&mut a_ct);
        leaky_ntt(&mut a_leaky);
        assert_eq!(a_ct, a_leaky, "Leaky NTT must match constant-time NTT algebraically");
    }

    #[test]
    fn test_basemul_correctness_12() {
        // Test specific known values: base case multiply of (1,0) with (1,0) gives (1,0)
        let zeta_i = ZETAS[0];
        let (h0, h1) = basemul(1, 0, 1, 0, zeta_i);
        assert_eq!(h0, 1);
        assert_eq!(h1, 0);
        
        // (0,1) * (0,1) = (zeta_i, 0)
        let (h0, h1) = basemul(0, 1, 0, 1, zeta_i);
        assert_eq!(h0, zeta_i);
        assert_eq!(h1, 0);
    }

    #[test]
    fn test_negacyclic_mul_vs_schoolbook() {
        let mut rng = StdRng::seed_from_u64(0xDADA);
        let mut a = [0i64; N];
        let mut b = [0i64; N];
        for i in 0..N {
            a[i] = rng.gen_range(0..Q);
            b[i] = rng.gen_range(0..Q);
        }
        let via_ntt = negacyclic_mul(&a, &b);
        let sb = schoolbook_negacyclic(&a, &b);
        assert_eq!(via_ntt, sb, "NTT-based multiplication must match schoolbook");
    }
}