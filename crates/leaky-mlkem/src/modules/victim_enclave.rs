// ============================================================================
// Victim Enclave — Isolated FIPS 203 ML-KEM Hardware Enclave Simulation
//
// Security boundary:
//   - Secret key `sk` is strictly private (no sk_ref, no test backdoor, no z).
//   - Attacker sees ONLY `public_key()`, `params()`, `decapsulate_leaky_timed(ct)`,
//     `decapsulate_ct_timed(ct)`, and boolean post-attack `check_recovered_key(guess)`.
// ============================================================================

use crate::modules::mlkem::{
    MlKemParams, Poly, ct_mlkem_decap, mlkem_decap_leaky, mlkem_keygen, poly_from_bytes_12,
};
use crate::modules::ntt::{N, Q, intt};
use std::hint::black_box;

pub struct VictimDevice {
    params: MlKemParams,
    pk: Vec<u8>,
    sk: Vec<u8>,
}

impl VictimDevice {
    /// Instantiate a sealed device with an unseen secret key generated from `seed`.
    pub fn new(params: &MlKemParams, seed: u64) -> Self {
        let kp = mlkem_keygen(params, seed);
        VictimDevice {
            params: *params,
            pk: kp.public_key,
            sk: kp.private_key,
        }
    }

    pub fn public_key(&self) -> &[u8] {
        &self.pk
    }

    pub fn params(&self) -> &MlKemParams {
        &self.params
    }

    /// Execute FULL vulnerable FIPS 203 decapsulation and return raw `_rdtsc` cycles.
    pub fn decapsulate_leaky_timed(&self, ct: &[u8]) -> u64 {
        #[cfg(target_arch = "x86_64")]
        {
            unsafe { core::arch::x86_64::_mm_lfence(); }
            let t0 = unsafe { core::arch::x86_64::_rdtsc() };
            unsafe { core::arch::x86_64::_mm_lfence(); }

            let _ = black_box(mlkem_decap_leaky(&self.params, &self.sk, ct));

            unsafe { core::arch::x86_64::_mm_lfence(); }
            let t1 = unsafe { core::arch::x86_64::_rdtsc() };
            unsafe { core::arch::x86_64::_mm_lfence(); }
            t1.saturating_sub(t0)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let start = std::time::Instant::now();
            let _ = black_box(mlkem_decap_leaky(&self.params, &self.sk, ct));
            start.elapsed().as_nanos() as u64
        }
    }

    /// Execute FULL hardened constant-time FIPS 203 decapsulation and return raw `_rdtsc` cycles.
    pub fn decapsulate_ct_timed(&self, ct: &[u8]) -> u64 {
        #[cfg(target_arch = "x86_64")]
        {
            unsafe { core::arch::x86_64::_mm_lfence(); }
            let t0 = unsafe { core::arch::x86_64::_rdtsc() };
            unsafe { core::arch::x86_64::_mm_lfence(); }

            let _ = black_box(ct_mlkem_decap(&self.params, &self.sk, ct));

            unsafe { core::arch::x86_64::_mm_lfence(); }
            let t1 = unsafe { core::arch::x86_64::_rdtsc() };
            unsafe { core::arch::x86_64::_mm_lfence(); }
            t1.saturating_sub(t0)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let start = std::time::Instant::now();
            let _ = black_box(ct_mlkem_decap(&self.params, &self.sk, ct));
            start.elapsed().as_nanos() as u64
        }
    }

    /// Black-box verifier: returns (exact_full_match, matching_coeff_count)
    /// without ever exposing internal key bytes or values.
    pub fn evaluate_recovery(&self, guess_sk: &[i64]) -> (bool, usize) {
        let k = self.params.k;
        if guess_sk.len() != k * N {
            return (false, 0);
        }
        let mut matched = 0usize;
        for i in 0..k {
            let mut s_poly: Poly = poly_from_bytes_12(&self.sk[i * 384..(i + 1) * 384]);
            intt(&mut s_poly);
            for j in 0..N {
                let actual = if s_poly[j] > Q / 2 { s_poly[j] - Q } else { s_poly[j] };
                let raw_g = ((guess_sk[i * N + j] % Q) + Q) % Q;
                let g_signed = if raw_g > Q / 2 { raw_g - Q } else { raw_g };
                if actual == g_signed {
                    matched += 1;
                }
            }
        }
        (matched == k * N, matched)
    }

    pub fn check_recovered_key(&self, guess_sk: &[i64]) -> bool {
        self.evaluate_recovery(guess_sk).0
    }
}
