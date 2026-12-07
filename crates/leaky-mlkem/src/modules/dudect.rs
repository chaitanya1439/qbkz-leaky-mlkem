// ============================================================================
// Full-Decapsulation Dudect Side-Channel Evaluation (>= 1,000,000 samples/class)
//
// Methodology (Reparaz, Balasch, Verbauwhede 2017):
//   - Measures FULL FIPS 203 decapsulation via VictimDevice::decapsulate_*_timed
//   - Equal-stride pre-allocated pools (fixed valid ct vs uniform random ct)
//   - Pre-shuffled interleaved execution order (immune to CPU thermal drift)
//   - Zero syscalls/RNG inside timed region
//   - Pooled 10% tail cropping before Welch's two-sample t-test (threshold |t| < 4.5)
// ============================================================================

use crate::modules::mlkem::{kpke_encrypt, MlKemParams};
use crate::modules::victim_enclave::VictimDevice;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{RngCore, SeedableRng};
use sha3::{Digest, Sha3_256};

const WARMUP_ITERS: usize = 2_000;
const POOL_SIZE: usize = 4_096;
const DEFAULT_SAMPLES_PER_CLASS: usize = 1_000_000;

#[derive(Debug, Clone)]
pub struct DudectResult {
    pub samples_per_class: usize,
    pub mean_fixed: f64,
    pub mean_random: f64,
    pub variance_fixed: f64,
    pub variance_random: f64,
    pub t_stat: f64,
    pub t_stat_uncropped: f64,
    pub leak_detected: bool,
    pub test_name: String,
}

impl DudectResult {
    pub fn summary(&self) -> String {
        format!(
            "{} | n={} | |t|={:.3} (raw={:.3}) | u_fix={:.1} | u_rnd={:.1} | leak={}",
            self.test_name,
            self.samples_per_class,
            self.t_stat,
            self.t_stat_uncropped,
            self.mean_fixed,
            self.mean_random,
            if self.leak_detected { "YES (>4.5)" } else { "NO (<4.5)" }
        )
    }
}

fn welch_t(x: &[f64], y: &[f64]) -> (f64, f64, f64, f64, f64) {
    let n1 = x.len() as f64;
    let n2 = y.len() as f64;
    if n1 < 2.0 || n2 < 2.0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let m1 = x.iter().sum::<f64>() / n1;
    let m2 = y.iter().sum::<f64>() / n2;
    let v1 = x.iter().map(|&v| (v - m1) * (v - m1)).sum::<f64>() / (n1 - 1.0);
    let v2 = y.iter().map(|&v| (v - m2) * (v - m2)).sum::<f64>() / (n2 - 1.0);
    let se = (v1 / n1 + v2 / n2).sqrt();
    let t = if se < 1e-12 { 0.0 } else { (m1 - m2).abs() / se };
    (m1, m2, v1, v2, t)
}

fn dudect_cropped_stats(fixed_raw: &[u64], random_raw: &[u64]) -> (f64, f64, f64, f64, f64, f64) {
    let mut pooled: Vec<u64> = Vec::with_capacity(fixed_raw.len() + random_raw.len());
    pooled.extend_from_slice(fixed_raw);
    pooled.extend_from_slice(random_raw);
    let p90_idx = (pooled.len() * 90) / 100;
    let (_, p90_val, _) = pooled.select_nth_unstable(p90_idx);
    let cutoff = *p90_val;

    let f_crop: Vec<f64> = fixed_raw.iter().copied().filter(|&v| v <= cutoff).map(|v| v as f64).collect();
    let r_crop: Vec<f64> = random_raw.iter().copied().filter(|&v| v <= cutoff).map(|v| v as f64).collect();

    let (m1, m2, v1, v2, t_crop) = welch_t(&f_crop, &r_crop);

    let f_all: Vec<f64> = fixed_raw.iter().map(|&v| v as f64).collect();
    let r_all: Vec<f64> = random_raw.iter().map(|&v| v as f64).collect();
    let (_, _, _, _, t_raw) = welch_t(&f_all, &r_all);

    (m1, m2, v1, v2, t_crop, t_raw)
}

fn measure_interleaved<F>(
    fixed_pool: &[Vec<u8>],
    rand_pool: &[Vec<u8>],
    samples_per_class: usize,
    seed: u64,
    name: &str,
    measure_fn: F,
) -> DudectResult
where
    F: Fn(&[u8]) -> u64,
{
    let mut order: Vec<(bool, usize)> = Vec::with_capacity(2 * samples_per_class);
    for i in 0..samples_per_class {
        order.push((false, i % fixed_pool.len()));
        order.push((true, i % rand_pool.len()));
    }
    let mut rng = StdRng::seed_from_u64(seed);
    order.shuffle(&mut rng);

    for i in 0..WARMUP_ITERS.min(order.len()) {
        let (is_rnd, slot) = order[i];
        let ct = if is_rnd { &rand_pool[slot] } else { &fixed_pool[slot] };
        let _ = measure_fn(ct);
    }

    let mut fixed_t = Vec::with_capacity(samples_per_class);
    let mut rand_t = Vec::with_capacity(samples_per_class);

    for (step_idx, &(is_rnd, slot)) in order.iter().enumerate() {
        let ct = if is_rnd { &rand_pool[slot] } else { &fixed_pool[slot] };
        let cycles = measure_fn(ct);
        if is_rnd {
            rand_t.push(cycles);
        } else {
            fixed_t.push(cycles);
        }
        if step_idx > 0 && step_idx % 100_000 == 0 {
            std::thread::sleep(std::time::Duration::from_millis(600));
        }
    }

    let (m1, m2, v1, v2, t_crop, t_raw) = dudect_cropped_stats(&fixed_t, &rand_t);
    DudectResult {
        samples_per_class,
        mean_fixed: m1,
        mean_random: m2,
        variance_fixed: v1,
        variance_random: v2,
        t_stat: t_crop,
        t_stat_uncropped: t_raw,
        leak_detected: t_crop > 4.5,
        test_name: name.to_string(),
    }
}

/// Run interleaved full-decapsulation Dudect across BOTH leaky and constant-time paths.
pub fn run_dudect_tests(
    device: &VictimDevice,
    samples: Option<usize>,
) -> (DudectResult, DudectResult) {
    let n = samples.unwrap_or(DEFAULT_SAMPLES_PER_CLASS);
    let params: &MlKemParams = device.params();
    let pk = device.public_key();
    let ct_len = params.ct_bytes();

    // Fixed class: valid ciphertext with 8 leading zeros (crisp Welch's |t| leak)
    let mut m_fixed = [0xFFu8; 32];
    m_fixed[0] = 0x00;
    let coins_fixed: [u8; 32] = Sha3_256::digest(b"DUDECT-FIXED-COINS").into();
    let ct_fixed = kpke_encrypt(params, pk, &m_fixed, &coins_fixed);
    let fixed_pool: Vec<Vec<u8>> = (0..POOL_SIZE).map(|_| ct_fixed.clone()).collect();

    // Random class: distinct uniformly random ciphertexts (~50% decoded bit 1s)
    let mut rng = StdRng::seed_from_u64(0xD0DE_C701);
    let rand_pool: Vec<Vec<u8>> = (0..POOL_SIZE)
        .map(|_| {
            let mut c = vec![0u8; ct_len];
            rng.fill_bytes(&mut c);
            c
        })
        .collect();

    let leaky_result = measure_interleaved(
        &fixed_pool,
        &rand_pool,
        n,
        0x1111_2222,
        "mlkem_decap_leaky (full FIPS 203)",
        |ct| device.decapsulate_leaky_timed(ct),
    );

    let ct_result = measure_interleaved(
        &fixed_pool,
        &rand_pool,
        n,
        0x3333_4444,
        "ct_mlkem_decap (patched FIPS 203)",
        |ct| device.decapsulate_ct_timed(ct),
    );

    (leaky_result, ct_result)
}
