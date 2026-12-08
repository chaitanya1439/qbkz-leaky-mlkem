// ============================================================================
// FIPS 203 ML-KEM-512/768/1024: Leaky & Constant-Time Full Decapsulation
// ============================================================================

pub mod modules {
    pub mod ntt;
    pub mod mlkem;
    pub mod victim_enclave;
    pub mod blind_attack;
    pub mod dudect;
}

use modules::mlkem::{ML_KEM_512, ML_KEM_768, ML_KEM_1024, mlkem_keygen, mlkem_keygen_derand, mlkem_encap, mlkem_encap_derand, mlkem_decap, mlkem_decap_leaky};
#[cfg(test)]
use modules::ntt::{ZETA, ZETAS_INV};
use modules::ntt::{N, Q, ZETAS, ntt, intt, negacyclic_mul, schoolbook_negacyclic};
use modules::victim_enclave::VictimDevice;
use modules::blind_attack::{run_blind_attack, run_blind_attack_with_hints, collect_traces_for_ablation, solve_block_ablation, recover_secret_with_method};
use modules::dudect::run_dudect_tests;

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyModule};
use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};
use crate::modules::blind_attack::BlockTraces;

// ============================================================================
// Python Module Definition
// ============================================================================

#[pymodule]
fn leaky_mlkem(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ntt_test, m)?)?;
    m.add_function(wrap_pyfunction!(kem_roundtrip, m)?)?;
    m.add_function(wrap_pyfunction!(kem_keygen_derand_py, m)?)?;
    m.add_function(wrap_pyfunction!(kem_encap_derand_py, m)?)?;
    m.add_function(wrap_pyfunction!(kem_decap_py, m)?)?;
    m.add_function(wrap_pyfunction!(blind_attack_py, m)?)?;
    m.add_function(wrap_pyfunction!(blind_attack_with_hints_py, m)?)?;
    m.add_function(wrap_pyfunction!(eval_ablation_real_traces_py, m)?)?;
    m.add_function(wrap_pyfunction!(eval_ablation_synthetic_py, m)?)?;
    m.add_function(wrap_pyfunction!(dudect_test_py, m)?)?;
    m.add_function(wrap_pyfunction!(get_zetas, m)?)?;
    Ok(())
}

#[pyfunction]
fn get_zetas() -> PyResult<Vec<i64>> {
    Ok(ZETAS.to_vec())
}

#[pyfunction]
fn ntt_test(seed: u64) -> PyResult<PyObject> {
    Python::with_gil(|py| {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(seed);
        let mut a = [0i64; N];
        for c in &mut a {
            *c = rng.gen_range(0..Q);
        }
        let orig = a;
        ntt(&mut a);
        intt(&mut a);
        let ok = (0..N).all(|i| {
            let diff = (a[i] - orig[i]).abs();
            diff == 0 || diff == Q
        });
        
        let mut b = [0i64; N];
        for c in &mut b {
            *c = rng.gen_range(0..Q);
        }
        let mul_ntt = negacyclic_mul(&orig, &b);
        let mul_sb = schoolbook_negacyclic(&orig, &b);
        let mul_ok = mul_ntt == mul_sb;
        
        let d = PyDict::new_bound(py);
        d.set_item("ntt_roundtrip_ok", ok)?;
        d.set_item("negacyclic_mul_ok", mul_ok)?;
        d.set_item("all_pass", ok && mul_ok)?;
        Ok(d.into())
    })
}

#[pyfunction]
fn kem_roundtrip(params_name: &str, seed: u64) -> PyResult<PyObject> {
    Python::with_gil(|py| {
        let params = match params_name.trim().to_ascii_uppercase().as_str() {
            "512" | "ML-KEM-512" => &ML_KEM_512,
            "768" | "ML-KEM-768" => &ML_KEM_768,
            "1024" | "ML-KEM-1024" => &ML_KEM_1024,
            _ => &ML_KEM_512,
        };
        
        let kp = mlkem_keygen(params, seed);
        let enc_seed = seed.wrapping_add(1000);
        let (ct, k1) = mlkem_encap(params, &kp.public_key, enc_seed);
        let k2 = mlkem_decap(params, &kp.private_key, &ct);
        let k2_leaky = mlkem_decap_leaky(params, &kp.private_key, &ct);
        
        let d = PyDict::new_bound(py);
        d.set_item("roundtrip_ok", k1 == k2)?;
        d.set_item("leaky_ok", k1 == k2_leaky)?;
        d.set_item("pk_bytes", kp.public_key.len())?;
        d.set_item("sk_bytes", kp.private_key.len())?;
        d.set_item("ct_bytes", ct.len())?;
        d.set_item("shared_secret", k1.iter().map(|b| format!("{:02x}", b)).collect::<Vec<_>>().concat())?;
        Ok(d.into())
    })
}

#[pyfunction]
fn blind_attack_py(params_name: &str, seed: u64) -> PyResult<PyObject> {
    Python::with_gil(|py| {
        let params = match params_name.trim().to_ascii_uppercase().as_str() {
            "512" | "ML-KEM-512" => &ML_KEM_512,
            "768" | "ML-KEM-768" => &ML_KEM_768,
            "1024" | "ML-KEM-1024" => &ML_KEM_1024,
            _ => &ML_KEM_512,
        };
        
        let device = VictimDevice::new(params, seed ^ 0xCAFE);
        let result = run_blind_attack(&device, seed);
        
        let d = PyDict::new_bound(py);
        d.set_item("dim", result.dim)?;
        d.set_item("k", result.k)?;
        d.set_item("total_probes", result.total_probes)?;
        d.set_item("block_size", result.block_size)?;
        d.set_item("recovered_coeffs", result.recovered_coeffs)?;
        d.set_item("total_coeffs", result.total_coeffs)?;
        d.set_item("accuracy", result.accuracy)?;
        d.set_item("exact_recovery", result.exact_recovery)?;
        d.set_item("elapsed_sec", result.elapsed_sec)?;
        d.set_item("mean_consensus", result.mean_consensus)?;
        Ok(d.into())
    })
}

#[pyfunction]
fn dudect_test_py(params_name: &str, seed: u64, samples_per_class: usize) -> PyResult<PyObject> {
    Python::with_gil(|py| {
        let params = match params_name.trim().to_ascii_uppercase().as_str() {
            "512" | "ML-KEM-512" => &ML_KEM_512,
            "768" | "ML-KEM-768" => &ML_KEM_768,
            "1024" | "ML-KEM-1024" => &ML_KEM_1024,
            _ => &ML_KEM_512,
        };
        
        let device = VictimDevice::new(params, seed);
        let (leaky_result, ct_result) = run_dudect_tests(&device, Some(samples_per_class));
        
        let d = PyDict::new_bound(py);
        
        let ld = PyDict::new_bound(py);
        ld.set_item("test_name", leaky_result.test_name.clone())?;
        ld.set_item("samples_per_class", leaky_result.samples_per_class)?;
        ld.set_item("t_stat", leaky_result.t_stat)?;
        ld.set_item("t_stat_uncropped", leaky_result.t_stat_uncropped)?;
        ld.set_item("mean_fixed", leaky_result.mean_fixed)?;
        ld.set_item("mean_random", leaky_result.mean_random)?;
        ld.set_item("leak_detected", leaky_result.leak_detected)?;
        d.set_item("leaky_decap", ld)?;
        
        let cd = PyDict::new_bound(py);
        cd.set_item("test_name", ct_result.test_name.clone())?;
        cd.set_item("samples_per_class", ct_result.samples_per_class)?;
        cd.set_item("t_stat", ct_result.t_stat)?;
        cd.set_item("t_stat_uncropped", ct_result.t_stat_uncropped)?;
        cd.set_item("mean_fixed", ct_result.mean_fixed)?;
        cd.set_item("mean_random", ct_result.mean_random)?;
        cd.set_item("leak_detected", ct_result.leak_detected)?;
        d.set_item("ct_decap", cd)?;
        
        Ok(d.into())
    })
}

// ============================================================================
// PyO3: FIPS 203 Deterministic KeyGen/Encap + Decap
// ============================================================================

#[pyfunction]
fn kem_keygen_derand_py(params_name: &str, d: Vec<u8>, z: Vec<u8>) -> PyResult<PyObject> {
    Python::with_gil(|py| {
        let params = match params_name.trim().to_ascii_uppercase().as_str() {
            "512" | "ML-KEM-512" => &ML_KEM_512,
            "768" | "ML-KEM-768" => &ML_KEM_768,
            "1024" | "ML-KEM-1024" => &ML_KEM_1024,
            _ => &ML_KEM_512,
        };
        if d.len() != 32 || z.len() != 32 {
            return Err(pyo3::exceptions::PyValueError::new_err("d and z must be exactly 32 bytes"));
        }
        let mut d_arr = [0u8; 32];
        let mut z_arr = [0u8; 32];
        d_arr.copy_from_slice(&d[..32]);
        z_arr.copy_from_slice(&z[..32]);
        let kp = mlkem_keygen_derand(params, &d_arr, &z_arr);
        let d_out = PyDict::new_bound(py);
        d_out.set_item("public_key", PyBytes::new_bound(py, &kp.public_key))?;
        d_out.set_item("private_key", PyBytes::new_bound(py, &kp.private_key))?;
        Ok(d_out.into())
    })
}

#[pyfunction]
fn kem_encap_derand_py(params_name: &str, pk: Vec<u8>, m: Vec<u8>) -> PyResult<PyObject> {
    Python::with_gil(|py| {
        let params = match params_name.trim().to_ascii_uppercase().as_str() {
            "512" | "ML-KEM-512" => &ML_KEM_512,
            "768" | "ML-KEM-768" => &ML_KEM_768,
            "1024" | "ML-KEM-1024" => &ML_KEM_1024,
            _ => &ML_KEM_512,
        };
        if m.len() != 32 {
            return Err(pyo3::exceptions::PyValueError::new_err("m must be exactly 32 bytes"));
        }
        let mut m_arr = [0u8; 32];
        m_arr.copy_from_slice(&m[..32]);
        let (ct, ss) = mlkem_encap_derand(params, &pk, &m_arr);
        let d_out = PyDict::new_bound(py);
        d_out.set_item("ciphertext", PyBytes::new_bound(py, &ct))?;
        d_out.set_item("shared_secret", PyBytes::new_bound(py, &ss))?;
        Ok(d_out.into())
    })
}

#[pyfunction]
fn kem_decap_py(params_name: &str, sk: Vec<u8>, ct: Vec<u8>, leaky: bool) -> PyResult<PyObject> {
    Python::with_gil(|py| {
        let params = match params_name.trim().to_ascii_uppercase().as_str() {
            "512" | "ML-KEM-512" => &ML_KEM_512,
            "768" | "ML-KEM-768" => &ML_KEM_768,
            "1024" | "ML-KEM-1024" => &ML_KEM_1024,
            _ => &ML_KEM_512,
        };
        let ss = if leaky {
            mlkem_decap_leaky(params, &sk, &ct)
        } else {
            mlkem_decap(params, &sk, &ct)
        };
        let d_out = PyDict::new_bound(py);
        d_out.set_item("shared_secret", PyBytes::new_bound(py, &ss))?;
        Ok(d_out.into())
    })
}

// ============================================================================
// PyO3: Blind Attack with Hints + Ablation Solvers
// ============================================================================

#[pyfunction]
fn blind_attack_with_hints_py(params_name: &str, seed: u64, hints_per_block: usize) -> PyResult<PyObject> {
    Python::with_gil(|py| {
        let params = match params_name.trim().to_ascii_uppercase().as_str() {
            "512" | "ML-KEM-512" => &ML_KEM_512,
            "768" | "ML-KEM-768" => &ML_KEM_768,
            "1024" | "ML-KEM-1024" => &ML_KEM_1024,
            _ => &ML_KEM_512,
        };
        let device = VictimDevice::new(params, seed ^ 0xCAFE);
        let result = run_blind_attack_with_hints(&device, seed, hints_per_block);
        let d = PyDict::new_bound(py);
        d.set_item("dim", result.dim)?;
        d.set_item("k", result.k)?;
        d.set_item("total_probes", result.total_probes)?;
        d.set_item("block_size", result.block_size)?;
        d.set_item("recovered_coeffs", result.recovered_coeffs)?;
        d.set_item("total_coeffs", result.total_coeffs)?;
        d.set_item("accuracy", result.accuracy)?;
        d.set_item("exact_recovery", result.exact_recovery)?;
        d.set_item("elapsed_sec", result.elapsed_sec)?;
        d.set_item("mean_consensus", result.mean_consensus)?;
        Ok(d.into())
    })
}

#[pyfunction]
fn eval_ablation_real_traces_py(
    params_name: &str,
    seed: u64,
    hints_per_block: usize,
    methods: Vec<String>,
) -> PyResult<PyObject> {
    Python::with_gil(|py| {
        let params = match params_name.trim().to_ascii_uppercase().as_str() {
            "512" | "ML-KEM-512" => &ML_KEM_512,
            "768" | "ML-KEM-768" => &ML_KEM_768,
            "1024" | "ML-KEM-1024" => &ML_KEM_1024,
            _ => &ML_KEM_512,
        };
        let device = VictimDevice::new(params, seed ^ 0xCAFE);
        // Warm up
        let dummy_ct = vec![0u8; params.ct_bytes()];
        for _ in 0..32 { let _ = device.decapsulate_leaky_timed(&dummy_ct); }
        
        let dim = params.k * crate::modules::ntt::N;
        let all_traces = collect_traces_for_ablation(&device, seed, hints_per_block);
        
        let d_out = PyDict::new_bound(py);
        for method in &methods {
            let t0 = std::time::Instant::now();
            let (recovered, mean_cons) = recover_secret_with_method(&all_traces, params, method, seed);
            let elapsed = t0.elapsed().as_secs_f64();
            let (exact, matched) = device.evaluate_recovery(&recovered);
            let mdict = PyDict::new_bound(py);
            mdict.set_item("accuracy", (matched as f64) / (dim as f64))?;
            mdict.set_item("exact_recovery", exact)?;
            mdict.set_item("recovered_coeffs", matched)?;
            mdict.set_item("total_coeffs", dim)?;
            mdict.set_item("mean_consensus", mean_cons)?;
            mdict.set_item("elapsed_sec", elapsed)?;
            d_out.set_item(method.as_str(), mdict)?;
        }
        Ok(d_out.into())
    })
}

#[pyfunction]
fn eval_ablation_synthetic_py(
    n: usize,
    eta_max: i64,
    m_hints: usize,
    outlier_rate: f64,
    noise_model: &str,
    sigma_jitter: f64,
    method: &str,
    seed: u64,
) -> PyResult<PyObject> {
    Python::with_gil(|py| {
        use rand::Rng;
        let mut rng = StdRng::seed_from_u64(seed);
        const Q_SYNTH: i64 = 3329;
        
        // Generate ground-truth short vector s in [-eta_max, eta_max]^n
        let s: Vec<i64> = (0..n).map(|_| rng.gen_range(-eta_max..=eta_max)).collect();
        
        let mut a_vectors = Vec::with_capacity(m_hints);
        let mut y_hints = Vec::with_capacity(m_hints);
        
        for i in 0..m_hints {
            let mut a: Vec<i64> = (0..n).map(|_| rng.gen_range(0..Q_SYNTH)).collect();
            let dot: i128 = a.iter().zip(s.iter()).map(|(&x, &si)| (x as i128) * (si as i128)).sum();
            let mut y = dot.rem_euclid(Q_SYNTH as i128) as i64;
            
            // Inject noise according to noise_model
            let is_outlier = rng.gen::<f64>() < outlier_rate;
            match noise_model {
                "burst_gaussian" => {
                    if is_outlier {
                        y = rng.gen_range(0..Q_SYNTH);
                    } else {
                        // Box-Muller approximation: sum of 12 uniforms -> N(0,1)
                        let u_sum: f64 = (0..12).map(|_| rng.gen::<f64>()).sum();
                        let gauss = (u_sum - 6.0) * sigma_jitter;
                        let jitter = gauss.round() as i64;
                        y = (y + jitter).rem_euclid(Q_SYNTH);
                    }
                },
                "laplace_burst" => {
                    if is_outlier {
                        y = rng.gen_range(0..Q_SYNTH);
                    } else {
                        // Laplace: log-uniform ratio method
                        let u: f64 = rng.gen::<f64>() * 2.0 - 1.0;
                        let laplace = -(u.abs()).ln() * u.signum() * (sigma_jitter / 1.41421356);
                        let jitter = laplace.round() as i64;
                        y = (y + jitter).rem_euclid(Q_SYNTH);
                    }
                },
                "uniform_jitter" => {
                    if is_outlier {
                        y = rng.gen_range(0..Q_SYNTH);
                    } else {
                        let jitter_f: f64 = rng.gen_range(-sigma_jitter..=sigma_jitter);
                        let jitter = jitter_f.round() as i64;
                        y = (y + jitter).rem_euclid(Q_SYNTH);
                    }
                },
                _ => {}
            }
            a_vectors.push(a);
            y_hints.push(y);
        }
        
        let traces = BlockTraces {
            block_idx: 0,
            block_start: 0,
            block_dim: n,
            a_vectors,
            y_hints,
        };
        
        let t0 = std::time::Instant::now();
        let (result, consensus) = solve_block_ablation(&traces, eta_max, method, seed);
        let elapsed = t0.elapsed().as_secs_f64();
        
        let mut exact = false;
        let mut coeff_acc = 0.0f64;
        if let Some(ref recovered) = result {
            let mut matched = 0usize;
            for (j, &val) in recovered.iter().enumerate() {
                let r_signed = if val > Q_SYNTH / 2 { val - Q_SYNTH } else { val };
                if r_signed == s[j] {
                    matched += 1;
                }
            }
            coeff_acc = (matched as f64) / (n as f64);
            exact = matched == n;
        }
        
        let d = PyDict::new_bound(py);
        d.set_item("exact", exact)?;
        d.set_item("coeff_acc", coeff_acc)?;
        d.set_item("consensus", consensus)?;
        d.set_item("elapsed_sec", elapsed)?;
        Ok(d.into())
    })
}

// ============================================================================
// Rust Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_module_imports() {
        assert_eq!(N, 256);
        assert_eq!(Q, 3329);
        assert_eq!(ZETA, 17);
        assert_eq!(ZETAS.len(), 128);
        assert_eq!(ZETAS_INV.len(), 128);
    }

    #[test]
    fn test_fips203_all_roundtrips() {
        for (name, params) in &[("ML-KEM-512", &ML_KEM_512), ("ML-KEM-768", &ML_KEM_768), ("ML-KEM-1024", &ML_KEM_1024)] {
            for seed in 0..3 {
                let kp = mlkem_keygen(params, seed);
                let enc_seed = 1000 + seed;
                let (ct, k1) = mlkem_encap(params, &kp.public_key, enc_seed);
                let k2 = mlkem_decap(params, &kp.private_key, &ct);
                assert_eq!(k1, k2, "{name}: roundtrip failed for seed={seed}");
                
                let k2_leaky = mlkem_decap_leaky(params, &kp.private_key, &ct);
                assert_eq!(k1, k2_leaky, "{name}: leaky roundtrip failed for seed={seed}");
            }
        }
    }

    #[test]
    fn test_victim_device_api() {
        let device = VictimDevice::new(&ML_KEM_768, 0xBEEF);
        let pk = device.public_key();
        assert!(!pk.is_empty(), "Public key must not be empty");
        
        let (ct, _k1) = mlkem_encap(&ML_KEM_768, pk, 0xCAFE);
        let timing = device.decapsulate_leaky_timed(&ct);
        assert!(timing > 0, "Timing must be positive: got {timing}");
        
        let ct_timing = device.decapsulate_ct_timed(&ct);
        assert!(ct_timing > 0, "CT timing must be positive: got {ct_timing}");
    }

    #[test]
    fn test_blind_attack_all_params() {
        for (name, params) in &[("ML-KEM-512", &ML_KEM_512), ("ML-KEM-768", &ML_KEM_768), ("ML-KEM-1024", &ML_KEM_1024)] {
            let device = VictimDevice::new(*params, 0xABCD);
            let result = run_blind_attack(&device, 0x1234);
            println!("{name}: exact={}, recovered={}/{} ({:.2}%), probes={}, cons={:.3}, elapsed={:.2}s",
                result.exact_recovery, result.recovered_coeffs, result.total_coeffs,
                result.accuracy * 100.0, result.total_probes, result.mean_consensus, result.elapsed_sec);
            
            assert!(result.accuracy >= 0.95,
                "{name}: expected >=95% blind recovery, got {}/{} ({:.2}%)",
                result.recovered_coeffs, result.total_coeffs, result.accuracy * 100.0);
        }
    }

    #[test]
    fn test_dudect_100k() {
        use super::modules::victim_enclave::VictimDevice;
        use super::modules::dudect::run_dudect_tests;
        let device = VictimDevice::new(&ML_KEM_768, 0x7777_8888);
        let (leaky_result, ct_result) = run_dudect_tests(&device, Some(100_000));
        
        println!("=== 100k Sample Dudect Results ===");
        println!("{}", leaky_result.summary());
        println!("{}", ct_result.summary());
        
        assert!(leaky_result.leak_detected && leaky_result.t_stat >= 4.5,
            "100k Dudect should detect leak (t>=4.5) for leaky decap, got t={:.3}", leaky_result.t_stat);
        assert!(!ct_result.leak_detected && ct_result.t_stat < 4.5,
            "CT decap must pass constant-time threshold (|t|<4.5), got t={:.3}", ct_result.t_stat);
    }

    #[test]
    fn test_zeta_properties() {
        let mod_pow_fn = |mut b: i64, mut e: usize| -> i64 {
            let mut res = 1i64;
            while e > 0 {
                if e & 1 == 1 { res = (res * b) % Q; }
                b = (b * b) % Q;
                e >>= 1;
            }
            res
        };
        assert_eq!(mod_pow_fn(ZETA, 128), Q - 1, "zeta^128 = -1 mod Q");
        assert_eq!(mod_pow_fn(ZETA, 256), 1, "zeta^256 = 1 mod Q");
    }
}