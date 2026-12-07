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

use modules::mlkem::{ML_KEM_512, ML_KEM_768, ML_KEM_1024, mlkem_keygen, mlkem_encap, mlkem_decap, mlkem_decap_leaky};
#[cfg(test)]
use modules::ntt::{ZETA, ZETAS_INV};
use modules::ntt::{N, Q, ZETAS, ntt, intt, negacyclic_mul, schoolbook_negacyclic};
use modules::victim_enclave::VictimDevice;
use modules::blind_attack::run_blind_attack;
use modules::dudect::run_dudect_tests;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};

// ============================================================================
// Python Module Definition
// ============================================================================

#[pymodule]
fn leaky_mlkem(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ntt_test, m)?)?;
    m.add_function(wrap_pyfunction!(kem_roundtrip, m)?)?;
    m.add_function(wrap_pyfunction!(blind_attack_py, m)?)?;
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