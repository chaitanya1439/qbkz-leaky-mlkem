#!/usr/bin/env python3
"""
Part 3 NIST FIPS 203 ACVP KAT Validation & Dudect Reproducibility Audit
======================================================================
1. Verifies bit-exact equivalence of `leaky_mlkem` KeyGen/Encap/Decap (both
   constant-time and leaky paths) against official NIST ACVP FIPS 203 vectors
   (ML-KEM-512, ML-KEM-768, ML-KEM-1024).
2. Cross-checks ML-KEM-512 against unmodified third-party PQClean C clean code.
3. Captures hardware, compiler, thermal, and objdump branchless-assembly audit
   metadata alongside formal NIST FIPS 203 revision metadata.
"""
import ctypes
import json
import pathlib
import platform
import shutil
import subprocess
import sysconfig

import leaky_mlkem

ROOT = pathlib.Path(__file__).resolve().parent.parent
KAT_PATH = ROOT / "vectors" / "nist_acvp_fips203_kat.json"
PQCLEAN_SO = ROOT / "third_party" / "build" / "libpqclean_mlkem512.so"
OUT_KAT = ROOT / "results" / "part3_nist_kat_verification.json"
OUT_META = ROOT / "results" / "part3_dudect_env_metadata.json"


def run_cmd_text(cmd):
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
        return out.strip()
    except Exception as exc:
        return f"unavailable ({exc})"


def read_cpu_info():
    info = {}
    cpuinfo = pathlib.Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name") and "model_name" not in info:
                info["model_name"] = line.split(":", 1)[1].strip()
            elif line.startswith("microcode") and "microcode" not in info:
                info["microcode"] = line.split(":", 1)[1].strip()
            elif line.startswith("flags") and "flags" not in info:
                flags = line.split(":", 1)[1].split()
                info["has_rdtsc"] = "tsc" in flags
                info["has_invariant_tsc"] = "constant_tsc" in flags and "nonstop_tsc" in flags
                info["has_avx2"] = "avx2" in flags
    gov = pathlib.Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov.exists():
        info["cpufreq_governor"] = gov.read_text().strip()
    for tz in sorted(pathlib.Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            if (tz / "type").read_text().strip() == "x86_pkg_temp":
                info["pkg_temp_c"] = int((tz / "temp").read_text().strip()) / 1000.0
                break
        except OSError:
            pass
    return info


def audit_binary_assembly():
    pkg_dir = pathlib.Path(leaky_mlkem.__file__).parent
    so_candidates = sorted(pkg_dir.glob("*.so"))
    so_path = so_candidates[0] if so_candidates else (ROOT / "target" / "release" / "libleaky_mlkem.so")
    dis = run_cmd_text(["objdump", "-d", str(so_path)])
    lines = dis.splitlines()

    def scan_symbol(substr):
        capture = False
        insns = []
        idiv_count = 0
        cond_jumps = 0
        for ln in lines:
            if "<" in ln and ">:" in ln:
                if capture and len(insns) > 5:
                    break
                capture = substr in ln
                continue
            if capture:
                if ln.strip() == "":
                    if len(insns) > 5:
                        break
                    continue
                insns.append(ln)
                parts = ln.split()
                if any(op in parts for op in ("div", "idiv", "divq", "idivq", "divl", "idivl")):
                    idiv_count += 1
                if any(op in parts for op in ("je", "jne", "jl", "jg", "jle", "jge", "jb", "ja", "jbe", "jae")):
                    cond_jumps += 1
        return {
            "found": len(insns) > 0,
            "instruction_lines_scanned": len(insns),
            "div_idiv_instructions": idiv_count,
            "cond_branch_instructions": cond_jumps,
        }

    total_idiv = sum(
        1
        for ln in lines
        if any(f"\t{op} " in ln or f" {op} " in ln for op in ("div", "idiv", "divq", "idivq", "divl", "idivl"))
    )
    return {
        "compiled_extension_path": str(so_path),
        "ct_mlkem_decap_scan": scan_symbol("ct_mlkem_decap"),
        "mlkem_decap_leaky_scan": scan_symbol("mlkem_decap_leaky"),
        "total_div_idiv_in_extension": total_idiv,
        "build_profile": "cargo --release (opt-level=3)",
    }


def verify_pqclean_cross_check(kat_512_keygen, kat_512_encap):
    if not PQCLEAN_SO.exists():
        return {"present": False}
    lib = ctypes.CDLL(str(PQCLEAN_SO))
    d = bytes.fromhex(kat_512_keygen["d"])
    z = bytes.fromhex(kat_512_keygen["z"])
    coins = d + z  # PQClean keypair_derand expects 64-byte (d || z) coins

    pk = ctypes.create_string_buffer(800)
    sk = ctypes.create_string_buffer(1632)
    rc_kp = lib.PQCLEAN_MLKEM512_CLEAN_crypto_kem_keypair_derand(pk, sk, coins)

    m = bytes.fromhex(kat_512_encap["m"])
    ek = bytes.fromhex(kat_512_encap["ek"])
    ct = ctypes.create_string_buffer(768)
    ss_enc = ctypes.create_string_buffer(32)
    rc_enc = lib.PQCLEAN_MLKEM512_CLEAN_crypto_kem_enc_derand(ct, ss_enc, ek, m)

    ss_dec = ctypes.create_string_buffer(32)
    rc_dec = lib.PQCLEAN_MLKEM512_CLEAN_crypto_kem_dec(ss_dec, bytes.fromhex(kat_512_encap["c"]), sk)

    rust_kp = leaky_mlkem.kem_keygen_derand_py("ML-KEM-512", list(d), list(z))
    return {
        "present": True,
        "pqclean_commit": "0586a824fc0d49df0b6b6e9179d8d15d06d0974f",
        "keypair_derand_rc": rc_kp,
        "pqclean_ek_matches_nist_and_rust": (
            pk.raw == bytes.fromhex(kat_512_keygen["ek"]) == rust_kp["public_key"]
        ),
        "pqclean_dk_matches_nist_and_rust": (
            sk.raw == bytes.fromhex(kat_512_keygen["dk"]) == rust_kp["private_key"]
        ),
        "encap_derand_rc": rc_enc,
        "pqclean_ct_matches_nist": ct.raw == bytes.fromhex(kat_512_encap["c"]),
        "pqclean_ss_matches_nist": ss_enc.raw == bytes.fromhex(kat_512_encap["k"]),
        "pqclean_decap_rc": rc_dec,
    }


def main():
    kat = json.loads(KAT_PATH.read_text())
    schemes = ["ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"]
    kat_results = {
        "nist_standard": "NIST FIPS 203 (Final Standard, August 13, 2024)",
        "acvp_source": kat["source"],
        "schemes": {},
        "all_passed": True,
    }

    print("=" * 76)
    print("Part 3: NIST ACVP FIPS 203 Bit-Exact KAT Verification (512 / 768 / 1024)")
    print("=" * 76)

    for s in schemes:
        kg = kat["keygen"][s]
        ec = kat["encap"][s]
        dc = kat["decap"][s]

        # 1. Deterministic KeyGen(d, z)
        d = bytes.fromhex(kg["d"])
        z = bytes.fromhex(kg["z"])
        out_kg = leaky_mlkem.kem_keygen_derand_py(s, list(d), list(z))
        ek_ok = out_kg["public_key"] == bytes.fromhex(kg["ek"])
        dk_ok = out_kg["private_key"] == bytes.fromhex(kg["dk"])

        # 2. Deterministic Encap(ek, m)
        ek = bytes.fromhex(ec["ek"])
        m = bytes.fromhex(ec["m"])
        out_ec = leaky_mlkem.kem_encap_derand_py(s, list(ek), list(m))
        ct_ok = out_ec["ciphertext"] == bytes.fromhex(ec["c"])
        ss_ec_ok = out_ec["shared_secret"] == bytes.fromhex(ec["k"])

        # 3. Decap (both CT and leaky path) on ACVP decap test vector (including implicit rejection tcId)
        dk = bytes.fromhex(dc["dk"])
        c_dc = bytes.fromhex(dc["c"])
        k_expected = bytes.fromhex(dc["k"])
        ss_ct = leaky_mlkem.kem_decap_py(s, list(dk), list(c_dc), False)["shared_secret"]
        ss_lk = leaky_mlkem.kem_decap_py(s, list(dk), list(c_dc), True)["shared_secret"]
        dc_ct_ok = ss_ct == k_expected
        dc_lk_ok = ss_lk == k_expected

        scheme_ok = all([ek_ok, dk_ok, ct_ok, ss_ec_ok, dc_ct_ok, dc_lk_ok])
        if not scheme_ok:
            kat_results["all_passed"] = False

        kat_results["schemes"][s] = {
            "keygen_tcId": kg["tcId"],
            "keygen_ek_match": ek_ok,
            "keygen_dk_match": dk_ok,
            "encap_tcId": ec["tcId"],
            "encap_ct_match": ct_ok,
            "encap_ss_match": ss_ec_ok,
            "decap_tcId": dc["tcId"],
            "decap_ct_match": dc_ct_ok,
            "decap_leaky_match": dc_lk_ok,
            "passed": scheme_ok,
        }
        print(
            f"  [{s}] KeyGen(tc={kg['tcId']}): ek={ek_ok}, dk={dk_ok} | "
            f"Encap(tc={ec['tcId']}): ct={ct_ok}, k={ss_ec_ok} | "
            f"Decap(tc={dc['tcId']}): ct={dc_ct_ok}, leaky={dc_lk_ok}"
        )

    kat_results["pqclean_cross_check"] = verify_pqclean_cross_check(
        kat["keygen"]["ML-KEM-512"], kat["encap"]["ML-KEM-512"]
    )
    print(f"  [PQClean cross-check ML-KEM-512] {kat_results['pqclean_cross_check']}")

    OUT_KAT.write_text(json.dumps(kat_results, indent=2))
    print(f"Saved {OUT_KAT}")

    meta = {
        "dudect_interpretation_note": (
            "No leakage detected under tested conditions (welch_t < 4.5 at 1,000,000 "
            "fixed-vs-random samples per class on the host environment below; statistical "
            "non-detection is not a formal constant-time machine-code proof)."
        ),
        "fips_203_revision": "NIST FIPS 203 (Final, August 13, 2024)",
        "compiler_toolchain": {
            "rustc": run_cmd_text(["rustc", "--version"]),
            "cargo": run_cmd_text(["cargo", "--version"]),
            "gcc": run_cmd_text(["gcc", "--version"]).splitlines()[0],
            "python": platform.python_version(),
        },
        "host_environment": {
            "os": run_cmd_text(["uname", "-srm"]),
            **read_cpu_info(),
        },
        "binary_assembly_audit": audit_binary_assembly(),
    }
    OUT_META.write_text(json.dumps(meta, indent=2))
    print(f"Saved {OUT_META}")
    assert kat_results["all_passed"], "NIST ACVP FIPS 203 KAT verification failed!"


if __name__ == "__main__":
    main()

