# Third-Party C Baselines Provenance

Unmodified upstream source snapshots fetched strictly for external verification
and baseline side-channel testing (zero custom leak patches inserted):

1. **PQClean (`third_party/pqclean`)**
   - Upstream: `https://github.com/PQClean/PQClean.git`
   - Pinned commit: `0586a824fc0d49df0b6b6e9179d8d15d06d0974f`
   - Files: `crypto_kem/ml-kem-512/clean/`, `common/`, `LICENSE`

2. **pq-crystals/kyber Pre-KyberSlash Reference (`third_party/kyber_prepatch`)**
   - Upstream: `https://github.com/pq-crystals/kyber.git`
   - Pinned commit: `fb06c68` (immediately prior to commit `bc8e640` dividing-by-`KYBER_Q` mitigation)
   - Files: `ref/`, `LICENSE`

