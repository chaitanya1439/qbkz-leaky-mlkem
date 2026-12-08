
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <math.h>
#include <x86intrin.h>

// Isolated symbols resolved cleanly per compiled shared lib or via dlsym function pointers
typedef int (*kem_keypair_fn)(uint8_t *pk, uint8_t *sk);
typedef int (*kem_enc_fn)(uint8_t *ct, uint8_t *ss, const uint8_t *pk);
typedef int (*kem_dec_fn)(uint8_t *ss, const uint8_t *ct, const uint8_t *sk);

static inline uint64_t rdtsc_begin(void) {
    unsigned aux;
    _mm_lfence();
    return __rdtscp(&aux);
}
static inline uint64_t rdtsc_end(void) {
    unsigned aux;
    uint64_t t = __rdtscp(&aux);
    _mm_lfence();
    return t;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    return (va > vb) - (va < vb);
}

static void welch_stats(const double *x, size_t nx, const double *y, size_t ny,
                        double *out_t, double *out_mx, double *out_my) {
    double sx = 0.0, sy = 0.0;
    for (size_t i = 0; i < nx; i++) sx += x[i];
    for (size_t i = 0; i < ny; i++) sy += y[i];
    double mx = sx / (double)nx;
    double my = sy / (double)ny;
    double vx = 0.0, vy = 0.0;
    for (size_t i = 0; i < nx; i++) { double d = x[i] - mx; vx += d * d; }
    for (size_t i = 0; i < ny; i++) { double d = y[i] - my; vy += d * d; }
    vx /= (double)(nx > 1 ? nx - 1 : 1);
    vy /= (double)(ny > 1 ? ny - 1 : 1);
    double se = sqrt(vx / (double)nx + vy / (double)ny);
    *out_mx = mx;
    *out_my = my;
    *out_t = (se > 1e-12) ? ((mx - my) / se) : 0.0;
}

void run_dudect_c(
    kem_dec_fn dec_fn,
    const uint8_t *sk,
    const uint8_t *ct_fixed_pool,
    const uint8_t *ct_rand_pool,
    size_t ct_bytes,
    size_t pool_len,
    size_t samples_per_class,
    double *out_t_cropped,
    double *out_t_uncropped,
    double *out_mean_fixed,
    double *out_mean_random
) {
    uint64_t *fixed_t = (uint64_t *)malloc(samples_per_class * sizeof(uint64_t));
    uint64_t *rand_t = (uint64_t *)malloc(samples_per_class * sizeof(uint64_t));
    uint64_t *pooled = (uint64_t *)malloc(2 * samples_per_class * sizeof(uint64_t));
    double *fx_d = (double *)malloc(samples_per_class * sizeof(double));
    double *rn_d = (double *)malloc(samples_per_class * sizeof(double));
    uint8_t ss[32];

    for (size_t w = 0; w < 2000; w++) {
        dec_fn(ss, ct_fixed_pool + (w % pool_len) * ct_bytes, sk);
    }

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    size_t fi = 0, ri = 0;
    while (fi < samples_per_class || ri < samples_per_class) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        int choose_fixed = (rng & 1ULL) ? 1 : 0;
        if (fi >= samples_per_class) choose_fixed = 0;
        if (ri >= samples_per_class) choose_fixed = 1;

        if (choose_fixed) {
            const uint8_t *ct_f = ct_fixed_pool + (fi % pool_len) * ct_bytes;
            uint64_t t0 = rdtsc_begin();
            dec_fn(ss, ct_f, sk);
            uint64_t t1 = rdtsc_end();
            fixed_t[fi] = t1 - t0;
            fx_d[fi] = (double)(t1 - t0);
            fi++;
        } else {
            const uint8_t *ct_r = ct_rand_pool + (ri % pool_len) * ct_bytes;
            uint64_t t0 = rdtsc_begin();
            dec_fn(ss, ct_r, sk);
            uint64_t t1 = rdtsc_end();
            rand_t[ri] = t1 - t0;
            rn_d[ri] = (double)(t1 - t0);
            ri++;
        }
    }

    double mf_u, mr_u;
    welch_stats(fx_d, samples_per_class, rn_d, samples_per_class, out_t_uncropped, &mf_u, &mr_u);

    for (size_t i = 0; i < samples_per_class; i++) {
        pooled[i] = fixed_t[i];
        pooled[samples_per_class + i] = rand_t[i];
    }
    qsort(pooled, 2 * samples_per_class, sizeof(uint64_t), cmp_u64);
    uint64_t cutoff = pooled[(size_t)(1.8 * (double)samples_per_class)];

    size_t nf = 0, nr = 0;
    for (size_t i = 0; i < samples_per_class; i++) {
        if (fixed_t[i] <= cutoff) fx_d[nf++] = (double)fixed_t[i];
        if (rand_t[i] <= cutoff) rn_d[nr++] = (double)rand_t[i];
    }
    welch_stats(fx_d, nf, rn_d, nr, out_t_cropped, out_mean_fixed, out_mean_random);

    free(fixed_t); free(rand_t); free(pooled); free(fx_d); free(rn_d);
}

void measure_interleaved_probe_delta(
    kem_dec_fn dec_fn,
    const uint8_t *sk,
    const uint8_t *ct0,
    const uint8_t *ct1,
    size_t repeats,
    double *out_med0,
    double *out_med1
) {
    uint64_t *a0 = (uint64_t *)malloc(repeats * sizeof(uint64_t));
    uint64_t *a1 = (uint64_t *)malloc(repeats * sizeof(uint64_t));
    uint8_t ss[32];
    for (size_t w = 0; w < 64; w++) {
        dec_fn(ss, ct0, sk);
        dec_fn(ss, ct1, sk);
    }
    for (size_t i = 0; i < repeats; i++) {
        if ((i & 1) == 0) {
            uint64_t t0 = rdtsc_begin(); dec_fn(ss, ct0, sk); a0[i] = rdtsc_end() - t0;
            uint64_t t1 = rdtsc_begin(); dec_fn(ss, ct1, sk); a1[i] = rdtsc_end() - t1;
        } else {
            uint64_t t1 = rdtsc_begin(); dec_fn(ss, ct1, sk); a1[i] = rdtsc_end() - t1;
            uint64_t t0 = rdtsc_begin(); dec_fn(ss, ct0, sk); a0[i] = rdtsc_end() - t0;
        }
    }
    qsort(a0, repeats, sizeof(uint64_t), cmp_u64);
    qsort(a1, repeats, sizeof(uint64_t), cmp_u64);
    *out_med0 = (double)a0[repeats / 2];
    *out_med1 = (double)a1[repeats / 2];
    free(a0); free(a1);
}
