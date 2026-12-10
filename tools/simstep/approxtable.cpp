// Writes this CPU's rcpps and rsqrtps results, so Python can reproduce the game's approximate
// reciprocal / reciprocal square root bit for bit (dustsim's exact step, tools/approx.py).
//   approxtable check             : checks that the result depends only on the input's top 12 mantissa
//                                   bits (+ exponent parity for rsqrtps) and scales with the exponent
//   approxtable write <out.bin>   : 4096 uint32 rcpps(1.m) then 8192 uint32 rsqrtps(1.m), rsqrtps(2.m)
//                                   (m = index << 11)
//   approxtable samples <out.bin> : 2 x 1M pairs (input bits, rcpps bits), (input bits, rsqrtps bits)
//                                   over all exponents incl. zero / denormal / inf, to test the emulation
// Both instructions are CPU-dependent (AMD and Intel differ), so the tables belong to the PC they
// were made on; this one was made on an AMD Ryzen 7 5800X. Build: build.bat.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xmmintrin.h>

static float u2f(unsigned u) { float f; memcpy(&f, &u, 4); return f; }

static void rcp4(const unsigned *in, unsigned *out) {
    _mm_storeu_ps((float *)out, _mm_rcp_ps(_mm_loadu_ps((const float *)in)));
}
static void rsq4(const unsigned *in, unsigned *out) {
    _mm_storeu_ps((float *)out, _mm_rsqrt_ps(_mm_loadu_ps((const float *)in)));
}

int main(int argc, char **argv) {
    const unsigned M = 1u << 23;
    unsigned *rcp = (unsigned *)malloc(M * 4), *rsq = (unsigned *)malloc(2 * M * 4);
    unsigned in[4], out[4];
    for (unsigned m = 0; m < M; m += 4) {
        for (int i = 0; i < 4; i++) in[i] = 0x3F800000u | (m + i);
        rcp4(in, rcp + m);
        rsq4(in, rsq + m);
        for (int i = 0; i < 4; i++) in[i] = 0x40000000u | (m + i);
        rsq4(in, rsq + M + m);
    }
    if (argc > 1 && !strcmp(argv[1], "check")) {
        long bad_rcp = 0, bad_rsq = 0;
        int ks[] = {-60, -40, -20, -5, 1, 7, 30, 60};
        for (int ki = 0; ki < 8; ki++) {
            int k = ks[ki];
            for (unsigned m = 0; m < M; m += 4) {
                for (int i = 0; i < 4; i++) in[i] = ((unsigned)(127 + k) << 23) | (m + i);
                rcp4(in, out);
                for (int i = 0; i < 4; i++)
                    if (out[i] != rcp[m + i] - ((unsigned)k << 23)) bad_rcp++;
                for (int par = 0; par < 2; par++) {
                    for (int i = 0; i < 4; i++) in[i] = ((unsigned)(127 + par + 2 * k) << 23) | (m + i);
                    rsq4(in, out);
                    for (int i = 0; i < 4; i++)
                        if (out[i] != rsq[par * M + m + i] - ((unsigned)k << 23)) bad_rsq++;
                }
            }
        }
        printf("exponent mismatches: rcp %ld, rsqrt %ld\n", bad_rcp, bad_rsq);
        long dep = 0;
        for (unsigned m = 0; m < M; m++)
            if (rcp[m] != rcp[m & ~0x7FFu] || rsq[m] != rsq[m & ~0x7FFu] || rsq[M + m] != rsq[M + (m & ~0x7FFu)]) dep++;
        printf("results depending on the low 11 mantissa bits: %ld\n", dep);
        double worst_r = 0, worst_s = 0;
        for (unsigned m = 0; m < M; m++) {
            double x = u2f(0x3F800000u | m);
            double e = fabs(u2f(rcp[m]) * x - 1);
            if (e > worst_r) worst_r = e;
            for (int par = 0; par < 2; par++) {
                double y = u2f((par ? 0x40000000u : 0x3F800000u) | m);
                double s = fabs(u2f(rsq[par * M + m]) * sqrt(y) - 1);
                if (s > worst_s) worst_s = s;
            }
        }
        printf("worst relative error: rcp %.3g, rsqrt %.3g\n", worst_r, worst_s);
        return 0;
    }
    if (argc > 2 && !strcmp(argv[1], "write")) {
        FILE *f = fopen(argv[2], "wb");
        for (unsigned i = 0; i < 4096; i++) fwrite(rcp + (i << 11), 4, 1, f);
        for (unsigned i = 0; i < 8192; i++) fwrite(rsq + (i << 11), 4, 1, f);
        fclose(f);
        printf("written\n");
        return 0;
    }
    if (argc > 2 && !strcmp(argv[1], "samples")) {
        FILE *f = fopen(argv[2], "wb");
        unsigned s = 12345;
        const int N = 1 << 20;
        for (int pass = 0; pass < 2; pass++) {
            for (int n = 0; n < N; n += 4) {
                for (int i = 0; i < 4; i++) {
                    s = s * 1664525u + 1013904223u;
                    unsigned v = s;
                    if ((n >> 2) % 16 == 0) v &= 0x807FFFFFu;              // zero / denormal
                    else if ((n >> 2) % 16 == 1) v |= 0x7F000000u;         // very large / inf / nan
                    in[i] = v;
                }
                if (pass == 0) rcp4(in, out); else rsq4(in, out);
                for (int i = 0; i < 4; i++) { fwrite(in + i, 4, 1, f); fwrite(out + i, 4, 1, f); }
            }
        }
        fclose(f);
        printf("written\n");
        return 0;
    }
    fprintf(stderr, "usage: approxtable check | write out.bin | samples out.bin\n");
    return 1;
}
