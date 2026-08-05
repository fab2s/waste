/* bw_stream.c — achievable memory bandwidth ceiling, for use as the
 * denominator in a "is this workload bandwidth-bound?" question.
 *
 * Deliberately simple: three kernels over arrays far larger than L3, best-of-N,
 * with the thread count left to OMP_NUM_THREADS so the caller can scan it.
 *
 * The READ figure is the one to compare against an inference engine's
 * per-token traffic, because a decode step's dominant pattern is re-reading
 * resident weights, not writing.
 *
 * IMPORTANT CAVEAT on using this as a denominator: STREAM has no data
 * dependencies. A chain of dependent matvecs cannot reach this number by
 * construction, so "workload achieves X% of bw_stream" is an upper bound on
 * *available headroom*, NOT a measure of efficiency. See README.
 *
 * Build: cc -O2 -fopenmp -march=native -o bw_stream bw_stream.c
 * Run:   for n in 1 2 4 6 8 12 16 24; do
 *          OMP_NUM_THREADS=$n OMP_PROC_BIND=spread OMP_PLACES=cores ./bw_stream
 *        done
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

/* 192 MB per array: must be >> L3. A 9900X has 2x32 MB, so this is ~3x the
 * total. Raise it if you run this on something with a much larger cache. */
#define N (192 * 1024 * 1024 / 8)

static double a[N], b[N], c[N];

int main(void)
{
    #pragma omp parallel for
    for (size_t i = 0; i < N; i++) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.0; }

    const double bytes_copy  = 2.0 * sizeof(double) * N;
    const double bytes_triad = 3.0 * sizeof(double) * N;
    const double bytes_read  = 1.0 * sizeof(double) * N;

    double best_copy = 1e30, best_triad = 1e30, best_read = 1e30;
    volatile double sink = 0;

    for (int r = 0; r < 5; r++) {
        double t = omp_get_wtime();
        #pragma omp parallel for
        for (size_t i = 0; i < N; i++) c[i] = a[i];
        t = omp_get_wtime() - t; if (t < best_copy) best_copy = t;

        t = omp_get_wtime();
        #pragma omp parallel for
        for (size_t i = 0; i < N; i++) a[i] = b[i] + 3.0 * c[i];
        t = omp_get_wtime() - t; if (t < best_triad) best_triad = t;

        double s = 0;
        t = omp_get_wtime();
        #pragma omp parallel for reduction(+:s)
        for (size_t i = 0; i < N; i++) s += a[i];
        t = omp_get_wtime() - t; if (t < best_read) best_read = t;
        sink += s;   /* keep the reduction from being optimised away */
    }

    printf("threads %2d  array %.0f MB  COPY %6.1f  TRIAD %6.1f  READ %6.1f  GB/s\n",
           omp_get_max_threads(), (double)N * sizeof(double) / 1048576.0,
           bytes_copy / best_copy / 1e9,
           bytes_triad / best_triad / 1e9,
           bytes_read / best_read / 1e9);
    return sink == 12345.6789 ? 1 : 0;    /* consume sink so DCE cannot drop the reduction */
}
