/* gate2_pcie.cu — what does one dependent matvec cost end to end on a discrete GPU?
 *
 * Gate 2 of sqliteai/waste#11:
 *   "What does one dependent matvec cost end to end over PCIe? Launch plus
 *    round-trip against the CPU's 6 ms for lm_head. This is the number that
 *    decided Metal, and one microbenchmark answers it."
 *
 * The engine's shape, from docs/BACKENDS.md, is what makes this the question:
 *   "This engine issues several hundred small dependent matvecs per token and
 *    waits for each; that is the worst possible fit for an accelerator."
 *
 * So two shapes are measured, not one:
 *
 *   lm_head        [163840 x 2304] int8 + fp16 group-128 scales = 383,385,600 B
 *                  the single largest, most contiguous, most GPU-favourable
 *                  matvec in the model. Measured on CPU at 6.600 ms.
 *
 *   expert matrix  [1024 x 2304] int8 + scales ~= 2.36 MB
 *                  one of the three matrices in an expert record. This is the
 *                  "small dependent matvec" the argument is actually about;
 *                  ~200 of these are issued per token.
 *
 * And four timings per shape:
 *
 *   1. KERNEL ONLY      weights already resident in VRAM, no transfers, no sync
 *                       per call. Upper bound on what the GPU can do.
 *   2. ROUND TRIP       H2D activation -> kernel -> D2H result -> synchronize.
 *                       What a host-driven engine pays per matvec.
 *   3. DEPENDENT CHAIN  N dispatches, each synchronized before the next is
 *                       issued. WASTE's actual pattern.
 *   4. QUEUED CHAIN     N dispatches, one synchronize at the end. Not what the
 *                       engine does, but the delta against (3) isolates the
 *                       cost of the dependency itself.
 *
 * Correctness is checked against a CPU reference before any timing, because a
 * fast wrong kernel measures nothing.
 *
 * Build & run (no host CUDA install needed if a CUDA image is available):
 *   docker run --rm --gpus all --user "$(id -u):$(id -g)" \
 *     -v "$PWD:/w" -w /w flodl-cuda:12.8 \
 *     bash -c 'nvcc -O3 -arch=sm_120 -o gate2_pcie gate2_pcie.cu && ./gate2_pcie'
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
    exit(1); } } while (0)

static const int GROUP = 128;          /* matches the container's Q8G group */
using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t0)
{
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}
static double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* One block per output row. Threads stride along the row so global loads
 * coalesce; char4 gives 128-byte transactions per warp. Dequantises with the
 * row's group-128 fp16 scales, exactly as the Q8G trunk format stores them. */
template <int BLOCK>
__global__ void matvec_q8g(const char4 * __restrict__ w,      /* [rows][cols/4] */
                           const __half * __restrict__ scale,/* [rows][cols/GROUP] */
                           const float  * __restrict__ x,    /* [cols] */
                           float        * __restrict__ y,    /* [rows] */
                           int rows, int cols)
{
    const int row = blockIdx.x;
    if (row >= rows) return;

    const int quads = cols >> 2;
    const int gpr   = cols / GROUP;                  /* groups per row */
    const char4  *wr = w + (size_t)row * quads;
    const __half *sr = scale + (size_t)row * gpr;

    float acc = 0.f;
    for (int q = threadIdx.x; q < quads; q += BLOCK) {
        const char4 v = wr[q];
        const int   c = q << 2;
        const float s = __half2float(sr[c / GROUP]);   /* 4 lanes share a group */
        acc += s * ((float)v.x * x[c    ] + (float)v.y * x[c + 1]
                  + (float)v.z * x[c + 2] + (float)v.w * x[c + 3]);
    }

    /* warp reduce, then across warps in shared memory */
    for (int off = 16; off; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float part[BLOCK / 32];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int i = 0; i < BLOCK / 32; i++) t += part[i];
        y[row] = t;
    }
}

/* Empty kernel: pure dispatch cost, and the container calibration.
 *
 * On a native modern driver stack a launch+synchronize is single-digit
 * microseconds. If this reports that, the dispatch path is clean and running
 * inside a container has not added a layer — the container uses the HOST
 * driver (nvidia-container-toolkit injects libcuda.so) and only the CUDA
 * runtime lives in the image, so there is no hypervisor on the path, just
 * namespaces. A result in the tens of microseconds would mean the opposite
 * and would invalidate every launch-sensitive number below.
 *
 * It is also the cleanest form of what gate 2 asks: the floor on what any
 * host-driven dispatch can cost, independent of how much work it carries. */
__global__ void nullk() {}

static void calibrate()
{
    nullk<<<1, 1>>>(); CK(cudaDeviceSynchronize());

    std::vector<double> a, b;
    for (int i = 0; i < 200; i++) {                 /* launch + synchronize */
        auto t0 = clk::now();
        nullk<<<1, 1>>>();
        CK(cudaDeviceSynchronize());
        a.push_back(ms_since(t0) * 1000.0);         /* microseconds */
    }
    for (int i = 0; i < 20; i++) {                  /* launch only, amortised */
        auto t0 = clk::now();
        for (int k = 0; k < 100; k++) nullk<<<1, 1>>>();
        CK(cudaDeviceSynchronize());
        b.push_back(ms_since(t0) * 1000.0 / 100.0);
    }
    const double lat = median(a), thr = median(b);
    printf("\n=== dispatch calibration (empty kernel) ===\n");
    printf("  launch + synchronize   %7.2f us   <- floor for one dependent dispatch\n", lat);
    printf("  launch only, amortised %7.2f us   <- floor when nothing waits\n", thr);
    printf("  verdict: %s\n", lat < 20.0
        ? "single-digit-to-low-double-digit us => dispatch path is clean (container adds nothing measurable)"
        : "*** unexpectedly high; suspect the environment, treat launch-sensitive numbers as unsafe ***");
}

/* The term that decides gate 2, and the one gate 3 is about.
 *
 * Even a perfect on-device engine — residual resident, one dispatch per layer,
 * no round-trips — must still get the routed experts into VRAM. On this model
 * that is ~544 MB per token (214 records x 2.54 MB), and it arrives
 * disk -> host RAM -> VRAM. This measures the last hop, both ways host memory
 * can be arranged, because pinned vs pageable is a factor-of-two decision that
 * an implementation would have to make.
 *
 * VRAM capacity is the escape hatch: if the whole expert set fits on the card,
 * the hop is a one-time load rather than a per-token cost. Kimi-Linear's VQ3R
 * expert set is 16.9 GB against 15.5 GB usable here — just misses. A VQ2R
 * container (~11.3 GB) would fit. K3's 982 GB never will. */
static void expert_stream(double token_mb, double cpu_token_ms, double vram_gb, double set_gb)
{
    const size_t n = (size_t)(token_mb * 1048576.0);
    printf("\n=== expert stream to VRAM (the hop an on-device engine still pays) ===\n");
    printf("  one token's routed experts: %.0f MB\n", token_mb);

    void *dbuf; CK(cudaMalloc(&dbuf, n));
    void *pinned = nullptr; CK(cudaHostAlloc(&pinned, n, cudaHostAllocDefault));
    void *pageable = malloc(n);
    if (!pageable) { printf("  (host alloc failed)\n"); CK(cudaFree(dbuf)); return; }

    auto bench = [&](void *src, const char *what) {
        CK(cudaMemcpy(dbuf, src, n, cudaMemcpyHostToDevice));   /* warm */
        CK(cudaDeviceSynchronize());
        std::vector<double> v;
        for (int i = 0; i < 20; i++) {
            auto t0 = clk::now();
            CK(cudaMemcpy(dbuf, src, n, cudaMemcpyHostToDevice));
            CK(cudaDeviceSynchronize());
            v.push_back(ms_since(t0));
        }
        const double ms = median(v), gbs = n / (ms * 1e-3) / 1e9;
        printf("  H2D %-9s %8.3f ms   %6.1f GB/s   => %.1f%% of a %.1f ms CPU token\n",
               what, ms, gbs, 100.0 * ms / cpu_token_ms, cpu_token_ms);
        return ms;
    };
    bench(pinned, "pinned");
    bench(pageable, "pageable");

    printf("  --\n");
    printf("  expert set %.1f GiB vs %.1f GiB usable VRAM: %s\n", set_gb, vram_gb,
           set_gb <= vram_gb ? "FITS — the hop is a one-time load, not per-token"
                             : "does NOT fit — the hop is paid every token");

    CK(cudaFreeHost(pinned)); free(pageable); CK(cudaFree(dbuf));
}

struct Shape { const char *name; int rows, cols; double cpu_ms; int per_token; };

static void run(const Shape &sh)
{
    const int    BLOCK = 256;
    const size_t nw    = (size_t)sh.rows * sh.cols;            /* int8 elems */
    const int    gpr   = sh.cols / GROUP;
    const size_t ns    = (size_t)sh.rows * gpr;                /* fp16 scales */
    const size_t bytes = nw + ns * sizeof(__half);

    printf("\n=== %s  [%d x %d] int8 + fp16 group-%d scales = %zu bytes ===\n",
           sh.name, sh.rows, sh.cols, GROUP, bytes);

    /* ---- host data ------------------------------------------------------ */
    std::vector<signed char> hw(nw);
    std::vector<__half>      hs(ns);
    std::vector<float>       hx(sh.cols), hy(sh.rows), ref(sh.rows);
    srand(1234);
    for (size_t i = 0; i < nw; i++) hw[i] = (signed char)((rand() & 0xff) - 128);
    for (size_t i = 0; i < ns; i++) hs[i] = __float2half(0.001f + 0.0001f * (i % 7));
    for (int i = 0; i < sh.cols; i++) hx[i] = 0.01f * ((i % 21) - 10);

    /* CPU reference — a fast wrong kernel measures nothing */
    for (int r = 0; r < sh.rows; r++) {
        double a = 0;
        for (int c = 0; c < sh.cols; c++)
            a += __half2float(hs[(size_t)r * gpr + c / GROUP]) * (double)hw[(size_t)r * sh.cols + c] * hx[c];
        ref[r] = (float)a;
    }

    /* ---- device data ---------------------------------------------------- */
    signed char *dw; __half *ds; float *dx, *dy;
    CK(cudaMalloc(&dw, nw));
    CK(cudaMalloc(&ds, ns * sizeof(__half)));
    CK(cudaMalloc(&dx, sh.cols * sizeof(float)));
    CK(cudaMalloc(&dy, sh.rows * sizeof(float)));
    CK(cudaMemcpy(dw, hw.data(), nw, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, hs.data(), ns * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx.data(), sh.cols * sizeof(float), cudaMemcpyHostToDevice));

    auto launch = [&]{ matvec_q8g<BLOCK><<<sh.rows, BLOCK>>>((const char4*)dw, ds, dx, dy, sh.rows, sh.cols); };

    /* ---- correctness ---------------------------------------------------- */
    launch(); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hy.data(), dy, sh.rows * sizeof(float), cudaMemcpyDeviceToHost));
    /* Norm-relative error, not per-element relative. Per-element relative error
     * is unstable wherever the reference lands near zero through cancellation,
     * and the chance of hitting such a row grows with the row count — it would
     * flag a correct kernel on a 163840-row matrix while passing the identical
     * kernel on 1024 rows. tools/pipeline.sh compares logits the same way. */
    double l2d = 0, l2r = 0, maxabs = 0, refmax = 0;
    for (int r = 0; r < sh.rows; r++) {
        const double d = (double)hy[r] - (double)ref[r];
        l2d += d * d; l2r += (double)ref[r] * (double)ref[r];
        maxabs = std::max(maxabs, fabs(d));
        refmax = std::max(refmax, fabs((double)ref[r]));
    }
    const double rel_l2 = sqrt(l2d) / std::max(sqrt(l2r), 1e-30);
    const double rel_mx = maxabs / std::max(refmax, 1e-30);
    printf("  correctness vs CPU reference: rel L2 %.3e, max|err|/max|ref| %.3e  %s\n",
           rel_l2, rel_mx, (rel_l2 < 1e-4) ? "OK" : "*** MISMATCH — timings below are meaningless ***");
    if (rel_l2 >= 1e-4) return;

    const int REP = sh.rows > 100000 ? 50 : 300;

    /* ---- 1. kernel only, weights resident, no per-call sync ------------- */
    for (int i = 0; i < 10; i++) launch();
    CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < REP; i++) launch();
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float tot_ms; CK(cudaEventElapsedTime(&tot_ms, e0, e1));
    const double kern_ms = tot_ms / REP;
    printf("  1. kernel only        %8.4f ms   %7.1f GB/s of VRAM\n",
           kern_ms, bytes / (kern_ms * 1e-3) / 1e9);

    /* ---- 2. single round trip: H2D -> kernel -> D2H -> sync ------------- */
    std::vector<double> rt;
    for (int i = 0; i < REP; i++) {
        auto t0 = clk::now();
        CK(cudaMemcpy(dx, hx.data(), sh.cols * sizeof(float), cudaMemcpyHostToDevice));
        launch();
        CK(cudaMemcpy(hy.data(), dy, sh.rows * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaDeviceSynchronize());
        rt.push_back(ms_since(t0));
    }
    const double rt_ms = median(rt);
    printf("  2. round trip         %8.4f ms   (+%.4f ms over kernel = transfer + launch + sync)\n",
           rt_ms, rt_ms - kern_ms);

    /* ---- 3. dependent chain: sync between every dispatch --------------- */
    const int CHAIN = 64;
    std::vector<double> dep;
    for (int i = 0; i < 20; i++) {
        auto t0 = clk::now();
        for (int k = 0; k < CHAIN; k++) { launch(); CK(cudaDeviceSynchronize()); }
        dep.push_back(ms_since(t0) / CHAIN);
    }
    const double dep_ms = median(dep);

    /* ---- 4. queued chain: one sync at the end -------------------------- */
    std::vector<double> qd;
    for (int i = 0; i < 20; i++) {
        auto t0 = clk::now();
        for (int k = 0; k < CHAIN; k++) launch();
        CK(cudaDeviceSynchronize());
        qd.push_back(ms_since(t0) / CHAIN);
    }
    const double qd_ms = median(qd);

    printf("  3. dependent chain    %8.4f ms/dispatch  (sync between each)\n", dep_ms);
    printf("  4. queued chain       %8.4f ms/dispatch  (one sync at the end)\n", qd_ms);
    printf("     dependency cost    %8.4f ms/dispatch  (3 minus 4)\n", dep_ms - qd_ms);

    /* ---- what it means at the engine's issue rate ---------------------- */
    printf("  --\n");
    if (sh.cpu_ms > 0)
        printf("  CPU (AVX-512, 6 threads, measured): %.4f ms  ->  GPU round trip is %.2fx %s\n",
               sh.cpu_ms, sh.cpu_ms > rt_ms ? sh.cpu_ms / rt_ms : rt_ms / sh.cpu_ms,
               sh.cpu_ms > rt_ms ? "FASTER" : "SLOWER");
    if (sh.per_token > 1)
        printf("  at ~%d dispatches/token: %.2f ms/token of dependent-dispatch cost alone\n",
               sh.per_token, sh.per_token * dep_ms);

    CK(cudaFree(dw)); CK(cudaFree(ds)); CK(cudaFree(dx)); CK(cudaFree(dy));
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
}

int main()
{
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    printf("device: %s  sm_%d%d  %.1f GB VRAM  %d SMs\n",
           p.name, p.major, p.minor, p.totalGlobalMem / 1073741824.0, p.multiProcessorCount);
    printf("theoretical VRAM bandwidth: %.1f GB/s (%d-bit @ %.0f MHz)\n",
           2.0 * p.memoryBusWidth / 8.0 * p.memoryClockRate * 1e3 / 1e9,
           p.memoryBusWidth, p.memoryClockRate / 1e3);
    int gen = 0, wid = 0;
    cudaDeviceGetAttribute(&gen, cudaDevAttrPciBusId, 0);
    cudaDeviceGetAttribute(&wid, cudaDevAttrClockRate, 0);
    calibrate();

    /* lm_head: measured on CPU at 6.600 ms. Issued once per token.
     * expert matrix: one of three per expert record, top-8 over 26 MoE layers
     * => ~208 expert records/token => ~624 matrices/token. */
    Shape shapes[] = {
        { "lm_head",       163840, 2304, 6.600, 1   },
        { "expert matrix",   1024, 2304, 0.0,   624 },
    };
    for (const auto &s : shapes) run(s);

    /* 214 expert records/token x 2.54 MB = ~544 MB. CPU token time at the
     * measured 16.01 tok/s peak = 62.5 ms. Expert set = 26 layers x 651 MB. */
    expert_stream(544.0, 62.5, p.totalGlobalMem / 1073741824.0, 26 * 651.0 / 1024.0);
    printf("\n");
    return 0;
}
