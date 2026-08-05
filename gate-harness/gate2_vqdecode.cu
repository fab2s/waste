// gate2_vqdecode.cu — GPU throughput on the expert path's residual-VQ matvec.
//
// Why this exists: the gate 2 projection took its expert-matmul term from an int8
// matvec (matvec_q8g). That is not the work the engine does. Experts are stored as
// residual VQ and must be decoded every token, because 16.53 GiB of 3-bit experts is
// ~88 GB at f16 and cannot be held dequantized on any consumer card. This measures
// the actual operation.
//
// It measures TWO algorithms, because the optimum differs by device:
//
//   LUT APPLY — what src/model.c does. Precompute, for every 8-dim slice of the input
//     and every codebook entry, a partial dot product; the matvec is then a sum of
//     table lookups indexed by the stored bytes. Saves the reconstruction FLOPs, at
//     the cost of a table of (N/8) x stages x 256 floats — 884 KB for the gate shape
//     at three stages (589 KB at two),
//     far past shared memory. src/model.c's own note says this loop is bound by "the
//     load -> address -> load dependency of each gather", not by table bandwidth.
//
//   DECODE-MATVEC — reconstruct each 8-dim vector from the codebook, then dot with the
//     input. Identical lookup count, but the table is stages x 256 x 8 floats (16-24
//     KiB, shared-memory resident), and it pays M*N extra MACs that a GPU does not
//     notice. On a CPU that trade is a loss, which is why the engine does not do it.
//
// A dependent-gather loop is what a GPU hides best, so the interesting question is not
// only how fast, but whether the CPU's FLOP-saving choice inverts here.
//
// Correctness is checked against a reference produced by extract_expert.py, which
// mirrors tools/verify_container.py's record parsing. Reported as norm-relative error:
// per-element relative error is meaningless where reference entries approach zero.
//
//   nvcc -O3 -arch=sm_120 -o gate2_vqdecode gate2_vqdecode.cu
//   ./gate2_vqdecode <refdir> [iters]
//
// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, \
            cudaGetErrorString(e)); exit(1); } } while (0)

static const int VEC_DIM = 8, ENTRIES = 256, BLOCK_ROWS = 64;  // BLOCK_ROWS = index_block

// ---------------------------------------------------------------- host helpers
template <typename T>
static std::vector<T> slurp(const std::string &path)
{
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<T> v(n / sizeof(T));
    if (fread(v.data(), 1, n, f) != (size_t)n) { fprintf(stderr, "short read\n"); exit(1); }
    fclose(f);
    return v;
}

// meta.json is written by extract_expert.py; only a few scalars are needed and a
// dependency-free scan keeps this file compilable with nothing but nvcc.
static long json_int(const std::string &s, const char *key)
{
    std::string k = std::string("\"") + key + "\"";
    size_t p = s.find(k);
    if (p == std::string::npos) { fprintf(stderr, "meta: no %s\n", key); exit(1); }
    p = s.find(':', p + k.size());
    return strtol(s.c_str() + p + 1, nullptr, 10);
}

static float f16_to_f32(unsigned short h)
{
    unsigned s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    unsigned out;
    if (e == 0) {
        if (!m) out = s << 31;
        else { e = 127 - 15 + 1; while (!(m & 0x400)) { m <<= 1; e--; }
               out = (s << 31) | (e << 23) | ((m & 0x3ff) << 13); }
    } else if (e == 31) {
        out = (s << 31) | 0x7f800000u | (m << 13);
    } else {
        out = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
    }
    float f; memcpy(&f, &out, 4); return f;
}

// ------------------------------------------------------------------- kernels
//
// Index layout, matching src/model.c's vq_rows: [M/64][N/8][64][stages], so for output
// row m, slice v, stage s the byte sits at (((m/64)*nvr + v)*64 + m%64)*stages + s.
// Getting this wrong yields a fast kernel that computes nonsense, so it is written once
// here and used by both.
__device__ __forceinline__ size_t idx_at(int m, int v, int s, int nvr, int stages)
{
    return ((size_t)((m / BLOCK_ROWS) * nvr + v) * BLOCK_ROWS + (m % BLOCK_ROWS))
           * stages + s;
}

// One warp per output row. Lanes stride over the N/8 slices, each reconstructing an
// 8-dim vector from `stages` codebook entries and dotting it with the input slice.
// The codebook (stages x 256 x 8 floats) and the input x both live in shared memory.
__global__ void decode_matvec(const unsigned char *__restrict__ idx,
                              const float *__restrict__ cb,
                              const float *__restrict__ x,
                              const float *__restrict__ scale,
                              float *__restrict__ y,
                              int M, int N, int stages)
{
    extern __shared__ float sh[];
    float *scb = sh;                       // stages * 256 * 8
    float *sx  = sh + stages * ENTRIES * VEC_DIM;   // N
    const int nvr = N / VEC_DIM;
    const int tid = threadIdx.x, nthr = blockDim.x;

    for (int i = tid; i < stages * ENTRIES * VEC_DIM; i += nthr) scb[i] = cb[i];
    for (int i = tid; i < N; i += nthr) sx[i] = x[i];
    __syncthreads();

    const int warp = tid / 32, lane = tid % 32, warps = nthr / 32;
    for (int m = blockIdx.x * warps + warp; m < M; m += gridDim.x * warps) {
        float acc = 0.f;
        for (int v = lane; v < nvr; v += 32) {
            const float *xs = sx + v * VEC_DIM;
            float w[VEC_DIM];
            #pragma unroll
            for (int d = 0; d < VEC_DIM; d++) w[d] = 0.f;
            for (int s = 0; s < stages; s++) {
                const float *e = scb + (s * ENTRIES + idx[idx_at(m, v, s, nvr, stages)])
                                       * VEC_DIM;
                #pragma unroll
                for (int d = 0; d < VEC_DIM; d++) w[d] += e[d];
            }
            #pragma unroll
            for (int d = 0; d < VEC_DIM; d++) acc += w[d] * xs[d];
        }
        #pragma unroll
        for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
        if (lane == 0) y[m] = acc * scale[m];
    }
}

// LUT[v][s][e] = dot(codebook[s][e], x[v*8 .. v*8+8]). One thread per (v, s, e).
__global__ void lut_build(const float *__restrict__ cb, const float *__restrict__ x,
                          float *__restrict__ lut, int nvr, int stages)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nvr * stages * ENTRIES) return;
    int e = t % ENTRIES, s = (t / ENTRIES) % stages, v = t / (ENTRIES * stages);
    const float *c = cb + (s * ENTRIES + e) * VEC_DIM;
    const float *xs = x + v * VEC_DIM;
    float d = 0.f;
    #pragma unroll
    for (int k = 0; k < VEC_DIM; k++) d += c[k] * xs[k];
    lut[t] = d;
}

// y[m] = scale[m] * sum_v sum_s LUT[v][s][idx[m,v,s]] — the engine's algorithm. The
// table is too large for shared memory, so these gathers go to L2.
__global__ void lut_apply(const unsigned char *__restrict__ idx,
                          const float *__restrict__ lut,
                          const float *__restrict__ scale,
                          float *__restrict__ y, int M, int N, int stages)
{
    const int nvr = N / VEC_DIM;
    const int tid = threadIdx.x, nthr = blockDim.x;
    const int warp = tid / 32, lane = tid % 32, warps = nthr / 32;
    for (int m = blockIdx.x * warps + warp; m < M; m += gridDim.x * warps) {
        float acc = 0.f;
        for (int v = lane; v < nvr; v += 32) {
            const float *blk = lut + (size_t)v * stages * ENTRIES;
            for (int s = 0; s < stages; s++)
                acc += blk[s * ENTRIES + idx[idx_at(m, v, s, nvr, stages)]];
        }
        #pragma unroll
        for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
        if (lane == 0) y[m] = acc * scale[m];
    }
}

// ---------------------------------------------------------------------- driver
struct Kind { const char *name; int M, N, cb_kind; };

static float relL2(const std::vector<float> &a, const std::vector<float> &b)
{
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); i++) {
        double d = (double)a[i] - b[i]; num += d * d; den += (double)a[i] * a[i];
    }
    return (float)sqrt(num / den);
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s <refdir> [iters]\n", argv[0]); return 2; }
    std::string dir = argv[1];
    int iters = argc > 2 ? atoi(argv[2]) : 200;

    std::vector<char> mj = slurp<char>(dir + "/meta.json");
    std::string meta(mj.begin(), mj.end());
    const int stages = (int)json_int(meta, "stages");
    if (json_int(meta, "entries") != ENTRIES || json_int(meta, "vec_dim") != VEC_DIM ||
        json_int(meta, "block") != BLOCK_ROWS) {
        fprintf(stderr, "meta mismatch: this kernel assumes entries=256 vec_dim=8 block=64\n");
        return 1;
    }

    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    printf("device: %s  sm_%d%d  %d SMs  %.1f GB  %.0f GB/s theoretical\n",
           p.name, p.major, p.minor, p.multiProcessorCount,
           p.totalGlobalMem / 1e9,
           2.0 * p.memoryClockRate * (p.memoryBusWidth / 8) / 1e6);
    printf("format: stages=%d entries=%d vec_dim=%d index_block=%d\n\n",
           stages, ENTRIES, VEC_DIM, BLOCK_ROWS);

    std::vector<float> cb = slurp<float>(dir + "/codebooks.f32");
    float *d_cb; CK(cudaMalloc(&d_cb, cb.size() * 4));
    CK(cudaMemcpy(d_cb, cb.data(), cb.size() * 4, cudaMemcpyHostToDevice));

    // extract_expert.py writes codebooks kind-major: [kind][stage][entry][dim]
    const int cb_per_kind = stages * ENTRIES * VEC_DIM;
    Kind kinds[3];
    kinds[0] = {"gate", 0, 0, 0}; kinds[1] = {"up", 0, 0, 1}; kinds[2] = {"down", 0, 0, 2};
    {   // shapes come from meta.json's per-kind blocks, read in emission order
        size_t pos = 0;
        for (int k = 0; k < 3; k++) {
            pos = meta.find(std::string("\"") + kinds[k].name + "\"", pos);
            if (pos == std::string::npos) { fprintf(stderr, "meta: no %s\n", kinds[k].name); return 1; }
            std::string sub = meta.substr(pos);
            kinds[k].M = (int)json_int(sub, "M");
            kinds[k].N = (int)json_int(sub, "N");
            pos += 4;
        }
    }

    double t_decode_tot = 0, t_lutb_tot = 0, t_luta_tot = 0;
    double ms_build[3] = {0, 0, 0}, ms_apply[3] = {0, 0, 0};
    printf("%-6s %-11s %10s %10s %10s %12s %10s\n",
           "kind", "shape", "decode ms", "build ms", "apply ms", "decode rel", "lut rel");
    printf("%-6s %-11s %10s %10s %10s %12s %10s\n",
           "----", "-----", "---------", "--------", "--------", "----------", "-------");

    for (int k = 0; k < 3; k++) {
        const int M = kinds[k].M, N = kinds[k].N, nvr = N / VEC_DIM;
        std::vector<unsigned char> idx =
            slurp<unsigned char>(dir + "/idx_" + kinds[k].name + ".u8");
        std::vector<unsigned short> sc16 =
            slurp<unsigned short>(dir + "/scale_" + kinds[k].name + ".f16");
        std::vector<float> x = slurp<float>(dir + "/x_" + kinds[k].name + ".f32");
        std::vector<float> ref = slurp<float>(dir + "/ref_" + kinds[k].name + ".f32");
        if ((int)x.size() != N || (int)ref.size() != M || (int)sc16.size() != M) {
            fprintf(stderr, "%s: size mismatch (x %zu N %d, ref %zu M %d)\n",
                    kinds[k].name, x.size(), N, ref.size(), M);
            return 1;
        }
        std::vector<float> sc(M);
        for (int i = 0; i < M; i++) sc[i] = f16_to_f32(sc16[i]);

        unsigned char *d_idx; float *d_x, *d_sc, *d_y, *d_lut;
        CK(cudaMalloc(&d_idx, idx.size()));
        CK(cudaMalloc(&d_x, N * 4)); CK(cudaMalloc(&d_sc, M * 4));
        CK(cudaMalloc(&d_y, M * 4));
        CK(cudaMalloc(&d_lut, (size_t)nvr * stages * ENTRIES * 4));
        CK(cudaMemcpy(d_idx, idx.data(), idx.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x, x.data(), N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sc, sc.data(), M * 4, cudaMemcpyHostToDevice));
        const float *kcb = d_cb + (size_t)kinds[k].cb_kind * cb_per_kind;

        const int thr = 256, warps = thr / 32;
        const int blocks = (M + warps - 1) / warps;
        size_t shmem = (size_t)(stages * ENTRIES * VEC_DIM + N) * 4;
        if (shmem > p.sharedMemPerBlockOptin) {
            fprintf(stderr, "%s: needs %zu B shared, device allows %zu\n",
                    kinds[k].name, shmem, p.sharedMemPerBlockOptin);
            return 1;
        }
        CK(cudaFuncSetAttribute(decode_matvec,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem));

        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        std::vector<float> got(M);

        // --- decode-matvec
        decode_matvec<<<blocks, thr, shmem>>>(d_idx, kcb, d_x, d_sc, d_y, M, N, stages);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(got.data(), d_y, M * 4, cudaMemcpyDeviceToHost));
        float rel_dec = relL2(ref, got);
        CK(cudaEventRecord(a));
        for (int i = 0; i < iters; i++)
            decode_matvec<<<blocks, thr, shmem>>>(d_idx, kcb, d_x, d_sc, d_y, M, N, stages);
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms_dec; CK(cudaEventElapsedTime(&ms_dec, a, b)); ms_dec /= iters;

        // --- lut build and apply, timed SEPARATELY. src/model.c builds the gate and
        // up tables once per layer per token (the `lut_ready` flag) and amortizes them
        // over all K routed experts, while `down` rebuilds per expert because its input
        // differs. Timing build+apply together per kind would charge every expert for a
        // table it did not build, which understates the engine's algorithm.
        const int lut_n = nvr * stages * ENTRIES;
        lut_build<<<(lut_n + 255) / 256, 256>>>(kcb, d_x, d_lut, nvr, stages);
        lut_apply<<<blocks, thr>>>(d_idx, d_lut, d_sc, d_y, M, N, stages);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(got.data(), d_y, M * 4, cudaMemcpyDeviceToHost));
        float rel_lut = relL2(ref, got);

        CK(cudaEventRecord(a));
        for (int i = 0; i < iters; i++)
            lut_build<<<(lut_n + 255) / 256, 256>>>(kcb, d_x, d_lut, nvr, stages);
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms_bld; CK(cudaEventElapsedTime(&ms_bld, a, b)); ms_bld /= iters;

        CK(cudaEventRecord(a));
        for (int i = 0; i < iters; i++)
            lut_apply<<<blocks, thr>>>(d_idx, d_lut, d_sc, d_y, M, N, stages);
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms_app; CK(cudaEventElapsedTime(&ms_app, a, b)); ms_app /= iters;

        char shape[32]; snprintf(shape, sizeof shape, "%dx%d", M, N);
        printf("%-6s %-11s %10.4f %10.4f %10.4f %12.2e %10.2e\n",
               kinds[k].name, shape, ms_dec, ms_bld, ms_app, rel_dec, rel_lut);

        ms_build[k] = ms_bld; ms_apply[k] = ms_app;
        t_decode_tot += ms_dec; t_lutb_tot += ms_bld; t_luta_tot += ms_app;
        CK(cudaFree(d_idx)); CK(cudaFree(d_x)); CK(cudaFree(d_sc));
        CK(cudaFree(d_y)); CK(cudaFree(d_lut));
        CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    }

    // A token routes top-K over the MoE layers. Per layer the engine builds the gate
    // and up tables once and reuses them for all K experts; `down` rebuilds each time.
    const int K = 8, LAYERS = 26;
    const double lut_token =
        LAYERS * ((ms_build[0] + ms_build[1])                      // gate+up, once
                  + K * (ms_apply[0] + ms_apply[1]                 // gate+up applies
                         + ms_build[2] + ms_apply[2]));            // down, per expert
    const double dec_token = LAYERS * K * t_decode_tot;
    printf("\nper routed expert (gate+up+down): decode %.4f ms, apply %.4f ms, "
           "build %.4f ms\n", t_decode_tot, t_luta_tot, t_lutb_tot);
    printf("projected per token — %d layers x top-%d, kernels only:\n", LAYERS, K);
    printf("  decode-matvec : %8.2f ms   (every expert reconstructs)\n", dec_token);
    printf("  lut, engine amortization : %8.2f ms   (gate/up tables built once per layer)\n",
           lut_token);
    printf("\nA projection, not a measurement: it assumes every routed expert costs the\n"
           "same as this one and ignores routing, the residual stream and lm_head. The\n"
           "engine has no CUDA backend, so no end-to-end tok/s is claimed.\n");
    CK(cudaFree(d_cb));
    return 0;
}
