// 1660BOLT+: INT8 matrix multiply for SM 7.5 cards without tensor cores (GTX 16-series).
// out[m][n] = dot(x[m], w[n]) * xs[m] * ws[n], with the dot product exact in int32.
//
// Each thread keeps a 16x8 tile of outputs in registers, so a word of w read from shared memory feeds sixteen
// dp4a instructions and a word of x eight. 128 threads leave room for a second block per SM, which computes
// while the first one waits for memory. Measured on a GTX 1660 Ti: up to 83% of the card's INT8 peak.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define MR 16
#define NR 8
#define KQ 8  // uint4 words of K staged per round
#define TX 8
#define TY 16
#define ROWS (TX * MR)
#define COLS (TY * NR)
#define LX (ROWS * KQ / (TX * TY))
#define LW (COLS * KQ / (TX * TY))

// shared memory has 8 banks of 16 bytes: shifting each word by its position keeps both a warp's stores
// (8 words of 4 rows) and its reads (1 word of 16 rows) spread over all of them
#define SKEW(t, q) (((t) & ~7) | (((t) + (q)) & 7))

struct __align__(8) half4 { half x, y, z, w; };
static __device__ __forceinline__ half4 make_half4(half x, half y, half z, half w) { half4 r = {x, y, z, w}; return r; }

// what a block does with its finished tile
#define PLAIN 0     // out = y
#define RESIDUAL 1  // out += y * gate
#define SITU 2      // y is [hidden | gate], out = 4 tanh(gate / 4) sigmoid(gate) * 25 tanh(hidden / 25), half as wide, fp16

template <int MODE>
__global__ __launch_bounds__(TX * TY, 2) void bolt_gemm(
    const uint4* __restrict__ x, const uint4* __restrict__ w, const float* __restrict__ xs, const float* __restrict__ ws,
    const float* __restrict__ gate, float* __restrict__ out, int m, int n, int kq, int ws_step) {
  // the thread index comes last so a warp's reads spread over the shared memory banks
  __shared__ uint4 sx[KQ][MR][TX];
  __shared__ uint4 sw[KQ][NR][TY];
  const int tid = threadIdx.x, tx = tid % TX, ty = tid / TX;
  const int m0 = blockIdx.y * ROWS, n0 = blockIdx.x * (MODE == SITU ? COLS / 2 : COLS);
  int acc[MR][NR];
#pragma unroll
  for (int i = 0; i < MR; i++)
#pragma unroll
    for (int j = 0; j < NR; j++) acc[i][j] = 0;

#pragma unroll 1
  for (int k0 = 0; k0 < kq; k0 += KQ) {
    uint4 xw[LX], ww[LW];
    // all fetches go out together, so the wait for memory is paid once per round
#pragma unroll
    for (int p = 0; p < LX; p++) {
      int e = p * TX * TY + tid, r = m0 + e / KQ;
      xw[p] = x[(size_t)(r < m ? r : m - 1) * kq + k0 + e % KQ];
    }
#pragma unroll
    for (int p = 0; p < LW; p++) {
      int e = p * TX * TY + tid, l = e / KQ, r = n0 + l;
      // four hidden columns and their four gates share a thread
      if (MODE == SITU) r = n0 + l / 8 * 4 + l % 4 + (l & 4 ? n / 2 : 0);
      ww[p] = w[(size_t)(r < n ? r : n - 1) * kq + k0 + e % KQ];
    }
#pragma unroll
    for (int p = 0; p < LX; p++) {
      int e = p * TX * TY + tid;
      sx[e % KQ][e / KQ % MR][SKEW(e / KQ / MR, e % KQ)] = xw[p];
    }
#pragma unroll
    for (int p = 0; p < LW; p++) {
      int e = p * TX * TY + tid;
      sw[e % KQ][e / KQ % NR][SKEW(e / KQ / NR, e % KQ)] = ww[p];
    }
    __syncthreads();
#pragma unroll 1
    for (int q = 0; q < KQ; q++) {
      uint4 b[NR];
#pragma unroll
      for (int j = 0; j < NR; j++) b[j] = sw[q][j][SKEW(ty, q)];
#pragma unroll
      for (int i = 0; i < MR; i++) {
        uint4 a = sx[q][i][SKEW(tx, q)];
#pragma unroll
        for (int j = 0; j < NR; j++) acc[i][j] = __dp4a((int)a.x, (int)b[j].x, acc[i][j]);
#pragma unroll
        for (int j = 0; j < NR; j++) acc[i][j] = __dp4a((int)a.y, (int)b[j].y, acc[i][j]);
#pragma unroll
        for (int j = 0; j < NR; j++) acc[i][j] = __dp4a((int)a.z, (int)b[j].z, acc[i][j]);
#pragma unroll
        for (int j = 0; j < NR; j++) acc[i][j] = __dp4a((int)a.w, (int)b[j].w, acc[i][j]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < MR; i++) {
    int r = m0 + tx * MR + i;
    if (r >= m) break;
    float s = xs[r];
    if (MODE == SITU) {
      float o[4];
      int c = n0 + ty * 4;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float hidden = (float)acc[i][j] * s * ws[(c + j) * ws_step], g = (float)acc[i][j + 4] * s * ws[(c + j + n / 2) * ws_step];
        o[j] = 25.f * tanhf(hidden * 0.04f) * (4.f * tanhf(g * 0.25f) / (1.f + expf(-g)));
      }
      // at most 100 in size and rounded to INT8 next, so half precision is plenty
      ((half4*)out)[((size_t)r * (n / 2) + c) / 4] = make_half4(__float2half(o[0]), __float2half(o[1]), __float2half(o[2]), __float2half(o[3]));
      continue;
    }
#pragma unroll
    for (int j = 0; j < NR; j++) {
      int c = n0 + ty * NR + j;
      if (c >= n) break;
      // same multiplication order as comfy-kitchen, so results match it bit for bit
      float y = (float)acc[i][j] * s * ws[c * ws_step];
      if (MODE == RESIDUAL) out[(size_t)r * n + c] += y * gate[c];
      else out[(size_t)r * n + c] = y;
    }
  }
}

template <int MODE>
static int launch(const void* x, const void* w, const void* xs, const void* ws, const void* gate, void* out, int m, int n, int k, int ws_count, void* stream) {
  dim3 grid((n + COLS - 1) / COLS, (m + ROWS - 1) / ROWS);
  bolt_gemm<MODE><<<grid, TX * TY, 0, (cudaStream_t)stream>>>((const uint4*)x, (const uint4*)w, (const float*)xs, (const float*)ws, (const float*)gate, (float*)out, m, n, k / 16, ws_count > 1);
  return cudaGetLastError();
}

// x [m, k] and w [n, k] int8, 16-byte aligned, k a multiple of 128; xs [m], ws [n] or [1], out [m, n] float32
extern "C" int bolt_int8_gemm(const void* x, const void* w, const void* xs, const void* ws, void* out, int m, int n, int k, int ws_count, void* stream) {
  return launch<PLAIN>(x, w, xs, ws, 0, out, m, n, k, ws_count, stream);
}

// out [m, n] += y * gate [n]
extern "C" int bolt_int8_residual(const void* x, const void* w, const void* xs, const void* ws, const void* gate, void* out, int m, int n, int k, int ws_count, void* stream) {
  return launch<RESIDUAL>(x, w, xs, ws, gate, out, m, n, k, ws_count, stream);
}

// out [m, n / 2] fp16, n a multiple of 128
extern "C" int bolt_int8_situ(const void* x, const void* w, const void* xs, const void* ws, void* out, int m, int n, int k, int ws_count, void* stream) {
  return launch<SITU>(x, w, xs, ws, 0, out, m, n, k, ws_count, stream);
}
