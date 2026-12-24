// 1660BOLT+: softmax attention for SM 7.5 cards without tensor cores (GTX 16-series).
//
// Every block computes 128 output rows of one head and walks over all keys 64 at a time: q.k as exact INT8
// dot products, the exponentials relative to the largest score seen so far in the row, then probabilities
// times v in fp16. The scores never leave the chip. Sums that run over the whole sequence are kept in fp32.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define ROWS 128  // output rows of a block
#define DIM 128   // head dimension
#define KEYS 64   // keys handled per round
#define TX 16     // threads along the rows, each owns 8 of them
#define TY 16     // threads along the keys (4 each) and along the head dimension (8 each)
#define FLUSH 4   // rounds summed in fp16 before moving to fp32

// shared memory has 8 banks of 16 bytes: shifting each word by its position keeps both a warp's stores
// (8 words of 4 rows) and its reads (1 word of 16 rows) spread over all of them
#define SKEW(t, q) (((t) & ~7) | (((t) + (q)) & 7))

static __device__ __forceinline__ half2 h2(unsigned int v) { half2 r; *(unsigned int*)&r = v; return r; }

// Conversions run at a quarter of the speed of adds here, so small ints and probabilities are converted through
// their bit patterns: MAGIC + x keeps x in the low mantissa bits for |x| < 2^22.
#define MAGIC 12582912.f
static __device__ __forceinline__ float small_int2float(int v) { return __int_as_float(0x4B400000 + v) - MAGIC; }
static __device__ __forceinline__ unsigned int pack(half2 v) { return *(unsigned int*)&v; }

// x [m, heads, DIM] fp32 -> q [heads, m, DIM] int8 with one scale per row
__global__ void bolt_quantize(const float4* __restrict__ x, int* __restrict__ q, float* __restrict__ scale, int m, int heads) {
  const int lane = threadIdx.x % 32, r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (r >= m * heads) return;
  float4 v = x[((size_t)(r % m) * heads + r / m) * 32 + lane];
  float top = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int i = 16; i; i >>= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, i));
  float s = fmaxf(top, 1e-30f) / 127.f, f = 1.f / s;
  int a = __float2int_rn(v.x * f), b = __float2int_rn(v.y * f), c = __float2int_rn(v.z * f), d = __float2int_rn(v.w * f);
  q[(size_t)r * 32 + lane] = (a & 255) | (b & 255) << 8 | (c & 255) << 16 | d << 24;
  if (lane == 0) scale[r] = s;
}

// v [n, heads, DIM] fp32, its tokens stride floats apart -> [heads, DIM, np] fp16 times *vmul; np is n rounded up to KEYS, columns past n are zero
__global__ __launch_bounds__(256) void bolt_transpose(const float4* __restrict__ v, const float* __restrict__ vmul, uint4* __restrict__ out, int heads, int n, int np, int stride) {
  __shared__ half t[DIM][64];
  const int tid = threadIdx.x, n0 = blockIdx.x * 64, head = blockIdx.y;
  const float f = *vmul;
#pragma unroll
  for (int e = tid; e < 64 * 32; e += 256) {
    int r = n0 + e / 32, c = e % 32;
    float4 w = {0, 0, 0, 0};
    if (r < n) w = v[(size_t)r * (stride / 4) + head * 32 + c];
    t[c * 4][e / 32] = __float2half(w.x * f);
    t[c * 4 + 1][e / 32] = __float2half(w.y * f);
    t[c * 4 + 2][e / 32] = __float2half(w.z * f);
    t[c * 4 + 3][e / 32] = __float2half(w.w * f);
  }
  __syncthreads();
#pragma unroll
  for (int e = tid; e < DIM * 8; e += 256) out[((size_t)head * DIM + e / 8) * (np / 8) + n0 / 8 + e % 8] = *(uint4*)&t[e / 8][e % 8 * 8];
}

// q [heads, m, DIM], k [heads, n, DIM] int8 with row scales qs, ks; v [heads, DIM, np] fp16 -> out [m, heads, DIM] fp32
__global__ __launch_bounds__(TX * TY) void bolt_attend(
    const uint4* __restrict__ q, const uint4* __restrict__ k, const float* __restrict__ qs, const float* __restrict__ ks,
    const uint4* __restrict__ v, const float* __restrict__ vmul, float* __restrict__ out, int heads, int m, int n, int np, float scale) {
  // the thread index comes last so a warp's reads spread over the shared memory banks
  __shared__ uint4 sq[8][8][TX];  // [16 bytes of DIM][row][tx]
  __shared__ uint4 sp[8][8][TX];  // [8 keys][row][tx]
  __shared__ uint4 sv[8][8][TY];  // [8 keys][dim][ty], holds k [16 bytes of DIM][key][ty] during the first half of a round
  const int tid = threadIdx.x, ty = tid % TY, tx = tid / TY, head = blockIdx.y, m0 = blockIdx.x * ROWS;
  q += (size_t)head * m * 8;
  k += (size_t)head * n * 8;
  qs += (size_t)head * m;
  ks += (size_t)head * n;
  v += (size_t)head * DIM * (np / 8);

#pragma unroll
  for (int e = tid; e < ROWS * 8; e += TX * TY) {
    int r = m0 + e / 8;
    sq[e % 8][e / 8 % 8][SKEW(e / 64, e % 8)] = q[(size_t)(r < m ? r : m - 1) * 8 + e % 8];
  }
  float rowscale[8], top[8], sum[8], acc[8][8];
  half2 part[8][8];  // emptied into acc every FLUSH rounds
#pragma unroll
  for (int i = 0; i < 8; i++) {
    int r = m0 + tx * 8 + i;
    rowscale[i] = qs[r < m ? r : m - 1] * scale * 1.4426950408889634f;  // log2(e)
    top[i] = -1e30f;
    sum[i] = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      acc[i][j] = 0;
      part[i][j] = h2(0);
    }
  }

  uint4 kw[2];
#pragma unroll
  for (int p = 0; p < 2; p++) {
    int e = p * TX * TY + tid;
    kw[p] = k[(size_t)(e / 8 < n ? e / 8 : n - 1) * 8 + e % 8];
  }

#pragma unroll 1
  for (int n0 = 0; n0 < np; n0 += KEYS) {
    uint4 vw[4];
#pragma unroll
    for (int p = 0; p < 4; p++) {
      int e = p * TX * TY + tid;
      vw[p] = v[(size_t)(e / 8) * (np / 8) + n0 / 8 + e % 8];
    }
#pragma unroll
    for (int p = 0; p < 2; p++) {
      int e = p * TX * TY + tid;
      sv[e % 8][e / 8 % 4][SKEW(e / 32, e % 8)] = kw[p];
    }
    // the next round's keys arrive while this one is computed
#pragma unroll
    for (int p = 0; p < 2; p++) {
      int e = p * TX * TY + tid, c = n0 + KEYS + e / 8;
      kw[p] = k[(size_t)(c < n ? c : n - 1) * 8 + e % 8];
    }
    __syncthreads();

    int dot[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
      for (int j = 0; j < 4; j++) dot[i][j] = 0;
#pragma unroll 1
    for (int d = 0; d < 8; d++) {
      uint4 b[4];
#pragma unroll
      for (int j = 0; j < 4; j++) b[j] = sv[d][j][SKEW(ty, d)];
#pragma unroll
      for (int i = 0; i < 8; i++) {
        uint4 a = sq[d][i][SKEW(tx, d)];
#pragma unroll
        for (int j = 0; j < 4; j++) dot[i][j] = __dp4a((int)a.x, (int)b[j].x, dot[i][j]);
#pragma unroll
        for (int j = 0; j < 4; j++) dot[i][j] = __dp4a((int)a.y, (int)b[j].y, dot[i][j]);
#pragma unroll
        for (int j = 0; j < 4; j++) dot[i][j] = __dp4a((int)a.z, (int)b[j].z, dot[i][j]);
#pragma unroll
        for (int j = 0; j < 4; j++) dot[i][j] = __dp4a((int)a.w, (int)b[j].w, dot[i][j]);
      }
    }
    __syncthreads();

    float keyscale[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int c = n0 + ty * 4 + j;
      keyscale[j] = c < n ? ks[c] : -1.f;
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float s[4], t = -1e30f;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        s[j] = keyscale[j] < 0 ? -1e30f : small_int2float(dot[i][j]) * keyscale[j] * rowscale[i];
        t = fmaxf(t, s[j]);
      }
      // the 16 threads that share these rows are one half of a warp
#pragma unroll
      for (int w = 8; w; w >>= 1) t = fmaxf(t, __shfl_xor_sync(~0u, t, w));
      if (t > top[i]) {
        float f = exp2f(top[i] - t);
        half2 hf = __float2half2_rn(f);
        sum[i] *= f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          acc[i][j] *= f;
          part[i][j] = __hmul2(part[i][j], hf);
        }
        top[i] = t;
      }
      float p[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        p[j] = exp2f(s[j] - top[i]);
        sum[i] += p[j];
      }
      ((uint2*)&sp[ty / 2][i][SKEW(tx, ty / 2)])[ty % 2] = make_uint2(pack(__floats2half2_rn(p[0], p[1])), pack(__floats2half2_rn(p[2], p[3])));
    }
#pragma unroll
    for (int p = 0; p < 4; p++) {
      int e = p * TX * TY + tid;
      sv[e % 8][e / 8 % 8][SKEW(e / 64, e % 8)] = vw[p];
    }
    __syncthreads();

#pragma unroll 1
    for (int d = 0; d < 8; d++) {
      uint4 b[8];
#pragma unroll
      for (int j = 0; j < 8; j++) b[j] = sv[d][j][SKEW(ty, d)];
#pragma unroll
      for (int i = 0; i < 8; i++) {
        uint4 a = sp[d][i][SKEW(tx, d)];
#pragma unroll
        for (int j = 0; j < 8; j++) part[i][j] = __hfma2(h2(a.x), h2(b[j].x), part[i][j]);
#pragma unroll
        for (int j = 0; j < 8; j++) part[i][j] = __hfma2(h2(a.y), h2(b[j].y), part[i][j]);
#pragma unroll
        for (int j = 0; j < 8; j++) part[i][j] = __hfma2(h2(a.z), h2(b[j].z), part[i][j]);
#pragma unroll
        for (int j = 0; j < 8; j++) part[i][j] = __hfma2(h2(a.w), h2(b[j].w), part[i][j]);
      }
    }
    if (n0 / KEYS % FLUSH == FLUSH - 1 || n0 + KEYS >= np) {
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) {
          acc[i][j] += __low2float(part[i][j]) + __high2float(part[i][j]);
          part[i][j] = h2(0);
        }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 8; i++) {
    float total = sum[i];
#pragma unroll
    for (int w = 8; w; w >>= 1) total += __shfl_xor_sync(~0u, total, w);
    int r = m0 + tx * 8 + i;
    float f = 1.f / (total * *vmul);
    if (r < m) {
      *(float4*)&out[((size_t)r * heads + head) * DIM + ty * 8] = make_float4(acc[i][0] * f, acc[i][1] * f, acc[i][2] * f, acc[i][3] * f);
      *(float4*)&out[((size_t)r * heads + head) * DIM + ty * 8 + 4] = make_float4(acc[i][4] * f, acc[i][5] * f, acc[i][6] * f, acc[i][7] * f);
    }
  }
}

// RMS norm over DIM, then split-half RoPE: pair i is elements i and i + DIM / 2
// x [m, heads, DIM] fp32, its tokens stride floats apart; pe [m, DIM / 2, 2, 2]; weight [DIM]; out [m, heads, DIM]
__global__ __launch_bounds__(256) void bolt_rope(
    const float4* __restrict__ x, const float4* __restrict__ pe, const float4* __restrict__ weight, float4* __restrict__ out, int m, int heads, int stride, float eps) {
  const int lane = threadIdx.x % 32, r = blockIdx.x * 8 + threadIdx.x / 32;
  if (r >= m * heads) return;
  const int token = r / heads, head = r % heads;
  float4 v = x[(size_t)token * (stride / 4) + head * 32 + lane], w = weight[lane];
  float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
  for (int i = 16; i; i >>= 1) sq += __shfl_xor_sync(~0u, sq, i);
  float f = rsqrtf(sq * (1.f / DIM) + eps);
  float a[4] = {v.x * f * w.x, v.y * f * w.y, v.z * f * w.z, v.w * f * w.w}, o[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float b = __shfl_xor_sync(~0u, a[j], 16);
    float4 rot = pe[(size_t)token * (DIM / 2) + lane % 16 * 4 + j];
    o[j] = lane < 16 ? rot.x * a[j] + rot.y * b : rot.w * a[j] + rot.z * b;
  }
  out[(size_t)r * 32 + lane] = make_float4(o[0], o[1], o[2], o[3]);
}

extern "C" int bolt_rms_rope(const void* x, const void* pe, const void* weight, void* out, int m, int heads, int stride, float eps, void* stream) {
  bolt_rope<<<(m * heads + 7) / 8, 256, 0, (cudaStream_t)stream>>>((const float4*)x, (const float4*)pe, (const float4*)weight, (float4*)out, m, heads, stride, eps);
  return cudaGetLastError();
}

// q, k [tokens, heads, DIM] fp32 and out alike, v too but with its tokens v_stride floats apart; the rest is scratch: qi, ki int8 and qs, ks fp32 of the same
// row counts, vt [heads, DIM, np] fp16 with np = n rounded up to KEYS; vmul brings v into fp16 range
extern "C" int bolt_attention(const void* q, const void* k, const void* v, const void* vmul, void* qi, void* qs, void* ki, void* ks, void* vt, void* out,
                              int heads, int m, int n, int np, int v_stride, float scale, void* stream) {
  cudaStream_t st = (cudaStream_t)stream;
  bolt_quantize<<<(m * heads + 7) / 8, 256, 0, st>>>((const float4*)q, (int*)qi, (float*)qs, m, heads);
  bolt_quantize<<<(n * heads + 7) / 8, 256, 0, st>>>((const float4*)k, (int*)ki, (float*)ks, n, heads);
  bolt_transpose<<<dim3(np / KEYS, heads), 256, 0, st>>>((const float4*)v, (const float*)vmul, (uint4*)vt, heads, n, np, v_stride);
  bolt_attend<<<dim3((m + ROWS - 1) / ROWS, heads), TX * TY, 0, st>>>((const uint4*)qi, (const uint4*)ki, (const float*)qs, (const float*)ks, (const uint4*)vt, (const float*)vmul, (float*)out, heads, m, n, np, scale);
  return cudaGetLastError();
}
