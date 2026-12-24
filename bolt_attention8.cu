// 1660BOLT+: softmax attention for SM 7.5 cards without tensor cores, with INT8 dot products on both sides.
//
// Every block computes 128 output rows of one head and walks over all keys 128 at a time: q . k, then the
// probabilities of these keys as bytes relative to the largest one in the row, then probabilities . v. Only the
// running sums are fp32. Compile with -ftz=true, which saves the denormal handling around every exponential.
#include <cuda_runtime.h>

#define ROWS 128  // output rows of a block
#define DIM 128   // head dimension
#define KEYS 128  // keys handled per round
#define TX 16     // threads along the rows, each owns 8 of them
#define TY 16     // threads along the keys (8 each) and along the head dimension (8 each)

// shared memory has 8 banks of 16 bytes: shifting each word by its position keeps both a warp's stores
// (8 words of 4 rows) and its reads (1 word of 16 rows) spread over all of them
#define SKEW(t, q) (((t) & ~7) | (((t) + (q)) & 7))

#define MAGIC 12582912.f
static __device__ __forceinline__ float small_int2float(int v) { return __int_as_float(0x4B400000 + v) - MAGIC; }
static __device__ __forceinline__ unsigned int byte_of(float p) { return __float_as_uint(p + MAGIC) & 255; }
// q . k is signed times signed, probabilities . v unsigned times signed
static __device__ __forceinline__ int dp(int x, unsigned int y, int z) { return __dp4a(x, (int)y, z); }
static __device__ __forceinline__ int dp(unsigned int x, unsigned int y, int z) {
  int r;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"((int)y), "r"(z));
  return r;
}
#define DP(x, y) dp((T)a.x, b[j].y, acc[i][j])

// Hadamard transform of a row spread over a warp, 4 elements per lane. It spreads outliers over the whole row, which
// makes the INT8 rounding error smaller, and cancels out: rotated q . rotated k = 128 * q . k
static __device__ __forceinline__ float4 rotate(float4 v, int lane) {
  float a = v.x + v.y, b = v.x - v.y, c = v.z + v.w, d = v.z - v.w;
  float o[4] = {a + c, b + d, a - c, b - d};
#pragma unroll
  for (int i = 16; i; i >>= 1)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float t = __shfl_xor_sync(~0u, o[j], i);
      o[j] = lane & i ? t - o[j] : t + o[j];
    }
  return make_float4(o[0], o[1], o[2], o[3]);
}

// v [n, heads, DIM] fp32, tokens stride floats apart -> out [heads, DIM, np] int8 and one scale per token and head
__global__ __launch_bounds__(256) void bolt_values(const float4* __restrict__ v, uint4* __restrict__ out, float* __restrict__ scale, int heads, int n, int np, int stride) {
  __shared__ unsigned int t[64][32];  // [token][4 dims]
  const int tid = threadIdx.x, lane = tid % 32, n0 = blockIdx.x * 64, head = blockIdx.y;
#pragma unroll 1
  for (int e = tid / 32; e < 64; e += 8) {
    int r = n0 + e;
    float4 x = {0, 0, 0, 0};
    if (r < n) x = v[(size_t)r * (stride / 4) + head * 32 + lane];
    x = rotate(x, lane);
    float top = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
#pragma unroll
    for (int i = 16; i; i >>= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, i));
    top = fmaxf(top, 1e-20f);
    float f = 127.f / top;
    t[e][lane] = byte_of(x.x * f) | byte_of(x.y * f) << 8 | byte_of(x.z * f) << 16 | byte_of(x.w * f) << 24;
    if (lane == 0 && r < n) scale[(size_t)head * n + r] = top * (1.f / 127.f);
  }
  __syncthreads();
  const unsigned char* b = (const unsigned char*)t;
#pragma unroll
  for (int e = tid; e < DIM * 4; e += 256) {
    int d = e % DIM, w = e / DIM;
    unsigned int o[4];
#pragma unroll
    for (int i = 0; i < 4; i++) o[i] = b[(w * 16 + i * 4) * DIM + d] | b[(w * 16 + i * 4 + 1) * DIM + d] << 8 | b[(w * 16 + i * 4 + 2) * DIM + d] << 16 | (unsigned int)b[(w * 16 + i * 4 + 3) * DIM + d] << 24;
    out[((size_t)head * DIM + d) * (np / 16) + n0 / 16 + w] = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

// one 8x8 tile of an INT8 matrix product over the 128 bytes staged in shared memory, T is the sign of the left side
template <typename T>
static __device__ __forceinline__ void tile(int (&acc)[8][8], const uint4 (*left)[8][TX], const uint4 (*right)[8][TY], int tx, int ty) {
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j] = 0;
#pragma unroll 1
  for (int d = 0; d < 8; d++) {
    uint4 b[8];
#pragma unroll
    for (int j = 0; j < 8; j++) b[j] = right[d][j][SKEW(ty, d)];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      uint4 a = left[d][i][SKEW(tx, d)];
#pragma unroll
      for (int j = 0; j < 8; j++) acc[i][j] = DP(x, x);
#pragma unroll
      for (int j = 0; j < 8; j++) acc[i][j] = DP(y, y);
#pragma unroll
      for (int j = 0; j < 8; j++) acc[i][j] = DP(z, z);
#pragma unroll
      for (int j = 0; j < 8; j++) acc[i][j] = DP(w, w);
    }
  }
}

// q [heads, m, DIM], k [heads, n, DIM], v [heads, DIM, np] int8 with one scale per token -> out [m, heads, DIM] fp32
__global__ __launch_bounds__(TX * TY) void bolt_attend8(
    const uint4* __restrict__ q, const uint4* __restrict__ k, const uint4* __restrict__ v, const float* __restrict__ qs, const float* __restrict__ ks,
    const float* __restrict__ vs, float* __restrict__ out, int heads, int m, int n, int np, float scale) {
  __shared__ uint4 sq[8][8][TX];  // [16 bytes of DIM][row][tx]
  __shared__ uint4 sp[8][8][TX];  // [16 keys][row][tx]
  __shared__ uint4 sv[8][8][TY];  // k [16 bytes of DIM][key][ty], then v [16 keys][dim][ty]
  const int tid = threadIdx.x, ty = tid % TY, tx = tid / TY, head = blockIdx.y, m0 = blockIdx.x * ROWS;
  q += (size_t)head * m * 8;
  k += (size_t)head * n * 8;
  v += (size_t)head * DIM * (np / 16);
  qs += (size_t)head * m;
  ks += (size_t)head * n;
  vs += (size_t)head * n;

#pragma unroll
  for (int e = tid; e < ROWS * 8; e += TX * TY) {
    int r = m0 + e / 8;
    sq[e % 8][e / 8 % 8][SKEW(e / 64, e % 8)] = q[(size_t)(r < m ? r : m - 1) * 8 + e % 8];
  }
  float rowscale[8], top[8], sum[8], acc[8][8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    int r = m0 + tx * 8 + i;
    rowscale[i] = qs[r < m ? r : m - 1] * scale * 1.4426950408889634f;  // log2(e)
    top[i] = -1e30f;
    sum[i] = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j] = 0;
  }

#pragma unroll 1
  for (int n0 = 0; n0 < np; n0 += KEYS) {
    uint4 w[4];
#pragma unroll
    for (int p = 0; p < 4; p++) {
      int e = p * TX * TY + tid, c = n0 + e / 8;
      w[p] = k[(size_t)(c < n ? c : n - 1) * 8 + e % 8];
    }
#pragma unroll
    for (int p = 0; p < 4; p++) {
      int e = p * TX * TY + tid;
      sv[e % 8][e / 8 % 8][SKEW(e / 64, e % 8)] = w[p];
    }
    __syncthreads();
    int dot[8][8];
    tile<int>(dot, sq, sv, tx, ty);

    // p * vs instead of p: the scale of a value goes into its probability, so v itself stays INT8
    float kscale[8], vlog[8], vinv[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int c = n0 + ty * 8 + j;
      float s = c < n ? vs[c] : 1.f;
      kscale[j] = c < n ? ks[c] : 0.f;
      vlog[j] = c < n ? log2f(s) : -1e30f;
      vinv[j] = c < n ? 1.f / s : 0.f;
    }
    float weight[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float s[8], t = -1e30f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        s[j] = small_int2float(dot[i][j]) * kscale[j] * rowscale[i] + vlog[j];
        t = fmaxf(t, s[j]);
      }
      // the 16 threads that share these rows are one half of a warp
#pragma unroll
      for (int x = 8; x; x >>= 1) t = fmaxf(t, __shfl_xor_sync(~0u, t, x));
      unsigned int bytes[2] = {0, 0};
      float part = 0, carry = 0;  // the rounding error of a probability moves on to the next one
#pragma unroll
      for (int j = 0; j < 8; j++) {
        float p = exp2f(s[j] - t);
        part += p * vinv[j];
        carry = fmaf(p, 254.f, carry);
        float whole = carry + MAGIC;
        bytes[j / 4] |= (__float_as_uint(whole) & 255) << (j % 4 * 8);
        carry -= whole - MAGIC;
      }
      ((uint2*)&sp[ty / 2][i][SKEW(tx, ty / 2)])[ty % 2] = make_uint2(bytes[0], bytes[1]);
      if (t > top[i]) {
        float f = exp2f(top[i] - t);
        sum[i] *= f;
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] *= f;
        top[i] = t;
      }
      weight[i] = exp2f(t - top[i]);
      sum[i] += part * weight[i];
      weight[i] *= 1.f / 254.f;
    }
#pragma unroll
    for (int p = 0; p < 4; p++) {
      int e = p * TX * TY + tid;
      w[p] = v[(size_t)(e / 8) * (np / 16) + n0 / 16 + e % 8];
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 4; p++) {
      int e = p * TX * TY + tid;
      sv[e % 8][e / 8 % 8][SKEW(e / 64, e % 8)] = w[p];
    }
    __syncthreads();
    tile<unsigned int>(dot, sp, sv, tx, ty);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
      for (int j = 0; j < 8; j++) acc[i][j] += small_int2float(dot[i][j]) * weight[i];
  }

#pragma unroll
  for (int i = 0; i < 8; i++) {
    float total = sum[i];
#pragma unroll
    for (int x = 8; x; x >>= 1) total += __shfl_xor_sync(~0u, total, x);
    int r = m0 + tx * 8 + i;
    float f = 1.f / (total * 128.f), *o = acc[i];
    // undo the rotation of v
#pragma unroll
    for (int x = 1; x < 8; x <<= 1)
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (!(j & x)) {
          float a = o[j], b = o[j + x];
          o[j] = a + b;
          o[j + x] = a - b;
        }
#pragma unroll
    for (int x = 8; x; x >>= 1)
#pragma unroll
      for (int j = 0; j < 8; j++) {
        float t = __shfl_xor_sync(~0u, o[j], x);
        o[j] = ty & x ? t - o[j] : t + o[j];
      }
    if (r < m) {
      *(float4*)&out[((size_t)r * heads + head) * DIM + ty * 8] = make_float4(acc[i][0] * f, acc[i][1] * f, acc[i][2] * f, acc[i][3] * f);
      *(float4*)&out[((size_t)r * heads + head) * DIM + ty * 8 + 4] = make_float4(acc[i][4] * f, acc[i][5] * f, acc[i][6] * f, acc[i][7] * f);
    }
  }
}

// rounds a rotated row spread over a warp
static __device__ __forceinline__ void store_row(float4 v, int* q, float* scale, int lane) {
  float top = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int i = 16; i; i >>= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, i));
  float s = fmaxf(top, 1e-30f) / 127.f, f = 1.f / s;
  int a = __float2int_rn(v.x * f), b = __float2int_rn(v.y * f), c = __float2int_rn(v.z * f), d = __float2int_rn(v.w * f);
  *q = (a & 255) | (b & 255) << 8 | (c & 255) << 16 | d << 24;
  if (lane == 0) *scale = s * 0.08838834764831845f;  // 1 / sqrt(128)
}

// x [m, heads, DIM] fp32 -> q [heads, m, DIM] int8 with one scale per row
__global__ void bolt_quantize8(const float4* __restrict__ x, int* __restrict__ q, float* __restrict__ scale, int m, int heads) {
  const int lane = threadIdx.x % 32, r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (r >= m * heads) return;
  float4 v = x[((size_t)(r % m) * heads + r / m) * 32 + lane];
  store_row(rotate(v, lane), &q[(size_t)r * 32 + lane], &scale[r], lane);
}

// RMS norm over DIM and split-half RoPE, then as bolt_quantize8. x [m, heads, DIM] fp32, its tokens stride floats apart; pe [m, DIM / 2, 2, 2]; weight [DIM]
__global__ void bolt_rope_quantize8(const float4* __restrict__ x, const float4* __restrict__ pe, const float4* __restrict__ weight, int* __restrict__ q, float* __restrict__ scale,
                                    int m, int heads, int stride, float eps) {
  const int lane = threadIdx.x % 32, r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (r >= m * heads) return;
  // the heads of a token run next to each other, they share its part of pe
  const int token = r / heads, head = r % heads, row = head * m + token;
  float4 v = x[(size_t)token * (stride / 4) + head * 32 + lane], w = weight[lane];
  float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
  for (int i = 16; i; i >>= 1) sq += __shfl_xor_sync(~0u, sq, i);
  float n = rsqrtf(sq * (1.f / DIM) + eps);
  float a[4] = {v.x * n * w.x, v.y * n * w.y, v.z * n * w.z, v.w * n * w.w}, o[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float b = __shfl_xor_sync(~0u, a[j], 16);
    float4 rot = pe[(size_t)token * (DIM / 2) + lane % 16 * 4 + j];
    o[j] = lane < 16 ? rot.x * a[j] + rot.y * b : rot.w * a[j] + rot.z * b;
  }
  store_row(rotate(make_float4(o[0], o[1], o[2], o[3]), lane), &q[(size_t)row * 32 + lane], &scale[row], lane);
}

// q, k, v [tokens, heads, DIM] fp32 and out alike, v with its tokens v_stride floats apart; np is n rounded up to KEYS; the rest is
// scratch: qi, ki, vi [heads, m, n or np, DIM] int8 and qs, ks, vs fp32, one per token and head
extern "C" int bolt_attention8(const void* q, const void* k, const void* v, void* qi, void* qs, void* ki, void* ks, void* vi, void* vs, void* out,
                               int heads, int m, int n, int np, int v_stride, float scale, void* stream) {
  cudaStream_t st = (cudaStream_t)stream;
  bolt_quantize8<<<(m * heads + 7) / 8, 256, 0, st>>>((const float4*)q, (int*)qi, (float*)qs, m, heads);
  bolt_quantize8<<<(n * heads + 7) / 8, 256, 0, st>>>((const float4*)k, (int*)ki, (float*)ks, n, heads);
  bolt_values<<<dim3(np / 64, heads), 256, 0, st>>>((const float4*)v, (uint4*)vi, (float*)vs, heads, n, np, v_stride);
  bolt_attend8<<<dim3((m + ROWS - 1) / ROWS, heads), TX * TY, 0, st>>>((const uint4*)qi, (const uint4*)ki, (const uint4*)vi, (const float*)qs, (const float*)ks, (const float*)vs, (float*)out, heads, m, n, np, scale);
  return cudaGetLastError();
}

// the same from the output of the qkv layer [tokens, 3, heads, DIM], including the norm and RoPE of q and k
extern "C" int bolt_attention8_qkv(const void* qkv, const void* pe, const void* q_weight, const void* k_weight, void* qi, void* qs, void* ki, void* ks, void* vi, void* vs, void* out,
                                   int heads, int m, int np, float scale, float eps, void* stream) {
  cudaStream_t st = (cudaStream_t)stream;
  const float4* x = (const float4*)qkv;
  const int width = heads * DIM / 4, stride = 3 * heads * DIM;
  bolt_rope_quantize8<<<(m * heads + 7) / 8, 256, 0, st>>>(x, (const float4*)pe, (const float4*)q_weight, (int*)qi, (float*)qs, m, heads, stride, eps);
  bolt_rope_quantize8<<<(m * heads + 7) / 8, 256, 0, st>>>(x + width, (const float4*)pe, (const float4*)k_weight, (int*)ki, (float*)ks, m, heads, stride, eps);
  bolt_values<<<dim3(np / 64, heads), 256, 0, st>>>(x + 2 * width, (uint4*)vi, (float*)vs, heads, m, np, stride);
  bolt_attend8<<<dim3((m + ROWS - 1) / ROWS, heads), TX * TY, 0, st>>>((const uint4*)qi, (const uint4*)ki, (const uint4*)vi, (const float*)qs, (const float*)ks, (const float*)vs, (float*)out, heads, m, m, np, scale);
  return cudaGetLastError();
}
