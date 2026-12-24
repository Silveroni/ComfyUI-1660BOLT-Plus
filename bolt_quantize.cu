// 1660BOLT+: one pass over the activations from fp32 to the rotated INT8 rows that the matrix multiply reads.
//
// A block holds one token in registers: optional RMS norm with modulation, the ConvRot rotation of every 256
// elements (four base-4 digits of the regular Hadamard matrix), then rounding with one scale per token.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

struct __align__(8) half4 { half x, y, z, w; };
static __device__ __forceinline__ float4 load(const float4* x) { return *x; }
static __device__ __forceinline__ float4 load(const half4* x) {
  half4 v = *x;
  return make_float4(__half2float(v.x), __half2float(v.y), __half2float(v.z), __half2float(v.w));
}

// y[i] = x[0] + x[1] + x[2] + x[3] - 2 * x[3 - i]
static __device__ __forceinline__ void turn(float& a, float& b, float& c, float& d) {
  float s = a + b + c + d, a2 = s - 2.f * d, b2 = s - 2.f * c, c2 = s - 2.f * b, d2 = s - 2.f * a;
  a = a2; b = b2; c = c2; d = d2;
}

static __device__ __forceinline__ float turn_lanes(float x, int step) {
  float s = x + __shfl_xor_sync(~0u, x, step);
  s += __shfl_xor_sync(~0u, s, 2 * step);
  return s - 2.f * __shfl_xor_sync(~0u, x, 3 * step);
}

template <bool NORM, typename T>
__global__ __launch_bounds__(512) void bolt_rotate_quantize(
    const T* __restrict__ x, const float4* __restrict__ weight, const float4* __restrict__ scale, const float4* __restrict__ shift,
    int* __restrict__ q, float* __restrict__ qs, int k, float eps) {
  __shared__ float sums[16], tops[16];
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, warps = blockDim.x / 32, r = blockIdx.x;
  float v[4][4];
#pragma unroll
  for (int d = 0; d < 4; d++) {
    float4 e = load(&x[(size_t)r * (k / 4) + tid / 16 * 64 + d * 16 + tid % 16]);
    v[d][0] = e.x; v[d][1] = e.y; v[d][2] = e.z; v[d][3] = e.w;
  }
  if (NORM) {
    float sq = 0.f;
#pragma unroll
    for (int d = 0; d < 4; d++)
#pragma unroll
      for (int j = 0; j < 4; j++) sq += v[d][j] * v[d][j];
#pragma unroll
    for (int i = 16; i; i >>= 1) sq += __shfl_xor_sync(~0u, sq, i);
    if (lane == 0) sums[warp] = sq;
    __syncthreads();
    sq = 0.f;
    for (int i = 0; i < warps; i++) sq += sums[i];
    const float f = rsqrtf(sq / k + eps);
#pragma unroll
    for (int d = 0; d < 4; d++) {
      const int i = tid / 16 * 64 + d * 16 + tid % 16;
      float4 w = weight[i], a = scale[i], b = shift[i];
      v[d][0] = v[d][0] * f * (w.x * (1.f + a.x)) + b.x;
      v[d][1] = v[d][1] * f * (w.y * (1.f + a.y)) + b.y;
      v[d][2] = v[d][2] * f * (w.z * (1.f + a.z)) + b.z;
      v[d][3] = v[d][3] * f * (w.w * (1.f + a.w)) + b.w;
    }
  }
#pragma unroll
  for (int d = 0; d < 4; d++) turn(v[d][0], v[d][1], v[d][2], v[d][3]);
#pragma unroll
  for (int j = 0; j < 4; j++) turn(v[0][j], v[1][j], v[2][j], v[3][j]);
  float top = 0.f;
#pragma unroll
  for (int d = 0; d < 4; d++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      v[d][j] = turn_lanes(turn_lanes(v[d][j], 1), 4) * (1.f / 16.f);
      top = fmaxf(top, fabsf(v[d][j]));
    }
#pragma unroll
  for (int i = 16; i; i >>= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, i));
  if (lane == 0) tops[warp] = top;
  __syncthreads();
  for (int i = 0; i < warps; i++) top = fmaxf(top, tops[i]);
  const float s = fmaxf(top / 127.f, 1e-30f), f = 1.f / s;
#pragma unroll
  for (int d = 0; d < 4; d++) {
    int a = __float2int_rn(v[d][0] * f), b = __float2int_rn(v[d][1] * f), c = __float2int_rn(v[d][2] * f), e = __float2int_rn(v[d][3] * f);
    q[(size_t)r * (k / 4) + tid / 16 * 64 + d * 16 + tid % 16] = (a & 255) | (b & 255) << 8 | (c & 255) << 16 | e << 24;
  }
  if (tid == 0) qs[r] = s;
}

// x [m, k] fp32 or fp16 -> q [m, k] int8 and qs [m], k a multiple of 512 up to 8192. With weight [k] the rows, fp32 then, first become
// rms_norm(x) * weight * (1 + scale) + shift
extern "C" int bolt_quantize_rows(const void* x, const void* weight, const void* scale, const void* shift, void* q, void* qs, int m, int k, int is_half, float eps, void* stream) {
  cudaStream_t st = (cudaStream_t)stream;
  const float4 *w = (const float4*)weight, *a = (const float4*)scale, *b = (const float4*)shift;
  if (is_half) bolt_rotate_quantize<false><<<m, k / 16, 0, st>>>((const half4*)x, w, a, b, (int*)q, (float*)qs, k, eps);
  else if (weight) bolt_rotate_quantize<true><<<m, k / 16, 0, st>>>((const float4*)x, w, a, b, (int*)q, (float*)qs, k, eps);
  else bolt_rotate_quantize<false><<<m, k / 16, 0, st>>>((const float4*)x, w, a, b, (int*)q, (float*)qs, k, eps);
  return cudaGetLastError();
}
