# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501  (CUDA source in a string, formatted to clang-format's width)
"""CUDA source of the GDN deferred-commit kernels (VLLM_GDN_DEFERRED_STATE_COMMIT=1).

gdn_deferred_commit.py compiles this with torch.utils.cpp_extension.load_inline on first use.
It is Python source rather than a .cu file on purpose: setup.py never builds it, so a release
that installs upstream's precompiled _C still has upstream's native sources (the image recipes
check exactly that), and it ships with the package without a package_data entry.
"""

CUDA_SOURCE = r"""/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * GDN MTP decode with deferred state commit (VLLM_GDN_DEFERRED_STATE_COMMIT=1).
 *
 * The fused MTP decode kernel (csrc/gdn/fused_gdn_decode_kernel.cu) stores the
 * full state after every verify token into slot[t], although only the accepted
 * prefix is ever read. Here the state is stored once, after the first verify
 * token (always accepted), and the drafts' small inputs are kept in slot[1];
 * the next step replays the accepted drafts with the same arithmetic. The state
 * traffic per step falls from 1 read + T writes to 1 read + 1 write, and the
 * results are bit-identical to the fused kernel built with the same flags.
 *
 * Built as a torch extension by gdn_deferred_commit.py, so a release that runs
 * upstream's precompiled _C keeps it unchanged. The helpers between the markers
 * are copied verbatim from fused_gdn_decode_kernel.cu and must stay in step with it.
 */

#include <cstdint>
#include <string>
#include <type_traits>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

namespace {

// ---- begin: copied from csrc/gdn/fused_gdn_decode_kernel.cu ----
namespace cg = cooperative_groups;

template <typename StateT>
__device__ __forceinline__ void cp_async_16b(StateT* smem_ptr,
                                             const StateT* gmem_ptr) {
  const uint32_t smem_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;\n" ::: "memory");
}

template <typename StateT, int ChunkV, int DimK, int Stages>
__device__ __forceinline__ void copy_state_chunk(StateT* shared_state,
                                                 const StateT* state, int chunk,
                                                 int thread, int threads) {
  constexpr int kElementsPerCopy = 16 / sizeof(StateT);
  constexpr int kCopiesPerChunk = ChunkV * DimK / kElementsPerCopy;
  const int stage = chunk % Stages;
  for (int copy = thread; copy < kCopiesPerChunk; copy += threads) {
    const int element = copy * kElementsPerCopy;
    cp_async_16b(shared_state + stage * ChunkV * DimK + element,
                 state + chunk * ChunkV * DimK + element);
  }
  cp_async_commit();
}

template <typename StateT>
__device__ __forceinline__ float4 load_state4(const StateT* state);

template <>
__device__ __forceinline__ float4 load_state4<float>(const float* state) {
  return *reinterpret_cast<const float4*>(state);
}

template <>
__device__ __forceinline__ float4
load_state4<__nv_bfloat16>(const __nv_bfloat16* state) {
  const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(state);
  const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(state + 2);
  return make_float4(__bfloat162float(lo.x), __bfloat162float(lo.y),
                     __bfloat162float(hi.x), __bfloat162float(hi.y));
}

template <typename StateT>
__device__ __forceinline__ void store_state4(StateT* state, float4 value);

template <>
__device__ __forceinline__ void store_state4<float>(float* state,
                                                    float4 value) {
  *reinterpret_cast<float4*>(state) = value;
}

template <>
__device__ __forceinline__ void store_state4<__nv_bfloat16>(
    __nv_bfloat16* state, float4 value) {
  *reinterpret_cast<__nv_bfloat162*>(state) =
      __floats2bfloat162_rn(value.x, value.y);
  *reinterpret_cast<__nv_bfloat162*>(state + 2) =
      __floats2bfloat162_rn(value.z, value.w);
}

constexpr int kDimK = 128;
constexpr int kDimV = 128;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kChunkV = 32;
constexpr int kNumChunks = kDimV / kChunkV;
constexpr int kRowsPerWarp = kChunkV / kWarps;
constexpr int kMaxMtpTokens = 9;
constexpr int kTokenPasses = (kMaxMtpTokens + kWarps - 1) / kWarps;
constexpr int kDtBiasFloat32 = 0;
constexpr int kDtBiasBFloat16 = 1;
constexpr int kDtBiasFloat16 = 2;

struct GdnDecodeStrides {
  int64_t mixed_row;
  int64_t a_row;
  int64_t b_row;
  int64_t gate_row;
  int64_t state_slot;
};

__device__ __forceinline__ float sigmoid_fast(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_fast(float x) {
  return x * sigmoid_fast(x);
}

__device__ __forceinline__ float softplus_fast(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float load_dt_bias(const void* dt_bias, int head,
                                              int dt_bias_type) {
  if (dt_bias_type == kDtBiasBFloat16) {
    return __bfloat162float(static_cast<const __nv_bfloat16*>(dt_bias)[head]);
  }
  if (dt_bias_type == kDtBiasFloat16) {
    return __half2float(static_cast<const __half*>(dt_bias)[head]);
  }
  return static_cast<const float*>(dt_bias)[head];
}

__device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

struct Sum2 {
  float x;
  float y;
};

__device__ __forceinline__ Sum2 warp_reduce_sum_pair(float x, float y) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, offset);
    y += __shfl_xor_sync(0xffffffffu, y, offset);
  }
  return {x, y};
}

// Split V over a cluster while the split grid still fits in one wave (2 CTAs
// per SM). On B300 this picks 4 up to 2 requests and 2 at 4 requests (value
// heads HV=32).
int choose_split_v(int num_blocks, int device) {
  int major = 0, num_sms = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device);
  if (major < 9) {
    return 1;
  }
  for (const int split : {4, 2}) {
    if (num_blocks * split <= 2 * num_sms) {
      return split;
    }
  }
  return 1;
}
// ---- end: copied from csrc/gdn/fused_gdn_decode_kernel.cu ----

// ---------------------------------------------------------------------------
// Deferred state commit.
//
// Layout every step leaves behind, per request and value head:
//   slot[0]  the state after the first verify token (always accepted);
//   slot[1]  the start of this head's region holds the draft tokens' inputs
//            (normalised k, v, decay, beta) for verify tokens 1..T-1.
// slot[2..T-1] are not used. A step with `accepted` tokens accepted last time
// starts from slot[0] and replays drafts 0..accepted-2 before its own tokens.
// ---------------------------------------------------------------------------

constexpr int kMaxSeq = kMaxMtpTokens;  // replayed drafts plus new tokens
constexpr int kSeqPasses = (kMaxSeq + kWarps - 1) / kWarps;

struct DraftRegion {
  float* k;
  __nv_bfloat16* v;
  float2* decay_beta;
};

template <typename StateT>
__device__ __forceinline__ DraftRegion draft_region(StateT* state, int64_t slot_stride,
                                                    int slot, int value_head, int capacity) {
  char* base = reinterpret_cast<char*>(state + static_cast<int64_t>(slot) * slot_stride +
                                       static_cast<int64_t>(value_head) * kDimV * kDimK);
  DraftRegion r;
  r.k = reinterpret_cast<float*>(base);
  r.v = reinterpret_cast<__nv_bfloat16*>(base + capacity * kDimK * sizeof(float));
  r.decay_beta = reinterpret_cast<float2*>(base + capacity * kDimK * sizeof(float) +
                                           capacity * kDimV * sizeof(__nv_bfloat16));
  return r;
}

// The per-token recurrence, written as in gdn_decode_post_conv_mtp_kernel so the
// compiler contracts it the same way (the tests compare bit for bit).
template <bool WithOutput>
__device__ __forceinline__ void delta_rule_token(float (&h)[kRowsPerWarp][4], const float* k_row,
                                                 const float* q_row,
                                                 const __nv_bfloat16* v_row, float decay,
                                                 float beta, int chunk,
                                                 const int (&rows)[kRowsPerWarp], int k_base,
                                                 float (&hq)[kRowsPerWarp]) {
  const float4 k4 = *reinterpret_cast<const float4*>(&k_row[k_base]);
  const float k_values[4] = {k4.x, k4.y, k4.z, k4.w};
  float q_values[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if constexpr (WithOutput) {
    const float4 q4 = *reinterpret_cast<const float4*>(&q_row[k_base]);
    q_values[0] = q4.x;
    q_values[1] = q4.y;
    q_values[2] = q4.z;
    q_values[3] = q4.w;
  }
  float dot_hk[kRowsPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int row = 0; row < kRowsPerWarp; ++row) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      h[row][i] *= decay;
      dot_hk[row] += h[row][i] * k_values[i];
    }
  }
  const Sum2 dot_hk_01 = warp_reduce_sum_pair(dot_hk[0], dot_hk[1]);
  const Sum2 dot_hk_23 = warp_reduce_sum_pair(dot_hk[2], dot_hk[3]);
  const float reduced_hk[kRowsPerWarp] = {dot_hk_01.x, dot_hk_01.y, dot_hk_23.x, dot_hk_23.y};
  float dot_hq[kRowsPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int row = 0; row < kRowsPerWarp; ++row) {
    const int value = chunk * kChunkV + rows[row];
    const float delta = (__bfloat162float(v_row[value]) - reduced_hk[row]) * beta;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      h[row][i] += k_values[i] * delta;
      if constexpr (WithOutput) {
        dot_hq[row] += h[row][i] * q_values[i];
      }
    }
  }
  if constexpr (WithOutput) {
    const Sum2 dot_hq_01 = warp_reduce_sum_pair(dot_hq[0], dot_hq[1]);
    const Sum2 dot_hq_23 = warp_reduce_sum_pair(dot_hq[2], dot_hq[3]);
    hq[0] = dot_hq_01.x;
    hq[1] = dot_hq_01.y;
    hq[2] = dot_hq_23.x;
    hq[3] = dot_hq_23.y;
  }
}

template <typename StateT>
__device__ __forceinline__ void store_rows(StateT* dst, const float (&h)[kRowsPerWarp][4],
                                           int chunk, const int (&rows)[kRowsPerWarp],
                                           int k_base) {
#pragma unroll
  for (int row = 0; row < kRowsPerWarp; ++row) {
    const int value = chunk * kChunkV + rows[row];
    store_state4(dst + value * kDimK + k_base,
                 make_float4(h[row][0], h[row][1], h[row][2], h[row][3]));
  }
}

// One warp prepares one token of the verify window exactly as the fused kernel
// does: l2-normalised q (times scale) and k, v, decay = exp(g), beta = sigmoid(b).
template <int ValueHeadsPerKeyHead>
__device__ __forceinline__ void prepare_token(
    const __nv_bfloat16* __restrict__ mixed_qkv, const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, int dt_bias_type, int token, int value_head, int H,
    float scale, const GdnDecodeStrides& strides, int lane, float* q_out, float* k_out,
    __nv_bfloat16* v_out, float* decay_out, float* beta_out) {
  const int key_head = value_head / ValueHeadsPerKeyHead;
  const int64_t mixed_base = static_cast<int64_t>(token) * strides.mixed_row;
  float q_values[4];
  float k_values[4];
  float q_square = 0.0f;
  float k_square = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int dim = lane + i * 32;
    q_values[i] = __bfloat162float(mixed_qkv[mixed_base + key_head * kDimK + dim]);
    k_values[i] = __bfloat162float(mixed_qkv[mixed_base + H * kDimK + key_head * kDimK + dim]);
    v_out[dim] = mixed_qkv[mixed_base + 2 * H * kDimK + value_head * kDimV + dim];
    q_square += q_values[i] * q_values[i];
    k_square += k_values[i] * k_values[i];
  }
  const Sum2 qk_sums = warp_reduce_sum_pair(q_square, k_square);
  const float q_scale =
      __shfl_sync(0xffffffffu, lane == 0 ? rsqrtf(qk_sums.x + 1.0e-6f) * scale : 0.0f, 0);
  const float k_scale = __shfl_sync(0xffffffffu, lane == 0 ? rsqrtf(qk_sums.y + 1.0e-6f) : 0.0f, 0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int dim = lane + i * 32;
    if (q_out != nullptr) {
      q_out[dim] = q_values[i] * q_scale;
    }
    k_out[dim] = k_values[i] * k_scale;
  }
  if (lane == 0) {
    const float a_value =
        __bfloat162float(a[static_cast<int64_t>(token) * strides.a_row + value_head]);
    const float b_value =
        __bfloat162float(b[static_cast<int64_t>(token) * strides.b_row + value_head]);
    const float g = -__expf(a_log[value_head]) *
                    softplus_fast(a_value + load_dt_bias(dt_bias, value_head, dt_bias_type));
    *decay_out = __expf(g);
    *beta_out = sigmoid_fast(b_value);
  }
}

template <typename StateT, int ValueHeadsPerKeyHead, bool SigmoidGate, int SplitV>
__global__ __launch_bounds__(kThreads, 2) void gdn_decode_deferred_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv, const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, const int* __restrict__ state_indices,
    const int* __restrict__ cu_seqlens, const int* __restrict__ num_accepted_tokens,
    StateT* __restrict__ state, const __nv_bfloat16* __restrict__ output_gate,
    const void* __restrict__ norm_weight, __nv_bfloat16* __restrict__ out, int H, int HV,
    int state_indices_width, int dt_bias_type, bool norm_weight_is_bf16, float scale,
    float norm_eps, GdnDecodeStrides strides) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  if constexpr (SplitV > 1) {
    __trap();
    return;
  }
#endif
  constexpr int kChunksPerCta = kNumChunks / SplitV;
  constexpr int kSliceV = kDimV / SplitV;
  const int request = blockIdx.x;
  const int value_head = blockIdx.y;
  const int split_rank = SplitV == 1 ? 0 : static_cast<int>(blockIdx.z);
  const int first_chunk = split_rank * kChunksPerCta;
  const int slice_begin = split_rank * kSliceV;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int bos = cu_seqlens[request];
  const int eos = cu_seqlens[request + 1];
  const int num_tokens = eos - bos;
  if (num_tokens <= 0) {
    return;
  }

  const int accepted = num_accepted_tokens[request];
  const int pending = accepted - 1;
  const int commit_slot = state_indices[request * state_indices_width];
  const int draft_slot = state_indices[request * state_indices_width + 1];
  const int capacity = state_indices_width - 1;
  if (accepted <= 0 || accepted > state_indices_width || commit_slot <= 0 ||
      ((pending > 0 || num_tokens > 1) && draft_slot <= 0) || num_tokens > state_indices_width ||
      pending + num_tokens > kMaxSeq) {
    for (int linear = tid; linear < num_tokens * kSliceV; linear += kThreads) {
      const int token = bos + linear / kSliceV;
      const int value = slice_begin + linear % kSliceV;
      out[(static_cast<int64_t>(token) * HV + value_head) * kDimV + value] =
          __float2bfloat16(0.0f);
    }
    return;
  }
  const int seq_len = pending + num_tokens;

  __shared__ StateT shared_state[2][kChunkV][kDimK];
  __shared__ float shared_q[kMaxMtpTokens][kDimK];
  __shared__ float shared_k[kMaxSeq][kDimK];
  __shared__ __nv_bfloat16 shared_v[kMaxSeq][kDimV];
  __shared__ __nv_bfloat16 shared_out[kMaxMtpTokens][kDimV];
  __shared__ float shared_decay[kMaxSeq];
  __shared__ float shared_beta[kMaxSeq];
  __shared__ float shared_sum_square[kMaxMtpTokens];

  StateT* commit_state = state + static_cast<int64_t>(commit_slot) * strides.state_slot +
                         static_cast<int64_t>(value_head) * kDimV * kDimK;
  copy_state_chunk<StateT, kChunkV, kDimK, 2>(&shared_state[0][0][0], commit_state, first_chunk,
                                               tid, kThreads);

  // Positions [0, pending) are replayed drafts, [pending, seq_len) the new tokens.
  const DraftRegion drafts =
      draft_region(state, strides.state_slot, draft_slot > 0 ? draft_slot : 0, value_head,
                   capacity);
#pragma unroll
  for (int pass = 0, s = warp; pass < kSeqPasses && s < seq_len; ++pass, s += kWarps) {
    if (s < pending) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int dim = lane + i * 32;
        shared_k[s][dim] = drafts.k[s * kDimK + dim];
        shared_v[s][dim] = drafts.v[s * kDimV + dim];
      }
      if (lane == 0) {
        const float2 db = drafts.decay_beta[s];
        shared_decay[s] = db.x;
        shared_beta[s] = db.y;
      }
    } else {
      const int t = s - pending;
      prepare_token<ValueHeadsPerKeyHead>(mixed_qkv, a, b, a_log, dt_bias, dt_bias_type, bos + t,
                                          value_head, H, scale, strides, lane, shared_q[t],
                                          shared_k[s], shared_v[s], &shared_decay[s],
                                          &shared_beta[s]);
    }
  }
  __syncthreads();

  // This window's drafts (tokens 1..T-1) become next step's replay inputs. They
  // overwrite the drafts read above, so this runs once every reader is done:
  // after the main loop here, after the cluster barrier when SplitV > 1.
  const auto save_drafts = [&]() {
    for (int linear = tid; linear < (num_tokens - 1) * kDimK; linear += kThreads) {
      const int d = linear / kDimK;
      const int dim = linear % kDimK;
      const int s = pending + 1 + d;
      drafts.k[d * kDimK + dim] = shared_k[s][dim];
      drafts.v[d * kDimV + dim] = shared_v[s][dim];
      if (dim == 0) {
        drafts.decay_beta[d] = make_float2(shared_decay[s], shared_beta[s]);
      }
    }
  };

  const int k_base = lane * 4;
  int rows[kRowsPerWarp];
#pragma unroll
  for (int row = 0; row < kRowsPerWarp; ++row) {
    rows[row] = warp + row * kWarps;
  }

#pragma unroll
  for (int cta_chunk = 0; cta_chunk < kChunksPerCta; ++cta_chunk) {
    const int chunk = first_chunk + cta_chunk;
    cp_async_wait_all();
    __syncthreads();
    if (cta_chunk + 1 < kChunksPerCta) {
      copy_state_chunk<StateT, kChunkV, kDimK, 2>(&shared_state[0][0][0], commit_state,
                                                   chunk + 1, tid, kThreads);
    }
    float h[kRowsPerWarp][4];
#pragma unroll
    for (int row = 0; row < kRowsPerWarp; ++row) {
      const float4 state_value = load_state4(&shared_state[chunk & 1][rows[row]][k_base]);
      h[row][0] = state_value.x;
      h[row][1] = state_value.y;
      h[row][2] = state_value.z;
      h[row][3] = state_value.w;
    }
    float hq[kRowsPerWarp];
    for (int s = 0; s < pending; ++s) {
      delta_rule_token<false>(h, shared_k[s], nullptr, shared_v[s], shared_decay[s],
                              shared_beta[s], chunk, rows, k_base, hq);
    }
    for (int s = pending; s < seq_len; ++s) {
      const int t = s - pending;
      delta_rule_token<true>(h, shared_k[s], shared_q[t], shared_v[s], shared_decay[s],
                             shared_beta[s], chunk, rows, k_base, hq);
      if (lane == 0) {
#pragma unroll
        for (int row = 0; row < kRowsPerWarp; ++row) {
          shared_out[t][chunk * kChunkV + rows[row]] = __float2bfloat16(hq[row]);
        }
      }
      if (t == 0) {
        // In place: this chunk was read into shared memory before the store, and
        // the prefetch of the next chunk reads other addresses.
        store_rows(commit_state, h, chunk, rows, k_base);
      }
    }
  }
  __syncthreads();
  if constexpr (SplitV == 1) {
    save_drafts();
  }

  constexpr int kValuesPerLane = kSliceV / 32;
  const auto write_token = [&](int t, float sum_square) {
    const float rstd = rsqrtf(sum_square / static_cast<float>(kDimV) + norm_eps);
    const int token = bos + t;
#pragma unroll
    for (int i = 0; i < kValuesPerLane; ++i) {
      const int value = slice_begin + lane + i * 32;
      const float output_value = __bfloat162float(shared_out[t][value]);
      const float gate_input = __bfloat162float(
          output_gate[static_cast<int64_t>(token) * strides.gate_row + value_head * kDimV + value]);
      const float gate = SigmoidGate ? sigmoid_fast(gate_input) : silu_fast(gate_input);
      const float weight =
          norm_weight_is_bf16
              ? __bfloat162float(static_cast<const __nv_bfloat16*>(norm_weight)[value])
              : static_cast<const float*>(norm_weight)[value];
      out[(static_cast<int64_t>(token) * HV + value_head) * kDimV + value] =
          __float2bfloat16(output_value * rstd * weight * gate);
    }
  };

#pragma unroll
  for (int pass = 0, t = warp; pass < kTokenPasses && t < num_tokens; ++pass, t += kWarps) {
    float sum_square = 0.0f;
#pragma unroll
    for (int i = 0; i < kValuesPerLane; ++i) {
      const float value = __bfloat162float(shared_out[t][slice_begin + lane + i * 32]);
      sum_square += value * value;
    }
    sum_square = warp_reduce_sum(sum_square);
    if constexpr (SplitV == 1) {
      write_token(t, sum_square);
    } else if (lane == 0) {
      shared_sum_square[t] = sum_square;
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (SplitV > 1) {
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();  // every CTA of the cluster has also finished reading the drafts
    for (int t = warp; t < num_tokens; t += kWarps) {
      float sum_square = 0.0f;
  #pragma unroll
      for (int rank = 0; rank < SplitV; ++rank) {
        sum_square += cluster.map_shared_rank(shared_sum_square, rank)[t];
      }
      write_token(t, sum_square);
    }
    if (split_rank == 0) {
      save_drafts();
    }
    cluster.sync();
  }
#endif
}

// Writes the state after the last accepted token into slot[accepted - 1], the
// layout the Triton spec-decode path reads, or with `in_place` back into
// slot[0], for a layout that keeps only slot[0] and slot[1] (the Triton path then
// reads slot[0]). Run before that path. In place is safe: each warp replays and
// stores only its own value rows, and the next chunk's prefetch reads other rows.
template <typename StateT>
__global__ __launch_bounds__(kThreads, 2) void gdn_materialize_kernel(
    const int* __restrict__ state_indices, const int* __restrict__ num_accepted_tokens,
    StateT* __restrict__ state, int state_indices_width, int64_t slot_stride, bool in_place) {
  const int request = blockIdx.x;
  const int value_head = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int accepted = num_accepted_tokens[request];
  const int pending = accepted - 1;
  if (accepted <= 1 || accepted > state_indices_width) {
    return;  // slot[0] already holds it (or an invalid row, which the decode zeroes)
  }
  const int commit_slot = state_indices[request * state_indices_width];
  const int draft_slot = state_indices[request * state_indices_width + 1];
  const int target_slot =
      in_place ? commit_slot : state_indices[request * state_indices_width + pending];
  if (commit_slot <= 0 || draft_slot <= 0 || target_slot <= 0) {
    return;
  }
  __shared__ StateT shared_state[2][kChunkV][kDimK];
  __shared__ float shared_k[kMaxSeq][kDimK];
  __shared__ __nv_bfloat16 shared_v[kMaxSeq][kDimV];
  __shared__ float shared_decay[kMaxSeq];
  __shared__ float shared_beta[kMaxSeq];
  const int64_t head_offset = static_cast<int64_t>(value_head) * kDimV * kDimK;
  const StateT* source_state = state + commit_slot * slot_stride + head_offset;
  StateT* target_state = state + target_slot * slot_stride + head_offset;
  copy_state_chunk<StateT, kChunkV, kDimK, 2>(&shared_state[0][0][0], source_state, 0, tid,
                                               kThreads);
  // The drafts live in slot[1], which may be the target: read them all first.
  const DraftRegion drafts =
      draft_region(state, slot_stride, draft_slot, value_head, state_indices_width - 1);
  for (int s = warp; s < pending; s += kWarps) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int dim = lane + i * 32;
      shared_k[s][dim] = drafts.k[s * kDimK + dim];
      shared_v[s][dim] = drafts.v[s * kDimV + dim];
    }
    if (lane == 0) {
      const float2 db = drafts.decay_beta[s];
      shared_decay[s] = db.x;
      shared_beta[s] = db.y;
    }
  }
  __syncthreads();
  const int k_base = lane * 4;
  int rows[kRowsPerWarp];
#pragma unroll
  for (int row = 0; row < kRowsPerWarp; ++row) {
    rows[row] = warp + row * kWarps;
  }
  for (int chunk = 0; chunk < kNumChunks; ++chunk) {
    cp_async_wait_all();
    __syncthreads();
    if (chunk + 1 < kNumChunks) {
      copy_state_chunk<StateT, kChunkV, kDimK, 2>(&shared_state[0][0][0], source_state,
                                                   chunk + 1, tid, kThreads);
    }
    float h[kRowsPerWarp][4];
#pragma unroll
    for (int row = 0; row < kRowsPerWarp; ++row) {
      const float4 state_value = load_state4(&shared_state[chunk & 1][rows[row]][k_base]);
      h[row][0] = state_value.x;
      h[row][1] = state_value.y;
      h[row][2] = state_value.z;
      h[row][3] = state_value.w;
    }
    float hq[kRowsPerWarp];
    for (int s = 0; s < pending; ++s) {
      delta_rule_token<false>(h, shared_k[s], nullptr, shared_v[s], shared_decay[s],
                              shared_beta[s], chunk, rows, k_base, hq);
    }
    store_rows(target_state, h, chunk, rows, k_base);
  }
}

// After a step that ran the per-position path, store that window's drafts in
// slot[1] so the next step can start from slot[0] again.
template <int ValueHeadsPerKeyHead, typename StateT>
__global__ __launch_bounds__(kThreads) void gdn_save_drafts_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv, const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, const int* __restrict__ state_indices,
    const int* __restrict__ cu_seqlens, StateT* __restrict__ state, int H,
    int state_indices_width, int dt_bias_type, float scale, GdnDecodeStrides strides) {
  const int request = blockIdx.x;
  const int value_head = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int bos = cu_seqlens[request];
  const int num_tokens = cu_seqlens[request + 1] - bos;
  const int draft_slot = state_indices[request * state_indices_width + 1];
  if (num_tokens <= 1 || num_tokens > state_indices_width || draft_slot <= 0) {
    return;
  }
  __shared__ float shared_k[kMaxMtpTokens][kDimK];
  __shared__ __nv_bfloat16 shared_v[kMaxMtpTokens][kDimV];
  __shared__ float shared_decay[kMaxMtpTokens];
  __shared__ float shared_beta[kMaxMtpTokens];
  for (int t = 1 + warp; t < num_tokens; t += kWarps) {
    prepare_token<ValueHeadsPerKeyHead>(mixed_qkv, a, b, a_log, dt_bias, dt_bias_type, bos + t,
                                        value_head, H, scale, strides, lane, nullptr,
                                        shared_k[t], shared_v[t], &shared_decay[t],
                                        &shared_beta[t]);
  }
  __syncthreads();
  const DraftRegion drafts = draft_region(state, strides.state_slot, draft_slot, value_head,
                                          state_indices_width - 1);
  for (int linear = threadIdx.x; linear < (num_tokens - 1) * kDimK; linear += kThreads) {
    const int d = linear / kDimK;
    const int dim = linear % kDimK;
    drafts.k[d * kDimK + dim] = shared_k[d + 1][dim];
    drafts.v[d * kDimV + dim] = shared_v[d + 1][dim];
    if (dim == 0) {
      drafts.decay_beta[d] = make_float2(shared_decay[d + 1], shared_beta[d + 1]);
    }
  }
}

template <int SplitV, typename Kernel, typename... Args>
cudaError_t launch_cluster(Kernel kernel, dim3 grid, cudaStream_t stream, Args... args) {
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim = {1, 1, SplitV};
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = dim3(kThreads);
  config.stream = stream;
  config.attrs = SplitV > 1 ? &attribute : nullptr;
  config.numAttrs = SplitV > 1 ? 1 : 0;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

template <typename F>
void dispatch_vpk(int vpk, F&& f) {
  switch (vpk) {
    case 1: f.template operator()<1>(); break;
    case 2: f.template operator()<2>(); break;
    case 3: f.template operator()<3>(); break;
    case 4: f.template operator()<4>(); break;
    case 8: f.template operator()<8>(); break;
    default: TORCH_CHECK(false, "GDN deferred commit requires HV/H in {1, 2, 3, 4, 8}");
  }
}

int dt_bias_kind(const at::Tensor& dt_bias) {
  return dt_bias.scalar_type() == at::kFloat      ? kDtBiasFloat32
         : dt_bias.scalar_type() == at::kBFloat16 ? kDtBiasBFloat16
                                                  : kDtBiasFloat16;
}

struct Shapes {
  int num_requests, width, H, HV, vpk;
};

Shapes check_inputs(const at::Tensor& mixed_qkv, const at::Tensor& a, const at::Tensor& b,
                    const at::Tensor& a_log, const at::Tensor& dt_bias,
                    const at::Tensor& state_indices, const at::Tensor& cu_seqlens,
                    const at::Tensor& state) {
  TORCH_CHECK(mixed_qkv.is_cuda() && mixed_qkv.scalar_type() == at::kBFloat16 &&
                  mixed_qkv.dim() == 2 && mixed_qkv.stride(1) == 1,
              "mixed_qkv must be CUDA bfloat16 [L, 2*H*128 + HV*128] with contiguous rows");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16 &&
                  a.stride(1) == 1 && b.stride(1) == 1 && a.size(0) == mixed_qkv.size(0) &&
                  b.size(0) == mixed_qkv.size(0),
              "a and b must be bfloat16 [L, HV] with contiguous heads");
  TORCH_CHECK(a_log.scalar_type() == at::kFloat && a_log.is_contiguous(), "A_log must be float32");
  TORCH_CHECK(dt_bias.is_contiguous() &&
                  (dt_bias.scalar_type() == at::kFloat || dt_bias.scalar_type() == at::kBFloat16 ||
                   dt_bias.scalar_type() == at::kHalf),
              "dt_bias must be float32, bfloat16 or float16");
  TORCH_CHECK(state_indices.dim() == 2 && state_indices.is_contiguous() &&
                  state_indices.scalar_type() == at::kInt,
              "state_indices must be contiguous int32 [N, T]");
  TORCH_CHECK(cu_seqlens.is_contiguous() && cu_seqlens.scalar_type() == at::kInt &&
                  cu_seqlens.numel() == state_indices.size(0) + 1,
              "cu_seqlens must be int32 with N + 1 elements");
  // float32 only: with a bfloat16 state the fused kernel rounds the state after
  // every position, which a replay from slot[0] cannot reproduce bit for bit.
  TORCH_CHECK(state.scalar_type() == at::kFloat && state.dim() == 4 && state.size(2) == kDimV &&
                  state.size(3) == kDimK && state.stride(1) == kDimV * kDimK &&
                  state.stride(2) == kDimK && state.stride(3) == 1,
              "deferred commit needs a float32 state [slots, HV, 128, 128] with contiguous slots");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0 && state.stride(0) % 4 == 0,
              "state slots must keep 16-byte alignment");
  Shapes s{};
  s.num_requests = static_cast<int>(state_indices.size(0));
  s.width = static_cast<int>(state_indices.size(1));
  s.HV = static_cast<int>(state.size(1));
  const int64_t key_width = mixed_qkv.size(1) - static_cast<int64_t>(s.HV) * kDimV;
  TORCH_CHECK(key_width > 0 && key_width % (2 * kDimK) == 0, "mixed_qkv width is inconsistent");
  s.H = static_cast<int>(key_width / (2 * kDimK));
  TORCH_CHECK(s.HV % s.H == 0, "HV must be a multiple of H");
  s.vpk = s.HV / s.H;
  TORCH_CHECK(a.size(1) == s.HV && b.size(1) == s.HV && a_log.numel() == s.HV &&
                  dt_bias.numel() == s.HV,
              "per-head inputs must have HV entries");
  TORCH_CHECK(s.width >= 2 && 2 * s.width - 1 <= kMaxSeq,
              "deferred commit needs 2 <= T and 2T - 1 <= 9 (at most 4 draft tokens)");
  const size_t region = static_cast<size_t>(s.width - 1) *
                        (kDimK * sizeof(float) + kDimV * sizeof(__nv_bfloat16) + sizeof(float2));
  TORCH_CHECK(region <= static_cast<size_t>(kDimV) * kDimK * state.element_size(),
              "draft inputs do not fit in one head of slot[1]");
  return s;
}

GdnDecodeStrides strides_of(const at::Tensor& mixed_qkv, const at::Tensor& a,
                            const at::Tensor& b, const at::Tensor* output_gate,
                            const at::Tensor& state) {
  return {mixed_qkv.stride(0), a.stride(0), b.stride(0),
          output_gate != nullptr ? output_gate->stride(0) : 0, state.stride(0)};
}

}  // namespace

void decode(at::Tensor mixed_qkv, at::Tensor a, at::Tensor b, at::Tensor a_log,
            at::Tensor dt_bias, at::Tensor state_indices, at::Tensor cu_seqlens,
            at::Tensor num_accepted_tokens, at::Tensor state, at::Tensor output_gate,
            at::Tensor norm_weight, at::Tensor out, double scale, double norm_eps,
            std::string output_gate_activation, int64_t force_split_v) {
  const c10::cuda::CUDAGuard guard(mixed_qkv.device());
  const Shapes s = check_inputs(mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens, state);
  TORCH_CHECK(num_accepted_tokens.is_contiguous() &&
                  num_accepted_tokens.scalar_type() == at::kInt &&
                  num_accepted_tokens.numel() == s.num_requests,
              "num_accepted_tokens must be int32 with N elements");
  TORCH_CHECK(output_gate.scalar_type() == at::kBFloat16 && output_gate.dim() == 3 &&
                  output_gate.size(0) == mixed_qkv.size(0) && output_gate.size(1) == s.HV &&
                  output_gate.size(2) == kDimV && output_gate.stride(2) == 1 &&
                  output_gate.stride(1) == kDimV,
              "output_gate must be bfloat16 [L, HV, 128] with contiguous head rows");
  TORCH_CHECK(norm_weight.is_contiguous() && norm_weight.numel() == kDimV &&
                  (norm_weight.scalar_type() == at::kFloat ||
                   norm_weight.scalar_type() == at::kBFloat16),
              "norm_weight must be float32 or bfloat16 with 128 elements");
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBFloat16 &&
                  out.size(0) == mixed_qkv.size(0) && out.size(1) == s.HV && out.size(2) == kDimV,
              "out must be contiguous bfloat16 [L, HV, 128]");
  TORCH_CHECK(output_gate_activation == "silu" || output_gate_activation == "sigmoid",
              "output_gate_activation must be 'silu' or 'sigmoid'");
  const GdnDecodeStrides strides = strides_of(mixed_qkv, a, b, &output_gate, state);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int split_v = force_split_v > 0
                          ? static_cast<int>(force_split_v)
                          : choose_split_v(s.num_requests * s.HV, mixed_qkv.get_device());
  const bool sigmoid = output_gate_activation == "sigmoid";
  const bool norm_bf16 = norm_weight.scalar_type() == at::kBFloat16;
  cudaError_t error = cudaSuccess;
  const auto run = [&]<typename StateT, int Vpk, bool Sigmoid, int SplitV>() {
    error = launch_cluster<SplitV>(
        gdn_decode_deferred_kernel<StateT, Vpk, Sigmoid, SplitV>,
        dim3(s.num_requests, s.HV, SplitV), stream,
        static_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()),
        static_cast<const __nv_bfloat16*>(a.data_ptr()),
        static_cast<const __nv_bfloat16*>(b.data_ptr()),
        static_cast<const float*>(a_log.data_ptr()), static_cast<const void*>(dt_bias.data_ptr()),
        static_cast<const int*>(state_indices.data_ptr()),
        static_cast<const int*>(cu_seqlens.data_ptr()),
        static_cast<const int*>(num_accepted_tokens.data_ptr()),
        static_cast<StateT*>(state.data_ptr()),
        static_cast<const __nv_bfloat16*>(output_gate.data_ptr()),
        static_cast<const void*>(norm_weight.data_ptr()),
        static_cast<__nv_bfloat16*>(out.data_ptr()), s.H, s.HV, s.width, dt_bias_kind(dt_bias),
        norm_bf16, static_cast<float>(scale), static_cast<float>(norm_eps), strides);
  };
  const auto by_split = [&]<typename StateT, int Vpk, bool Sigmoid>() {
    if (split_v == 4) {
      run.template operator()<StateT, Vpk, Sigmoid, 4>();
    } else if (split_v == 2) {
      run.template operator()<StateT, Vpk, Sigmoid, 2>();
    } else {
      run.template operator()<StateT, Vpk, Sigmoid, 1>();
    }
  };
  dispatch_vpk(s.vpk, [&]<int Vpk>() {
    sigmoid ? by_split.template operator()<float, Vpk, true>()
            : by_split.template operator()<float, Vpk, false>();
  });
  TORCH_CHECK(error == cudaSuccess, "GDN deferred decode launch failed: ", cudaGetErrorString(error));
}

void materialize(at::Tensor state_indices, at::Tensor num_accepted_tokens, at::Tensor state,
                 bool in_place) {
  const c10::cuda::CUDAGuard guard(state.device());
  TORCH_CHECK(state_indices.dim() == 2 && state_indices.is_contiguous() &&
                  state_indices.scalar_type() == at::kInt && state_indices.size(1) >= 2,
              "state_indices must be contiguous int32 [N, T] with T >= 2");
  TORCH_CHECK(num_accepted_tokens.is_contiguous() && num_accepted_tokens.scalar_type() == at::kInt &&
                  num_accepted_tokens.numel() == state_indices.size(0),
              "num_accepted_tokens must be int32 with N elements");
  TORCH_CHECK(state.scalar_type() == at::kFloat && state.dim() == 4 && state.size(2) == kDimV &&
                  state.size(3) == kDimK && state.stride(1) == kDimV * kDimK &&
                  state.stride(2) == kDimK && state.stride(3) == 1,
              "deferred commit needs a float32 state [slots, HV, 128, 128]");
  const int n = static_cast<int>(state_indices.size(0));
  if (n == 0) {
    return;
  }
  const dim3 grid(n, static_cast<unsigned>(state.size(1)));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  gdn_materialize_kernel<float><<<grid, kThreads, 0, stream>>>(
      state_indices.data_ptr<int>(), num_accepted_tokens.data_ptr<int>(),
      static_cast<float*>(state.data_ptr()), static_cast<int>(state_indices.size(1)),
      state.stride(0), in_place);
  const cudaError_t error = cudaGetLastError();
  TORCH_CHECK(error == cudaSuccess, "GDN materialize launch failed: ", cudaGetErrorString(error));
}

void save_drafts(at::Tensor mixed_qkv, at::Tensor a, at::Tensor b, at::Tensor a_log,
                 at::Tensor dt_bias, at::Tensor state_indices, at::Tensor cu_seqlens,
                 at::Tensor state) {
  const c10::cuda::CUDAGuard guard(mixed_qkv.device());
  const Shapes s = check_inputs(mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens, state);
  if (s.num_requests == 0) {
    return;
  }
  const GdnDecodeStrides strides = strides_of(mixed_qkv, a, b, nullptr, state);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const dim3 grid(s.num_requests, s.HV);
  dispatch_vpk(s.vpk, [&]<int Vpk>() {
    const auto args = [&](auto* state_ptr) {
      using StateT = std::remove_pointer_t<decltype(state_ptr)>;
      gdn_save_drafts_kernel<Vpk, StateT><<<grid, kThreads, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()),
          static_cast<const __nv_bfloat16*>(a.data_ptr()),
          static_cast<const __nv_bfloat16*>(b.data_ptr()),
          static_cast<const float*>(a_log.data_ptr()),
          static_cast<const void*>(dt_bias.data_ptr()), state_indices.data_ptr<int>(),
          cu_seqlens.data_ptr<int>(), state_ptr, s.H, s.width, dt_bias_kind(dt_bias), 1.0f,
          strides);
    };
    args(static_cast<float*>(state.data_ptr()));
  });
  const cudaError_t error = cudaGetLastError();
  TORCH_CHECK(error == cudaSuccess, "GDN save-drafts launch failed: ", cudaGetErrorString(error));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("decode", &decode, "GDN MTP decode with deferred state commit");
  m.def("materialize", &materialize,
        "Write the accepted state into slot[accepted - 1], or slot[0] in place");
  m.def("save_drafts", &save_drafts, "Store a window's draft inputs in slot[1]");
}
"""
