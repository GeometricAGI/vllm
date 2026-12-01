// Prototype: GDN MTP decode with deferred state commit, next to the fork's current kernel.
//
// Current kernel (ref_kernel.cuh): reads the state of the last accepted position,
// slot[accepted - 1], runs the T verify tokens and stores the full float32 state
// after every one of them into slot[t]: 1 read + T writes of 64 KiB per (request, head).
//
// Deferred commit: the first verify token is always accepted, so only the state after
// it is stored, in place in slot[0]. The verify tokens 1..T-1 are drafts; their small
// per-token inputs (normalised k, v, decay, beta) go to a per-slot replay buffer. Next
// step, the kernel loads slot[0] and replays the accepted drafts (accepted - 1 of them)
// with the same arithmetic before the new tokens: 1 read + 1 write of the state, so
// about 2.5x less state traffic at T = 4, and bit-exact with the current kernel.
//
// replay_count[slot, head] says what slot[0] holds:
//   >= 0  deferred: slot[0] is the state after the always-accepted token and the buffer
//         holds that many drafts after it;
//   <  0  materialised: slot[accepted - 1] holds the state, as the current kernel expects.
// Any other path that reads or writes these slots (the Triton spec path for batches with
// prefills) must run gdn_materialize first, which replays into slot[accepted - 1] and
// marks the slot materialised.
#include "ref_kernel.cuh"

#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

// Pending drafts plus new tokens share the token arrays, so they must fit together.
constexpr int kMaxSeq = kMaxMtpTokens;
constexpr int kSeqPasses = (kMaxSeq + kWarps - 1) / kWarps;

struct ReplayBuffers {
  float* k;           // [slots, HV, R, 128] float32, the normalised key
  __nv_bfloat16* v;   // [slots, HV, R, 128]
  float2* decay_beta; // [slots, HV, R]
  int* count;         // [slots, HV]
  int capacity;       // R
};

// The per-token recurrence, written exactly as in the current kernel so the
// compiler contracts it the same way (checked bit for bit by the test).
template <bool WithOutput>
__device__ __forceinline__ void delta_rule_token(float (&h)[kRowsPerWarp][4],
                                                 const float* k_row, const float* q_row,
                                                 const __nv_bfloat16* v_row, float decay,
                                                 float beta, int chunk, const int (&rows)[kRowsPerWarp],
                                                 int k_base, float (&hq)[kRowsPerWarp]) {
  const float4 k4 = *reinterpret_cast<const float4*>(&k_row[k_base]);
  const float k_values[4] = {k4.x, k4.y, k4.z, k4.w};
  float q_values[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if constexpr (WithOutput) {
    const float4 q4 = *reinterpret_cast<const float4*>(&q_row[k_base]);
    q_values[0] = q4.x; q_values[1] = q4.y; q_values[2] = q4.z; q_values[3] = q4.w;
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
  const float reduced_hk[kRowsPerWarp] = {dot_hk_01.x, dot_hk_01.y, dot_hk_23.x,
                                          dot_hk_23.y};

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
    hq[0] = dot_hq_01.x; hq[1] = dot_hq_01.y; hq[2] = dot_hq_23.x; hq[3] = dot_hq_23.y;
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

template <typename StateT, int ValueHeadsPerKeyHead, bool SigmoidGate, int SplitV>
__global__ __launch_bounds__(kThreads, 2) void gdn_decode_deferred_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv, const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, const int* __restrict__ state_indices,
    const int* __restrict__ cu_seqlens, const int* __restrict__ num_accepted_tokens,
    StateT* __restrict__ state, ReplayBuffers replay,
    const __nv_bfloat16* __restrict__ output_gate, const void* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out, int H, int HV, int state_indices_width,
    int dt_bias_type, bool norm_weight_is_bf16, float scale, float norm_eps,
    GdnDecodeStrides strides) {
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
  const int commit_slot = state_indices[request * state_indices_width];
  const int64_t replay_row =
      static_cast<int64_t>(commit_slot > 0 ? commit_slot : 0) * HV + value_head;
  const int stored = commit_slot > 0 ? replay.count[replay_row] : -1;
  const bool valid_accepted = accepted > 0 && accepted <= state_indices_width;
  int pending = 0;
  int source_slot = commit_slot;
  if (valid_accepted && accepted > 1) {
    if (stored >= 0) {
      pending = accepted - 1;  // replay the accepted drafts from slot[0]
    } else {
      source_slot = state_indices[request * state_indices_width + accepted - 1];
    }
  }
  if (!valid_accepted || commit_slot <= 0 || source_slot <= 0 ||
      (stored >= 0 && pending > stored) || pending + num_tokens > kMaxSeq) {
    for (int linear = tid; linear < num_tokens * kSliceV; linear += kThreads) {
      const int token = bos + linear / kSliceV;
      const int value = slice_begin + linear % kSliceV;
      out[(static_cast<int64_t>(token) * HV + value_head) * kDimV + value] =
          __float2bfloat16(0.0f);
    }
    return;
  }
  const int seq_len = pending + num_tokens;

  const int key_head = value_head / ValueHeadsPerKeyHead;
  __shared__ StateT shared_state[2][kChunkV][kDimK];
  __shared__ float shared_q[kMaxMtpTokens][kDimK];
  __shared__ float shared_k[kMaxSeq][kDimK];
  __shared__ __nv_bfloat16 shared_v[kMaxSeq][kDimV];
  __shared__ __nv_bfloat16 shared_out[kMaxMtpTokens][kDimV];
  __shared__ float shared_decay[kMaxSeq];
  __shared__ float shared_beta[kMaxSeq];
  __shared__ float shared_sum_square[kMaxMtpTokens];

  const int64_t head_offset = static_cast<int64_t>(value_head) * kDimV * kDimK;
  const StateT* source_state =
      state + static_cast<int64_t>(source_slot) * strides.state_slot + head_offset;
  StateT* commit_state =
      state + static_cast<int64_t>(commit_slot) * strides.state_slot + head_offset;
  copy_state_chunk<StateT, kChunkV, kDimK, 2>(&shared_state[0][0][0], source_state,
                                               first_chunk, tid, kThreads);

  // Positions [0, pending) are replayed drafts, [pending, seq_len) the new tokens.
  const int64_t replay_base = replay_row * replay.capacity;
#pragma unroll
  for (int pass = 0, s = warp; pass < kSeqPasses && s < seq_len; ++pass, s += kWarps) {
    if (s < pending) {
      const int64_t entry = replay_base + s;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int dim = lane + i * 32;
        shared_k[s][dim] = replay.k[entry * kDimK + dim];
        shared_v[s][dim] = replay.v[entry * kDimV + dim];
      }
      if (lane == 0) {
        const float2 db = replay.decay_beta[entry];
        shared_decay[s] = db.x;
        shared_beta[s] = db.y;
      }
      continue;
    }
    const int t = s - pending;
    const int token = bos + t;
    const int64_t mixed_base = static_cast<int64_t>(token) * strides.mixed_row;
    float q_values[4];
    float k_values[4];
    float q_square = 0.0f;
    float k_square = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int dim = lane + i * 32;
      q_values[i] = __bfloat162float(mixed_qkv[mixed_base + key_head * kDimK + dim]);
      k_values[i] =
          __bfloat162float(mixed_qkv[mixed_base + H * kDimK + key_head * kDimK + dim]);
      shared_v[s][dim] = mixed_qkv[mixed_base + 2 * H * kDimK + value_head * kDimV + dim];
      q_square += q_values[i] * q_values[i];
      k_square += k_values[i] * k_values[i];
    }
    const Sum2 qk_sums = warp_reduce_sum_pair(q_square, k_square);
    const float q_scale = __shfl_sync(
        0xffffffffu, lane == 0 ? rsqrtf(qk_sums.x + 1.0e-6f) * scale : 0.0f, 0);
    const float k_scale =
        __shfl_sync(0xffffffffu, lane == 0 ? rsqrtf(qk_sums.y + 1.0e-6f) : 0.0f, 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int dim = lane + i * 32;
      shared_q[t][dim] = q_values[i] * q_scale;
      shared_k[s][dim] = k_values[i] * k_scale;
    }
    if (lane == 0) {
      const float a_value =
          __bfloat162float(a[static_cast<int64_t>(token) * strides.a_row + value_head]);
      const float b_value =
          __bfloat162float(b[static_cast<int64_t>(token) * strides.b_row + value_head]);
      const float g = -__expf(a_log[value_head]) *
                      softplus_fast(a_value + load_dt_bias(dt_bias, value_head, dt_bias_type));
      shared_decay[s] = __expf(g);
      shared_beta[s] = sigmoid_fast(b_value);
    }
  }
  __syncthreads();

  // The drafts of this window (new tokens 1..T-1) become next step's replay inputs.
  // Every reader of the old entries has passed the barrier above (the cluster barrier
  // below when SplitV > 1), so they can be overwritten in place.
  const auto save_drafts = [&]() {
    for (int linear = tid; linear < (num_tokens - 1) * kDimK; linear += kThreads) {
      const int d = linear / kDimK;
      const int dim = linear % kDimK;
      const int s = pending + 1 + d;
      const int64_t entry = replay_base + d;
      replay.k[entry * kDimK + dim] = shared_k[s][dim];
      replay.v[entry * kDimV + dim] = shared_v[s][dim];
      if (dim == 0) {
        replay.decay_beta[entry] = make_float2(shared_decay[s], shared_beta[s]);
      }
    }
    if (tid == 0) {
      replay.count[replay_row] = num_tokens - 1;
    }
  };
  if constexpr (SplitV == 1) {
    save_drafts();
  }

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
        // Chunk `chunk` of the source was read into shared memory before this store,
        // and the prefetch of chunk + 1 reads other addresses, so the in-place
        // store is safe when the source is slot[0] itself.
        store_rows(commit_state, h, chunk, rows, k_base);
      }
    }
  }
  __syncthreads();

  constexpr int kValuesPerLane = kSliceV / 32;
  const auto write_token = [&](int t, float sum_square) {
    const float rstd = rsqrtf(sum_square / static_cast<float>(kDimV) + norm_eps);
    const int token = bos + t;
#pragma unroll
    for (int i = 0; i < kValuesPerLane; ++i) {
      const int value = slice_begin + lane + i * 32;
      const float output_value = __bfloat162float(shared_out[t][value]);
      const float gate_input = __bfloat162float(
          output_gate[static_cast<int64_t>(token) * strides.gate_row + value_head * kDimV +
                      value]);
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
    cluster.sync();  // also: every CTA of the cluster has read the old replay entries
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

// Replays the stored drafts into slot[accepted - 1] and marks the slot materialised,
// so code that expects the current per-position layout can run on this step.
template <typename StateT>
__global__ __launch_bounds__(kThreads, 2) void gdn_materialize_kernel(
    const int* __restrict__ state_indices, const int* __restrict__ num_accepted_tokens,
    StateT* __restrict__ state, ReplayBuffers replay, int HV, int state_indices_width,
    int64_t state_slot_stride) {
  const int request = blockIdx.x;
  const int value_head = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int commit_slot = state_indices[request * state_indices_width];
  if (commit_slot <= 0) {
    return;
  }
  const int64_t replay_row = static_cast<int64_t>(commit_slot) * HV + value_head;
  const int stored = replay.count[replay_row];
  if (stored < 0) {
    return;
  }
  const int accepted = num_accepted_tokens[request];
  const int pending = accepted - 1;
  const int target_slot = accepted > 0 && accepted <= state_indices_width && pending <= stored
                              ? state_indices[request * state_indices_width + accepted - 1]
                              : 0;
  if (pending > 0 && target_slot > 0) {
    __shared__ StateT shared_state[2][kChunkV][kDimK];
    __shared__ float shared_k[kMaxSeq][kDimK];
    __shared__ __nv_bfloat16 shared_v[kMaxSeq][kDimV];
    __shared__ float shared_decay[kMaxSeq];
    __shared__ float shared_beta[kMaxSeq];
    const int64_t head_offset = static_cast<int64_t>(value_head) * kDimV * kDimK;
    const StateT* source_state = state + commit_slot * state_slot_stride + head_offset;
    StateT* target_state = state + target_slot * state_slot_stride + head_offset;
    copy_state_chunk<StateT, kChunkV, kDimK, 2>(&shared_state[0][0][0], source_state, 0, tid,
                                                 kThreads);
    const int64_t replay_base = replay_row * replay.capacity;
    for (int s = warp; s < pending; s += kWarps) {
      const int64_t entry = replay_base + s;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int dim = lane + i * 32;
        shared_k[s][dim] = replay.k[entry * kDimK + dim];
        shared_v[s][dim] = replay.v[entry * kDimV + dim];
      }
      if (lane == 0) {
        const float2 db = replay.decay_beta[entry];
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
    __syncthreads();
  }
  if (tid == 0) {
    replay.count[replay_row] = -1;
  }
}

constexpr int kVpk = 3;  // Qwen3.8-27B: 48 value heads over 16 key heads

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

struct Common {
  int num_requests, H, HV, width;
  GdnDecodeStrides strides;
  cudaStream_t stream;
  int split_v;
};

Common check_common(const at::Tensor& mixed_qkv, const at::Tensor& a, const at::Tensor& b,
                    const at::Tensor& state, const at::Tensor& state_indices,
                    const at::Tensor& output_gate, int64_t force_split) {
  TORCH_CHECK(state.scalar_type() == at::kFloat, "prototype: float32 state only");
  TORCH_CHECK(mixed_qkv.scalar_type() == at::kBFloat16 && mixed_qkv.stride(1) == 1);
  TORCH_CHECK(state.dim() == 4 && state.size(2) == kDimV && state.size(3) == kDimK);
  TORCH_CHECK(state_indices.dim() == 2 && state_indices.is_contiguous() &&
              state_indices.scalar_type() == at::kInt);
  Common c{};
  c.num_requests = static_cast<int>(state_indices.size(0));
  c.width = static_cast<int>(state_indices.size(1));
  c.HV = static_cast<int>(state.size(1));
  c.H = static_cast<int>((mixed_qkv.size(1) - c.HV * kDimV) / (2 * kDimK));
  TORCH_CHECK(c.HV / c.H == kVpk && c.HV % c.H == 0, "prototype: HV/H == 3 only");
  c.strides = {mixed_qkv.stride(0), a.stride(0), b.stride(0), output_gate.stride(0),
               state.stride(0)};
  c.stream = c10::cuda::getCurrentCUDAStream().stream();
  c.split_v = force_split > 0 ? static_cast<int>(force_split)
                              : choose_split_v(c.num_requests * c.HV, state.get_device());
  return c;
}

ReplayBuffers make_replay(at::Tensor& k, at::Tensor& v, at::Tensor& db, at::Tensor& count) {
  TORCH_CHECK(k.scalar_type() == at::kFloat && k.dim() == 4 && k.size(3) == kDimK &&
              k.is_contiguous());
  TORCH_CHECK(v.scalar_type() == at::kBFloat16 && v.sizes() == k.sizes() && v.is_contiguous());
  TORCH_CHECK(db.scalar_type() == at::kFloat && db.dim() == 4 && db.size(3) == 2 &&
              db.is_contiguous());
  TORCH_CHECK(count.scalar_type() == at::kInt && count.dim() == 2 && count.is_contiguous());
  return {k.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(v.data_ptr()),
          reinterpret_cast<float2*>(db.data_ptr<float>()), count.data_ptr<int>(),
          static_cast<int>(k.size(2))};
}

}  // namespace

void ref_decode(at::Tensor mixed_qkv, at::Tensor a, at::Tensor b, at::Tensor a_log,
                at::Tensor dt_bias, at::Tensor state_indices, at::Tensor cu_seqlens,
                at::Tensor num_accepted, at::Tensor state, at::Tensor output_gate,
                at::Tensor norm_weight, at::Tensor out, double scale, double eps,
                int64_t force_split) {
  const c10::cuda::CUDAGuard guard(mixed_qkv.device());
  const Common c = check_common(mixed_qkv, a, b, state, state_indices, output_gate, force_split);
  const auto launch = [&]<int S>() {
    return launch_split<float, kVpk, false, S>(
        dim3(c.num_requests, c.HV, S), c.stream,
        reinterpret_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), a_log.data_ptr<float>(),
        dt_bias.data_ptr(), state_indices.data_ptr<int>(), cu_seqlens.data_ptr<int>(),
        num_accepted.data_ptr<int>(), state.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(output_gate.data_ptr()), norm_weight.data_ptr(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), c.H, c.HV, c.width, kDtBiasFloat32,
        norm_weight.scalar_type() == at::kBFloat16, static_cast<float>(scale),
        static_cast<float>(eps), c.strides);
  };
  const cudaError_t e = c.split_v == 4   ? launch.template operator()<4>()
                        : c.split_v == 2 ? launch.template operator()<2>()
                                         : launch.template operator()<1>();
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}

void deferred_decode(at::Tensor mixed_qkv, at::Tensor a, at::Tensor b, at::Tensor a_log,
                     at::Tensor dt_bias, at::Tensor state_indices, at::Tensor cu_seqlens,
                     at::Tensor num_accepted, at::Tensor state, at::Tensor replay_k,
                     at::Tensor replay_v, at::Tensor replay_db, at::Tensor replay_count,
                     at::Tensor output_gate, at::Tensor norm_weight, at::Tensor out,
                     double scale, double eps, int64_t force_split) {
  const c10::cuda::CUDAGuard guard(mixed_qkv.device());
  const Common c = check_common(mixed_qkv, a, b, state, state_indices, output_gate, force_split);
  TORCH_CHECK(2 * c.width - 1 <= kMaxSeq, "pending drafts plus new tokens must fit");
  TORCH_CHECK(replay_k.size(2) >= c.width - 1, "replay capacity below width - 1");
  const ReplayBuffers rb = make_replay(replay_k, replay_v, replay_db, replay_count);
  const auto launch = [&]<int S>() {
    return launch_cluster<S>(
        gdn_decode_deferred_kernel<float, kVpk, false, S>, dim3(c.num_requests, c.HV, S),
        c.stream, reinterpret_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
        static_cast<const float*>(a_log.data_ptr<float>()),
        static_cast<const void*>(dt_bias.data_ptr()),
        static_cast<const int*>(state_indices.data_ptr<int>()),
        static_cast<const int*>(cu_seqlens.data_ptr<int>()),
        static_cast<const int*>(num_accepted.data_ptr<int>()), state.data_ptr<float>(), rb,
        reinterpret_cast<const __nv_bfloat16*>(output_gate.data_ptr()),
        static_cast<const void*>(norm_weight.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), c.H, c.HV, c.width, kDtBiasFloat32,
        norm_weight.scalar_type() == at::kBFloat16, static_cast<float>(scale),
        static_cast<float>(eps), c.strides);
  };
  const cudaError_t e = c.split_v == 4   ? launch.template operator()<4>()
                        : c.split_v == 2 ? launch.template operator()<2>()
                                         : launch.template operator()<1>();
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}

void materialize(at::Tensor state_indices, at::Tensor num_accepted, at::Tensor state,
                 at::Tensor replay_k, at::Tensor replay_v, at::Tensor replay_db,
                 at::Tensor replay_count) {
  const c10::cuda::CUDAGuard guard(state.device());
  TORCH_CHECK(state.scalar_type() == at::kFloat);
  const ReplayBuffers rb = make_replay(replay_k, replay_v, replay_db, replay_count);
  const int n = static_cast<int>(state_indices.size(0));
  const int hv = static_cast<int>(state.size(1));
  gdn_materialize_kernel<float><<<dim3(n, hv), kThreads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
      state_indices.data_ptr<int>(), num_accepted.data_ptr<int>(), state.data_ptr<float>(), rb,
      hv, static_cast<int>(state_indices.size(1)), state.stride(0));
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ref_decode", &ref_decode);
  m.def("deferred_decode", &deferred_decode);
  m.def("materialize", &materialize);
}
