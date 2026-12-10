#include "model/step_kernels.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/pdl.cuh"
#include "kernels/common/score_id_order.cuh"

#include <stdexcept>

namespace qwengine::model {
namespace {

__global__ void copy16_kernel(int4* dst, const int4* src, int n) {
  for (int i = int(threadIdx.x); i < n; i += int(blockDim.x)) dst[i] = src[i];
}

__global__ void finish_single_kernel(const StepInDev* in, StepOutDev* out) {
  if (threadIdx.x != 0) return;
  out->licensed_count = 1;
  out->accepted = 0;
  out->anchor = out->licensed[0];
  out->length = in->length + 1;
}

__global__ void set_commit_kernel(const StepOutDev* out, kernels::GdnStepControl* control) {
  if (threadIdx.x == 0) control->commit = out->accepted + 1;
}

__global__ void logit_gaps_kernel(const float* logits, StepOutDev* out) {
  __shared__ float first[256], second[256];
  const int lane = threadIdx.x;
  const float* row = logits + std::size_t(blockIdx.x) * dims::kVocab;
  float a = -INFINITY, b = -INFINITY;
  for (int i = lane; i < dims::kVocab; i += blockDim.x) {
    const float v = row[i];
    if (v >= a) { b = a; a = v; }
    else b = fmaxf(b, v);
  }
  first[lane] = a;
  second[lane] = b;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (lane < stride) {
      second[lane] = fmaxf(fminf(first[lane], first[lane + stride]),
                           fmaxf(second[lane], second[lane + stride]));
      first[lane] = fmaxf(first[lane], first[lane + stride]);
    }
    __syncthreads();
  }
  if (lane == 0) out->target_gap[blockIdx.x] = first[0] - second[0];
}

__global__ void mtp_transition_kernel(const StepInDev* in, const StepOutDev* out, int32_t T,
                                      StepScratch* scratch) {
  const int32_t A = out->accepted;
  const int j = threadIdx.x;
  if (j < T) scratch->alignment_ids[j] = j < A ? in->tokens[j + 1] : out->anchor;
  if (j < 4) scratch->ar_positions[j] = in->positions[0] + A + 1 + j;
  if (j == 0) scratch->bridge_pos = in->positions[0] + A;
}

__global__ void select_hidden_kernel(const float* src, const StepOutDev* out, float* dst) {
  const int32_t A = out->accepted;
  const float4* s = reinterpret_cast<const float4*>(src + std::size_t(A) * dims::kStreamHidden);
  float4* d = reinterpret_cast<float4*>(dst);
  for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < dims::kStreamHidden / 4;
       i += blockDim.x * gridDim.x)
    d[i] = s[i];
}

__global__ void select_mtp_qsa_kernel(__nv_bfloat16* q, __nv_bfloat16* qkv, __nv_bfloat16* q_idx,
                                      float* inj, const float* x_mtp, const StepOutDev* out,
                                      float* x_ar) {
  kernels::pdl_wait();
  kernels::pdl_trigger();
  constexpr int kXVecs    = dims::kStreamHidden / 4;                              // 2048 float4
  constexpr int kQVecs    = dims::kQsaAttnOut / 8;                                // 512 uint4
  constexpr int kQkvVecs  = dims::kQsaQProjRows / 8;                              // 1024 uint4
  constexpr int kQkvRowV  = dims::kQsaQkvRows / 8;                                // 1152 uint4
  constexpr int kIdxVecs  = (dims::kIndexerHeads * dims::kIndexerHeadDim) / 8;    // 64 uint4
  const int32_t A = kernels::pdl_coherent(out)->accepted;
  const int tid = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (tid < kXVecs) {
    reinterpret_cast<float4*>(x_ar)[tid] =
        reinterpret_cast<const float4*>(kernels::pdl_coherent(x_mtp))[std::size_t(A) * kXVecs + tid];
    return;
  }
  if (A == 0) return;
  int off = tid - kXVecs;
  if (off < kQVecs) {
    auto* v = reinterpret_cast<uint4*>(kernels::pdl_coherent(q));
    v[off] = v[std::size_t(A) * kQVecs + off];
    return;
  }
  off -= kQVecs;
  if (off < kQkvVecs) {
    auto* v = reinterpret_cast<uint4*>(kernels::pdl_coherent(qkv));
    v[off] = v[std::size_t(A) * kQkvRowV + off];
    return;
  }
  off -= kQkvVecs;
  if (off < kIdxVecs) {
    auto* v = reinterpret_cast<uint4*>(kernels::pdl_coherent(q_idx));
    v[off] = v[std::size_t(A) * kIdxVecs + off];
    return;
  }
  if (off == kIdxVecs) {
    auto* v = reinterpret_cast<float4*>(kernels::pdl_coherent(inj));
    v[0] = v[A];
  }
}

__global__ void ar_advance_kernel(const float* src, float* dst, StepOutDev* out,
                                  StepScratch* scratch, int32_t slot) {
  if (dst != nullptr && src != nullptr) {
    const float4* s = reinterpret_cast<const float4*>(src);
    float4* d = reinterpret_cast<float4*>(dst);
    for (int t = threadIdx.x + blockIdx.x * blockDim.x; t < dims::kStreamHidden / 4;
         t += blockDim.x * gridDim.x)
      d[t] = s[t];
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const int32_t tok = scratch->mtp_token[0];
    out->mtp_drafts[slot] = tok;
    scratch->ar_token[slot] = tok;
  }
}

__device__ __forceinline__ unsigned long long block_max_key_256(unsigned long long key) {
  __shared__ unsigned long long warp_keys[8];
  const int lane = int(threadIdx.x) & 31;
  const int warp = int(threadIdx.x) >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned long long other = __shfl_down_sync(0xffffffffu, key, o);
    if (other > key) key = other;
  }
  if (lane == 0) warp_keys[warp] = key;
  __syncthreads();
  if (warp == 0) {
    key = lane < 8 ? warp_keys[lane] : 0ull;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const unsigned long long other = __shfl_down_sync(0xffffffffu, key, o);
      if (other > key) key = other;
    }
  }
  return key;
}

__device__ __forceinline__ unsigned long long scan_row_argmax_key(const float* row, int32_t vocab,
                                                                  int32_t block_idx,
                                                                  int32_t num_blocks) {
  unsigned long long best = 0ull;
  const int32_t vec_n = vocab >> 2;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  const int32_t tid = block_idx * int32_t(blockDim.x) + int32_t(threadIdx.x);
  const int32_t stride = num_blocks * int32_t(blockDim.x);
  for (int32_t i = tid; i < vec_n; i += stride) {
    const float4 v = row4[i];
    const int32_t base = i << 2;
    const unsigned long long k0 = kernels::score_id_order_key(v.x, base);
    const unsigned long long k1 = kernels::score_id_order_key(v.y, base + 1);
    const unsigned long long k2 = kernels::score_id_order_key(v.z, base + 2);
    const unsigned long long k3 = kernels::score_id_order_key(v.w, base + 3);
    if (k0 > best) best = k0;
    if (k1 > best) best = k1;
    if (k2 > best) best = k2;
    if (k3 > best) best = k3;
  }
  if (block_idx == 0) {
    const int32_t tail = (vec_n << 2) + int32_t(threadIdx.x);
    if (tail < vocab) {
      const unsigned long long kt = kernels::score_id_order_key(row[tail], tail);
      if (kt > best) best = kt;
    }
  }
  return block_max_key_256(best);
}

__launch_bounds__(256) __global__
    void greedy_decode_1_kernel(const float* __restrict__ logits, int32_t vocab,
                                const StepInDev* __restrict__ in, StepOutDev* __restrict__ out,
                                StepScratch* __restrict__ scratch,
                                const kernels::SamplingConfig* __restrict__ config,
                                int32_t do_mtp_transition) {
  kernels::pdl_wait();
  kernels::pdl_trigger();
  logits = kernels::pdl_coherent(logits);
  in     = kernels::pdl_coherent(in);
  const unsigned long long best =
      scan_row_argmax_key(logits, vocab, int32_t(blockIdx.x), int32_t(gridDim.x));
  if (threadIdx.x != 0) return;
  atomicMax(&scratch->argmax_key[0], best);
  __threadfence();
  if (atomicAdd(&scratch->argmax_done[0], 1) + 1 == int32_t(gridDim.x)) {
    const unsigned long long win = atomicExch(&scratch->argmax_key[0], 0ull);
    scratch->argmax_done[0] = 0;
    const int32_t picked = kernels::id_from_order_key(win);
    out->licensed[0] = picked;
    out->licensed_count = 1;
    out->accepted = 0;
    out->anchor = picked;
    out->length = in->length + 1;
    if (config->token_counts != nullptr) atomicAdd(&config->token_counts[picked], 1);
    if (do_mtp_transition) {
      const int32_t p0 = in->positions[0];
      scratch->alignment_ids[0] = picked;
      scratch->bridge_pos = p0;
#pragma unroll
      for (int j = 0; j < 4; ++j) scratch->ar_positions[j] = p0 + 1 + j;
    }
  }
}

__launch_bounds__(256) __global__
    void greedy_verify_accept_kernel(const float* __restrict__ logits, int32_t T, int32_t vocab,
                                     const StepInDev* __restrict__ in, StepOutDev* __restrict__ out,
                                     StepScratch* __restrict__ scratch,
                                     kernels::GdnStepControl* __restrict__ gdn_control,
                                     const kernels::SamplingConfig* __restrict__ config,
                                     int32_t do_mtp_transition) {
  kernels::pdl_wait();
  kernels::pdl_trigger();
  logits = kernels::pdl_coherent(logits);
  in     = kernels::pdl_coherent(in);
  const int32_t col = int32_t(blockIdx.y);
  const float* row = logits + std::size_t(col) * dims::kVocab;
  const unsigned long long best =
      scan_row_argmax_key(row, vocab, int32_t(blockIdx.x), int32_t(gridDim.x));
  if (threadIdx.x != 0) return;
  atomicMax(&scratch->argmax_key[col], best);
  __threadfence();
  if (atomicAdd(&scratch->argmax_done[col], 1) + 1 == int32_t(gridDim.x)) {
    const unsigned long long win = atomicExch(&scratch->argmax_key[col], 0ull);
    scratch->argmax_done[col] = 0;
    out->target[col] = kernels::id_from_order_key(win);
    __threadfence();
    if (atomicAdd(&scratch->accept_done, 1) + 1 == T) {
      __threadfence();
      scratch->accept_done = 0;
      const int32_t k = T - 1;
      int32_t extent = in->k;
      if (extent < 0) extent = 0;
      if (extent > k) extent = k;
      int32_t a = 0;
      while (a < extent && __ldcg(&out->target[a]) == in->drafts[a]) ++a;
      const int32_t terminal = __ldcg(&out->target[a]);
      for (int32_t i = 0; i <= k; ++i) out->licensed[i] = 0;
      for (int32_t i = 0; i < a; ++i) out->licensed[i] = in->drafts[i];
      out->licensed[a] = terminal;
      const int32_t produced = a + 1;
      out->licensed_count = produced;
      out->accepted = a;
      out->anchor = terminal;
      out->length = in->length + produced;
      if (config->token_counts != nullptr) {
        for (int32_t i = 0; i < produced; ++i) atomicAdd(&config->token_counts[out->licensed[i]], 1);
      }
      gdn_control->commit = produced;
      if (do_mtp_transition) {
        const int32_t p0 = in->positions[0];
        for (int32_t j = 0; j < T; ++j) {
          scratch->alignment_ids[j] = j < a ? in->tokens[j + 1] : terminal;
        }
        scratch->bridge_pos = p0 + a;
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) scratch->ar_positions[j] = p0 + a + 1 + j;
      }
    }
  }
}

__launch_bounds__(256) __global__
    void greedy_draft_advance_kernel(const float* __restrict__ logits, int32_t vocab,
                                     const int32_t* __restrict__ id_map,
                                     const float* __restrict__ src_hidden,
                                     float* __restrict__ dst_hidden, StepOutDev* __restrict__ out,
                                     StepScratch* __restrict__ scratch,
                                     kernels::DraftDistribution* __restrict__ dist, int32_t slot) {
  kernels::pdl_wait();
  kernels::pdl_trigger();
  logits = kernels::pdl_coherent(logits);
  if (src_hidden != nullptr && dst_hidden != nullptr) {
    src_hidden = kernels::pdl_coherent(src_hidden);
    constexpr int32_t kXVecs = dims::kStreamHidden / 4;
    const int32_t gid = int32_t(blockIdx.x) * int32_t(blockDim.x) + int32_t(threadIdx.x);
    const int32_t gstride = int32_t(gridDim.x) * int32_t(blockDim.x);
    const float4* s = reinterpret_cast<const float4*>(src_hidden);
    float4* d = reinterpret_cast<float4*>(dst_hidden);
    for (int32_t i = gid; i < kXVecs; i += gstride) d[i] = s[i];
  }
  const unsigned long long best =
      scan_row_argmax_key(logits, vocab, int32_t(blockIdx.x), int32_t(gridDim.x));
  if (threadIdx.x != 0) return;
  atomicMax(&scratch->argmax_key[0], best);
  __threadfence();
  if (atomicAdd(&scratch->argmax_done[0], 1) + 1 == int32_t(gridDim.x)) {
    const unsigned long long win = atomicExch(&scratch->argmax_key[0], 0ull);
    scratch->argmax_done[0] = 0;
    const int32_t row = kernels::id_from_order_key(win);
    const int32_t picked = id_map != nullptr ? id_map[row] : row;
    out->mtp_drafts[slot] = picked;
    scratch->ar_token[slot] = picked;
    if (dist != nullptr) dist->n = 0;
  }
}

__global__ void gather_rows_kernel(const uint8_t* src_codes, const __nv_bfloat16* src_scales,
                                   const int32_t* vocab, int32_t k, uint8_t* dst_codes,
                                   __nv_bfloat16* dst_scales) {
  const int32_t row = blockIdx.x;
  const int32_t src = vocab[row];
  const auto* s = reinterpret_cast<const uint4*>(src_codes + std::size_t(src) * k);
  auto* d = reinterpret_cast<uint4*>(dst_codes + std::size_t(row) * k);
  for (int i = threadIdx.x; i < k / 16; i += blockDim.x) d[i] = s[i];
  if (threadIdx.x == 0) dst_scales[row] = src_scales[src];
}

__global__ void ablate_delta_add_kernel(float* __restrict__ X, const float* __restrict__ delta,
                                        const float* __restrict__ dir1,
                                        const float* __restrict__ weight1_ptr,
                                        const float* __restrict__ dir2,
                                        const float* __restrict__ weight2_ptr) {
  const int idx = blockIdx.x;  // t * 4 + s
  const int tid = threadIdx.x;
  const float w1 = *weight1_ptr;
  const float w2 = (dir2 && weight2_ptr) ? *weight2_ptr : 0.0f;
  const std::size_t base = std::size_t(idx) * dims::kHidden;
  float* xrow = X + base;
  const float* drow = delta + base;
  if (w1 == 0.0f && w2 == 0.0f) {
    for (int d = tid; d < dims::kHidden; d += blockDim.x) xrow[d] += drow[d];
    return;
  }
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  for (int d = tid; d < dims::kHidden; d += blockDim.x) {
    const float v = drow[d];
    if (w1 != 0.0f) acc1 += dir1[d] * v;
    if (w2 != 0.0f) acc2 += dir2[d] * v;
  }
  __shared__ float smem1[256];
  __shared__ float smem2[256];
  smem1[tid] = acc1;
  smem2[tid] = acc2;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      smem1[tid] += smem1[tid + stride];
      smem2[tid] += smem2[tid + stride];
    }
    __syncthreads();
  }
  const float s1 = w1 * smem1[0];
  const float s2 = w2 * smem2[0];
  for (int d = tid; d < dims::kHidden; d += blockDim.x) {
    float out = drow[d];
    if (w1 != 0.0f) out -= s1 * dir1[d];
    if (w2 != 0.0f) out -= s2 * dir2[d];
    xrow[d] += out;
  }
}

__global__ void log_softmax_topk_kernel(const float* __restrict__ logits, int32_t vocab, int32_t K,
                                        float* __restrict__ out_vals,
                                        int32_t* __restrict__ out_ids) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* x = logits + std::size_t(row) * vocab;
  __shared__ float sval[256];
  __shared__ int32_t sidx[256];

  float local_max = -INFINITY;
  for (int i = tid; i < vocab; i += 256) local_max = fmaxf(local_max, x[i]);
  sval[tid] = local_max;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sval[tid] = fmaxf(sval[tid], sval[tid + s]);
    __syncthreads();
  }
  const float rmax = sval[0];

  float local_sum = 0.0f;
  for (int i = tid; i < vocab; i += 256) local_sum += expf(x[i] - rmax);
  sval[tid] = local_sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sval[tid] += sval[tid + s];
    __syncthreads();
  }
  const float lse = rmax + logf(sval[0]);

  float prev_val = INFINITY;
  int32_t prev_id = -1;
  for (int k = 0; k < K; ++k) {
    float bv = -INFINITY;
    int32_t bi = vocab;
    for (int i = tid; i < vocab; i += 256) {
      const float v = x[i];
      if ((v < prev_val || (v == prev_val && i > prev_id)) &&
          (v > bv || (v == bv && i < bi))) {
        bv = v;
        bi = i;
      }
    }
    sval[tid] = bv;
    sidx[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s) {
        const float ov = sval[tid + s];
        const int32_t oi = sidx[tid + s];
        if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) {
          sval[tid] = ov;
          sidx[tid] = oi;
        }
      }
      __syncthreads();
    }
    prev_val = sval[0];
    prev_id = sidx[0];
    if (tid == 0) {
      out_vals[std::size_t(row) * K + k] = prev_val - lse;
      out_ids[std::size_t(row) * K + k] = prev_id;
    }
    __syncthreads();
  }
}

__global__ void log_softmax_gather_kernel(const float* __restrict__ logits, int32_t vocab,
                                          const int32_t* __restrict__ ref_ids, int32_t K,
                                          float* __restrict__ out_lp,
                                          int32_t* __restrict__ out_argmax) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* x = logits + std::size_t(row) * vocab;
  __shared__ float sval[256];
  __shared__ int32_t sidx[256];

  float bv = -INFINITY;
  int32_t bi = vocab;
  for (int i = tid; i < vocab; i += 256) {
    const float v = x[i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
  sval[tid] = bv;
  sidx[tid] = bi;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = sval[tid + s];
      const int32_t oi = sidx[tid + s];
      if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) {
        sval[tid] = ov;
        sidx[tid] = oi;
      }
    }
    __syncthreads();
  }
  const float rmax = sval[0];
  if (tid == 0 && out_argmax != nullptr) out_argmax[row] = sidx[0];

  float local_sum = 0.0f;
  for (int i = tid; i < vocab; i += 256) local_sum += expf(x[i] - rmax);
  sval[tid] = local_sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sval[tid] += sval[tid + s];
    __syncthreads();
  }
  const float lse = rmax + logf(sval[0]);
  const int32_t* ids = ref_ids + std::size_t(row) * K;
  float* dst = out_lp + std::size_t(row) * K;
  for (int k = tid; k < K; k += 256) dst[k] = x[ids[k]] - lse;
}

}  // namespace

void step_copy(void* dst, const void* src, std::size_t bytes, cudaStream_t s) {
  if (bytes % 16 != 0) throw std::invalid_argument("step_copy: size must be a multiple of 16");
  copy16_kernel<<<1, 32, 0, s>>>(static_cast<int4*>(dst), static_cast<const int4*>(src), int(bytes / 16));
  CUDA_CHECK(cudaGetLastError());
}

void step_finish_single(const StepInDev* in, StepOutDev* out, cudaStream_t s) {
  finish_single_kernel<<<1, 32, 0, s>>>(in, out);
  CUDA_CHECK(cudaGetLastError());
}

void step_logit_gaps(const float* logits, int32_t rows, StepOutDev* out, cudaStream_t s) {
  logit_gaps_kernel<<<rows, 256, 0, s>>>(logits, out);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void draft_confidence_kernel(const kernels::DraftDistribution* dists, StepOutDev* out,
                                        int32_t slots) {
  const int j = threadIdx.x;
  if (j >= slots) return;
  const kernels::DraftDistribution& d = dists[j];
  const int32_t token = out->mtp_drafts[j];
  float conf = d.n > 0 ? 0.0f : 1.0f;
  float expected = d.n > 0 ? 0.0f : 1.0f;
  for (int i = 0; i < d.n && i < kernels::kDraftSupport; ++i) {
    if (d.ids[i] == token) conf = d.probs[i];
    expected += d.probs[i] * d.probs[i];
  }
  out->draft_conf[j] = conf;
  out->draft_conf_expected[j] = expected;
}

void step_draft_confidence(const kernels::DraftDistribution* dists, StepOutDev* out, int32_t slots,
                           cudaStream_t s) {
  draft_confidence_kernel<<<1, 32, 0, s>>>(dists, out, slots);
  CUDA_CHECK(cudaGetLastError());
}

void step_set_gdn_commit(const StepOutDev* out, kernels::GdnStepControl* control, cudaStream_t s) {
  set_commit_kernel<<<1, 32, 0, s>>>(out, control);
  CUDA_CHECK(cudaGetLastError());
}

void step_mtp_transition(const StepInDev* in, const StepOutDev* out, int32_t T,
                         StepScratch* scratch, cudaStream_t s) {
  mtp_transition_kernel<<<1, 32, 0, s>>>(in, out, T, scratch);
  CUDA_CHECK(cudaGetLastError());
}

void step_select_hidden(const float* src, const StepOutDev* out, float* dst, cudaStream_t s) {
  select_hidden_kernel<<<dims::kStreamHidden / (4 * 256), 256, 0, s>>>(src, out, dst);
  CUDA_CHECK(cudaGetLastError());
}

void step_select_mtp_qsa(__nv_bfloat16* q, __nv_bfloat16* qkv, __nv_bfloat16* q_idx, float* inj,
                         const float* x_mtp, const StepOutDev* out, float* x_ar, cudaStream_t s) {
  // 2048 + 512 + 1024 + 64 + 1 = 3649 threads -> 15 CTAs of 256.
  CUDA_CHECK(kernels::pdl_launch(select_mtp_qsa_kernel, dim3(15), dim3(256), 0, s, q, qkv, q_idx,
                                 inj, x_mtp, out, x_ar));
  CUDA_CHECK(cudaGetLastError());
}

void step_ar_advance(const float* src, float* dst, StepOutDev* out, StepScratch* scratch,
                     int32_t slot, cudaStream_t s) {
  const int blocks = (dst != nullptr && src != nullptr) ? dims::kStreamHidden / (4 * 256) : 1;
  const int threads = (dst != nullptr && src != nullptr) ? 256 : 32;
  ar_advance_kernel<<<blocks, threads, 0, s>>>(src, dst, out, scratch, slot);
  CUDA_CHECK(cudaGetLastError());
}

void step_greedy_decode_1(const float* logits, int32_t vocab, const StepInDev* in, StepOutDev* out,
                          StepScratch* scratch, const kernels::SamplingConfig* config,
                          bool do_mtp_transition, cudaStream_t s) {
  CUDA_CHECK(kernels::pdl_launch(greedy_decode_1_kernel, dim3(64), dim3(256), 0, s, logits, vocab,
                                 in, out, scratch, config, do_mtp_transition ? 1 : 0));
  CUDA_CHECK(cudaGetLastError());
}

void step_greedy_verify_accept(const float* logits, int32_t T, int32_t vocab, const StepInDev* in,
                               StepOutDev* out, StepScratch* scratch,
                               kernels::GdnStepControl* gdn_control,
                               const kernels::SamplingConfig* config, bool do_mtp_transition,
                               cudaStream_t s) {
  const dim3 grid(32, static_cast<unsigned int>(T));
  CUDA_CHECK(kernels::pdl_launch(greedy_verify_accept_kernel, grid, dim3(256), 0, s, logits, T,
                                 vocab, in, out, scratch, gdn_control, config,
                                 do_mtp_transition ? 1 : 0));
  CUDA_CHECK(cudaGetLastError());
}

void step_greedy_draft_advance(const float* logits, int32_t vocab, const int32_t* id_map,
                               const float* src_hidden, float* dst_hidden, StepOutDev* out,
                               StepScratch* scratch, kernels::DraftDistribution* dist,
                               int32_t slot, cudaStream_t s) {
  const int blocks = vocab > 65536 ? 64 : 16;
  CUDA_CHECK(kernels::pdl_launch(greedy_draft_advance_kernel, dim3(blocks), dim3(256), 0, s, logits,
                                 vocab, id_map, src_hidden, dst_hidden, out, scratch, dist, slot));
  CUDA_CHECK(cudaGetLastError());
}

void gather_fp8_rows(const uint8_t* src_codes, const __nv_bfloat16* src_scales, const int32_t* vocab,
                     int32_t rows, int32_t k, uint8_t* dst_codes, __nv_bfloat16* dst_scales,
                     cudaStream_t s) {
  if (k % 16 != 0) throw std::invalid_argument("gather_fp8_rows: k must be a multiple of 16");
  gather_rows_kernel<<<rows, 128, 0, s>>>(src_codes, src_scales, vocab, k, dst_codes, dst_scales);
  CUDA_CHECK(cudaGetLastError());
}

void step_ablate_delta_add(float* X, const float* delta, const float* dir, const float* weight,
                           int32_t T, cudaStream_t s, const float* dir2, const float* weight2) {
  ablate_delta_add_kernel<<<T * dims::kStreams, 256, 0, s>>>(X, delta, dir, weight, dir2, weight2);
  CUDA_CHECK(cudaGetLastError());
}

void step_log_softmax_topk(const float* logits, int32_t rows, int32_t vocab, int32_t K,
                           float* out_vals, int32_t* out_ids, cudaStream_t s) {
  log_softmax_topk_kernel<<<rows, 256, 0, s>>>(logits, vocab, K, out_vals, out_ids);
  CUDA_CHECK(cudaGetLastError());
}

void step_log_softmax_gather(const float* logits, int32_t rows, int32_t vocab,
                             const int32_t* ref_ids, int32_t K, float* out_logprobs,
                             int32_t* out_argmax, cudaStream_t s) {
  log_softmax_gather_kernel<<<rows, 256, 0, s>>>(logits, vocab, ref_ids, K, out_logprobs,
                                                 out_argmax);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::model
