// Continuous batching: speculative acceptance for B sequences in one launch pair.
//
// The two kernels below are 2.1's speculative_sampling_partial_topk_kernel and
// speculative_sampling_group_finalize_kernel (speculative_round.cu) with a batch dimension
// (blockIdx.z = entry b): every pointer the single-sequence launcher takes becomes entry b's
// pointer from SpecAcceptBatchArgs, each entry gets its own workspace slice, and the per-column
// arithmetic is copied unchanged. Entry b therefore computes exactly what speculative_accept()
// computes for that sequence with k = W - 1 and *current_extent = extent[b] (tests/test_batching.cu
// checks it bit for bit). The raw-greedy finalize branch (which reads a precomputed argmax) is not
// part of it: raw-greedy entries are skipped here and take model::step_batch_greedy_verify.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/pdl.cuh"
#include "kernels/head/head.h"
#include "kernels/head/sampling_device.cuh"

#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

struct EntryOut {
    std::int32_t* licensed;
    std::int32_t* licensed_count;
    std::int32_t* accepted;
    std::int32_t* anchor;
    std::int32_t* length;
};

__device__ __forceinline__ EntryOut entry_out(const SpecAcceptBatchArgs& a, int b) {
    const std::int64_t off = static_cast<std::int64_t>(b) * a.out_stride;
    return {a.licensed + off, a.licensed_count + off, a.accepted + off, a.anchor + off,
            a.length + off};
}

__device__ __forceinline__ SamplingWorkspace entry_workspace(const SamplingWorkspace& base,
                                                             std::size_t slice_bytes, int b) {
    SamplingWorkspace w     = base;
    const std::size_t shift = slice_bytes * static_cast<std::size_t>(b);
    auto move               = [&](auto* p) {
        return reinterpret_cast<decltype(p)>(reinterpret_cast<unsigned char*>(p) + shift);
    };
    w.partial_keys               = move(w.partial_keys);
    w.dist_idx                   = move(w.dist_idx);
    w.dist_prob                  = move(w.dist_prob);
    w.dist_support               = move(w.dist_support);
    w.group_done                 = move(w.group_done);
    w.speculative_finalize_count = move(w.speculative_finalize_count);
    return w;
}

__device__ __forceinline__ void
batched_store_accept_result(const std::int32_t* drafts, std::int32_t k,
                            std::int32_t accepted_count, std::int32_t terminal_token,
                            const std::int32_t* in_length, const EntryOut& o,
                            const SamplingConfig& config) {
    for (int i = 0; i <= k; ++i) { o.licensed[i] = 0; }
    for (int i = 0; i < accepted_count; ++i) { o.licensed[i] = drafts[i]; }
    o.licensed[accepted_count] = terminal_token;

    const int produced = accepted_count + 1;
    *o.licensed_count  = produced;
    *o.accepted        = accepted_count;
    *o.anchor          = terminal_token;
    *o.length          = (in_length != nullptr ? *in_length : *o.length) + produced;
    if (config.token_counts != nullptr) {
        for (int i = 0; i < produced; ++i) { atomicAdd(&config.token_counts[o.licensed[i]], 1); }
    }
}

__launch_bounds__(kSamplerBlock) __global__ void speculative_batched_partial_topk_kernel(
    const float* logits, SpecAcceptBatchArgs args, std::int32_t token_domain,
    std::int32_t physical_rows, std::int32_t k, std::int32_t num_tiles,
    SamplingWorkspace workspace_base, std::size_t slice_bytes) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.z);
    // Every early exit waits first: a CTA that exits without pdl_wait() lets this grid complete
    // before its predecessor, and a round whose entries are all skipped would then let the
    // dependents (which wait only on this grid) run ahead of the greedy verdicts.
    if (args.skip != nullptr && args.skip[b] != 0) {
        pdl_wait();
        return;
    }
    const std::int32_t* drafts = args.drafts + static_cast<std::int64_t>(b) * args.drafts_stride;
    int extent                 = args.extent[b];
    extent                     = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) {
        pdl_wait();
        return;
    }
    const SamplingConfig cfg = *args.configs[b];
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    const bool relaxed       = cfg.spec_relaxed_tau > 0.0f;
    if (greedy && !penalties && !relaxed) {
        pdl_wait();
        return;
    }
    const SamplingWorkspace workspace = entry_workspace(workspace_base, slice_bytes, b);
    if (tile == 0 && threadIdx.x == 0) {
        workspace.group_done[col] = 0;
        if (col == 0) { *workspace.speculative_finalize_count = 0; }
    }

    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int cap           = (greedy && !relaxed) ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base = (static_cast<std::int64_t>(b) * (k + 1) + col) * physical_rows;
    const int tile_len      = ((token_domain + num_tiles - 1) / num_tiles + 3) & ~3;
    const int t_begin       = tile * tile_len;
    const int t_end         = min(token_domain, t_begin + tile_len);

    pdl_wait();
    const float* row = pdl_coherent(logits) + base;

    if (greedy && !relaxed) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int v = t_begin + static_cast<int>(threadIdx.x); v < t_end; v += kSamplerBlock) {
            const float raw      = row[v];
            const float adjusted = sampling_adjusted_logit(raw, v, cfg, drafts, col);
            const unsigned long long key = sampling_sort_key(adjusted, v);
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        pdl_trigger();
        if (threadIdx.x == 0) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, 0)] = best;
        }
        return;
    }

    auto adjust_fn = [&](float raw, int v) -> float {
        return penalties ? sampling_adjusted_logit(raw, v, cfg, drafts, col) : raw;
    };
    unsigned long long merged = 0ull;
    if (!sampling_tile_top20_fast(row, t_begin, t_end, cap, static_cast<int>(threadIdx.x), warp,
                                  lane, penalties, adjust_fn, merged)) {
        const bool allow_prefilter =
            !penalties || (cfg.presence_penalty >= 0.0f && cfg.frequency_penalty >= 0.0f);
        const unsigned long long top20 = sampling_scan_tile_top20<kSamplerBlock>(
            row, t_begin, t_end, cap, warp, lane, allow_prefilter, adjust_fn);
        __shared__ unsigned long long smem[kSamplerBlock / 32][kSamplerCandidateCap];
        merged = sampling_block_merge_top20<kSamplerBlock / 32>(top20, cap, warp, lane, smem);
    }
    pdl_trigger();
    if (warp == 0 && lane < cap) {
        workspace.partial_keys[sampling_partial_offset(workspace, col, tile, lane)] = merged;
    }
}

__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_batched_group_finalize_kernel(
    SpecAcceptBatchArgs args, std::int32_t token_domain, std::int32_t k, std::int32_t num_tiles,
    SamplingWorkspace workspace_base, std::size_t slice_bytes) {
    const int col = static_cast<int>(blockIdx.y);
    const int b   = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    // Early exits wait first (see the partial top-k kernel).
    if (args.skip != nullptr && args.skip[b] != 0) {
        pdl_wait();
        return;
    }
    const std::int32_t* drafts = args.drafts + static_cast<std::int64_t>(b) * args.drafts_stride;
    int extent                 = args.extent[b];
    extent                     = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) {
        pdl_wait();
        return;
    }
    const SamplingConfig cfg = *args.configs[b];
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    const bool relaxed       = cfg.spec_relaxed_tau > 0.0f;
    // Raw greedy entries must be marked in args.skip (their verdict comes from the argmax).
    if (greedy && !penalties && !relaxed) {
        pdl_wait();
        return;
    }
    const SamplingWorkspace workspace = entry_workspace(workspace_base, slice_bytes, b);
    const EntryOut out                = entry_out(args, b);
    const std::int32_t* in_length     = args.in_length != nullptr ? args.in_length + b : nullptr;
    const DraftDistribution* draft_dist =
        args.dists != nullptr ? args.dists[b] : nullptr;
    const std::int32_t* draft_kind = args.draft_kind != nullptr ? args.draft_kind + b : nullptr;

    pdl_wait();
    const unsigned long long* partial_keys = pdl_coherent(workspace.partial_keys);

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cap  = (greedy && !relaxed) ? 1 : sampling_candidate_cap(cfg, token_domain);

    if (greedy && !relaxed) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];
        unsigned long long best = 0ull;
        for (int t = tid; t < num_tiles; t += kSamplerGroupBlock) {
            const unsigned long long key =
                partial_keys[sampling_partial_offset(workspace, col, t, 0)];
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            cand_val[0] = sampling_key_float(best);
            cand_idx[0] = sampling_key_index(best);
        }
        __syncthreads();
    } else {
        unsigned long long top20 = 0ull;
        for (int t = warp; t < num_tiles; t += (kSamplerGroupBlock / 32)) {
            const unsigned long long cand =
                (lane < cap) ? partial_keys[sampling_partial_offset(workspace, col, t, lane)]
                             : 0ull;
            top20 = sampling_warp_merge_top20(top20, cand, cap, lane);
        }
        __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
        const unsigned long long merged =
            sampling_block_merge_top20<kSamplerGroupBlock / 32>(top20, cap, warp, lane, smem);
        if (warp == 0 && lane < cap) {
            cand_val[lane] = sampling_key_float(merged);
            cand_idx[lane] = sampling_key_index(merged);
        }
        __syncthreads();
    }
    pdl_trigger();

    if (greedy && !relaxed) {
        if (tid == 0) {
            workspace.dist_idx[sampling_dist_offset(col, 0)] = cand_idx[0];
            workspace.group_done[col]                        = 0;
            __threadfence();
            const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
            if (done_cols == extent + 1) {
                __threadfence();
                int a     = 0;
                int tstar = 0;
                for (int i = 0; i <= extent; ++i) {
                    const int selected = workspace.dist_idx[sampling_dist_offset(i, 0)];
                    if (i < extent && selected == drafts[i]) {
                        a = i + 1;
                        continue;
                    }
                    tstar = selected;
                    break;
                }
                batched_store_accept_result(drafts, k, a, tstar, in_length, out, cfg);
                *workspace.speculative_finalize_count = 0;
            }
        }
        return;
    }

    SamplingConfig norm_cfg = cfg;
    if (greedy) {
        norm_cfg.temperature = 1.0f;
        norm_cfg.top_p       = 1.0f;
        norm_cfg.min_p       = 0.0f;
    }
    sampling_normalize_support(norm_cfg, cand_val, cand_idx, prob, &n_support, cap);

    if (tid == 0) {
        workspace.dist_support[col] = n_support;
        for (int j = 0; j < n_support; ++j) {
            const int off            = sampling_dist_offset(col, j);
            workspace.dist_idx[off]  = cand_idx[j];
            workspace.dist_prob[off] = prob[j];
        }
        workspace.group_done[col] = 0;
        __threadfence();
        const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
        if (done_cols == extent + 1) {
            __threadfence();
            const int L        = in_length != nullptr ? *in_length : *out.length;
            const bool coupled = draft_dist != nullptr && draft_kind != nullptr && *draft_kind != 0;
            int a              = 0;
            int tstar          = 0;
            if (greedy) {
                const float ratio_min = expf(-cfg.spec_relaxed_tau);
                for (int i = 0; i <= extent; ++i) {
                    const int n            = workspace.dist_support[i];
                    const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(i, 0);
                    const float* dist_prob = workspace.dist_prob + sampling_dist_offset(i, 0);
                    if (i < extent) {
                        const int d = drafts[i];
                        if (d == dist_idx[0]) {
                            a = i + 1;
                            continue;
                        }
                        float H = 0.0f;
                        for (int j = 0; j < n; ++j) {
                            const float pj = dist_prob[j];
                            if (pj > 1e-12f) H -= pj * __logf(pj);
                        }
                        if (H >= cfg.spec_relaxed_entropy) {
                            float pd = 0.0f;
                            for (int j = 0; j < n; ++j) {
                                if (dist_idx[j] == d) {
                                    pd = dist_prob[j];
                                    break;
                                }
                            }
                            if (pd > 0.0f && pd >= dist_prob[0] * ratio_min) {
                                a = i + 1;
                                continue;
                            }
                        }
                        tstar = dist_idx[0];
                        break;
                    }
                    tstar = dist_idx[0];
                }
            } else if (extent == 0 && args.positions != nullptr) {
                // No live drafts: 2.1 runs a T = 1 decode step, i.e. sample() at the row's
                // position with purpose Decode (and its inverse-CDF walk), not a bonus draw.
                const int n            = workspace.dist_support[0];
                const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(0, 0);
                const float* dist_prob = workspace.dist_prob + sampling_dist_offset(0, 0);
                const int pos = args.positions[static_cast<std::int64_t>(b) * args.positions_stride];
                const float u = sampling_uniform(cfg.seed, pos, kSamplePurposeDecode, 0u);
                float acc     = 0.0f;
                tstar         = dist_idx[n - 1];
                for (int j = 0; j < n; ++j) {
                    acc += dist_prob[j];
                    if (u < acc) {
                        tstar = dist_idx[j];
                        break;
                    }
                }
            } else {
                const float relax_boost = relaxed ? expf(cfg.spec_relaxed_tau) : 1.0f;
                for (int i = 0; i <= extent; ++i) {
                    const int n            = workspace.dist_support[i];
                    const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(i, 0);
                    const float* dist_prob = workspace.dist_prob + sampling_dist_offset(i, 0);
                    if (i < extent) {
                        const int d = drafts[i];
                        float pd    = 0.0f;
                        for (int j = 0; j < n; ++j) {
                            if (dist_idx[j] == d) {
                                pd = dist_prob[j];
                                break;
                            }
                        }
                        const DraftDistribution* q = nullptr;
                        float qd                   = 1.0f;
                        if (coupled) {
                            const DraftDistribution& dd = draft_dist[i];
                            const int q_n = dd.n < kDraftSupport ? dd.n : kDraftSupport;
                            for (int j = 0; j < q_n; ++j) {
                                if (dd.ids[j] == d && dd.probs[j] > 0.0f) {
                                    q  = &dd;
                                    qd = dd.probs[j];
                                    break;
                                }
                            }
                        }
                        float accept_scale = 1.0f;
                        if (relaxed && pd > 0.0f) {
                            float H = 0.0f;
                            for (int j = 0; j < n; ++j) {
                                const float pj = dist_prob[j];
                                if (pj > 1e-12f) H -= pj * __logf(pj);
                            }
                            if (H >= cfg.spec_relaxed_entropy) {
                                accept_scale = relax_boost;
                            }
                        }
                        const float u = sampling_uniform(cfg.seed, L + i + 1,
                                                         kSamplePurposeSpeculativeAccept, 0u);
                        if (u * qd < pd * accept_scale) {
                            a = i + 1;
                            continue;
                        }
                        const float ur = sampling_uniform(cfg.seed, L + i + 1,
                                                          kSamplePurposeSpeculativeCorrection, 0u);
                        tstar = q != nullptr
                                    ? sampling_pick_residual(
                                          dist_idx, dist_prob, n, q->ids, q->probs,
                                          q->n < kDraftSupport ? q->n : kDraftSupport, ur)
                                    : sampling_pick_from_support(dist_idx, dist_prob, n, d, ur);
                        break;
                    }
                    const float u = sampling_uniform(cfg.seed, L + extent + 1,
                                                     kSamplePurposeSpeculativeBonus, 0u);
                    tstar = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
                }
            }
            batched_store_accept_result(drafts, k, a, tstar, in_length, out, cfg);
            *workspace.speculative_finalize_count = 0;
        }
    }
}

std::size_t slice_bytes_for(std::int32_t token_domain, std::int32_t W) {
    const std::size_t bytes = make_sampling_workspace_layout(token_domain, W).bytes;
    return (bytes + 255) / 256 * 256;
}

} // namespace

std::size_t speculative_accept_batched_workspace_bytes(std::int32_t token_domain, std::int32_t B,
                                                       std::int32_t W) {
    if (B < 1 || W < 1 || !sampler_route_ok(token_domain, W)) {
        throw std::invalid_argument(
            "speculative_accept_batched_workspace_bytes: token_domain must be in (256, 248320], "
            "B >= 1 and W in [1, 16]");
    }
    return slice_bytes_for(token_domain, W) * static_cast<std::size_t>(B);
}

void speculative_accept_batched(const float* logits, std::int32_t B, std::int32_t W,
                                std::int32_t token_domain, const SpecAcceptBatchArgs& args,
                                void* workspace, std::size_t workspace_bytes,
                                cudaStream_t stream) {
    if (B < 1 || B > 65535 || W < 1 || token_domain > dims::kVocab ||
        !sampler_route_ok(token_domain, W)) {
        throw std::invalid_argument(
            "speculative_accept_batched: token_domain must be in (256, 248320], B >= 1 and W in "
            "[1, 16]");
    }
    if (args.drafts == nullptr || args.extent == nullptr || args.configs == nullptr ||
        args.licensed == nullptr || args.licensed_count == nullptr || args.accepted == nullptr ||
        args.anchor == nullptr || args.length == nullptr || args.drafts_stride < W - 1) {
        throw std::invalid_argument("speculative_accept_batched: missing argument arrays");
    }
    const std::size_t slice = slice_bytes_for(token_domain, W);
    if (workspace == nullptr || workspace_bytes < slice * static_cast<std::size_t>(B)) {
        throw std::invalid_argument("speculative_accept_batched: workspace too small");
    }
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, W);
    const SamplingWorkspace base         = layout.bind(workspace);
    const std::int32_t num_tiles         = sampler_num_tiles(token_domain, W);
    const std::int32_t k                 = W - 1;
    const dim3 partial_grid(static_cast<unsigned int>(num_tiles), static_cast<unsigned int>(W),
                            static_cast<unsigned int>(B));
    CUDA_CHECK(pdl_launch(speculative_batched_partial_topk_kernel, partial_grid,
                          dim3(kSamplerBlock), 0, stream, logits, args, token_domain, dims::kVocab,
                          k, num_tiles, base, slice));
    const dim3 final_grid(1u, static_cast<unsigned int>(W), static_cast<unsigned int>(B));
    CUDA_CHECK(pdl_launch(speculative_batched_group_finalize_kernel, final_grid,
                          dim3(kSamplerGroupBlock), 0, stream, args, token_domain, k, num_tiles,
                          base, slice));
}

} // namespace qwengine::kernels
