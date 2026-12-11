#include "model/forward.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/loop/loop_ops.h"
#include "kernels/mtp/mtp.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "kernels/vision/vision.h"
#include "model/step_kernels.h"

#include <algorithm>
#include <stdexcept>

namespace qwengine::model {
namespace k = qwengine::kernels;

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

k::Fp8RowWeight fp8(const Fp8Weight& w) { return {w.codes, w.scales, w.n, w.k}; }
k::Bf16Weight bf16(const Bf16Weight& w) { return {w.data, w.n, w.k}; }

}  // namespace

Forward::Forward(const ForwardContext& ctx) : ctx_(ctx) {
    if (!ctx_.weights || !ctx_.state || !ctx_.ws || !ctx_.cublas) {
        throw std::invalid_argument("Forward: weights, state, workspace and cublas are required");
    }
    if (ctx_.dense_bf16 && !ctx_.weights->has_bf16()) {
        throw std::invalid_argument("Forward: dense_bf16 requires BF16 weight copies");
    }
    if (ctx_.bg_stream) {
        check(cudaEventCreateWithFlags(&bg_fork_, cudaEventDisableTiming), "bg fork event");
        check(cudaEventCreateWithFlags(&bg_join_, cudaEventDisableTiming), "bg join event");
    }
    if (ctx_.aux_stream && !ctx_.dense_bf16 && ctx_.fp8_path != k::Fp8LinearPath::A8) {
        check(cudaEventCreateWithFlags(&aux_fork_, cudaEventDisableTiming), "aux fork event");
        check(cudaEventCreateWithFlags(&aux_join_, cudaEventDisableTiming), "aux join event");
    }
}

Forward::~Forward() {
    if (bg_fork_) cudaEventDestroy(bg_fork_);
    if (bg_join_) cudaEventDestroy(bg_join_);
    if (aux_fork_) cudaEventDestroy(aux_fork_);
    if (aux_join_) cudaEventDestroy(aux_join_);
}

cudaStream_t Forward::fork_background(cudaStream_t s) {
    if (!bg_fork_) return nullptr;
    check(cudaEventRecord(bg_fork_, s), "bg fork");
    check(cudaStreamWaitEvent(ctx_.bg_stream, bg_fork_, 0), "bg fork wait");
    bg_pending_ = true;
    return ctx_.bg_stream;
}

void Forward::join_background(cudaStream_t s) {
    if (!bg_pending_) return;
    check(cudaEventRecord(bg_join_, ctx_.bg_stream), "bg join");
    check(cudaStreamWaitEvent(s, bg_join_, 0), "bg join wait");
    bg_pending_ = false;
}

cudaStream_t Forward::fork_aux_stream(cudaStream_t s) {
    if (!aux_fork_ || !ctx_.aux_stream || ctx_.aux_stream == s) return nullptr;
    check(cudaEventRecord(aux_fork_, s), "aux fork");
    check(cudaStreamWaitEvent(ctx_.aux_stream, aux_fork_, 0), "aux fork wait");
    return ctx_.aux_stream;
}

cudaStream_t Forward::fork_aux(const StepIo& io, cudaStream_t s) {
    if (io.pass == Pass::Prefill) return nullptr;
    return fork_aux_stream(s);
}

void Forward::join_aux(cudaStream_t s) {
    check(cudaEventRecord(aux_join_, ctx_.aux_stream), "aux join");
    check(cudaStreamWaitEvent(s, aux_join_, 0), "aux join wait");
}

void Forward::dense(const __nv_bfloat16* x, int32_t T, const Fp8Weight& w,
                    const k::LinearEpilogueParams& ep, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    if (ctx_.dense_bf16) {
        k::linear_bf16(x, T, {w.bf16, w.n, w.k}, ep, ctx_.cublas, ws.linear_ws, ws.linear_ws_bytes, s);
    } else {
        const k::Fp8LinearPath path = w.n == dims::kVocab ? k::Fp8LinearPath::Auto : ctx_.fp8_path;
        k::linear_fp8(x, T, fp8(w), ep, ws.linear_ws, ws.linear_ws_bytes, s, path);
    }
}

void Forward::dense(const __nv_bfloat16* x, int32_t T, const Bf16Weight& w,
                    const k::LinearEpilogueParams& ep, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    k::linear_bf16(x, T, bf16(w), ep, ctx_.cublas, ws.linear_ws, ws.linear_ws_bytes, s);
}

void Forward::embed(const StepIo& io, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    k::embed_gather(ctx_.weights->embedding().device, io.tokens, io.T, ws.X, nullptr, s);
    if (io.vision_count > 0 && io.vision_embeds != nullptr && io.vision_chunk_pos != nullptr) {
        k::vision_embed_scatter(io.vision_embeds, io.vision_chunk_pos, io.vision_count, ws.X, s);
    }
}

void Forward::gr_front(const float* X, int32_t T, const float* hc_norm,
                       const __nv_bfloat16* inject, const Fp8Weight& down, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    // Hopper/Blackwell uses 4-CTA cluster gr_norm_down for T <= 16. Pre-sm_90 GPUs without
    // clusters use single-CTA gr_norm_down for T <= 2 (saves 80 launches/step) and unfused
    // gr_norm + kFp8N256K8192 for T >= 3 (avoids multi-token register/L2 pressure).
    const int32_t max_fused = current_device_supports_cluster() ? k::kGrNormDownMaxTokens : 2;
    if (!ctx_.dense_bf16 && ctx_.fp8_path != k::Fp8LinearPath::A8 && T <= max_fused) {
        k::gr_norm_down(X, T, hc_norm, inject, down.codes, down.scales, ws.Xn,
                        inject ? ws.inj : nullptr, ws.r, s);
        return;
    }
    k::gr_norm(X, T, hc_norm, inject, ws.Xn, inject ? ws.inj : nullptr, s);
    dense(ws.Xn, T, down, k::linear_silu_quarter(ws.r), s);
}

void Forward::gr_read(const GrWeights& w, const float* X, int32_t T, cudaStream_t s,
                      bool skip_norm) {
    Workspace& ws = *ctx_.ws;
    if (skip_norm) {
        dense(ws.Xn, T, w.down, k::linear_silu_quarter(ws.r), s);
    } else {
        gr_front(X, T, w.hc_norm.data, w.inject.data, w.down, s);
    }
    dense(ws.r, T, w.up, k::linear_gr_mix(ws.mix, ws.Xn), s);
}

void Forward::final_mixer(const MixerWeights& w, const float* X, int32_t rows,
                          __nv_bfloat16* mix_out, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    gr_front(X, rows, w.hc_norm.data, nullptr, w.down, s);
    dense(ws.r, rows, w.up, k::linear_gr_mix(mix_out, ws.Xn), s);
}

void Forward::lm_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s) {
    if (rows > ctx_.ws->options.logit_rows) throw std::invalid_argument("lm_head: too many rows");
    dense(mix, rows, ctx_.weights->lm_head(), k::linear_store_f32(logits), s);
}

void Forward::draft_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s) {
    if (rows > ctx_.ws->options.logit_rows) throw std::invalid_argument("draft_head: too many rows");
    if (!ctx_.weights->draft_head().codes) throw std::logic_error("draft_head: no draft vocabulary");
    dense(mix, rows, ctx_.weights->draft_head(), k::linear_store_f32(logits), s);
}

void Forward::ple(const StepIo& io, cudaStream_t s) {
    Workspace& ws       = *ctx_.ws;
    const PleWeights& w = ctx_.weights->ple();
    if (ctx_.ple_device_table.data != nullptr) {
        k::ple_gather_dequant(ctx_.ple_device_table, io.tokens, io.T, io.ple_history_dev,
                              io.ple_prev1, io.ple_prev2, ws.E, s);
    } else if (ctx_.ple_int4) {
        k::ple_dequant_int4(ctx_.ple_rows, io.T, ctx_.ple_weight_scale, ws.E, s);
    } else {
        const uint8_t* rows = io.ple_rows ? io.ple_rows : ctx_.ple_rows;
        k::ple_dequant(rows, io.T, ctx_.ple_weight_scale, ws.E, s);
        if (io.ple_done) check(cudaEventRecord(io.ple_done, s), "ple_done record");
    }
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        dense(ws.E, io.T, w.value, k::linear_store_bf16(ws.V), aux);
    }
    dense(ws.E, io.T, w.key, k::linear_store_bf16(ws.K), s);
    if (aux) {
        join_aux(s);
    } else {
        dense(ws.E, io.T, w.value, k::linear_store_bf16(ws.V), s);
    }
    const k::PleMixWeights mw{w.norm_key.data, w.norm_query.data, w.norm_conv.data, w.conv.data};
    k::ple_mix(ws.X, ws.K, ws.V, mw, ctx_.state->ple_conv_state(), ws.c_record, io.T,
               /*commit_state=*/io.pass != Pass::Verify, ws.ple_ws, ws.ple_ws_bytes, s);
}

void Forward::gdn(int32_t l, const StepIo& io, cudaStream_t s, int32_t loop_pass) {
    Workspace& ws       = *ctx_.ws;
    ModelState& st      = *ctx_.state;
    const GdnWeights& w = ctx_.weights->layer(l).gdn;
    const int32_t gi    = dims::gdn_index(l);
    const int32_t T     = io.T;
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), aux);
        k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, aux);
    }
    dense(ws.mix, T, w.qkvz, k::linear_store_bf16(ws.qkvz), s);
    switch (io.pass) {
    case Pass::Prefill: {
        // Overlap w.ab + gdn_gating on aux_stream with gdn_conv_prefill on main stream;
        // gdn_conv_prefill does not touch ws.linear_ws, ws.ab, ws.g, or ws.beta.
        const cudaStream_t pf_aux = (T > 64) ? fork_aux_stream(s) : nullptr;
        if (pf_aux) {
            dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), pf_aux);
            k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, pf_aux);
        } else {
            dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), s);
        }
        k::gdn_conv_prefill(ws.qkvz, w.conv.data, st.gdn_conv(gi, loop_pass),
                            st.gdn_conv(gi, loop_pass), ws.conv_out, T, s);
        if (pf_aux) {
            join_aux(s);
        } else {
            k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s);
        }
        k::gdn_prefill(ws.conv_out, ws.g, ws.beta, st.gdn_recurrent(gi, loop_pass),
                       st.gdn_recurrent(gi, loop_pass), ws.core, T, ws.gdn_ws, ws.gdn_ws_bytes, s);
        break;
    }
    case Pass::Decode:
        if (!aux) dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), s);
        k::gdn_conv_decode(ws.qkvz, w.conv.data, st.gdn_pool(loop_pass), gi, st.gdn_control(),
                           ws.conv_out, s);
        if (aux) join_aux(s);
        else k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s);
        k::gdn_recurrent_decode(ws.conv_out, ws.g, ws.beta, st.gdn_pool(loop_pass), gi,
                                st.gdn_control(), ws.core, s);
        break;
    case Pass::Verify:
        if (!aux) dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), s);
        k::gdn_conv_record(ws.qkvz, w.conv.data, st.gdn_pool(loop_pass), gi, st.gdn_control(),
                           st.gdn_records(loop_pass), T, ws.conv_out, s);
        if (aux) join_aux(s);
        else k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s);
        k::gdn_recurrent_record(ws.conv_out, ws.g, ws.beta, st.gdn_pool(loop_pass), gi,
                                st.gdn_control(), st.gdn_records(loop_pass), T, ws.core, s);
        break;
    }
    k::gdn_out_norm(ws.core, ws.qkvz + dims::kGdnConvChannels, dims::kGdnQkvzRows, w.norm.data,
                    ws.normed, T, s);
    if (proj_in_hook_ && io.pass == Pass::Prefill) {
        check(cudaStreamSynchronize(s), "proj_in_hook gdn");
        proj_in_hook_(l, 0, ws.normed, dims::kGdnValueDim, T);
    }
    const bool ablate_attn = ctx_.ablation && ctx_.ablation->dir_attn && ctx_.ablation->w_attn &&
                             (io.pass != Pass::Prefill || ((ctx_.ablation->attn_mask >> l) & 1ull));
    if (ablate_attn) {
        check(cudaMemsetAsync(ws.X_mtp, 0,
                              std::size_t(T) * dims::kStreamHidden * sizeof(float), s),
              "gdn ablate zero");
        dense(ws.normed, T, w.out, k::linear_gr_write(ws.X_mtp, ws.inj), s);
        step_ablate_delta_add(
            ws.X, ws.X_mtp, ctx_.ablation->dir_attn + std::size_t(l) * dims::kHidden,
            ctx_.ablation->w_attn + l, T, s,
            ctx_.ablation->dir2_attn ? ctx_.ablation->dir2_attn + std::size_t(l) * dims::kHidden : nullptr,
            ctx_.ablation->w2_attn ? ctx_.ablation->w2_attn + l : nullptr);
    } else {
        dense(ws.normed, T, w.out, k::linear_gr_write(ws.X, ws.inj), s);
    }
}

void Forward::qsa(const QsaWeights& w, int32_t cache, int32_t layer_idx, float* X, const StepIo& io,
                  cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const QsaLayerState& st = ctx_.state->qsa(cache);
    const int32_t T         = io.T;
    const int32_t max_blocks = io.pass == Pass::Prefill
                                   ? std::max<int32_t>(1, (io.last_position + 1) / 4)
                                   : ctx_.state->max_blocks();
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), aux);
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, aux, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev);
        k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, T, max_blocks, ws.score_ws,
                              ws.score_ws_bytes, ws.selected, ws.counts, aux);
    }
    dense(ws.mix, T, w.qkv, k::linear_store_bf16(ws.qkv), s);
    const cudaStream_t pf_aux =
        (!aux && io.pass == Pass::Prefill && T > 64) ? fork_aux_stream(s) : nullptr;
    if (pf_aux) {
        // Overlap indexer branch (idx_qk + prepare + score_topk) on aux_stream with
        // qsa_qk_norm_rope_kv_append on main stream; buffers and ws.linear_ws are disjoint.
        dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), pf_aux);
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, pf_aux, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev);
        k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, T, max_blocks, ws.score_ws,
                              ws.score_ws_bytes, ws.selected, ws.counts, pf_aux);
    } else if (!aux) {
        dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    }
    k::qsa_qk_norm_rope_kv_append(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T, ws.q,
                                  ws.k, s, io.mrope_pos, io.mrope_ld, io.rope_delta_dev);
    if (aux || pf_aux) {
        join_aux(s);
    } else {
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, s, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev);
        k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, T, max_blocks, ws.score_ws,
                              ws.score_ws_bytes, ws.selected, ws.counts, s);
    }
    k::qsa_attention(st.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, T, ws.attn_ws,
                     ws.attn_ws_bytes, ws.attn, s);
    if (proj_in_hook_ && io.pass == Pass::Prefill && layer_idx >= 0) {
        check(cudaStreamSynchronize(s), "proj_in_hook qsa");
        proj_in_hook_(layer_idx, 0, ws.attn, dims::kQsaAttnOut, T);
    }
    const bool ablate_attn = layer_idx >= 0 && ctx_.ablation && ctx_.ablation->dir_attn &&
                             ctx_.ablation->w_attn &&
                             (io.pass != Pass::Prefill || ((ctx_.ablation->attn_mask >> layer_idx) & 1ull));
    if (ablate_attn) {
        check(cudaMemsetAsync(ws.X_mtp, 0,
                              std::size_t(T) * dims::kStreamHidden * sizeof(float), s),
              "qsa ablate zero");
        dense(ws.attn, T, w.o, k::linear_gr_write(ws.X_mtp, ws.inj), s);
        step_ablate_delta_add(
            X, ws.X_mtp, ctx_.ablation->dir_attn + std::size_t(layer_idx) * dims::kHidden,
            ctx_.ablation->w_attn + layer_idx, T, s,
            ctx_.ablation->dir2_attn ? ctx_.ablation->dir2_attn + std::size_t(layer_idx) * dims::kHidden : nullptr,
            ctx_.ablation->w2_attn ? ctx_.ablation->w2_attn + layer_idx : nullptr);
    } else {
        dense(ws.attn, T, w.o, k::linear_gr_write(X, ws.inj), s);
    }
}

void Forward::moe(const MoeWeights& w, int32_t l, float* X, const StepIo& io, cudaStream_t s,
                  const GrWeights* next_attn_gr) {
    Workspace& ws = *ctx_.ws;
    const int32_t T = io.T;
    const bool mtp = l < 0;
    const k::Nvfp4Experts& exp = mtp ? ctx_.weights->mtp().experts : ctx_.weights->layer(l).experts;
    const bool ablate_mlp =
        !mtp && ctx_.ablation && ctx_.ablation->dir_mlp && ctx_.ablation->w_mlp &&
        (io.pass != Pass::Prefill || ((ctx_.ablation->mlp_mask >> l) & 1ull));
    float* target_X = X;
    if (ablate_mlp) {
        check(cudaMemsetAsync(ws.X_mtp, 0,
                              std::size_t(T) * dims::kStreamHidden * sizeof(float), s),
              "moe ablate zero");
        target_X = ws.X_mtp;
    }
    dense(ws.mix, T, w.router, k::linear_store_f32(ws.router), s);
    if (io.pass == Pass::Prefill) {
        dense(ws.mix, T, w.shared_gate_up, k::linear_swiglu(ws.shared_h), s);
        if (proj_in_hook_ && !mtp) {
            check(cudaStreamSynchronize(s), "proj_in_hook shared");
            proj_in_hook_(l, 1, ws.shared_h, dims::kSharedInter, T);
        }
        dense(ws.shared_h, T, w.shared_down,
              k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterStride), s);
        k::MoeNextGrNorm next{};
        const k::MoeNextGrNorm* next_ptr = nullptr;
        if (next_attn_gr != nullptr && !ablate_mlp) {
            next.hc_norm = next_attn_gr->hc_norm.data;
            next.inject  = next_attn_gr->inject.data;
            next.Xn      = ws.Xn;
            next.inj_out = ws.inj;
            next_ptr     = &next;
        }
        k::moe_prefill(ws.mix, ws.router, dims::kRouterStride, T, exp, ws.y_shared, ws.inj, target_X,
                       ws.moe_prefill, s, next_ptr);
    } else {
        const cudaStream_t aux    = fork_aux(io, s);
        const cudaStream_t shared = aux ? aux : s;
        dense(ws.mix, T, w.shared_gate_up, k::linear_swiglu(ws.shared_h), shared);
        dense(ws.shared_h, T, w.shared_down,
              k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterStride),
              shared);
        k::moe_route_decode(ws.router, dims::kRouterStride, T, ws.moe_decode.idx, ws.moe_decode.wts,
                            s);
        k::moe_up_decode(ws.mix, T, ws.moe_decode.idx, exp, ws.moe_decode.act, /*pdl=*/true, s);
        if (aux) join_aux(s);
        k::moe_down_combine_decode(ws.moe_decode.act, T, ws.moe_decode.idx, ws.moe_decode.wts, exp,
                                   ws.y_shared, ws.inj, target_X, /*pdl=*/!ablate_mlp, s);
    }
    if (ablate_mlp) {
        step_ablate_delta_add(
            X, ws.X_mtp, ctx_.ablation->dir_mlp + std::size_t(l) * dims::kHidden,
            ctx_.ablation->w_mlp + l, T, s,
            ctx_.ablation->dir2_mlp ? ctx_.ablation->dir2_mlp + std::size_t(l) * dims::kHidden : nullptr,
            ctx_.ablation->w2_mlp ? ctx_.ablation->w2_mlp + l : nullptr);
    }
}

void Forward::layer(int32_t l, const StepIo& io, cudaStream_t s, int32_t loop_pass,
                    bool capture_dflash, bool skip_attn_gr_norm, const GrWeights* next_attn_gr) {
    Workspace& ws       = *ctx_.ws;
    const LayerWeights& L = ctx_.weights->layer(l);
    if (l == dims::kPleLayer && loop_pass == 0) ple(io, s);
    gr_read(L.attn_gr, ws.X, io.T, s, skip_attn_gr_norm);
    if (capture_dflash && ctx_.dflash && ctx_.dflash->loaded()) {
        const int32_t tap_slot = ctx_.dflash->tap_slot_for_layer(l);
        if (tap_slot >= 0) {
            const int32_t row_off = std::max<int32_t>(0, io.T - ws.dflash_max_ctx_rows);
            k::dflash_capture_tap(ws.mix, io.T, row_off, tap_slot, ws.dflash_feat, s);
        }
    }
    if (gr_read_hook_ && io.pass == Pass::Prefill) {
        check(cudaStreamSynchronize(s), "gr_read_hook attn");
        gr_read_hook_(l, 0, io.T);
    }
    if (L.qsa) {
        qsa(L.attn, ctx_.state->qsa_cache_index(l, loop_pass), l, ws.X, io, s);
    } else {
        gdn(l, io, s, loop_pass);
    }
    gr_read(L.mlp_gr, ws.X, io.T, s);
    if (gr_read_hook_ && io.pass == Pass::Prefill) {
        check(cudaStreamSynchronize(s), "gr_read_hook mlp");
        gr_read_hook_(l, 1, io.T);
    }
    moe(L.moe, l, ws.X, io, s, next_attn_gr);
}

void Forward::apply_loop_workspace_entry(int32_t pass_idx, int32_t T, cudaStream_t s) {
    Workspace& ws        = *ctx_.ws;
    const LoopWeights& lw = *ctx_.loop;
    const LoopConfig& lc  = lw.config();
    const auto& pw        = lw.entry_pass(pass_idx);
    k::loop_workspace_entry_prep(ws.loop_anchor, ws.loop_s_prev, lw.entry_norm_s_1p(),
                                 lw.entry_norm_a_1p(), pw.gs_tanh, lc.mul_ref_rms, T, ws.loop_cat,
                                 ws.X, s);
    dense(ws.loop_cat, T, lw.entry_a(), k::linear_store_bf16(ws.loop_mid), s);
    dense(ws.loop_mid, T, lw.entry_b(), k::linear_store_bf16(ws.loop_delta), s);
    k::loop_workspace_entry_finish(ws.loop_anchor, ws.X, ws.loop_delta, pw.gm_eff,
                                   lc.delta_rms_match, T, ws.X, s);
}

void Forward::apply_loop_mixer(const LoopMixerLayerWeights& m, int32_t pass_idx, int32_t T,
                               cudaStream_t s) {
    Workspace& ws       = *ctx_.ws;
    const LoopConfig& lc = ctx_.loop->config();
    const auto& pw       = m.passes.at(std::size_t(pass_idx - 1));
    k::loop_mixer_norm(ws.loop_s_prev, m.norm_1p, T, ws.loop_cat, s);
    dense(ws.loop_cat, T, m.mix_a, k::linear_store_bf16(ws.loop_mid), s);
    dense(ws.loop_mid, T, m.mix_b, k::linear_store_bf16(ws.loop_delta), s);
    k::loop_mixer_finish(ws.X, ws.loop_delta, pw.one_plus_dkappa_eff, pw.gamma_eff,
                         lc.delta_rms_match, T, s);
}

void Forward::all_layers(const StepIo& io, cudaStream_t s,
                         const std::function<void(int32_t)>& after_layer) {
    if (!ctx_.loop || !ctx_.loop->loaded()) {
        bool have_attn_norm = false;
        for (int32_t l = 0; l < dims::kLayers; ++l) {
            const bool ablate_mlp =
                ctx_.ablation && ctx_.ablation->dir_mlp && ctx_.ablation->w_mlp &&
                ((ctx_.ablation->mlp_mask >> l) & 1ull);
            const bool fuse_next =
                io.pass == Pass::Prefill && !after_layer && !gr_read_hook_ && !ablate_mlp &&
                io.T > k::kGrNormDownMaxTokens && (l + 1 < dims::kLayers) &&
                (l + 1 != dims::kPleLayer);
            const GrWeights* next_gr = fuse_next ? &ctx_.weights->layer(l + 1).attn_gr : nullptr;
            layer(l, io, s, /*loop_pass=*/0, /*capture_dflash=*/true, have_attn_norm, next_gr);
            have_attn_norm = fuse_next;
            if (after_layer) after_layer(l);
        }
        return;
    }

    Workspace& ws         = *ctx_.ws;
    const LoopWeights& lw = *ctx_.loop;
    const LoopConfig& lc  = lw.config();
    const int32_t cs      = lc.core_start;
    const int32_t ce      = lc.core_end;
    const int32_t P       = lc.num_passes;
    const std::size_t x_bytes = std::size_t(io.T) * dims::kStreamHidden * sizeof(float);

    // 1. Prelude [0, core_start).
    for (int32_t l = 0; l < cs; ++l) {
        layer(l, io, s, /*loop_pass=*/0, /*capture_dflash=*/true);
        if (after_layer) after_layer(l);
    }

    // Save anchor = Prelude exit state.
    check(cudaMemcpyAsync(ws.loop_anchor, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
          "loop save anchor");

    // 2. Core pass 0 [core_start, core_end).
    for (int32_t l = cs; l < ce; ++l) {
        layer(l, io, s, /*loop_pass=*/0, /*capture_dflash=*/false);
    }
    check(cudaMemcpyAsync(ws.loop_s_prev, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
          "loop save s_prev 0");
    if (lc.loop_cd_omega != 0.0f && lc.loop_cd_ref_first && P > 2) {
        check(cudaMemcpyAsync(ws.loop_s_ref, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
              "loop save s_ref 0");
    }

    // 3. Extra core passes p = 1 .. P - 1.
    for (int32_t p = 1; p < P; ++p) {
        const bool last_pass = (p + 1 == P);
        apply_loop_workspace_entry(p, io.T, s);
        for (int32_t l = cs; l < ce; ++l) {
            if (const LoopMixerLayerWeights* m = lw.mixer_for_layer(l)) {
                apply_loop_mixer(*m, p, io.T, s);
            }
            layer(l, io, s, p, /*capture_dflash=*/last_pass);
            if (last_pass && after_layer) after_layer(l);
        }
        if (!last_pass) {
            check(cudaMemcpyAsync(ws.loop_s_prev, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
                  "loop save s_prev");
        }
    }

    // 4. Optional LoopCD-Hidden extrapolation right before Coda.
    if (lc.loop_cd_omega != 0.0f) {
        const float* s_ref = (lc.loop_cd_ref_first && P > 2) ? ws.loop_s_ref : ws.loop_s_prev;
        k::loop_cd_hidden(ws.X, s_ref, lc.loop_cd_omega, lc.loop_cd_rms_global, io.T, s);
    }

    // 5. Coda [core_end, kLayers).
    for (int32_t l = ce; l < dims::kLayers; ++l) {
        layer(l, io, s, /*loop_pass=*/0, /*capture_dflash=*/true);
        if (after_layer) after_layer(l);
    }
}

void Forward::mtp_layer_kv_prep(const float* x_src, const StepIo& io, cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const MtpWeights& m     = ctx_.weights->mtp();
    const QsaLayerState& st = ctx_.state->qsa(kMtpCache);
    if (!m.experts.w13) throw std::logic_error("MTP experts are not loaded");
    if (x_src == ws.X_mtp) throw std::invalid_argument("mtp_layer: x_src may not alias ws.X_mtp");
    const int32_t T        = io.T;
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, aux);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, aux);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), aux);
    }
    k::rmsnorm_bf16(x_src, T, dims::kStreamHidden, m.pre_fc_norm_hidden.data, ws.hid_n, s);
    dense(ws.hid_n, T * dims::kStreams, m.fc_hidden, k::linear_store_bf16(ws.h), s);
    if (aux) {
        join_aux(s);
    } else {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, s);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, s);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), s);
    }
    k::mtp_merge_streams(ws.h, ws.e, T, ws.X_mtp, s);
    gr_read(m.attn_gr, ws.X_mtp, T, s);
    const QsaWeights& w    = m.attn;
    const cudaStream_t aux2 = fork_aux(io, s);
    if (aux2) {
        dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), aux2);
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, aux2, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev);
    }
    dense(ws.mix, T, w.qkv, k::linear_store_bf16(ws.qkv), s);
    if (!aux2) dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    k::qsa_qk_norm_rope_kv_append(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T, ws.q,
                                  ws.k, s, io.mrope_pos, io.mrope_ld, io.rope_delta_dev);
    if (aux2) {
        join_aux(s);
    } else {
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, s, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev);
    }
}

void Forward::mtp_layer_finish_single(float* x_inout, const StepIo& io, cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const MtpWeights& m     = ctx_.weights->mtp();
    const QsaLayerState& st = ctx_.state->qsa(kMtpCache);
    const QsaWeights& w     = m.attn;
    const int32_t max_blocks = ctx_.state->max_blocks();
    k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, 1, max_blocks, ws.score_ws,
                          ws.score_ws_bytes, ws.selected, ws.counts, s);
    k::qsa_attention(st.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, 1, ws.attn_ws,
                     ws.attn_ws_bytes, ws.attn, s);
    dense(ws.attn, 1, w.o, k::linear_gr_write(x_inout, ws.inj), s);
    gr_read(m.mlp_gr, x_inout, 1, s);
    moe(m.moe, -1, x_inout, io, s);
}

void Forward::mtp_layer(const float* x_src, const StepIo& io, cudaStream_t s) {
    Workspace& ws       = *ctx_.ws;
    const MtpWeights& m = ctx_.weights->mtp();
    if (!m.experts.w13) throw std::logic_error("MTP experts are not loaded");
    if (x_src == ws.X_mtp) throw std::invalid_argument("mtp_layer: x_src may not alias ws.X_mtp");
    const int32_t T        = io.T;
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, aux);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, aux);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), aux);
    }
    k::rmsnorm_bf16(x_src, T, dims::kStreamHidden, m.pre_fc_norm_hidden.data, ws.hid_n, s);
    dense(ws.hid_n, T * dims::kStreams, m.fc_hidden, k::linear_store_bf16(ws.h), s);
    if (aux) {
        join_aux(s);
    } else {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, s);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, s);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), s);
    }
    k::mtp_merge_streams(ws.h, ws.e, T, ws.X_mtp, s);
    gr_read(m.attn_gr, ws.X_mtp, T, s);
    qsa(m.attn, kMtpCache, -1, ws.X_mtp, io, s);
    gr_read(m.mlp_gr, ws.X_mtp, T, s);
    moe(m.moe, -1, ws.X_mtp, io, s);
}

void Forward::mtp_layer_prefill(const float* x_src, const StepIo& io, cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const MtpWeights& m     = ctx_.weights->mtp();
    const QsaLayerState& st = ctx_.state->qsa(kMtpCache);
    if (!m.experts.w13) throw std::logic_error("MTP experts are not loaded");
    if (x_src == ws.X_mtp) throw std::invalid_argument("mtp_layer: x_src may not alias ws.X_mtp");
    const int32_t T = io.T;
    k::rmsnorm_bf16(x_src, T, dims::kStreamHidden, m.pre_fc_norm_hidden.data, ws.hid_n, s);
    dense(ws.hid_n, T * dims::kStreams, m.fc_hidden, k::linear_store_bf16(ws.h), s);
    k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, s);
    k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, s);
    dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), s);
    k::mtp_merge_streams(ws.h, ws.e, T, ws.X_mtp, s);
    gr_read(m.attn_gr, ws.X_mtp, T, s);
    // Prefill only needs MTP's KV cache and indexer state; attention/O/MLP/MoE outputs are unused.
    const QsaWeights& w = m.attn;
    dense(ws.mix, T, w.qkv, k::linear_store_bf16(ws.qkv), s);
    dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    k::qsa_qk_norm_rope_kv_append(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T, ws.q,
                                  ws.k, s);
    k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                       st.block_keys, ws.q_idx, s);
}

void Forward::dflash_context_materialize(int32_t T, const int32_t* pos0_dev,
                                         const int32_t* valid_count_dev, int32_t pos0_host,
                                         cudaStream_t s) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_context_materialize: DFlash2 is not loaded");
    }
    Workspace& ws            = *ctx_.ws;
    ModelState& st           = *ctx_.state;
    const DFlashWeights& df  = *ctx_.dflash;
    const DFlashConfig& cfg  = df.config();
    const int32_t T_mat      = std::min(T, ws.dflash_max_ctx_rows);
    const int32_t pos_start  = pos0_host + (T - T_mat);
    if (T_mat <= 0) return;

    dense(ws.dflash_feat, T_mat, df.fc(), k::linear_store_bf16(ws.dflash_ctx), s);
    k::dflash_rmsnorm_bf16(ws.dflash_ctx, df.hidden_norm(), T_mat, cfg.rms_norm_eps, ws.dflash_ctx,
                           s);
    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_ctx, T_mat, L.kv_proj, k::linear_store_bf16(ws.dflash_ctx_kv), s);
        k::dflash_context_kv_write(ws.dflash_ctx_kv, L.k_norm, pos0_dev, valid_count_dev, T_mat,
                                   pos_start, k::kDflashRingCapacity, cfg.rms_norm_eps,
                                   st.dflash_k_ring(l), st.dflash_v_ring(l), s);
    }
}

void Forward::dflash_draft_block(const int32_t* anchor_dev, const int32_t* pos0_dev,
                                 const int32_t* add_count_dev, const uint32_t* seq_dev,
                                 const k::SamplingConfig* sampling_cfg, int32_t* drafts_out,
                                 k::DraftDistribution* dists_out, bool use_draft_head,
                                 cudaStream_t s) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_draft_block: DFlash2 is not loaded");
    }
    Workspace& ws           = *ctx_.ws;
    ModelState& st          = *ctx_.state;
    const DFlashWeights& df = *ctx_.dflash;
    const DFlashConfig& cfg = df.config();
    constexpr int32_t B     = k::kDflashBlockSize;
    constexpr int32_t S     = k::kDflashDraftSlots;

    k::dflash_embed_block(ctx_.weights->embedding().device, anchor_dev, cfg.mask_token_id,
                          df.layer(0).input_layernorm, B, cfg.rms_norm_eps, ws.dflash_x,
                          ws.dflash_n, pos0_dev, add_count_dev, ws.dflash_frontier, s);

    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_n, B, L.attention_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.attention_conv.base_kernel, B,
                               ws.dflash_conv_in, s);
        dense(ws.dflash_conv_in, B, L.qkv_proj, k::linear_store_bf16(ws.dflash_qkv), s);
        k::dflash_qk_norm_rope(ws.dflash_qkv, L.q_norm, L.k_norm, ws.dflash_frontier, B,
                               cfg.rms_norm_eps, ws.dflash_q, ws.dflash_k, ws.dflash_v, s);
        k::dflash_swa_attention(ws.dflash_q, ws.dflash_k, ws.dflash_v, st.dflash_k_ring(l),
                                st.dflash_v_ring(l), ws.dflash_frontier, B, cfg.sliding_window,
                                k::kDflashRingCapacity, cfg.is_causal, ws.dflash_attn_out,
                                ws.dflash_attn_ws, s);
        dense(ws.dflash_attn_out, B, L.o_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                          L.attention_conv.base_kernel, ws.dflash_x,
                                          L.post_attention_layernorm, B, 0, cfg.rms_norm_eps,
                                          ws.dflash_n, s);

        dense(ws.dflash_n, B, L.mlp_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.mlp_conv.base_kernel, B,
                               ws.dflash_conv_in, s);
        dense(ws.dflash_conv_in, B, L.gate_up_proj, k::linear_swiglu(ws.dflash_mlp_h), s);
        dense(ws.dflash_mlp_h, B, L.down_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        const bool last_layer          = (l + 1 == k::kDflashLayers);
        const __nv_bfloat16* next_norm = last_layer ? df.norm() : df.layer(l + 1).input_layernorm;
        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                          L.mlp_conv.base_kernel, ws.dflash_x, next_norm, B,
                                          last_layer ? 1 : 0, cfg.rms_norm_eps, ws.dflash_n, s);
    }

    // ws.dflash_n[0..6] now holds the 7 final normalized mask hidden states.
    const bool use_short = use_draft_head && ctx_.weights->draft_head().codes != nullptr;
    const int32_t vocab  = use_short ? ctx_.weights->draft_head().n : dims::kVocab;
    const int32_t* idmap = use_short ? ctx_.weights->draft_vocab() : nullptr;

    StepIo fake_io;
    fake_io.pass           = Pass::Decode;
    const cudaStream_t aux = fork_aux(fake_io, s);
    auto launch_supp       = [&](cudaStream_t st_s) {
        if (ctx_.dense_bf16 && ctx_.weights->lm_head().bf16) {
            k::dflash_score_supplement_bf16(ws.dflash_n, S, ctx_.weights->lm_head().bf16,
                                            ws.dflash_supp_ids, ws.dflash_supp_count,
                                            ws.dflash_supp_logits, st_s);
        } else {
            k::dflash_score_supplement_fp8(ws.dflash_n, S, ctx_.weights->lm_head().codes,
                                           ctx_.weights->lm_head().scales, ws.dflash_supp_ids,
                                           ws.dflash_supp_count, ws.dflash_supp_logits, st_s);
        }
    };
    if (aux) {
        dense(ws.dflash_n, S, df.selector().hidden_projection, k::linear_store_f32(ws.dflash_g),
              aux);
        if (use_short) launch_supp(aux);
    }
    if (use_short) {
        draft_head(ws.dflash_n, S, ws.logits, s);
        if (!aux) {
            dense(ws.dflash_n, S, df.selector().hidden_projection,
                  k::linear_store_f32(ws.dflash_g), s);
            launch_supp(s);
        } else {
            join_aux(s);
        }
        k::dflash_topk16(ws.logits, S, vocab, idmap, ws.dflash_topk_ws, ws.dflash_topk_vals,
                         ws.dflash_topk_ids, s, ws.dflash_supp_logits, ws.dflash_supp_ids,
                         ws.dflash_supp_count);
    } else {
        lm_head(ws.dflash_n, S, ws.logits, s);
        k::dflash_topk16(ws.logits, S, vocab, idmap, ws.dflash_topk_ws, ws.dflash_topk_vals,
                         ws.dflash_topk_ids, s);
        if (aux) {
            join_aux(s);
        } else {
            dense(ws.dflash_n, S, df.selector().hidden_projection,
                  k::linear_store_f32(ws.dflash_g), s);
        }
    }
    k::dflash_select_candidates(ws.dflash_topk_vals, ws.dflash_topk_ids, ws.dflash_g,
                                df.selector().predecessor_codebook,
                                df.selector().successor_codebook, anchor_dev, ws.dflash_frontier,
                                seq_dev, sampling_cfg, S, drafts_out, dists_out, s);
}

}  // namespace qwengine::model
