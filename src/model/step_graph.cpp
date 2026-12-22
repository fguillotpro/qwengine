#include "model/step_graph.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/ple/ple.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace qwengine::model {
namespace k = qwengine::kernels;

namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

struct DevLayout {
    std::size_t in, out, scratch, dists, config, counts, x_ar, total;
};

DevLayout dev_layout() {
    DevLayout l{};
    std::size_t off = 0;
    l.in      = off; off = align_up(off + sizeof(StepInDev));
    l.out     = off; off = align_up(off + sizeof(StepOutDev));
    l.scratch = off; off = align_up(off + sizeof(StepScratch));
    l.dists   = off; off = align_up(off + sizeof(StepDraftDists));
    l.config  = off; off = align_up(off + sizeof(k::SamplingConfig));
    l.counts  = off; off = align_up(off + sizeof(int32_t) * dims::kVocab);
    l.x_ar    = off; off = align_up(off + sizeof(float) * dims::kStreamHidden);
    l.total   = off;
    return l;
}

constexpr int32_t kDraftPositionOffset = 2;

}  // namespace

StepRunner::StepRunner(ModelRuntime& rt, bool use_graphs, bool mtp, bool logit_diagnostics,
                       bool dflash)
    : rt_(rt),
      use_graphs_(use_graphs),
      mtp_(mtp),
      dflash_(dflash),
      dmtp_(dflash && rt.has_dmtp()),
      logit_diagnostics_(logit_diagnostics),
      step_slots_(static_cast<std::size_t>(std::max<int32_t>(1, rt.slot_count()))) {
    if (mtp_ && dflash_) {
        throw std::invalid_argument("StepRunner: MTP and DFlash2 are mutually exclusive");
    }
    if (mtp_ && !rt_.options().mtp) {
        throw std::invalid_argument("StepRunner: MTP requires runtime MTP");
    }
    if (dflash_ && !rt_.has_dflash() && !rt_.has_dmtp()) {
        throw std::invalid_argument("StepRunner: DFlash2 requires runtime DFlash2 or DMTP");
    }
    {
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            sms > 42) {
            bg_fold_ctas_ = std::max(128, sms - 42);
        }
    }
    const DevLayout l         = dev_layout();
    const std::size_t host_sz = align_up(sizeof(StepInDev)) + align_up(sizeof(StepOutDev)) + 64;
    for (auto& ss : step_slots_) {
        ss.dev = DeviceBuffer(l.total);
        ss.dev.fill(0);
        ss.host = MappedHostBuffer(host_sz);
        auto* ple_ready = reinterpret_cast<volatile uint32_t*>(
            static_cast<unsigned char*>(ss.host.data()) + align_up(sizeof(StepInDev)) +
            align_up(sizeof(StepOutDev)));
        *ple_ready = 0u;
    }
    if (const char* env = std::getenv("QWENGINE_ASYNC_PLE")) {
        async_ple_ = (std::atoi(env) != 0);
    }
    for (int32_t i = 0; i < static_cast<int32_t>(step_slots_.size()); ++i) {
        active_slot_ = i;
        bind_slot_ptrs(i);
        set_sampling(k::SamplingConfig{});
        step_slots_[static_cast<std::size_t>(i)].raw_greedy = raw_greedy_;
    }
    active_slot_ = 0;
    bind_slot_ptrs(0);
}

void StepRunner::bind_slot_ptrs(int32_t slot) {
    const DevLayout l = dev_layout();
    auto& ss          = step_slots_[static_cast<std::size_t>(slot)];
    auto* b           = static_cast<unsigned char*>(ss.dev.p);
    in_dev_           = reinterpret_cast<StepInDev*>(b + l.in);
    out_dev_          = reinterpret_cast<StepOutDev*>(b + l.out);
    scratch_          = reinterpret_cast<StepScratch*>(b + l.scratch);
    dists_            = reinterpret_cast<StepDraftDists*>(b + l.dists);
    config_dev_       = reinterpret_cast<k::SamplingConfig*>(b + l.config);
    token_counts_     = reinterpret_cast<int32_t*>(b + l.counts);
    x_ar_             = reinterpret_cast<float*>(b + l.x_ar);
    in_host_          = static_cast<StepInDev*>(ss.host.data());
    out_host_         = reinterpret_cast<StepOutDev*>(static_cast<unsigned char*>(ss.host.data()) +
                                                      align_up(sizeof(StepInDev)));
    ple_ready_host_   = reinterpret_cast<volatile uint32_t*>(
        static_cast<unsigned char*>(ss.host.data()) + align_up(sizeof(StepInDev)) +
        align_up(sizeof(StepOutDev)));
    in_mapped_        = static_cast<const StepInDev*>(ss.host.device_ptr());
    out_mapped_       = reinterpret_cast<StepOutDev*>(
        static_cast<unsigned char*>(ss.host.device_ptr()) + align_up(sizeof(StepInDev)));
    ple_ready_mapped_ = reinterpret_cast<const uint32_t*>(
        static_cast<unsigned char*>(ss.host.device_ptr()) + align_up(sizeof(StepInDev)) +
        align_up(sizeof(StepOutDev)));
    raw_greedy_     = ss.raw_greedy;
    ple_seq_        = ss.ple_seq;
    last_mtp_       = ss.last_mtp;
    last_mtp_count_ = ss.last_mtp_count;
}

void StepRunner::bind_slot(int32_t slot) {
    if (slot < 0 || slot >= static_cast<int32_t>(step_slots_.size())) {
        throw std::out_of_range("StepRunner::bind_slot: slot out of range");
    }
    if (slot == active_slot_) return;
    auto& cur          = step_slots_[static_cast<std::size_t>(active_slot_)];
    cur.raw_greedy     = raw_greedy_;
    cur.ple_seq        = ple_seq_;
    cur.last_mtp       = last_mtp_;
    cur.last_mtp_count = last_mtp_count_;
    active_slot_       = slot;
    bind_slot_ptrs(slot);
}

void StepRunner::set_sampling(const k::SamplingConfig& config) {
    raw_greedy_ = !(config.temperature > 0.0f) && config.presence_penalty == 0.0f &&
                  config.frequency_penalty == 0.0f && !(config.spec_relaxed_tau > 0.0f);
    k::SamplingConfig c = config;
    c.token_counts      = token_counts_;
    cudaStream_t s      = rt_.stream();
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaMemsetAsync(token_counts_, 0, sizeof(int32_t) * dims::kVocab, s));
    CUDA_CHECK(cudaMemcpyAsync(config_dev_, &c, sizeof(c), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
}

const k::SamplingConfig* StepRunner::sampling_config(int32_t slot) const {
    const auto& ss = step_slots_.at(static_cast<std::size_t>(slot));
    return reinterpret_cast<const k::SamplingConfig*>(static_cast<const unsigned char*>(ss.dev.p) +
                                                      dev_layout().config);
}

bool StepRunner::raw_greedy(int32_t slot) const {
    if (slot == active_slot_) return raw_greedy_;
    return step_slots_.at(static_cast<std::size_t>(slot)).raw_greedy;
}

k::DraftDistribution* StepRunner::next_draft_dists(int32_t slot) const {
    const auto& ss = step_slots_.at(static_cast<std::size_t>(slot));
    auto* d = reinterpret_cast<StepDraftDists*>(static_cast<unsigned char*>(ss.dev.p) +
                                                dev_layout().dists);
    return d->next;
}

std::span<const int32_t> StepRunner::last_drafts(int32_t slot) const {
    if (slot == active_slot_) return {last_mtp_.data(), std::size_t(last_mtp_count_)};
    const auto& ss = step_slots_.at(static_cast<std::size_t>(slot));
    return {ss.last_mtp.data(), std::size_t(ss.last_mtp_count)};
}

void StepRunner::set_last_drafts(int32_t slot, std::span<const int32_t> drafts) {
    if (drafts.size() > std::size_t(kStepMaxTokens)) {
        throw std::invalid_argument("StepRunner::set_last_drafts: too many drafts");
    }
    auto& cnt = slot == active_slot_ ? last_mtp_count_
                                     : step_slots_.at(static_cast<std::size_t>(slot)).last_mtp_count;
    auto& arr = slot == active_slot_ ? last_mtp_ : step_slots_.at(static_cast<std::size_t>(slot)).last_mtp;
    arr.fill(0);
    std::copy(drafts.begin(), drafts.end(), arr.begin());
    cnt = int32_t(drafts.size());
}

void StepRunner::reset_graphs() {
    for (auto& ss : step_slots_) {
        for (auto& bank : ss.graphs) {
            for (auto& g : bank) g.reset();
        }
    }
}

void StepRunner::warmup_graphs() {
    if (!use_graphs_) return;
    cudaStream_t s = rt_.stream();
    const bool saved_raw_greedy = raw_greedy_;
    const bool draft_en         = mtp_ || dflash_;
    std::vector<int32_t> widths;
    if (dflash_ || mtp_) {
        // Warm every verify width (T=1..8) used by DFlash2 confidence trimming, MTP, and
        // PromptLookup so the first request never stalls mid-decode capturing CUDA graphs.
        widths = {1, 2, 3, 4, 5, 6, 7, 8};
    } else {
        widths = {1};
    }
    try {
        auto& active_graphs = step_slots_[static_cast<std::size_t>(active_slot_)].graphs;
        for (const bool greedy_mode : {false, true}) {
            raw_greedy_ = greedy_mode;
            auto& bank  = active_graphs[greedy_mode ? 1u : 0u];
            for (const int32_t T : widths) {
                if (T > dims::kMaxGraphWidth || bank[std::size_t(T)]) continue;
                DecodeGraphDefinition def;
                def.capture(s, [&] { enqueue_step(T, s, draft_en); });
                auto g = std::make_unique<DecodeGraphExecutable>();
                g->instantiate(def);
                g->upload(s);
                bank[std::size_t(T)] = std::move(g);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
    } catch (...) {
        raw_greedy_ = saved_raw_greedy;
        throw;
    }
    raw_greedy_ = saved_raw_greedy;
}

void StepRunner::enqueue_mtp(int32_t T, const float* x_src, cudaStream_t s, bool transition_done) {
    Forward& fwd        = rt_.forward();
    Workspace& ws       = rt_.ws();
    const MtpWeights& m = rt_.weights().mtp();
    if (!transition_done) step_mtp_transition(in_dev_, out_dev_, T, scratch_, s);
    StepIo bio;
    bio.T         = T;
    bio.tokens    = scratch_->alignment_ids;
    bio.positions = in_dev_->positions;
    bio.pass      = T == 1 ? Pass::Decode : Pass::Verify;
    if (T == 1) {
        fwd.mtp_layer(x_src, bio, s);
        fwd.final_mixer(m.mixer, ws.X_mtp, 1, ws.mix, s);
        draft_and_advance(&scratch_->bridge_pos, 0, &dists_->next[0], ws.X_mtp, x_ar_, s);
    } else {
        fwd.mtp_layer_kv_prep(x_src, bio, s);
        step_select_mtp_qsa(ws.q, ws.qkv, ws.q_idx, ws.inj, ws.X_mtp, out_dev_, x_ar_, s);
        StepIo mio1;
        mio1.T         = 1;
        mio1.positions = &scratch_->bridge_pos;
        mio1.pass      = Pass::Decode;
        fwd.mtp_layer_finish_single(x_ar_, mio1, s);
        fwd.final_mixer(m.mixer, x_ar_, 1, ws.mix, s);
        draft_and_advance(&scratch_->bridge_pos, 0, &dists_->next[0], nullptr, nullptr, s);
    }
    for (int32_t i = 0; i + 1 < kMtpDrafts; ++i) {
        StepIo aio;
        aio.T         = 1;
        aio.tokens    = &scratch_->ar_token[i];
        aio.positions = &scratch_->ar_positions[i];
        aio.pass      = Pass::Decode;
        fwd.mtp_layer(x_ar_, aio, s);
        fwd.final_mixer(m.mixer, ws.X_mtp, 1, ws.mix, s);
        const bool need_hidden = (i + 2 < kMtpDrafts);
        draft_and_advance(&scratch_->ar_positions[i], i + 1, &dists_->next[i + 1],
                          need_hidden ? ws.X_mtp : nullptr, need_hidden ? x_ar_ : nullptr, s);
    }
}

// DMTP round: native MTP over the verify rows (bridge on the last committed row) gives h_MTP in
// ws.mix, then T1 + the 8-row block + the selector walk write the 7 next drafts.
void StepRunner::enqueue_dmtp(int32_t T, const float* x_src, const int32_t* pos0_dev,
                              const int32_t* add_count_dev, cudaStream_t s, bool mat_aux) {
    Forward& fwd        = rt_.forward();
    Workspace& ws       = rt_.ws();
    const MtpWeights& m = rt_.weights().mtp();
    step_mtp_transition(in_dev_, out_dev_, T, scratch_, s);
    StepIo bio;
    bio.T         = T;
    bio.tokens    = scratch_->alignment_ids;
    bio.positions = in_dev_->positions;
    bio.pass      = T == 1 ? Pass::Decode : Pass::Verify;
    if (T == 1) {
        fwd.mtp_layer(x_src, bio, s);
        fwd.final_mixer(m.mixer, ws.X_mtp, 1, ws.mix, s);
    } else {
        fwd.mtp_layer_kv_prep(x_src, bio, s);
        step_select_mtp_qsa(ws.q, ws.qkv, ws.q_idx, ws.inj, ws.X_mtp, out_dev_, x_ar_, s);
        bool joined_aux = false;
        if (mat_aux) {
            const cudaStream_t aux = fwd.fork_aux_stream(s);
            if (aux) {
                fwd.dmtp_context_materialize(T, pos0_dev, add_count_dev, 0, aux);
                joined_aux = true;
            } else {
                fwd.dmtp_context_materialize(T, pos0_dev, add_count_dev, 0, s);
            }
        }
        StepIo mio1;
        mio1.T         = 1;
        mio1.positions = &scratch_->bridge_pos;
        mio1.pass      = Pass::Decode;
        fwd.mtp_layer_finish_single(x_ar_, mio1, s, joined_aux);
        fwd.final_mixer(m.mixer, x_ar_, 1, ws.mix, s);
    }
    fwd.dmtp_draft(ws.mix, &out_dev_->anchor, pos0_dev, add_count_dev, &in_dev_->seq, config_dev_,
                   out_dev_->mtp_drafts, dists_->next, s);
}

void StepRunner::draft_tokens(int32_t rows, const int32_t* positions, int32_t overlay_len,
                              k::DraftDistribution* dist, cudaStream_t s) {
    Forward& fwd         = rt_.forward();
    Workspace& ws        = rt_.ws();
    const ModelWeights& w = rt_.weights();
    const bool head      = w.draft_head().codes != nullptr;
    const int32_t n      = head ? w.draft_head().n : dims::kVocab;
    if (head) {
        fwd.draft_head(ws.mix, rows, ws.logits, s);
    } else {
        fwd.lm_head(ws.mix, rows, ws.logits, s);
    }
    k::sample_drafts(ws.logits, rows, n, n, head ? w.draft_vocab() : nullptr, config_dev_, positions,
                     kDraftPositionOffset, &in_dev_->seq, out_dev_->mtp_drafts, overlay_len,
                     scratch_->mtp_token, dist, ws.sample_ws, ws.sample_ws_bytes, s);
}

void StepRunner::draft_and_advance(const int32_t* position, int32_t slot,
                                   k::DraftDistribution* dist, const float* src_hidden,
                                   float* dst_hidden, cudaStream_t s) {
    if (!raw_greedy_) {
        draft_tokens(1, position, slot, dist, s);
        step_ar_advance(src_hidden, dst_hidden, out_dev_, scratch_, slot, s);
        return;
    }
    Forward& fwd          = rt_.forward();
    Workspace& ws         = rt_.ws();
    const ModelWeights& w = rt_.weights();
    const bool head       = w.draft_head().codes != nullptr;
    const int32_t n       = head ? w.draft_head().n : dims::kVocab;
    if (head) {
        fwd.draft_head(ws.mix, 1, ws.logits, s);
    } else {
        fwd.lm_head(ws.mix, 1, ws.logits, s);
    }
    step_greedy_draft_advance(ws.logits, n, head ? w.draft_vocab() : nullptr, src_hidden,
                              dst_hidden, out_dev_, scratch_, dist, slot, s);
}

void StepRunner::enqueue_step(int32_t T, cudaStream_t s, bool draft) {
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    ModelState& st = rt_.state();
    step_copy(in_dev_, in_mapped_, sizeof(StepInDev), s);
    StepIo io;
    io.T               = T;
    io.tokens          = in_dev_->tokens;
    io.positions       = in_dev_->positions;
    io.pass            = T == 1 ? Pass::Decode : Pass::Verify;
    io.ple_history_dev = in_dev_->ple_history;
    if (!rt_.ple_in_vram() && async_ple_) {
        io.ple_ready_flag   = ple_ready_mapped_;
        io.ple_expected_seq = &in_dev_->ple_seq;
    }
    io.rope_delta_dev = &in_dev_->rope_delta;
    fwd.embed(io, s);
    // All 5 DFlash2 target hidden taps are finalized as soon as the last tap layer (layer 36)
    // captures its tap. Fork fc + rmsnorm + 5x kv_proj onto lowest-priority bg_stream right after
    // that layer so it completes behind layers 37..39 + final_mixer + lm_head (zero extra VRAM,
    // disjoint bg_stream linear_ws slice, CUDA-graph capturable).
    const bool overlap_df_ctx =
        dflash_ && !dmtp_ && !rt_.options().dense_bf16 && T <= dims::kMaxGraphWidth;
    cudaStream_t df_bg = nullptr;
    if (overlap_df_ctx) {
        fwd.all_layers(io, s, [&](int32_t l) {
            if (!df_bg && rt_.dflash_weights().tap_slot_for_layer(l) == k::kDflashNumTaps - 1) {
                df_bg = fwd.fork_background(s);
                if (df_bg) fwd.dflash_context_proj(T, df_bg);
            }
        });
        if (!df_bg) {
            df_bg = fwd.fork_background(s);
            if (df_bg) fwd.dflash_context_proj(T, df_bg);
        }
    } else {
        fwd.all_layers(io, s);
    }
    fwd.final_mixer(rt_.weights().mixer(), ws.X, T, ws.mix, s);
    if (dmtp_) fwd.dmtp_capture_final_tap(ws.mix, T, s);
    fwd.lm_head(ws.mix, T, ws.logits, s);
    if (logit_diagnostics_) step_logit_gaps(ws.logits, T, out_dev_, s);
    bool transition_done = false;
    if (T == 1) {
        if (raw_greedy_) {
            step_greedy_decode_1(ws.logits, dims::kVocab, in_dev_, out_dev_, scratch_, config_dev_,
                                 draft && mtp_, s);
            transition_done = draft && mtp_;
        } else {
            k::sample(ws.logits, 1, dims::kVocab, config_dev_, in_dev_->positions,
                      k::kSamplePurposeDecode, out_dev_->licensed, ws.sample_ws,
                      ws.sample_ws_bytes, s);
            step_finish_single(in_dev_, out_dev_, s);
        }
        // Decode already folded any prior pending verify columns in-register and updated state.
        if (df_bg) {
            fwd.join_background(s);
            const cudaStream_t bg = fwd.fork_background(s);
            for (int32_t p = 0; p < st.num_loop_passes(); ++p) {
                step_clear_gdn_pending(st.gdn_records(p).pending, bg ? bg : s);
            }
        } else {
            for (int32_t p = 0; p < st.num_loop_passes(); ++p) {
                step_clear_gdn_pending(st.gdn_records(p).pending, s);
            }
        }
    } else {
        if (raw_greedy_) {
            step_greedy_verify_accept(ws.logits, T, dims::kVocab, in_dev_, out_dev_, scratch_,
                                      st.gdn_control(), config_dev_, draft && mtp_, s);
            transition_done = draft && mtp_;
        } else {
            k::speculative_accept(out_dev_->target, ws.logits, in_dev_->drafts, &in_dev_->k, T - 1,
                                  dims::kVocab, config_dev_, &out_dev_->length, &out_dev_->anchor,
                                  out_dev_->licensed, &out_dev_->licensed_count,
                                  &out_dev_->accepted, ws.accept_ws, ws.accept_ws_bytes, s,
                                  dists_->next, &in_dev_->draft_kind, &in_dev_->length,
                                  &st.gdn_control()->commit);
        }
        // Defer GDN state folding into the next step's gdn_conv/gdn_recurrent kernels in-register
        // (using double-buffered 8-column record banks, zero extra HBM pass). Join df_bg first
        // (already finished during layers 37..39 + lm_head) so record_gdn_pending + ple_fold
        // overlap on bg_stream with dflash_context_kv_write_all + dflash_draft_block.
        if (df_bg) {
            fwd.join_background(s);
        }
        const bool overlap_fold   = draft || dflash_;
        const cudaStream_t bg     = overlap_fold ? fwd.fork_background(s) : nullptr;
        const cudaStream_t fold_s = bg ? bg : s;
        for (int32_t p = 0; p < st.num_loop_passes(); ++p) {
            step_record_gdn_pending(out_dev_, st.gdn_records(p).pending, fold_s);
        }
        k::ple_fold(st.ple_conv_state(), ws.c_record, &out_dev_->licensed_count, T, fold_s);
    }
    if (dmtp_) {
        static const bool dmtp_mat_aux_cfg = [] {
            const char* e = std::getenv("QWENGINE_DMTP_MAT_AUX");
            return e == nullptr || e[0] != '0';
        }();
        const bool mat_aux = dmtp_mat_aux_cfg && draft && T >= 2;
        if (!mat_aux) {
            fwd.dmtp_context_materialize(T, &in_dev_->positions[0], &out_dev_->licensed_count, 0, s);
        }
        if (draft) {
            enqueue_dmtp(T, ws.X, &in_dev_->positions[0], &out_dev_->licensed_count, s, mat_aux);
        }
    } else if (dflash_) {
        if (df_bg) {
            fwd.dflash_context_kv_write_all(T, &in_dev_->positions[0], &out_dev_->licensed_count, 0,
                                            s);
        } else {
            fwd.dflash_context_materialize(T, &in_dev_->positions[0], &out_dev_->licensed_count, 0,
                                           s);
        }
        if (draft) {
            fwd.dflash_draft_block(&out_dev_->anchor, &in_dev_->positions[0],
                                   &out_dev_->licensed_count, &in_dev_->seq, config_dev_,
                                   out_dev_->mtp_drafts, dists_->next,
                                   rt_.options().dflash_use_draft_head, s);
        }
    } else if (draft && mtp_) {
        enqueue_mtp(T, ws.X, s, transition_done);
    }
    if (draft && dflash_) step_draft_confidence(dists_->next, out_dev_, k::kDflashDraftSlots, s);
    fwd.join_background(s);
    step_copy(out_mapped_, out_dev_, sizeof(StepOutDev), s);
}

StepResult StepRunner::finish(double seconds, bool draft) {
    StepResult r;
    r.count    = out_host_->licensed_count;
    r.accepted = out_host_->accepted;
    if (r.count < 1 || r.count > kStepMaxTokens) {
        throw std::runtime_error("step produced an invalid token count");
    }
    std::memcpy(r.licensed, out_host_->licensed, sizeof(int32_t) * std::size_t(r.count));
    const int32_t max_d = dflash_ ? k::kDflashDraftSlots : kMtpDrafts;
    r.mtp_count         = draft ? max_d : 0;
    if (draft) std::memcpy(r.mtp_drafts, out_host_->mtp_drafts, sizeof(int32_t) * std::size_t(max_d));
    if (draft && dflash_) {
        std::memcpy(r.mtp_conf, out_host_->draft_conf, sizeof(float) * std::size_t(max_d));
        std::memcpy(r.mtp_conf_expected, out_host_->draft_conf_expected, sizeof(float) * std::size_t(max_d));
    }
    if (logit_diagnostics_) {
        std::memcpy(r.target_gap, out_host_->target_gap, sizeof(float) * std::size_t(r.count));
    }
    r.seconds       = seconds;
    last_mtp_count_ = r.mtp_count;
    last_mtp_.fill(0);
    if (r.mtp_count > 0) {
        std::copy_n(r.mtp_drafts, r.mtp_count, last_mtp_.begin());
    }
    return r;
}

StepResult StepRunner::first_token(int32_t length) {
    const int32_t rows = rt_.last_rows();
    if (rows <= 0) throw std::logic_error("first_token: no prefill rows");
    cudaStream_t s = rt_.stream();
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    const auto t0  = std::chrono::steady_clock::now();
    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->positions[0] = rt_.position() - 1;
    in_host_->length       = length;
    in_host_->seq          = rt_.next_seq();
    step_copy(in_dev_, in_mapped_, sizeof(StepInDev), s);
    const float* x_last = ws.X + std::size_t(rows - 1) * dims::kStreamHidden;
    fwd.final_mixer(rt_.weights().mixer(), x_last, 1, ws.mix, s);
    fwd.lm_head(ws.mix, 1, ws.logits, s);
    if (logit_diagnostics_) step_logit_gaps(ws.logits, 1, out_dev_, s);
    k::sample(ws.logits, 1, dims::kVocab, config_dev_, in_dev_->positions, k::kSamplePurposePrefill,
              out_dev_->licensed, ws.sample_ws, ws.sample_ws_bytes, s);
    step_finish_single(in_dev_, out_dev_, s);
    const bool draft_mtp    = mtp_ && rt_.options().max_context - rt_.position() >= kMtpDrafts - 1;
    const bool draft_dflash = dflash_ && rt_.options().max_context - rt_.position() >= 1;
    const bool draft        = draft_mtp || draft_dflash;
    if (draft_mtp || (draft_dflash && dmtp_)) {
        rt_.state().ensure_capacity(
            std::min(rt_.state().capacity(), rt_.position() + kMtpDrafts));
    }
    if (draft_dflash && dmtp_) {
        rt_.sync_dflash_supplement(s);
        // Prompt taps and context K/V were materialized by the prefill; the anchor sits at `length`.
        enqueue_dmtp(1, x_last, &in_dev_->length, nullptr, s);
    } else if (draft_dflash) {
        rt_.sync_dflash_supplement(s);
        fwd.dflash_draft_block(&out_dev_->anchor, &in_dev_->length, nullptr, &in_dev_->seq,
                               config_dev_, out_dev_->mtp_drafts, dists_->next,
                               rt_.options().dflash_use_draft_head, s);
    } else if (draft_mtp) {
        CUDA_CHECK(cudaMemcpyAsync(x_ar_, x_last, sizeof(float) * dims::kStreamHidden,
                                   cudaMemcpyDeviceToDevice, s));
        enqueue_mtp(1, x_ar_, s, /*transition_done=*/false);
    }
    if (draft_dflash) step_draft_confidence(dists_->next, out_dev_, k::kDflashDraftSlots, s);
    step_copy(out_mapped_, out_dev_, sizeof(StepOutDev), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return finish(secs, draft);
}

StepResult StepRunner::step(int32_t anchor, std::span<const int32_t> drafts, bool mtp_drafts) {
    const int32_t k = int32_t(drafts.size());
    const int32_t T = k + 1;
    if (T > dims::kMaxGraphWidth) throw std::invalid_argument("step: too many drafts");
    const int32_t p0 = rt_.position();
    if (T > rt_.options().max_context - p0) {
        throw std::length_error("step exceeds the context capacity");
    }
    rt_.state().ensure_capacity(
        std::min(rt_.state().capacity(), p0 + T + (mtp_ ? kMtpDrafts : 0)));
    const bool draft = (mtp_ && rt_.options().max_context - p0 - T >= kMtpDrafts - 1) ||
                       (dflash_ && rt_.options().max_context - p0 - T >= 1);
    const bool graph = use_graphs_ && ((!mtp_ && !dflash_) || draft);
    cudaStream_t s   = rt_.stream();
    const uint32_t seq = rt_.next_seq();

    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->tokens[0] = anchor;
    for (int32_t j = 0; j < k; ++j) {
        in_host_->tokens[j + 1] = drafts[std::size_t(j)];
        in_host_->drafts[j]     = drafts[std::size_t(j)];
    }
    for (int32_t j = 0; j < T; ++j) in_host_->positions[j] = p0 + j;
    in_host_->k              = k;
    in_host_->length         = p0;
    in_host_->seq            = seq;
    in_host_->draft_kind     = mtp_drafts && k > 0 && k <= last_mtp_count_ &&
                               std::equal(drafts.begin(), drafts.end(), last_mtp_.begin());
    in_host_->ple_history[0] = rt_.ngram_history().prev1;
    in_host_->ple_history[1] = rt_.ngram_history().prev2;
    const uint32_t ple_seq   = ++ple_seq_;
    in_host_->ple_seq        = ple_seq;
    in_host_->rope_delta     = rt_.rope_delta();

    auto& graph_slot =
        step_slots_[static_cast<std::size_t>(active_slot_)].graphs[raw_greedy_ ? 1u : 0u][std::size_t(T)];
    if (graph && !graph_slot) {
        DecodeGraphDefinition def;
        def.capture(s, [&] { enqueue_step(T, s, draft); });
        graph_slot = std::make_unique<DecodeGraphExecutable>();
        graph_slot->instantiate(def);
        graph_slot->upload(s);
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    const auto t0 = std::chrono::steady_clock::now();
    const bool overlap_ple = !rt_.ple_in_vram() && async_ple_;
    // Kick off parallel host PLE gather BEFORE sync_dflash_supplement + CUDA graph launch so
    // worker threads resolve minor page faults and gather rows concurrently with launch + Layer 0.
    struct PleAsyncGuard {
        io::PleStore* store      = nullptr;
        volatile uint32_t* flag  = nullptr;
        uint32_t seq             = 0;
        bool started             = false;
        bool launched            = false;
        ~PleAsyncGuard() {
            if (started) store->gather_tokens_finish();
            if (launched) {
                std::atomic_thread_fence(std::memory_order_release);
                *flag = seq;
            }
        }
    } ple_guard{&rt_.ple_store(), ple_ready_host_, ple_seq, false, false};

    if (rt_.ple_in_vram()) {
        rt_.ple_store().note_lookups(static_cast<std::uint64_t>(T) * io::kNgramHeads);
    } else if (overlap_ple) {
        rt_.ple_store().gather_tokens_begin(in_host_->tokens, T, rt_.ngram_history(),
                                            rt_.ple_staging_host());
        ple_guard.started = true;
    } else {
        rt_.ple_store().gather_tokens(in_host_->tokens, T, rt_.ngram_history(), rt_.ple_staging_host());
    }
    if (dflash_) {
        rt_.note_dflash_tokens(std::span<const int32_t>(&anchor, 1));
        rt_.sync_dflash_supplement(s);
    }
    if (graph) {
        graph_slot->launch(s);
    } else {
        enqueue_step(T, s, draft);
    }
    if (overlap_ple) {
        ple_guard.launched = true;
        // Flush graph submission to the GPU immediately so Layer 0 runs concurrently with gather.
        (void)cudaStreamQuery(s);
        rt_.ple_store().gather_tokens_finish();
        ple_guard.started = false;
        std::atomic_thread_fence(std::memory_order_release);
        *ple_ready_host_   = ple_seq;
        ple_guard.launched = false;
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    StepResult r = finish(secs, draft);
    int32_t processed[kStepMaxTokens];
    processed[0] = anchor;
    for (int32_t j = 0; j < r.accepted; ++j) processed[j + 1] = r.licensed[j];
    rt_.commit(std::span<const int32_t>(processed, std::size_t(r.accepted + 1)));
    return r;
}

}  // namespace qwengine::model
