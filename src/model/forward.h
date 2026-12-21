#pragma once

// Composition of the Qwen4-35B-A3B forward pass: embedding, 40 decoder layers
// (PLE at layer 1, attention GR, GDN or QSA mixer, MLP GR, GPU-resident NVFP4 MoE),
// final mixer + lm_head, and the MTP draft layer. Every launch goes to the caller's stream;
// nothing allocates or synchronizes, so decode/verify bodies are CUDA-graph capturable.
#include "kernels/common/batch.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "kernels/ple/ple.h"
#include "model/dflash_weights.h"
#include "model/dmtp_weights.h"
#include "model/loop_weights.h"
#include "model/state.h"
#include "model/weights.h"
#include "model/workspace.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>

namespace qwengine::model {

// Optional runtime directional ablation over residual-stream writes (used for Heretic search and
// runtime sidecar serving; null during standard inference = zero overhead).
struct RuntimeAblation {
    const float* dir_attn  = nullptr;  // device FP32 [40][2048], unit vectors (rank-1)
    const float* w_attn    = nullptr;  // device FP32 [40]
    const float* dir_mlp   = nullptr;  // device FP32 [40][2048], unit vectors (rank-1)
    const float* w_mlp     = nullptr;  // device FP32 [40]
    const float* dir2_attn = nullptr;  // optional orthogonal rank-2 [40][2048]
    const float* w2_attn   = nullptr;  // optional device FP32 [40]
    const float* dir2_mlp  = nullptr;  // optional orthogonal rank-2 [40][2048]
    const float* w2_mlp    = nullptr;  // optional device FP32 [40]
    // Host-side active layer bitmasks used during eager Prefill to skip zero-weight layers
    // bit-identically (Decode/Verify graphs always read device w_attn/w_mlp without recapture).
    uint64_t attn_mask     = ~uint64_t(0);
    uint64_t mlp_mask      = ~uint64_t(0);
};

enum class Pass : uint8_t { Prefill, Decode, Verify };

class BatchStateViews;  // model/batch_state.h

// A batched decode step over B sequences (kernels/common/batch.h): StepIo::T = B * W rows with
// row r = b*W + j of sequence b. Row-local layers (dense, MoE, norms, the PLE gate) run at T rows;
// PLE conv, GDN and QSA state is reached through `views`. Only Pass::Decode with W = 1 so far.
struct BatchStepIo {
    const kernels::BatchSeq* seqs = nullptr;  // device [B], in place before the step's chain
    const int32_t* row_positions  = nullptr;  // device [B*W], seqs[b].position + j
    const int32_t* ple_history    = nullptr;  // device [B][2] {prev1, prev2} (VRAM-resident PLE)
    const BatchStateViews* views  = nullptr;
    int32_t B                     = 0;
    int32_t W                     = 1;
};

// Batched DFlash2 drafting (Forward::dflash_draft_block_batched): scratch for up to
// kernels::kDflashMaxBatchEntries draft blocks (BatchRunner owns it; see dflash_batch_scratch_bytes)
// and the per-entry inputs / outputs, entry e's at pointer + e * stride.
struct DflashBatchDraft {
    __nv_bfloat16* x         = nullptr;  // [64][2048]
    __nv_bfloat16* n         = nullptr;  // [64][2048]
    __nv_bfloat16* conv_proj = nullptr;  // [64][512]
    __nv_bfloat16* conv_in   = nullptr;  // [64][2048]
    __nv_bfloat16* qkv       = nullptr;  // [64][2560]
    __nv_bfloat16* q         = nullptr;  // [64][2048]
    __nv_bfloat16* k         = nullptr;  // [64][256]
    __nv_bfloat16* v         = nullptr;  // [64][256]
    __nv_bfloat16* attn_out  = nullptr;  // [64][2048]
    __nv_bfloat16* sub_out   = nullptr;  // [64][2048]
    __nv_bfloat16* mlp_h     = nullptr;  // [64][6144]
    float* attn_ws           = nullptr;  // 8 x dflash_attn_workspace_bytes
    unsigned long long* topk_ws = nullptr;  // 8 x dflash_topk_workspace_bytes
    float* topk_vals         = nullptr;  // [56][16]
    int32_t* topk_ids        = nullptr;  // [56][16]
    float* g                 = nullptr;  // [56][256]
    float* supp_logits       = nullptr;  // [56][512]
    int32_t* frontier        = nullptr;  // [8]

    const int32_t* anchor    = nullptr;  int32_t anchor_stride = 0;
    const int32_t* pos0      = nullptr;  int32_t pos0_stride   = 0;
    const int32_t* add_count = nullptr;  int32_t add_stride    = 0;
    const uint32_t* seq      = nullptr;  // [nb]
    const kernels::SamplingConfig* cfg = nullptr;  // [nb], rewritten every step
    int32_t* drafts          = nullptr;  int32_t drafts_stride = 0;
    kernels::DraftDistribution* dists = nullptr;  // [nb][7]
    const int32_t* supp_ids  = nullptr;  // entry e: + e * supp_stride
    const int32_t* supp_count = nullptr;
    int32_t supp_stride      = 0;

    // Optional streams for the per-entry dense projections (kernel/qkv projections, draft head):
    // entry e runs on lane[e % lanes], forked from and joined back into the drafting stream, so
    // the small per-entry GEMMs overlap. Each runs the same kernel on the same rows either way.
    static constexpr int32_t kMaxLanes = 8;
    int32_t lanes                      = 0;
    cudaStream_t lane[kMaxLanes]       = {};
    cudaEvent_t lane_fork              = nullptr;
    cudaEvent_t lane_join[kMaxLanes]   = {};
};
// Device bytes of the DflashBatchDraft scratch, and carving it from one allocation.
std::size_t dflash_batch_scratch_bytes();
void dflash_batch_scratch_carve(void* base, DflashBatchDraft& d);

struct StepIo {
    int32_t T                          = 0;
    const int32_t* tokens              = nullptr;  // device [T]
    const int32_t* positions           = nullptr;  // device [T], consecutive
    Pass pass                          = Pass::Prefill;
    // Prefill only: host copy of positions[T-1] (sizes the indexer score grid).
    int32_t last_position              = 0;
    // VRAM-resident PLE n-gram history: device [2] {prev1, prev2} for graphs, or host scalars for prefill.
    const int32_t* ple_history_dev     = nullptr;
    int32_t ple_prev1                  = dims::kEosToken;
    int32_t ple_prev2                  = dims::kEosToken;
    // Optional double-buffered prefill PLE staging override (null -> ctx_.ple_rows).
    const uint8_t* ple_rows            = nullptr;
    // Optional event recorded on `s` once ple_dequant finishes reading ple_rows.
    cudaEvent_t ple_done               = nullptr;
    // Optional async host-PLE sync (non-null -> ple_dequant waits for *ple_ready_flag >= *ple_expected_seq).
    const uint32_t* ple_ready_flag     = nullptr;
    const uint32_t* ple_expected_seq   = nullptr;
    // Optional 3D mRoPE (multimodal prefill) and scalar decode rope_delta (post-vision decode).
    const int32_t* mrope_pos           = nullptr;  // device [3][mrope_ld]
    int32_t mrope_ld                   = 0;
    const int32_t* rope_delta_dev      = nullptr;  // device [1] (decode/verify graphs)
    // Optional chunk-local vision embeddings scattered into ws.X right after embed_gather.
    const __nv_bfloat16* vision_embeds = nullptr;  // device [vision_count][2048]
    const int32_t* vision_chunk_pos    = nullptr;  // device [vision_count] in [0, T)
    int32_t vision_count               = 0;
    // Non-null: a batched step (T = batch->B * batch->W); `positions` are its row positions.
    const BatchStepIo* batch           = nullptr;
};

struct ForwardContext {
    const ModelWeights* weights          = nullptr;
    ModelState* state                    = nullptr;
    Workspace* ws                        = nullptr;
    const uint8_t* ple_rows              = nullptr;  // device-visible staged FP8 n-gram rows
    float ple_weight_scale               = 1.0f;
    bool ple_int4                        = false;
    kernels::PleDeviceTable ple_device_table{};      // non-null data -> GPU-resident PLE gather+dequant
    bool dense_bf16                      = false;
    kernels::Fp8LinearPath fp8_path      = kernels::Fp8LinearPath::Auto;
    kernels::CublasLtContext* cublas     = nullptr;
    // Background stream for GDN/PLE verify folds overlapped with MTP drafting.
    cudaStream_t bg_stream               = nullptr;
    // Auxiliary stream for short parallel branches inside a layer (GDN ab+gating, QSA indexer,
    // MoE shared expert).
    cudaStream_t aux_stream              = nullptr;
    const RuntimeAblation* ablation      = nullptr;
    const DFlashWeights* dflash          = nullptr;
    const DmtpWeights* dmtp              = nullptr;
    const LoopWeights* loop              = nullptr;
};

class Forward {
public:
    explicit Forward(const ForwardContext& ctx);
    ~Forward();
    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    void set_workspace(Workspace& workspace) noexcept { ctx_.ws = &workspace; }
    void set_state(ModelState& state) noexcept { ctx_.state = &state; }
    void set_ablation(const RuntimeAblation* ablation) noexcept { ctx_.ablation = ablation; }
    // Optional prefill probe: called after stream sync right after attn_gr (kind=0) and mlp_gr (kind=1)
    // with ws.mix BF16 [T][2048] valid on device.
    void set_gr_read_hook(std::function<void(int32_t layer, int32_t kind, int32_t T)> hook) {
        gr_read_hook_ = std::move(hook);
    }
    // Optional prefill probe: called after stream sync right before out_proj/o_proj (kind=0, K=4096)
    // and shared_expert.down_proj (kind=1, K=512) with the BF16 [T][K] input valid on device.
    void set_proj_in_hook(
        std::function<void(int32_t layer, int32_t kind, const __nv_bfloat16* x, int32_t K, int32_t T)> hook) {
        proj_in_hook_ = std::move(hook);
    }
    // Optional prefill probe (single-sequence QSA path): called after stream sync once the
    // indexer has run, with q_idx BF16 [T][4][128], the layer's block keys and selected [T][512] /
    // counts [T] valid on device.
    void set_qsa_index_hook(
        std::function<void(int32_t layer, const __nv_bfloat16* q_idx, const void* block_keys,
                           const int32_t* selected, const int32_t* counts, int32_t T)>
            hook) {
        qsa_index_hook_ = std::move(hook);
    }

    void embed(const StepIo& io, cudaStream_t s);
    void layer(int32_t l, const StepIo& io, cudaStream_t s, int32_t loop_pass = 0,
               bool capture_dflash = true, bool skip_attn_gr_norm = false,
               const GrWeights* next_attn_gr = nullptr);
    // Runs all 40 decoder layers, looping [core_start, core_end) with cross-pass bridges when
    // ctx_.loop is loaded (and executing the exact linear 0..39 loop with zero overhead when off).
    void all_layers(const StepIo& io, cudaStream_t s,
                    const std::function<void(int32_t)>& after_layer = {});
    // batched: a BatchRunner step (B x W rows of several sequences), see gr_front.
    void final_mixer(const MixerWeights& w, const float* X, int32_t rows, __nv_bfloat16* mix_out,
                     cudaStream_t s, bool batched = false);
    void lm_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s,
                 bool batched = false);
    void draft_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s);
    void mtp_layer(const float* x_src, const StepIo& io, cudaStream_t s);
    void mtp_layer_kv_prep(const float* x_src, const StepIo& io, cudaStream_t s);
    void mtp_layer_finish_single(float* x_inout, const StepIo& io, cudaStream_t s, bool join_aux_before_moe = false);
    void mtp_layer_prefill(const float* x_src, const StepIo& io, cudaStream_t s);

    // DFlash2 context KV materialization (prefill: pos0_dev=nullptr; decode/verify: device pos0 &
    // valid_count guard so only committed rows enter the sliding-window ring).
    void dflash_context_materialize(int32_t T, const int32_t* pos0_dev,
                                    const int32_t* valid_count_dev, int32_t pos0_host,
                                    cudaStream_t s);
    // Split decode/verify context KV materialization so fc + rmsnorm + 5x kv_proj run on
    // bg_stream concurrently with final_mixer + lm_head + speculative_accept, followed by a
    // single fused multi-layer ring write once licensed_count is ready.
    // batched: the B x W verify rows of a BatchRunner step (the shapes' batched schedules).
    void dflash_context_proj(int32_t T, cudaStream_t s, bool batched = false);
    void dflash_context_kv_write_all(int32_t T, const int32_t* pos0_dev,
                                     const int32_t* valid_count_dev, int32_t pos0_host,
                                     cudaStream_t s);
    // Batched form: the B*W rows of dflash_context_proj(B*W) go to each sequence's own rings
    // (rows j < n_commit[b * n_commit_stride] when n_commit is non-null).
    void dflash_context_kv_write_all_batched(const BatchStepIo& batch, const int32_t* n_commit,
                                             int32_t n_commit_stride, cudaStream_t s);
    // DFlash2 5-layer block-diffusion draft + candidate selector (writes 7 drafts + distributions).
    void dflash_draft_block(const int32_t* anchor_dev, const int32_t* pos0_dev,
                            const int32_t* add_count_dev, const uint32_t* seq_dev,
                            const kernels::SamplingConfig* sampling_cfg, int32_t* drafts_out,
                            kernels::DraftDistribution* dists_out, bool use_draft_head,
                            cudaStream_t s);
    // dflash_draft_block for entry `entry` of a batched step: the context rings are
    // batch.views->dflash()[batch.seqs[entry].slot] (resolved on the device, so one graph serves
    // any slot assignment) and the out-of-vocabulary supplement is supp_ids/supp_count (device).
    void dflash_draft_block_entry(const BatchStepIo& batch, int32_t entry, const int32_t* supp_ids,
                                  const int32_t* supp_count, const int32_t* anchor_dev,
                                  const int32_t* pos0_dev, const int32_t* add_count_dev,
                                  const uint32_t* seq_dev,
                                  const kernels::SamplingConfig* sampling_cfg, int32_t* drafts_out,
                                  kernels::DraftDistribution* dists_out, bool use_draft_head,
                                  cudaStream_t s);

    // All batch.B entries' dflash_draft_block_entry in one pass: the row-local drafter kernels,
    // attention, NVFP4 projections, top-k and selector run once over all entries; FP8/BF16 dense
    // projections run per entry at 2.1's row counts. Every entry's drafts and distributions are
    // bit-identical to dflash_draft_block_entry's. Needs the draft head (use_draft_head).
    void dflash_draft_block_batched(const BatchStepIo& batch, const DflashBatchDraft& d,
                                    cudaStream_t s);

    // DMTP: tap 4 = the target final-mixer output `mix` [T][2048] (rows 0..T-1 of the tap buffer).
    void dmtp_capture_final_tap(const __nv_bfloat16* mix, int32_t T, cudaStream_t s);
    // DMTP context K/V of the T tapped rows (prefill: pos0_dev = nullptr, positions pos0_host + t;
    // decode/verify: positions *pos0_dev + t, rows t < *valid_count_dev only).
    void dmtp_context_materialize(int32_t T, const int32_t* pos0_dev,
                                  const int32_t* valid_count_dev, int32_t pos0_host,
                                  cudaStream_t s, bool skip_swa = false);
    // DMTP draft from the MTP head hidden `h_mtp` BF16 [2048]: T1 (drafts_out[0], dists_out[0]),
    // the 8-row block [anchor, T1, mask..] at frontier *pos0_dev (+ *add_count_dev), then the
    // selector walk over block rows 1..6 (drafts_out[1..6], dists_out[1..6]).
    void dmtp_draft(const __nv_bfloat16* h_mtp, const int32_t* anchor_dev, const int32_t* pos0_dev,
                    const int32_t* add_count_dev, const uint32_t* seq_dev,
                    const kernels::SamplingConfig* sampling_cfg, int32_t* drafts_out,
                    kernels::DraftDistribution* dists_out, cudaStream_t s);

    // Background branch (verify GDN/PLE folds overlapped with MTP drafts).
    cudaStream_t fork_background(cudaStream_t s);
    void join_background(cudaStream_t s);
    cudaStream_t fork_aux_stream(cudaStream_t s);
    void join_aux_stream(cudaStream_t s);

    [[nodiscard]] const ForwardContext& context() const noexcept { return ctx_; }

private:
    void dflash_draft_block_impl(const int32_t* anchor_dev, const int32_t* pos0_dev,
                                 const int32_t* add_count_dev, const uint32_t* seq_dev,
                                 const kernels::SamplingConfig* sampling_cfg, int32_t* drafts_out,
                                 kernels::DraftDistribution* dists_out, bool use_draft_head,
                                 const BatchStepIo* batch, int32_t entry, const int32_t* supp_ids,
                                 const int32_t* supp_count, cudaStream_t s);
    void dense(const __nv_bfloat16* x, int32_t T, const Fp8Weight& w,
               const kernels::LinearEpilogueParams& ep, cudaStream_t s);
    void dense(const __nv_bfloat16* x, int32_t T, const Bf16Weight& w,
               const kernels::LinearEpilogueParams& ep, cudaStream_t s);
    // Set while a BatchRunner step's layer / final mixer enqueues its projections: dense() then
    // asks linear_fp8 for the batched schedules (rows of several sequences).
    struct BatchedDenseScope {
        bool& flag;
        bool saved;
        BatchedDenseScope(bool& f, bool on) : flag(f), saved(f) { flag = on; }
        ~BatchedDenseScope() { flag = saved; }
        BatchedDenseScope(const BatchedDenseScope&)            = delete;
        BatchedDenseScope& operator=(const BatchedDenseScope&) = delete;
    };
    bool batched_dense_ = false;
    void gr_front(const float* X, int32_t T, const float* hc_norm, const __nv_bfloat16* inject,
                  const Fp8Weight& down, cudaStream_t s, bool batched = false);
    bool gr_down_ksplit_ok(int32_t T, const Fp8Weight& down) const;
    void gr_read(const GrWeights& w, const float* X, int32_t T, cudaStream_t s,
                 bool skip_norm = false, bool batched = false);
    void gr_read(const GrWeights& w, const float* X, int32_t T, __nv_bfloat16* mix_out,
                 cudaStream_t s, bool skip_norm = false, bool batched = false);
    void ple(const StepIo& io, cudaStream_t s);
    void gdn(int32_t l, const StepIo& io, cudaStream_t s, int32_t loop_pass = 0);
    void qsa(const QsaWeights& w, int32_t cache, int32_t layer_idx, float* X, const StepIo& io,
             cudaStream_t s);
    void qsa_batched(const QsaWeights& w, int32_t cache, const StepIo& io, cudaStream_t s);
    void qsa_output(const QsaWeights& w, int32_t layer_idx, float* X, const StepIo& io,
                    cudaStream_t s);
    void moe(const MoeWeights& w, int32_t l, float* X, const StepIo& io, cudaStream_t s,
             const GrWeights* next_attn_gr = nullptr);
    void dmtp_block_layer(int32_t l, cudaStream_t s);
    void apply_loop_workspace_entry(int32_t pass_idx, int32_t T, cudaStream_t s);
    void apply_loop_mixer(const LoopMixerLayerWeights& m, int32_t pass_idx, int32_t T,
                          cudaStream_t s);

    // What the caller puts on aux_stream. A BF16 projection of more than 16 rows on cuBLASLt needs
    // more workspace than aux_stream's slice, so Any forks only steps of <= 16 rows. Fp8: FP8
    // projections only (A16 below 256 rows takes no workspace). SmallBf16: K = 2048 BF16
    // projections with a plain store, which batched steps run on the workspace-free tensor-core
    // K-split. Both fork batched verify steps of up to 64 rows as well.
    enum class AuxWork { Any, Fp8, SmallBf16 };
    cudaStream_t fork_aux(const StepIo& io, cudaStream_t s, AuxWork work = AuxWork::Any);
    void join_aux(cudaStream_t s);

    ForwardContext ctx_;
    cudaEvent_t bg_fork_  = nullptr;
    cudaEvent_t bg_join_  = nullptr;
    bool bg_pending_      = false;
    cudaEvent_t aux_fork_ = nullptr;
    cudaEvent_t aux_mid_  = nullptr;
    cudaEvent_t aux_join_ = nullptr;
    std::function<void(int32_t, int32_t, int32_t)> gr_read_hook_;
    std::function<void(int32_t, int32_t, const __nv_bfloat16*, int32_t, int32_t)> proj_in_hook_;
    std::function<void(int32_t, const __nv_bfloat16*, const void*, const int32_t*, const int32_t*,
                       int32_t)>
        qsa_index_hook_;
};

}  // namespace qwengine::model
