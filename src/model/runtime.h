#pragma once

// ModelRuntime owns everything one loaded Qwen4-35B-A3B model needs: GPU-resident weights (FP8
// dense + NVFP4 routed experts + optional MTP), mmap/RAM FP8 PLE n-gram table, per-sequence
// state, workspace, and the Forward composer. It runs eager prefill chunks; decode/verify graphs
// are built on top of it by StepRunner (model/step_graph.h).
#include "core/arena.h"
#include "core/host_memory.h"
#include "io/ple_store.h"
#include "kernels/linear/linear.h"
#include "kernels/qsa/qsa.h"
#include "model/config.h"
#include "model/dflash_weights.h"
#include "model/forward.h"
#include "model/loop_weights.h"
#include "model/state.h"
#include "model/vision_encoder.h"
#include "model/weights.h"
#include "model/workspace.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace qwengine::model {

struct RuntimeOptions {
    std::filesystem::path model_dir;
    int32_t max_context              = 131072;  // 0 = auto-size from available VRAM
    int32_t prefill_chunk            = 4096;
    kernels::QsaKvFormat kv          = kernels::QsaKvFormat::K8V8;
    kernels::IdxKeys idx_keys        = kernels::IdxKeys::BF16;  // QSA indexer block keys (opt-in fp8 / fp4)
    bool dense_bf16                  = false;
    kernels::Fp8LinearPath fp8_path  = kernels::Fp8LinearPath::Auto;
    bool mtp                         = true;
    std::filesystem::path dflash_dir;
    bool dflash_use_draft_head       = true;
    std::filesystem::path loop_dir;
    int32_t loop_depth               = 0;  // 0 = adapter default, 1 = disabled, 2..3 = loop passes
    std::optional<float> loop_cd_omega;
    std::optional<bool> loop_cd_ref_first;
    bool enable_vision               = true;
    int32_t logit_rows               = 16;
    int read_threads                 = 8;
    int32_t slots                    = 1;  // VRAM-resident sequence slots (1 = default)
    // Prewarm part of the PLE table when RAM is short of the whole table plus 8 GiB (the engine,
    // which pauses the prewarm while requests run). Tools keep the all-or-nothing prewarm.
    bool ple_prewarm_partial         = false;
};

struct VisionImageInput {
    int32_t grid_h          = 0;
    int32_t grid_w          = 0;
    const uint16_t* patches = nullptr;  // host BF16 [grid_h * grid_w * 1536]
    int32_t token_offset    = 0;        // prompt token offset of first <|image_pad|>
    int32_t token_count     = 0;        // (grid_h/2) * (grid_w/2)
    uint64_t content_hash   = 0;        // FNV-1a hash of source image bytes (0 = uncached)
};

struct VisionPrefillInput {
    // Full-prompt 3D mRoPE positions (length = prompt_len).
    const int32_t* mrope_t             = nullptr;
    const int32_t* mrope_h             = nullptr;
    const int32_t* mrope_w             = nullptr;
    int32_t prompt_len                 = 0;
    int32_t rope_delta                 = 0;
    // Pre-encoded GPU vision embeddings for uncached images beyond reused prefix.
    const __nv_bfloat16* vision_embeds = nullptr;  // device [total_vision_tokens, 2048]
    const int32_t* vision_token_pos    = nullptr;  // host [total_vision_tokens], ascending
    int32_t total_vision_tokens        = 0;
};

struct EncodedVisionBatch {
    const __nv_bfloat16* embeds = nullptr;  // device pointer owned by ModelRuntime
    std::vector<int32_t> token_positions;   // host prompt token positions, ascending
};

struct PrefillHooks {
    // Called (after a stream sync) once the embedding (layer = -1) and each main layer finished
    // for the chunk at rows [0, T) = positions [pos0, pos0 + T).
    std::function<void(int32_t layer, int32_t pos0, int32_t T)> after_layer;
    // When set, logits are computed for every position of the chunk in slices of logit_rows and
    // passed as device FP32 [rows][248320] (valid until the callback returns).
    std::function<void(int32_t pos0, int32_t rows, const float* logits)> on_logits;
    // Called after every completed chunk with the new position (e.g. to take session snapshots).
    std::function<void(int32_t position)> after_chunk;
    // Earliest position at which `after_chunk` may snapshot the state (allows skipping overwritten
    // SWA drafter KV ring writes on earlier prefill chunks). Default 0 preserves full history.
    int32_t min_snapshot_position = 0;
    // End of the whole sequence when one prefill is split over several calls (time-sliced
    // scheduling): the SWA skip then matches a single call up to that end. 0 = this call's end.
    int32_t sequence_end = 0;
    // Optional early stop layer (inclusive, e.g. 11 to capture post-Prelude loop anchors without
    // running layers 12..39, logits, MTP, or DFlash2). -1 disables early stop.
    int32_t stop_after_layer = -1;
};

class ModelRuntime {
public:
    // Computes the largest safe page-aligned context length fitting in current free VRAM
    // (multiple of 4096, clamped to [4096, model_max_positions]). Requires the CUDA device to be
    // selected already.
    static int32_t resolve_auto_context(const RuntimeOptions& options, int32_t model_max_positions);
    // Sequence-slot state VRAM to budget: one slot grown to the full context (a lone request's
    // solo context) plus every other slot's initial VMM mapping, since VRAM admission keeps the
    // slots' concurrent growth within what is free; every slot at full size without VMM.
    static std::uint64_t slots_state_budget(const StateOptions& state, int32_t slots);
    // Graph memory beyond slot 0's: the other slots' decode graphs and step buffers and the
    // batched verify graphs (0 with one slot).
    static std::uint64_t extra_slot_graph_bytes(int32_t slots);

    explicit ModelRuntime(const RuntimeOptions& options);
    ~ModelRuntime();
    ModelRuntime(const ModelRuntime&)            = delete;
    ModelRuntime& operator=(const ModelRuntime&) = delete;

    [[nodiscard]] const RuntimeOptions& options() const noexcept { return options_; }
    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }
    [[nodiscard]] const ModelWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] ModelWeights& mutable_weights() noexcept { return weights_; }
    [[nodiscard]] const DFlashWeights& dflash_weights() const noexcept { return dflash_weights_; }
    [[nodiscard]] bool has_dflash() const noexcept { return dflash_weights_.loaded(); }
    [[nodiscard]] const DmtpWeights& dmtp_weights() const noexcept { return dmtp_weights_; }
    [[nodiscard]] bool has_dmtp() const noexcept { return dmtp_weights_.loaded(); }
    [[nodiscard]] const LoopWeights& loop_weights() const noexcept { return loop_weights_; }
    [[nodiscard]] bool has_loop() const noexcept { return loop_weights_.loaded(); }
    [[nodiscard]] bool has_vision() const noexcept { return vision_encoder_ != nullptr; }
    [[nodiscard]] std::size_t vision_vram_bytes() const noexcept {
        return vision_encoder_ ? vision_encoder_->vram_bytes() : 0;
    }
    [[nodiscard]] VisionEncoder* vision_encoder() noexcept { return vision_encoder_.get(); }
    [[nodiscard]] ModelState& state() noexcept { return *state_; }
    [[nodiscard]] const ModelState& state() const noexcept { return *state_; }
    [[nodiscard]] Workspace& ws() noexcept { return workspace_->get(); }
    [[nodiscard]] const WorkspaceBuffer& workspace_buffer() const noexcept { return *workspace_; }
    [[nodiscard]] Forward& forward() noexcept { return *forward_; }
    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }
    [[nodiscard]] io::PleStore& ple_store() noexcept { return *ple_store_; }
    [[nodiscard]] const io::PleStore& ple_store() const noexcept { return *ple_store_; }
    [[nodiscard]] bool ple_in_vram() const noexcept { return ple_vram_.p != nullptr; }
    [[nodiscard]] std::size_t ple_vram_bytes() const noexcept { return ple_vram_.bytes; }
    [[nodiscard]] uint8_t* ple_staging_host() const noexcept {
        return static_cast<uint8_t*>(ple_buf_[0].data());
    }
    [[nodiscard]] const uint8_t* ple_staging_device() const noexcept {
        return static_cast<const uint8_t*>(ple_buf_[0].device_ptr());
    }
    [[nodiscard]] std::size_t host_pinned_bytes() const noexcept {
        return ple_buf_[0].size() + ple_buf_[1].size() +
               (input_staging_[0] ? input_staging_[0]->size() : 0) +
               (input_staging_[1] ? input_staging_[1]->size() : 0);
    }

    // New sequence: zero all state, position 0, n-gram history at sequence start.
    void reset_sequence();
    // Whether the drafter's K/V ring (DFlash2 / DMTP) holds the last 2048 positions. A prefill
    // skips ring writes below the window before its sequence's end, so a prefill stopped early
    // (cancelled) leaves a hole; such a state must not be parked for reuse.
    [[nodiscard]] bool drafter_ring_complete() const noexcept;
    [[nodiscard]] int32_t slot_count() const noexcept { return static_cast<int32_t>(slots_.size()); }
    [[nodiscard]] int32_t active_slot() const noexcept { return active_slot_; }
    void bind_slot(int32_t slot);
    // Slot `slot`'s state (the bound slot's is state()); its address never changes.
    [[nodiscard]] ModelState& slot_state(int32_t slot) {
        return *slots_.at(static_cast<std::size_t>(slot)).state;
    }
    [[nodiscard]] int32_t position() const noexcept { return position_; }
    // Slot `slot`'s sequence position (the bound slot's is position()).
    [[nodiscard]] int32_t slot_position(int32_t slot) const {
        return slot == active_slot_ ? position_ : slots_.at(static_cast<std::size_t>(slot)).position;
    }
    [[nodiscard]] int32_t rope_delta() const noexcept { return rope_delta_; }
    void set_rope_delta(int32_t delta) noexcept { rope_delta_ = delta; }
    [[nodiscard]] const io::NgramHistory& ngram_history() const noexcept { return history_; }

    // Encodes all images whose token spans intersect [min_token_pos, inf) into a reusable GPU buffer.
    EncodedVisionBatch encode_vision(std::span<const VisionImageInput> images,
                                     int32_t min_token_pos = 0);
    // Device bytes encode_vision(images) in slot `slot` may allocate beyond what is held now (the
    // slot's embedding buffer, encoder scratch and cache growth at their peak), counting every
    // image (patch pointers are not read). VRAM admission budgets them.
    [[nodiscard]] std::size_t vision_growth_bytes(std::span<const VisionImageInput> images,
                                                  int32_t slot) const;

    // Eager prefill of `tokens` at the current position (chunks of prefill_chunk). When MTP is
    // enabled, the MTP layer runs over every prompt position whose next token is known.
    void prefill(std::span<const int32_t> tokens, const PrefillHooks* hooks = nullptr,
                 std::optional<int32_t> next_token = std::nullopt,
                 const VisionPrefillInput* vision  = nullptr);
    [[nodiscard]] int32_t last_rows() const noexcept { return last_rows_; }

    // Next nonzero step sequence number of the bound slot (used by draft RNG). Each slot counts
    // its own steps, so a sequence's draft draws do not depend on what other slots ran; with one
    // slot this is 2.1's single counter. The value is domain-separated by the slot's draft stream
    // (default: the slot index; stream 0 returns the plain counter, as 2.1), so two slots whose
    // requests share a seed and positions never draw the same draft uniforms.
    uint32_t next_seq();
    // Sets the bound slot's draft stream (< 32). Tools that replay one sequence in two slots
    // (qwengine-batch-check's reference slots) give both the same stream.
    void set_draft_stream(uint32_t stream);
    // Serial multi-slot serving (one request at a time): one step counter shared by every slot
    // and no stream separation, so a request draws 2.1's draft uniforms whichever slot it lands
    // on. Call before the first request.
    void set_shared_draft_seq(bool shared) noexcept { shared_seq_ = shared; }

    // Advance position/history after tokens were committed by a decode/verify step.
    void commit(std::span<const int32_t> tokens);

    // DFlash2 per-sequence recently-used out-of-draft-vocab token supplement (<= 512 ids).
    void reset_dflash_supplement(std::span<const int32_t> seed_tokens = {});
    void note_dflash_tokens(std::span<const int32_t> tokens);
    void sync_dflash_supplement(cudaStream_t s);
    // The bound slot's supplement as sync_dflash_supplement would upload it (empty when the
    // drafter has no short draft vocabulary, whose kernels then never read it).
    [[nodiscard]] std::span<const int32_t> dflash_supplement() const noexcept {
        if (dflash_in_draft_vocab_.empty()) return {};
        return {dflash_supp_ids_.data(), std::size_t(dflash_supp_count_)};
    }

    // Session snapshots (GDN recurrent + conv, PLE conv, indexer raw-key rings).
    [[nodiscard]] std::size_t snapshot_bytes() const;
    void snapshot_to(void* host) const;
    // Launches D2H snapshot asynchronously on bg_stream_ after stream_ reaches `ready_event`,
    // recording `done_event` on bg_stream_ when all regions are copied into `host`.
    void snapshot_to_async(void* host, cudaEvent_t ready_event, cudaEvent_t done_event) const;
    // Stages snapshot_regions() via a fast D2D copy into a lazy VRAM staging buffer on stream_,
    // then copies the staged buffer D2H on bg_stream_ so subsequent kernels on stream_ may mutate
    // live state immediately without stalling on PCIe. Returns false if VRAM headroom is low.
    [[nodiscard]] bool snapshot_to_staged_async(void* host, cudaEvent_t ready_event,
                                                cudaEvent_t done_event) const;
    void restore_from(const void* host, int32_t position, const io::NgramHistory& history);

    // Full branch snapshots (non-position state + active [0..position) QSA KV & indexer planes).
    // With `spill` (the bound slot's KV spill, covering `position`), positions it holds are copied
    // from it instead of the device, where they are no longer mapped.
    [[nodiscard]] std::size_t full_snapshot_bytes(int32_t position) const;
    void snapshot_full_to(void* host, int32_t position, const KvSpill* spill = nullptr) const;
    void restore_full_from(const void* host, int32_t position, const io::NgramHistory& history);
    // Restores an earlier checkpoint `target_position <= full_position` using the position-addressed
    // KV/indexer prefix stored inside `full_host` together with `fixed_host` (snapshot_bytes at
    // `target_position`).
    void restore_full_from_at(const void* full_host, int32_t full_position, const void* fixed_host,
                              int32_t target_position, const io::NgramHistory& history);

    [[nodiscard]] std::string summary() const;

private:
    void prefill_chunk(const int32_t* tokens, int32_t T, bool has_next, int32_t next,
                       const PrefillHooks* hooks, bool skip_swa = false,
                       const VisionPrefillInput* vision = nullptr);

    RuntimeOptions options_;
    ModelConfig config_;
    cudaStream_t stream_     = nullptr;
    cudaStream_t bg_stream_  = nullptr;  // lowest priority; verify GDN/PLE folds
    cudaStream_t aux_stream_ = nullptr;  // short parallel branches inside a layer
    ModelWeights weights_;
    DFlashWeights dflash_weights_;
    DmtpWeights dmtp_weights_;
    LoopWeights loop_weights_;
    std::unique_ptr<VisionEncoder> vision_encoder_;
    std::unique_ptr<io::PleStore> ple_store_;
    DeviceBuffer ple_vram_;
    kernels::PleDeviceTable ple_device_table_{};
    struct SequenceSlot {
        std::unique_ptr<ModelState> state;
        DeviceBuffer vision_embed_buf;
        io::NgramHistory history{};
        int32_t position   = 0;
        int32_t rope_delta = 0;
        int32_t last_rows  = 0;
        std::array<int32_t, kernels::kDflashMaxSupplement> dflash_supp_ids{};
        int32_t dflash_supp_count     = 0;
        int32_t dflash_supp_write_pos = 0;
        uint32_t seq                  = 0;
        uint32_t draft_stream         = 0;
        int32_t swa_gap_end           = 0;
    };
    std::vector<SequenceSlot> slots_;
    int32_t active_slot_ = 0;
    ModelState* state_   = nullptr;  // non-owning pointer to slots_[active_slot_].state
    std::unique_ptr<WorkspaceBuffer> workspace_;
    std::unique_ptr<kernels::CublasLtContext> cublas_;
    MappedHostBuffer ple_buf_[2];
    std::unique_ptr<PinnedHostBuffer> input_staging_[2];
    cudaEvent_t stage_done_[2] = {nullptr, nullptr};
    int32_t stage_slot_        = 0;
    std::unique_ptr<Forward> forward_;
    io::NgramHistory history_{};
    int32_t position_   = 0;
    int32_t rope_delta_ = 0;
    int32_t last_rows_  = 0;
    uint32_t seq_       = 0;
    uint32_t draft_stream_ = 0;
    bool shared_seq_       = false;  // set_shared_draft_seq
    // End of the last prefill chunk that skipped the drafter ring writes (0 = none since the
    // sequence started or was restored).
    int32_t swa_gap_end_ = 0;

    // Host tracking for DFlash2 per-sequence supplement (only active when draft_head is built).
    std::vector<uint8_t> dflash_in_draft_vocab_;
    std::vector<uint32_t> dflash_supp_stamp_;
    uint32_t dflash_supp_epoch_ = 1;
    std::array<int32_t, kernels::kDflashMaxSupplement> dflash_supp_ids_{};
    int32_t dflash_supp_count_     = 0;
    int32_t dflash_supp_write_pos_ = 0;
    bool dflash_supp_dirty_        = true;
    std::unique_ptr<PinnedHostBuffer> dflash_supp_stage_;
    mutable DeviceBuffer snapshot_stage_;
};

}  // namespace qwengine::model
