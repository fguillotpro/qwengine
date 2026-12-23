#include "model/runtime.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "model/mrope.h"
#include "qwengine/types.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr int32_t kDefaultDraftVocab = 32768;
// Drafter sliding window (DFlash2 / DMTP K/V rings): a prefill writes only the positions within
// this many tokens before its last snapshot or the sequence's end.
constexpr int32_t kSwaKeepRing = 2048;

bool has_mrope_arrays(const VisionPrefillInput* vision) noexcept {
    return vision->mrope_t != nullptr && vision->mrope_h != nullptr && vision->mrope_w != nullptr;
}

}  // namespace

std::uint64_t ModelRuntime::slots_state_budget(const StateOptions& state, int32_t slots) {
    const std::uint64_t full = ModelState::device_bytes(state);
    if (slots <= 1) return full;
    bool vmm = true;  // as ModelState: QWENGINE_KV_VMM=0 allocates every slot in full
    if (const char* env = std::getenv("QWENGINE_KV_VMM")) vmm = std::atoi(env) != 0;
    const std::uint64_t other = vmm ? ModelState::initial_device_bytes(state) : full;
    return full + std::uint64_t(slots - 1) * other;
}

std::uint64_t ModelRuntime::extra_slot_graph_bytes(int32_t slots) {
    if (slots <= 1) return 0;
    constexpr std::uint64_t kSlotGraphBytes = 64ull << 20;  // decode graphs + step buffers (~55 MiB)
    // Batched verify: graphs for B = 2..min(slots, 8) at the W table's widths (W <= 4: 34 MiB at
    // B <= 4, 72-96 MiB at B <= 8, so 16 MiB per B), the batched drafter's scratch and the
    // runner's step buffers.
    constexpr std::uint64_t kVerifyGraphBytesPerB = 16ull << 20;
    constexpr std::uint64_t kRunnerBufferBytes    = 4ull << 20;
    const auto bmax = std::uint64_t(std::min<int32_t>(slots, dims::kMaxStepTokens));
    const std::uint64_t verify =
        (bmax - 1) * kVerifyGraphBytesPerB + dflash_batch_scratch_bytes() + kRunnerBufferBytes;
    return std::uint64_t(slots - 1) * kSlotGraphBytes + verify;
}

int32_t ModelRuntime::resolve_auto_context(const RuntimeOptions& options,
                                           int32_t model_max_positions) {
    const int32_t cap_hi =
        std::max<int32_t>(4096, (model_max_positions / 4096) * 4096);
    std::size_t free_vram = 0, total_vram = 0;
    if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess || free_vram == 0) {
        return std::min<int32_t>(131072, cap_hi);
    }
    const bool has_dflash = !options.dflash_dir.empty();
    const bool has_mtp    = !has_dflash && options.mtp;
    const bool has_loop   = !options.loop_dir.empty() && options.loop_depth != 1;
    const int32_t loop_passes =
        has_loop ? (options.loop_depth > 1 ? options.loop_depth : 2) : 1;

    // Conservative fixed VRAM estimate (excluding embed, state, and workspace).
    constexpr std::uint64_t kExpertLayerBytes = 432ull << 20;
    const std::uint64_t experts_est =
        std::uint64_t(dims::kLayers + (has_mtp ? 1 : 0)) * kExpertLayerBytes;
    const std::uint64_t dense_est =
        (options.dense_bf16 ? (5250ull << 20) : (2720ull << 20)) +
        (has_mtp ? (80ull << 20) : 0);
    const std::uint64_t dflash_est = has_dflash ? (200ull << 20) : 0;
    const std::uint64_t draft_est =
        (has_mtp || (has_dflash && options.dflash_use_draft_head)) ? (100ull << 20) : 0;
    const std::uint64_t loop_est = has_loop ? (128ull << 20) : 0;
    // The ViT encoder (~852 MiB BF16) loads whenever vision is enabled and the weights exist.
    const std::uint64_t vision_est = options.enable_vision ? (900ull << 20) : 0;
    constexpr std::uint64_t kAutoHeadroom = 768ull << 20;
    const std::uint64_t fixed_est = experts_est + dense_est + dflash_est + draft_est + loop_est +
                                    vision_est + kAutoHeadroom;
    const std::uint64_t embed_bytes =
        std::uint64_t(dims::kVocab) * std::uint64_t(dims::kHidden) * sizeof(__nv_bfloat16);

    auto fits = [&](int32_t ctx, std::uint64_t extra_reserve) -> bool {
        StateOptions sopt;
        sopt.max_context = ctx;
        sopt.kv_format   = options.kv;
        sopt.idx_keys    = options.idx_keys;
        sopt.has_mtp     = has_mtp;
        sopt.has_dflash  = has_dflash;
        sopt.loop_passes = loop_passes;
        WorkspaceOptions wsopt;
        wsopt.batch_rows = options.slots > 1 ? WorkspaceOptions::kBatchRows : 0;
        wsopt.max_tokens = std::max<int32_t>({options.prefill_chunk, dims::kMaxStepTokens,
                                              wsopt.batch_rows});
        wsopt.logit_rows = std::max<int32_t>({options.logit_rows, dims::kMaxStepTokens,
                                              wsopt.batch_rows});
        wsopt.max_blocks = (ctx + 3) / 4;
        wsopt.dense_bf16 = options.dense_bf16;
        wsopt.has_dflash = has_dflash;
        wsopt.has_loop   = has_loop;
        // One slot may grow to the full context; the others start at their initial mapping and
        // grow as VRAM admission allows (one shared workspace).
        const int32_t slots = std::max<int32_t>(1, options.slots);
        const std::uint64_t need = fixed_est + extra_reserve + slots_state_budget(sopt, slots) +
                                   extra_slot_graph_bytes(slots) +
                                   WorkspaceBuffer::device_bytes(wsopt);
        return need <= free_vram;
    };

    auto max_ctx = [&](std::uint64_t extra_reserve) -> int32_t {
        if (!fits(4096, extra_reserve)) return 0;
        int32_t lo = 1, hi = cap_hi / 4096;
        while (lo < hi) {
            const int32_t mid = lo + (hi - lo + 1) / 2;
            if (fits(mid * 4096, extra_reserve)) lo = mid;
            else hi = mid - 1;
        }
        return lo * 4096;
    };

    const int32_t with_embed = max_ctx(embed_bytes);
    if (with_embed >= std::min<int32_t>(131072, cap_hi)) {
        return with_embed;
    }
    const int32_t without_embed = max_ctx(0);
    return std::max<int32_t>(4096, without_embed);
}

ModelRuntime::ModelRuntime(const RuntimeOptions& options) : options_(options) {
    if (options_.prefill_chunk < dims::kMaxStepTokens ||
        options_.prefill_chunk % dims::kMaxStepTokens != 0) {
        throw std::invalid_argument("prefill_chunk must be a positive multiple of " +
                                    std::to_string(dims::kMaxStepTokens));
    }
    if (options_.logit_rows < dims::kMaxStepTokens) options_.logit_rows = dims::kMaxStepTokens;

    const auto t0 = std::chrono::steady_clock::now();
    config_       = ModelConfig::from_model_dir(options_.model_dir);
    if (options_.max_context == 0) {
        options_.max_context = resolve_auto_context(options_, config_.max_positions);
        spdlog::info("runtime: --ctx auto selected {} tokens", options_.max_context);
    }
    if (options_.max_context > config_.max_positions) {
        throw std::invalid_argument("max_context exceeds model max_position_embeddings (" +
                                    std::to_string(config_.max_positions) + ")");
    }

    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost));
    int least_prio = 0, greatest_prio = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&bg_stream_, cudaStreamNonBlocking, least_prio));
    const int aux_prio = std::min(least_prio, greatest_prio + 1);
    CUDA_CHECK(cudaStreamCreateWithPriority(&aux_stream_, cudaStreamNonBlocking, aux_prio));

    // A DMTP checkpoint in dflash_dir drafts from the native MTP head: keep MTP loaded.
    const bool has_dmtp   = !options_.dflash_dir.empty() && DmtpWeights::is_dmtp_dir(options_.dflash_dir);
    const bool has_dflash = !options_.dflash_dir.empty() && !has_dmtp;
    if (has_dflash) options_.mtp = false;
    if (has_dmtp) options_.mtp = true;

    try {
        SafetensorsModel sf(options_.model_dir);
        if (const char* ov = std::getenv("QWENGINE_MTP_OVERRIDE"); ov != nullptr && ov[0] != '\0') {
            const std::size_t n_ov = sf.overlay(ov);
            spdlog::info("runtime: overlaid {} tensors from QWENGINE_MTP_OVERRIDE={}", n_ov, ov);
        }
        const bool has_loop = !options_.loop_dir.empty() && options_.loop_depth != 1;
        StateOptions est_sopt;
        est_sopt.max_context = options_.max_context;
        est_sopt.kv_format   = options_.kv;
        est_sopt.idx_keys    = options_.idx_keys;
        est_sopt.has_mtp     = options_.mtp;
        est_sopt.has_dflash  = has_dflash;
        est_sopt.loop_passes = has_loop ? (options_.loop_depth > 1 ? options_.loop_depth : 2) : 1;
        // All slots (one at full context) and their graphs.
        const int32_t est_slots = std::max<int32_t>(1, options_.slots);
        const std::uint64_t est_state_bytes =
            slots_state_budget(est_sopt, est_slots) + extra_slot_graph_bytes(est_slots);
        const int32_t est_cap =
            ((options_.max_context + kernels::kQsaKvPageTokens - 1) / kernels::kQsaKvPageTokens) *
            kernels::kQsaKvPageTokens;
        WorkspaceOptions est_wsopt;
        est_wsopt.batch_rows = options_.slots > 1 ? WorkspaceOptions::kBatchRows : 0;
        est_wsopt.max_tokens = std::max(options_.prefill_chunk, est_wsopt.batch_rows);
        est_wsopt.logit_rows = std::max(options_.logit_rows, est_wsopt.batch_rows);
        est_wsopt.max_blocks = (est_cap + 3) / 4;
        est_wsopt.dense_bf16 = options_.dense_bf16;
        est_wsopt.has_dflash = has_dflash;
        est_wsopt.has_loop   = has_loop;
        const std::uint64_t est_ws_bytes     = WorkspaceBuffer::device_bytes(est_wsopt);
        const std::uint64_t est_dflash_bytes = has_dflash ? (200ull << 20) : 0;
        const std::uint64_t est_draft_bytes =
            (options_.mtp || (has_dflash && options_.dflash_use_draft_head)) ? (100ull << 20) : 0;
        const std::uint64_t est_loop_bytes   = has_loop ? (128ull << 20) : 0;
        constexpr std::uint64_t kHeadroom    = 512ull << 20;  // cuBLASLt + CUDA graphs + margin
        const std::uint64_t post_dflash_reserve =
            est_state_bytes + est_ws_bytes + est_draft_bytes + est_loop_bytes + kHeadroom;

        const bool has_vision =
            options_.enable_vision && sf.contains("model.visual.patch_embed.proj.weight");
        const std::uint64_t est_vision_bytes = has_vision ? (900ull << 20) : 0;

        WeightsOptions wopt;
        wopt.dense_bf16         = options_.dense_bf16;
        wopt.load_mtp_experts   = options_.mtp;
        wopt.read_threads       = options_.read_threads;
        wopt.embed_vram_reserve = post_dflash_reserve + est_dflash_bytes + est_vision_bytes;
        weights_                = ModelWeights::load(sf, stream_, wopt);
        if (options_.enable_vision) {
            vision_encoder_ = VisionEncoder::try_load(sf, stream_);
        }

        if (has_dflash) {
            dflash_weights_ = DFlashWeights::load(options_.dflash_dir, stream_, options_.dense_bf16,
                                                  post_dflash_reserve);
        }
        if (has_dmtp) {
            if (options_.dense_bf16) throw StartupError("DMTP drafting does not support --dense-bf16");
            if (!weights_.has_mtp()) throw StartupError("DMTP drafting needs the model's MTP layer");
            dmtp_weights_ = DmtpWeights::load(options_.dflash_dir, stream_);
        }

        if (!options_.loop_dir.empty() && options_.loop_depth != 1) {
            LoopLoadOptions lopt;
            lopt.depth_override        = options_.loop_depth;
            lopt.cd_omega_override     = options_.loop_cd_omega;
            lopt.cd_ref_first_override = options_.loop_cd_ref_first;
            loop_weights_              = LoopWeights::load(options_.loop_dir, stream_, lopt);
        }

        const bool block_draft = has_dflash || has_dmtp;
        if ((options_.mtp && !has_dmtp) || (block_draft && options_.dflash_use_draft_head)) {
            const std::filesystem::path vocab_path = options_.model_dir / "draft-vocab.bin";
            std::error_code ec;
            const auto bytes = std::filesystem::file_size(vocab_path, ec);
            std::vector<int32_t> vocab;
            if (!ec && (bytes == 8192 * sizeof(int32_t) || bytes == 16384 * sizeof(int32_t) ||
                        bytes == 32768 * sizeof(int32_t) || bytes == 49152 * sizeof(int32_t))) {
                vocab.resize(bytes / sizeof(int32_t));
                std::ifstream in(vocab_path, std::ios::binary);
                if (!in.read(reinterpret_cast<char*>(vocab.data()), std::streamsize(bytes))) {
                    throw StartupError("cannot read " + vocab_path.string());
                }
            } else {
                // Qwen4 BPE IDs 0..N-33 are ordered by merge frequency rank; append the 32 core
                // control/special tokens (248044..248075: <|endoftext|>, <|im_end|>, </think>,
                // <tool_call>, etc.). Target verification always uses the full 248,320-row lm_head.
                int32_t draft_vocab_size = kDefaultDraftVocab;
                const char* env = std::getenv("QWENGINE_DRAFT_VOCAB");
                if (!env && block_draft) env = std::getenv("QWENGINE_DFLASH_DRAFT_VOCAB");
                if (env) {
                    const int v = std::atoi(env);
                    if (v == 8192 || v == 16384 || v == 32768 || v == 49152) draft_vocab_size = v;
                }
                constexpr int32_t kSpecialBase  = 248044;
                constexpr int32_t kSpecialCount = 32;
                const int32_t bpe_count         = draft_vocab_size - kSpecialCount;
                vocab.resize(std::size_t(draft_vocab_size));
                for (int32_t i = 0; i < bpe_count; ++i) vocab[std::size_t(i)] = i;
                for (int32_t i = 0; i < kSpecialCount; ++i) {
                    vocab[std::size_t(bpe_count + i)] = kSpecialBase + i;
                }
            }
            weights_.build_draft_head(vocab, stream_);
            if (block_draft) {
                dflash_in_draft_vocab_.assign(dims::kVocab, 0);
                for (int32_t id : vocab) {
                    if (id >= 0 && id < dims::kVocab) dflash_in_draft_vocab_[std::size_t(id)] = 1;
                }
                dflash_supp_stamp_.assign(dims::kVocab, 0);
                dflash_supp_epoch_ = 1;
                dflash_supp_stage_ = std::make_unique<PinnedHostBuffer>(
                    sizeof(int32_t) * (kernels::kDflashMaxSupplement + 4));
            }
            spdlog::info("Draft head: {} draft-vocabulary rows ({:.1f} MiB){}", vocab.size(),
                         double(vocab.size()) * dims::kHidden / double(1 << 20),
                         block_draft ? " + 512-token per-sequence supplement" : "");
        }

        StateOptions sopt;
        sopt.max_context     = options_.max_context;
        sopt.kv_format       = options_.kv;
        sopt.idx_keys        = options_.idx_keys;
        sopt.has_mtp         = options_.mtp;
        sopt.has_dflash      = has_dflash;
        sopt.has_dmtp        = has_dmtp;
        sopt.loop_passes     = loop_weights_.num_passes();
        sopt.loop_core_start = loop_weights_.core_start();
        sopt.loop_core_end   = loop_weights_.core_end();
        const int32_t nslots = std::max<int32_t>(1, options_.slots);
        slots_.reserve(static_cast<std::size_t>(nslots));
        for (int32_t i = 0; i < nslots; ++i) {
            SequenceSlot s;
            s.state        = std::make_unique<ModelState>(sopt);
            s.draft_stream = static_cast<uint32_t>(i) & 31u;
            slots_.push_back(std::move(s));
        }
        active_slot_ = 0;
        state_       = slots_[0].state.get();

        WorkspaceOptions wsopt;
        wsopt.batch_rows = nslots > 1 ? WorkspaceOptions::kBatchRows : 0;
        // A batched step runs up to batch_rows rows through the same buffers, even with a smaller
        // prefill chunk.
        wsopt.max_tokens = std::max(options_.prefill_chunk, wsopt.batch_rows);
        // lm_head of a batched verify step (options_.logit_rows keeps slicing full prefill logits).
        wsopt.logit_rows = std::max(options_.logit_rows, wsopt.batch_rows);
        wsopt.max_blocks = (state_->capacity() + 3) / 4;
        wsopt.dense_bf16 = options_.dense_bf16;
        wsopt.has_dflash = has_dflash;
        wsopt.has_dmtp   = has_dmtp;
        wsopt.has_loop   = loop_weights_.loaded();
        wsopt.loop_rank  = std::max(loop_weights_.config().entry_rank,
                                    loop_weights_.config().mixer_rank);
        workspace_       = std::make_unique<WorkspaceBuffer>(wsopt);

        cublas_ = std::make_unique<kernels::CublasLtContext>();

        // Keep the 19.07 GiB PLE table directly in VRAM on 48-96+ GB GPUs (zero page faults,
        // zero host gather, zero PCIe traffic). Decide VRAM placement before opening PleStore so
        // QWENGINE_PLE_INT4=1 does not build and immediately discard a 10.73 GiB host table.
        int force_ple_vram = -1;
        if (const char* env = std::getenv("QWENGINE_PLE_VRAM")) {
            if (std::strcmp(env, "0") == 0) force_ple_vram = 0;
            else if (std::strcmp(env, "1") == 0) force_ple_vram = 1;
        }
        std::size_t free_vram = 0, total_vram = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
        if (nslots > 1) {
            // Keep one slot's growth to the full context and the other slots' graphs free (one
            // slot: 2.1's rule).
            const std::uint64_t keep = (state_->bytes() - state_->mapped_bytes()) +
                                       extra_slot_graph_bytes(nslots);
            free_vram -= std::min<std::size_t>(free_vram, keep);
        }
        constexpr std::uint64_t kPleEstBytes = 20ULL << 30;
        const bool likely_ple_vram =
            (force_ple_vram == 1) ||
            (force_ple_vram != 0 && free_vram >= kPleEstBytes + (2ULL << 30));

        const int32_t eos =
            config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
        ple_store_ = std::make_unique<io::PleStore>(sf, eos, /*allow_int4=*/!likely_ple_vram);

        const std::uint64_t ple_total_bytes = ple_store_->table_bytes();
        const bool load_ple_vram =
            (force_ple_vram == 1) ||
            (force_ple_vram != 0 && free_vram >= ple_total_bytes + (2ULL << 30));

        if (load_ple_vram) {
            const auto t_ple = std::chrono::steady_clock::now();
            ple_vram_        = DeviceBuffer(static_cast<std::size_t>(ple_total_bytes));
            const std::size_t sbytes = static_cast<std::size_t>(ple_store_->shard_bytes());
            PinnedHostBuffer stage[2] = {PinnedHostBuffer(sbytes), PinnedHostBuffer(sbytes)};
            cudaEvent_t copy_done[2]  = {nullptr, nullptr};
            CUDA_CHECK(cudaEventCreateWithFlags(&copy_done[0], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&copy_done[1], cudaEventDisableTiming));
            try {
                auto* dst_base = static_cast<std::uint8_t*>(ple_vram_.p);
                for (int s = 0; s < io::kNgramShards; ++s) {
                    const int slot = s & 1;
                    if (s >= 2) CUDA_CHECK(cudaEventSynchronize(copy_done[slot]));
                    ple_store_->read_shard(s, stage[slot].data());
                    CUDA_CHECK(cudaMemcpyAsync(dst_base + std::size_t(s) * sbytes,
                                               stage[slot].data(), sbytes, cudaMemcpyHostToDevice,
                                               stream_));
                    CUDA_CHECK(cudaEventRecord(copy_done[slot], stream_));
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            } catch (...) {
                cudaEventDestroy(copy_done[0]);
                cudaEventDestroy(copy_done[1]);
                throw;
            }
            cudaEventDestroy(copy_done[0]);
            cudaEventDestroy(copy_done[1]);

            const io::PleParams& pp    = ple_store_->params();
            ple_device_table_.data     = static_cast<const std::uint8_t*>(ple_vram_.p);
            ple_device_table_.eos      = pp.eos;
            ple_device_table_.weight_scale = pp.weight_scale;
            std::copy_n(pp.multipliers, 3, ple_device_table_.multipliers);
            std::copy_n(pp.head_sizes, io::kNgramHeads, ple_device_table_.head_sizes);
            std::copy_n(pp.head_offsets, io::kNgramHeads, ple_device_table_.head_offsets);
            ple_store_->release_host_mappings();

            const double ple_secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ple).count();
            spdlog::info("loaded PLE table into VRAM ({:.2f} GiB in {:.2f} s)",
                         double(ple_total_bytes) / double(1ULL << 30), ple_secs);
        } else {
            // Host PLE rows of a prefill chunk or of a batched step (workspace max_tokens rows).
            const std::size_t ple_bytes =
                std::size_t(wsopt.max_tokens) * dims::kPleHeads * ple_store_->row_bytes();
            ple_buf_[0] = MappedHostBuffer(ple_bytes);
            ple_buf_[1] = MappedHostBuffer(ple_bytes);
            ple_store_->start_background_prewarm(options_.ple_prewarm_partial);
        }
        const std::size_t in_bytes =
            sizeof(int32_t) * (6 * std::size_t(options_.prefill_chunk) + 128);
        for (int i = 0; i < 2; ++i) {
            input_staging_[i] = std::make_unique<PinnedHostBuffer>(in_bytes);
            CUDA_CHECK(cudaEventCreateWithFlags(&stage_done_[i], cudaEventDisableTiming));
        }
    } catch (const std::exception& e) {
        const std::string what = e.what();
        if (what.find("out of memory") != std::string::npos ||
            what.find("cudaMalloc") != std::string::npos) {
            throw StartupError("not enough GPU memory for qwengine (" + what +
                               "); stop other GPU processes or lower --ctx / --prefill-chunk");
        }
        throw;
    }

    ForwardContext ctx;
    ctx.weights          = &weights_;
    ctx.state            = state_;
    ctx.ws               = &workspace_->get();
    ctx.ple_rows         = ple_in_vram() ? nullptr : ple_staging_device();
    ctx.ple_weight_scale = ple_store_->weight_scale();
    ctx.ple_int4         = !ple_in_vram() && ple_store_->is_int4();
    ctx.ple_device_table = ple_device_table_;
    ctx.dense_bf16       = options_.dense_bf16;
    ctx.fp8_path         = options_.fp8_path;
    ctx.cublas           = cublas_.get();
    ctx.bg_stream        = bg_stream_;
    ctx.aux_stream       = aux_stream_;
    ctx.dflash           = has_dflash ? &dflash_weights_ : nullptr;
    ctx.dmtp             = has_dmtp ? &dmtp_weights_ : nullptr;
    ctx.loop             = loop_weights_.loaded() ? &loop_weights_ : nullptr;
    forward_             = std::make_unique<Forward>(ctx);

    reset_sequence();
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("runtime ready in {:.1f} s: {}", secs, summary());
}

ModelRuntime::~ModelRuntime() {
    if (stream_) {
        cudaStreamSynchronize(stream_);
        forward_.reset();
        if (bg_stream_) {
            cudaStreamSynchronize(bg_stream_);
            cudaStreamDestroy(bg_stream_);
        }
        if (aux_stream_) {
            cudaStreamSynchronize(aux_stream_);
            cudaStreamDestroy(aux_stream_);
        }
        for (auto& ev : stage_done_) {
            if (ev) {
                cudaEventDestroy(ev);
                ev = nullptr;
            }
        }
        cudaStreamDestroy(stream_);
    }
}

void ModelRuntime::bind_slot(int32_t slot) {
    if (slot < 0 || slot >= slot_count()) {
        throw std::out_of_range("ModelRuntime::bind_slot: slot out of range");
    }
    if (slot == active_slot_) return;
    // Save active slot scalars and DFlash2 supplement.
    SequenceSlot& cur         = slots_[static_cast<std::size_t>(active_slot_)];
    cur.history               = history_;
    cur.position              = position_;
    cur.rope_delta            = rope_delta_;
    cur.last_rows             = last_rows_;
    cur.dflash_supp_ids       = dflash_supp_ids_;
    cur.dflash_supp_count     = dflash_supp_count_;
    cur.dflash_supp_write_pos = dflash_supp_write_pos_;
    if (!shared_seq_) {
        cur.seq          = seq_;
        cur.draft_stream = draft_stream_;
    }
    cur.swa_gap_end           = swa_gap_end_;

    // Bind target slot.
    active_slot_              = slot;
    SequenceSlot& dst         = slots_[static_cast<std::size_t>(active_slot_)];
    state_                    = dst.state.get();
    forward_->set_state(*state_);
    history_                  = dst.history;
    position_                 = dst.position;
    rope_delta_               = dst.rope_delta;
    last_rows_                = dst.last_rows;
    dflash_supp_ids_          = dst.dflash_supp_ids;
    dflash_supp_count_        = dst.dflash_supp_count;
    dflash_supp_write_pos_    = dst.dflash_supp_write_pos;
    if (!shared_seq_) {
        seq_          = dst.seq;
        draft_stream_ = dst.draft_stream;
    }
    swa_gap_end_              = dst.swa_gap_end;
    if (!dflash_supp_stamp_.empty()) {
        if (++dflash_supp_epoch_ == 0) {
            std::fill(dflash_supp_stamp_.begin(), dflash_supp_stamp_.end(), 0u);
            dflash_supp_epoch_ = 1;
        }
        for (int32_t i = 0; i < dflash_supp_count_; ++i) {
            const int32_t tok = dflash_supp_ids_[static_cast<std::size_t>(i)];
            if (tok >= 0 && static_cast<std::size_t>(tok) < dflash_supp_stamp_.size()) {
                dflash_supp_stamp_[static_cast<std::size_t>(tok)] = dflash_supp_epoch_;
            }
        }
        dflash_supp_dirty_ = true;
    }
}

void ModelRuntime::reset_sequence() {
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    state_->reset(stream_);
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_    = io::NgramHistory::start(eos);
    position_   = 0;
    rope_delta_ = 0;
    last_rows_  = 0;
    swa_gap_end_ = 0;
    reset_dflash_supplement();
}

bool ModelRuntime::drafter_ring_complete() const noexcept {
    return swa_gap_end_ == 0 || position_ - kSwaKeepRing >= swa_gap_end_;
}

EncodedVisionBatch ModelRuntime::encode_vision(std::span<const VisionImageInput> images,
                                               int32_t min_token_pos) {
    EncodedVisionBatch out;
    if (images.empty()) return out;
    if (!vision_encoder_) {
        throw RequestError(
            RequestErrorKind::InvalidRequest,
            options_.enable_vision
                ? "vision encoder weights (model.visual.*) are not present in this checkpoint"
                : "vision is disabled (--no-vision)");
    }
    int64_t total_tokens = 0;
    for (const auto& img : images) {
        if (img.token_offset + img.token_count <= min_token_pos) continue;
        total_tokens += img.token_count;
    }
    if (total_tokens == 0) return out;

    const std::size_t need_bytes =
        static_cast<std::size_t>(total_tokens) * dims::kVisionOutHidden * sizeof(__nv_bfloat16);
    DeviceBuffer& vbuf = slots_[static_cast<std::size_t>(active_slot_)].vision_embed_buf;
    if (vbuf.bytes < need_bytes) {
        vbuf = DeviceBuffer(need_bytes);
    }
    auto* dev_base = static_cast<__nv_bfloat16*>(vbuf.p);
    out.embeds     = dev_base;
    out.token_positions.reserve(static_cast<std::size_t>(total_tokens));

    // The scratch for the largest uncached image, allocated once (vision_growth_bytes counts it).
    int32_t max_patches = 0;
    for (const auto& img : images) {
        if (img.token_offset + img.token_count <= min_token_pos) continue;
        if (vision_encoder_->is_cached(img.content_hash, img.grid_h, img.grid_w)) continue;
        max_patches = std::max(max_patches, img.grid_h * img.grid_w);
    }
    if (max_patches > 0) vision_encoder_->ensure_scratch(max_patches);

    int64_t cursor = 0;
    for (const auto& img : images) {
        if (img.token_offset + img.token_count <= min_token_pos) continue;
        vision_encoder_->encode_image(img.patches, img.grid_h, img.grid_w,
                                      dev_base + cursor * dims::kVisionOutHidden, stream_,
                                      img.content_hash);
        for (int32_t k = 0; k < img.token_count; ++k) {
            out.token_positions.push_back(img.token_offset + k);
        }
        cursor += img.token_count;
    }
    return out;
}

std::size_t ModelRuntime::vision_growth_bytes(std::span<const VisionImageInput> images,
                                              int32_t slot) const {
    if (images.empty() || !vision_encoder_) return 0;
    int64_t tokens          = 0;
    int32_t max_patches     = 0;
    std::size_t cache_bytes = 0;
    for (const auto& img : images) {
        tokens += img.token_count;
        if (vision_encoder_->is_cached(img.content_hash, img.grid_h, img.grid_w)) continue;
        max_patches = std::max(max_patches, img.grid_h * img.grid_w);
        const std::size_t out =
            std::size_t(img.token_count) * dims::kVisionOutHidden * sizeof(__nv_bfloat16);
        if (img.content_hash != 0 && out <= VisionEncoder::kEmbedCacheMaxBytes) cache_bytes += out;
    }
    std::size_t bytes = vision_encoder_->encode_growth_bytes(max_patches, cache_bytes);
    const std::size_t embed =
        std::size_t(tokens) * dims::kVisionOutHidden * sizeof(__nv_bfloat16);
    if (slots_.at(std::size_t(slot)).vision_embed_buf.bytes < embed) bytes += embed;
    return bytes;
}

void ModelRuntime::reset_dflash_supplement(std::span<const int32_t> seed_tokens) {
    if (dflash_in_draft_vocab_.empty()) return;
    if (++dflash_supp_epoch_ == 0) {
        std::fill(dflash_supp_stamp_.begin(), dflash_supp_stamp_.end(), 0u);
        dflash_supp_epoch_ = 1;
    }
    dflash_supp_count_     = 0;
    dflash_supp_write_pos_ = 0;
    dflash_supp_dirty_     = true;
    if (!seed_tokens.empty()) note_dflash_tokens(seed_tokens);
}

void ModelRuntime::note_dflash_tokens(std::span<const int32_t> tokens) {
    if (dflash_in_draft_vocab_.empty()) return;
    const uint32_t ep = dflash_supp_epoch_;
    for (const int32_t tok : tokens) {
        if (tok < 0 || tok >= dims::kVocab) continue;
        if (dflash_in_draft_vocab_[std::size_t(tok)]) continue;
        if (dflash_supp_stamp_[std::size_t(tok)] == ep) continue;
        if (dflash_supp_count_ < kernels::kDflashMaxSupplement) {
            dflash_supp_ids_[std::size_t(dflash_supp_count_++)] = tok;
        } else {
            const int32_t old_tok = dflash_supp_ids_[std::size_t(dflash_supp_write_pos_)];
            dflash_supp_stamp_[std::size_t(old_tok)]               = 0u;
            dflash_supp_ids_[std::size_t(dflash_supp_write_pos_)]  = tok;
            dflash_supp_write_pos_ = (dflash_supp_write_pos_ + 1) % kernels::kDflashMaxSupplement;
        }
        dflash_supp_stamp_[std::size_t(tok)] = ep;
        dflash_supp_dirty_                   = true;
    }
}

void ModelRuntime::sync_dflash_supplement(cudaStream_t s) {
    if (!dflash_supp_dirty_ || dflash_in_draft_vocab_.empty() || !dflash_supp_stage_) return;
    auto* stage = static_cast<int32_t*>(dflash_supp_stage_->data());
    stage[0]    = dflash_supp_count_;
    if (dflash_supp_count_ > 0) {
        std::memcpy(stage + 4, dflash_supp_ids_.data(),
                    sizeof(int32_t) * std::size_t(dflash_supp_count_));
        CUDA_CHECK(cudaMemcpyAsync(ws().dflash_supp_ids, stage + 4,
                                   sizeof(int32_t) * std::size_t(dflash_supp_count_),
                                   cudaMemcpyHostToDevice, s));
    }
    CUDA_CHECK(cudaMemcpyAsync(ws().dflash_supp_count, stage, sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    dflash_supp_dirty_ = false;
}

uint32_t ModelRuntime::next_seq() {
    ++seq_;
    if (seq_ == 0) seq_ = 1;
    if (shared_seq_) return seq_;
    // Stream s > 0 flips the top 5 bits: distinct from every other stream's values until a slot
    // has run 2^27 steps, and never 0.
    return seq_ ^ (draft_stream_ << 27);
}

void ModelRuntime::set_draft_stream(uint32_t stream) {
    if (stream >= 32) throw std::out_of_range("ModelRuntime::set_draft_stream: stream >= 32");
    draft_stream_ = stream;
}

void ModelRuntime::commit(std::span<const int32_t> tokens) {
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_ = history_.advanced(tokens.data(), int(tokens.size()), eos);
    position_ += int32_t(tokens.size());
    note_dflash_tokens(tokens);
}

void ModelRuntime::prefill(std::span<const int32_t> tokens, const PrefillHooks* hooks,
                           std::optional<int32_t> next_token, const VisionPrefillInput* vision) {
    if (tokens.empty()) return;
    if (position_ + int64_t(tokens.size()) > options_.max_context) {
        throw std::length_error("prompt exceeds the context capacity");
    }
    note_dflash_tokens(tokens);
    const int32_t total_end = position_ + int32_t(tokens.size());
    state_->ensure_capacity(total_end);
    const int32_t swa_keep_from =
        (hooks && hooks->after_chunk)
            ? std::min(std::max(total_end, hooks->sequence_end), hooks->min_snapshot_position) -
                  kSwaKeepRing
            : total_end - kSwaKeepRing;
    if (!hooks) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        stage_slot_ = 0;
    }
    // rope_delta_ is the delta valid at position_: prefill_chunk advances it from the 3D positions
    // of each chunk, so snapshots taken between chunks (before or between images) record the delta
    // a text continuation from there needs. Without position arrays only the prompt total is known.
    if (vision != nullptr && !has_mrope_arrays(vision)) {
        rope_delta_ = vision->rope_delta;
    }
    std::size_t done = 0;
    while (done < tokens.size()) {
        int32_t T =
            int32_t(std::min<std::size_t>(std::size_t(options_.prefill_chunk), tokens.size() - done));
        // Snapshot hooks see exact 4096-token boundaries even with nondivisor chunk sizes.
        if (hooks && hooks->after_chunk) T = std::min(T, 4096 - position_ % 4096);
        const bool last     = done + std::size_t(T) == tokens.size();
        const bool has_next = !last || next_token.has_value();
        const int32_t next  = last ? next_token.value_or(0) : tokens[done + std::size_t(T)];
        const bool skip_swa = (position_ + T) <= swa_keep_from;
        if (skip_swa && (dflash_weights_.loaded() || dmtp_weights_.loaded())) {
            swa_gap_end_ = position_ + T;
        }
        prefill_chunk(tokens.data() + done, T, has_next, next, hooks, skip_swa, vision);
        done += std::size_t(T);
    }
    if (vision != nullptr && has_mrope_arrays(vision) && position_ == vision->prompt_len &&
        rope_delta_ != vision->rope_delta) {
        spdlog::warn("prefill: tracked mRoPE delta {} differs from the prompt's {}; using the prompt's",
                     rope_delta_, vision->rope_delta);
        rope_delta_ = vision->rope_delta;
    }
    if (!hooks) CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void ModelRuntime::prefill_chunk(const int32_t* tokens, int32_t T, bool has_next, int32_t next,
                                 const PrefillHooks* hooks, bool skip_swa,
                                 const VisionPrefillInput* vision) {
    Workspace& w     = ws();
    const int32_t p0 = position_;
    if (p0 > 0) {
        int32_t core_gdn_lo = 0, core_gdn_hi = dims::kGdnLayers;
        if (loop_weights_.loaded()) {
            core_gdn_lo = dims::gdn_index(loop_weights_.core_start());
            core_gdn_hi = dims::gdn_index(loop_weights_.core_end());
        }
        for (int32_t p = 0; p < state_->num_loop_passes(); ++p) {
            const int32_t lo = (p == 0) ? 0 : core_gdn_lo;
            const int32_t hi = (p == 0) ? dims::kGdnLayers : core_gdn_hi;
            kernels::gdn_flush_pending(state_->gdn_pool(p), state_->gdn_records(p), 0, stream_, lo,
                                       hi);
        }
    }

    const bool async_pipe = (hooks == nullptr || (!hooks->after_layer && !hooks->on_logits));
    const int32_t slot    = async_pipe ? stage_slot_ : 0;
    if (async_pipe) {
        stage_slot_ ^= 1;
        CUDA_CHECK(cudaEventSynchronize(stage_done_[slot]));
    } else {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // Gather FP8 PLE rows from host RAM/mmap into this slot while the GPU runs the previous chunk
    // (skipped completely when the PLE table is VRAM-resident).
    if (ple_in_vram()) {
        ple_store_->note_lookups(static_cast<std::uint64_t>(T) * io::kNgramHeads);
    } else {
        ple_store_->gather_tokens(tokens, T, history_, static_cast<uint8_t*>(ple_buf_[slot].data()));
    }

    auto* stage = static_cast<int32_t*>(input_staging_[slot]->data());
    std::memcpy(stage, tokens, sizeof(int32_t) * std::size_t(T));
    stage[T]     = has_next ? next : 0;
    int32_t* pos = stage + T + 1;
    for (int32_t t = 0; t < T; ++t) pos[t] = p0 + t;
    CUDA_CHECK(cudaMemcpyAsync(w.tokens, stage, sizeof(int32_t) * std::size_t(T + 1),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(w.positions, pos, sizeof(int32_t) * std::size_t(T),
                               cudaMemcpyHostToDevice, stream_));

    StepIo io;
    io.T             = T;
    io.tokens        = w.tokens;
    io.positions     = w.positions;
    io.pass          = Pass::Prefill;
    io.last_position = p0 + T - 1;
    io.ple_prev1     = history_.prev1;
    io.ple_prev2     = history_.prev2;
    if (!ple_in_vram()) {
        io.ple_rows = static_cast<const uint8_t*>(ple_buf_[slot].device_ptr());
        if (async_pipe) io.ple_done = stage_done_[slot];
    }

    const bool use_mrope = vision != nullptr && has_mrope_arrays(vision);
    if (use_mrope) {
        const int32_t ld     = T + 1;
        int32_t* mrope_stage = pos + T;
        int32_t* dst_t       = mrope_stage;
        int32_t* dst_h       = mrope_stage + ld;
        int32_t* dst_w       = mrope_stage + 2 * ld;
        std::memcpy(dst_t, vision->mrope_t + p0, sizeof(int32_t) * std::size_t(T));
        std::memcpy(dst_h, vision->mrope_h + p0, sizeof(int32_t) * std::size_t(T));
        std::memcpy(dst_w, vision->mrope_w + p0, sizeof(int32_t) * std::size_t(T));
        // Slot T holds the 3D position of the block-start token (p0 / 4) * 4 for cross-chunk blocks.
        const int32_t blk_start = (p0 / 4) * 4;
        dst_t[T]                = vision->mrope_t[blk_start];
        dst_h[T]                = vision->mrope_h[blk_start];
        dst_w[T]                = vision->mrope_w[blk_start];
        CUDA_CHECK(cudaMemcpyAsync(w.mrope_pos, mrope_stage,
                                   sizeof(int32_t) * std::size_t(3 * ld), cudaMemcpyHostToDevice,
                                   stream_));
        io.mrope_pos = w.mrope_pos;
        io.mrope_ld  = ld;

        if (vision->total_vision_tokens > 0 && vision->vision_embeds != nullptr &&
            vision->vision_token_pos != nullptr) {
            const int32_t* vbegin = vision->vision_token_pos;
            const int32_t* vend   = vbegin + vision->total_vision_tokens;
            const int32_t* lo     = std::lower_bound(vbegin, vend, p0);
            const int32_t* hi     = std::lower_bound(lo, vend, p0 + T);
            const int32_t vcount  = static_cast<int32_t>(hi - lo);
            if (vcount > 0) {
                int32_t* vpos_stage = mrope_stage + 3 * ld;
                for (int32_t i = 0; i < vcount; ++i) vpos_stage[i] = lo[i] - p0;
                CUDA_CHECK(cudaMemcpyAsync(w.vision_chunk_pos, vpos_stage,
                                           sizeof(int32_t) * std::size_t(vcount),
                                           cudaMemcpyHostToDevice, stream_));
                const std::ptrdiff_t voff = lo - vbegin;
                io.vision_embeds =
                    vision->vision_embeds + std::size_t(voff) * dims::kVisionOutHidden;
                io.vision_chunk_pos = w.vision_chunk_pos;
                io.vision_count     = vcount;
            }
        }
    } else if (rope_delta_ != 0) {
        // Text continuing a sequence that holds an image (restored snapshot): every axis is
        // seq_pos + rope_delta, as in decode. mrope_pos is idle on this path and holds the scalar.
        int32_t* delta_stage = pos + T;
        delta_stage[0]       = rope_delta_;
        CUDA_CHECK(cudaMemcpyAsync(w.mrope_pos, delta_stage, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_));
        io.rope_delta_dev = w.mrope_pos;
    }

    if (async_pipe && ple_in_vram()) {
        CUDA_CHECK(cudaEventRecord(stage_done_[slot], stream_));
    }

    forward_->embed(io, stream_);
    if (hooks && hooks->after_layer) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        hooks->after_layer(-1, p0, T);
    }
    std::function<void(int32_t)> after_layer;
    if (hooks && hooks->after_layer) {
        after_layer = [&](int32_t l) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            hooks->after_layer(l, p0, T);
        };
    }
    const bool early_stop = hooks && hooks->stop_after_layer >= 0;
    if (early_stop) {
        const int32_t stop_l = std::min<int32_t>(hooks->stop_after_layer, dims::kLayers - 1);
        for (int32_t l = 0; l <= stop_l; ++l) {
            forward_->layer(l, io, stream_, /*loop_pass=*/0, /*capture_dflash=*/false);
            if (after_layer) after_layer(l);
        }
    } else {
        forward_->all_layers(io, stream_, after_layer);
        const bool need_final_mix = (hooks && hooks->on_logits) || dmtp_weights_.loaded();
        if (need_final_mix) {
            // Tap 4 = final mixer output; before the MTP layer, whose gr_read overwrites w.mix.
            forward_->final_mixer(weights_.mixer(), w.X, T, w.mix, stream_);
            if (dmtp_weights_.loaded()) {
                forward_->dmtp_capture_final_tap(w.mix, T, stream_);
            }
            if (hooks && hooks->on_logits) {
                for (int32_t r0 = 0; r0 < T; r0 += options_.logit_rows) {
                    const int32_t rows = std::min(options_.logit_rows, T - r0);
                    forward_->lm_head(w.mix + std::size_t(r0) * dims::kHidden, rows, w.logits, stream_);
                    CUDA_CHECK(cudaStreamSynchronize(stream_));
                    hooks->on_logits(p0 + r0, rows, w.logits);
                }
            }
        }
        if (options_.mtp) {
            const int32_t cols = has_next ? T : T - 1;
            if (cols > 0) {
                StepIo mio        = io;
                mio.T             = cols;
                mio.tokens        = w.tokens + 1;
                mio.last_position = p0 + cols - 1;
                forward_->mtp_layer_prefill(w.X, mio, stream_);
            }
        }
        if (dflash_weights_.loaded() && !skip_swa) {
            forward_->dflash_context_materialize(T, nullptr, nullptr, p0, stream_);
        }
        if (dmtp_weights_.loaded()) {
            forward_->dmtp_context_materialize(T, nullptr, nullptr, p0, stream_);
        }
    }
    if (!async_pipe) CUDA_CHECK(cudaStreamSynchronize(stream_));

    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_   = history_.advanced(tokens, T, eos);
    position_ += T;
    last_rows_ = T;
    if (use_mrope) {
        rope_delta_ = mrope_next_position(vision->mrope_t, vision->mrope_h, vision->mrope_w, p0,
                                          position_, p0 + rope_delta_) -
                      position_;
    }
    if (hooks && hooks->after_chunk) hooks->after_chunk(position_);
}

std::size_t ModelRuntime::snapshot_bytes() const {
    std::size_t total = 0;
    for (const auto& r : state_->snapshot_regions()) total += (r.bytes + 255) / 256 * 256;
    return total;
}

void ModelRuntime::snapshot_to(void* host) const {
    auto* dst = static_cast<unsigned char*>(host);
    int32_t core_gdn_lo = 0, core_gdn_hi = dims::kGdnLayers;
    if (loop_weights_.loaded()) {
        core_gdn_lo = dims::gdn_index(loop_weights_.core_start());
        core_gdn_hi = dims::gdn_index(loop_weights_.core_end());
    }
    for (int32_t p = 0; p < state_->num_loop_passes(); ++p) {
        const int32_t lo = (p == 0) ? 0 : core_gdn_lo;
        const int32_t hi = (p == 0) ? dims::kGdnLayers : core_gdn_hi;
        kernels::gdn_flush_pending(state_->gdn_pool(p), state_->gdn_records(p), 0, stream_, lo, hi);
    }
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(dst, r.data, r.bytes, cudaMemcpyDeviceToHost, stream_));
        dst += (r.bytes + 255) / 256 * 256;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void ModelRuntime::snapshot_to_async(void* host, cudaEvent_t ready_event,
                                     cudaEvent_t done_event) const {
    auto* dst = static_cast<unsigned char*>(host);
    int32_t core_gdn_lo = 0, core_gdn_hi = dims::kGdnLayers;
    if (loop_weights_.loaded()) {
        core_gdn_lo = dims::gdn_index(loop_weights_.core_start());
        core_gdn_hi = dims::gdn_index(loop_weights_.core_end());
    }
    for (int32_t p = 0; p < state_->num_loop_passes(); ++p) {
        const int32_t lo = (p == 0) ? 0 : core_gdn_lo;
        const int32_t hi = (p == 0) ? dims::kGdnLayers : core_gdn_hi;
        kernels::gdn_flush_pending(state_->gdn_pool(p), state_->gdn_records(p), 0, stream_, lo, hi);
    }
    CUDA_CHECK(cudaEventRecord(ready_event, stream_));
    CUDA_CHECK(cudaStreamWaitEvent(bg_stream_, ready_event, 0));
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(dst, r.data, r.bytes, cudaMemcpyDeviceToHost, bg_stream_));
        dst += (r.bytes + 255) / 256 * 256;
    }
    CUDA_CHECK(cudaEventRecord(done_event, bg_stream_));
}

bool ModelRuntime::snapshot_to_staged_async(void* host, cudaEvent_t ready_event,
                                            cudaEvent_t done_event) const {
    const std::size_t need = snapshot_bytes();
    if (need == 0) return false;
    if (snapshot_stage_.bytes < need) {
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < need + (512ULL << 20)) {
            return false;
        }
        try {
            snapshot_stage_ = DeviceBuffer(need);
        } catch (...) {
            // The failed cudaMalloc (DeviceBuffer ctor) left the register dirty; this
            // swallowed failure would otherwise abort the synchronous fallback's bare
            // CUDA_CHECK sites (gdn_flush_pending) in the same call stack. Drain here.
            (void)cudaGetLastError();
            return false;
        }
    }
    auto* stage = static_cast<unsigned char*>(snapshot_stage_.p);
    int32_t core_gdn_lo = 0, core_gdn_hi = dims::kGdnLayers;
    if (loop_weights_.loaded()) {
        core_gdn_lo = dims::gdn_index(loop_weights_.core_start());
        core_gdn_hi = dims::gdn_index(loop_weights_.core_end());
    }
    for (int32_t p = 0; p < state_->num_loop_passes(); ++p) {
        const int32_t lo = (p == 0) ? 0 : core_gdn_lo;
        const int32_t hi = (p == 0) ? dims::kGdnLayers : core_gdn_hi;
        kernels::gdn_flush_pending(state_->gdn_pool(p), state_->gdn_records(p), 0, stream_, lo, hi);
    }
    std::size_t off = 0;
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(stage + off, r.data, r.bytes, cudaMemcpyDeviceToDevice, stream_));
        off += (r.bytes + 255) / 256 * 256;
    }
    CUDA_CHECK(cudaEventRecord(ready_event, stream_));
    CUDA_CHECK(cudaStreamWaitEvent(bg_stream_, ready_event, 0));
    CUDA_CHECK(cudaMemcpyAsync(host, stage, need, cudaMemcpyDeviceToHost, bg_stream_));
    CUDA_CHECK(cudaEventRecord(done_event, bg_stream_));
    return true;
}

void ModelRuntime::restore_from(const void* host, int32_t position,
                                const io::NgramHistory& history) {
    if (position < 0 || position > options_.max_context) {
        throw std::out_of_range("snapshot position");
    }
    const auto* src = static_cast<const unsigned char*>(host);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(r.data, src, r.bytes, cudaMemcpyHostToDevice, stream_));
        src += (r.bytes + 255) / 256 * 256;
    }
    const kernels::GdnStepControl control{0, 0, 0, 0};
    CUDA_CHECK(cudaMemcpyAsync(state_->gdn_control(), &control, sizeof(control),
                               cudaMemcpyHostToDevice, stream_));
    for (int32_t p = 0; p < state_->num_loop_passes(); ++p) {
        if (state_->gdn_records(p).pending != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(state_->gdn_records(p).pending, 0,
                                       sizeof(kernels::GdnPendingFold), stream_));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    position_  = position;
    history_   = history;
    last_rows_ = 0;
    swa_gap_end_ = 0;  // snapshots hold complete drafter rings
}

std::size_t ModelRuntime::full_snapshot_bytes(int32_t position) const {
    if (position < 0 || position > options_.max_context) {
        throw std::out_of_range("full_snapshot_bytes: position out of range");
    }
    const std::size_t page_tokens =
        ((std::size_t(position) + std::size_t(kernels::kQsaKvPageTokens) - 1) /
         std::size_t(kernels::kQsaKvPageTokens)) *
        std::size_t(kernels::kQsaKvPageTokens);
    std::size_t total = snapshot_bytes();
    for (const auto& r : ModelState::position_regions(state_->options())) {
        const std::size_t nb = std::min(r.bytes, page_tokens * r.bytes_per_token);
        total += (nb + 255) / 256 * 256;
    }
    return total;
}

void ModelRuntime::snapshot_full_to(void* host, int32_t position, const KvSpill* spill) const {
    if (position < 0 || position > options_.max_context) {
        throw std::out_of_range("snapshot_full_to: position out of range");
    }
    if (spill != nullptr && position > spill->to) {
        throw std::logic_error("snapshot_full_to: the KV spill does not cover the position");
    }
    auto* dst = static_cast<unsigned char*>(host);
    int32_t core_gdn_lo = 0, core_gdn_hi = dims::kGdnLayers;
    if (loop_weights_.loaded()) {
        core_gdn_lo = dims::gdn_index(loop_weights_.core_start());
        core_gdn_hi = dims::gdn_index(loop_weights_.core_end());
    }
    for (int32_t p = 0; p < state_->num_loop_passes(); ++p) {
        const int32_t lo = (p == 0) ? 0 : core_gdn_lo;
        const int32_t hi = (p == 0) ? dims::kGdnLayers : core_gdn_hi;
        kernels::gdn_flush_pending(state_->gdn_pool(p), state_->gdn_records(p), 0, stream_, lo, hi);
    }
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(dst, r.data, r.bytes, cudaMemcpyDeviceToHost, stream_));
        dst += (r.bytes + 255) / 256 * 256;
    }
    const std::size_t page_tokens =
        ((std::size_t(position) + std::size_t(kernels::kQsaKvPageTokens) - 1) /
         std::size_t(kernels::kQsaKvPageTokens)) *
        std::size_t(kernels::kQsaKvPageTokens);
    const unsigned char* base = state_->base();
    const unsigned char* spilled = spill != nullptr ? spill->data.data() : nullptr;
    for (const auto& r : ModelState::position_regions(state_->options())) {
        const std::size_t nb = std::min(r.bytes, page_tokens * r.bytes_per_token);
        std::size_t on_device = nb;
        if (spill != nullptr) {
            const std::size_t lo  = r.bytes_below(spill->from);
            const std::size_t end = r.bytes_below(spill->to);
            on_device             = std::min(nb, lo);
            if (nb > lo) std::memcpy(dst + lo, spilled, nb - lo);
            if (end > lo) spilled += end - lo;
        }
        if (on_device > 0) {
            CUDA_CHECK(
                cudaMemcpyAsync(dst, base + r.offset, on_device, cudaMemcpyDeviceToHost, stream_));
        }
        dst += (nb + 255) / 256 * 256;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void ModelRuntime::restore_full_from(const void* host, int32_t position,
                                     const io::NgramHistory& history) {
    if (position < 0 || position > options_.max_context) {
        throw std::out_of_range("restore_full_from: position out of range");
    }
    state_->ensure_capacity(position);
    const auto* src = static_cast<const unsigned char*>(host);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(r.data, src, r.bytes, cudaMemcpyHostToDevice, stream_));
        src += (r.bytes + 255) / 256 * 256;
    }
    const std::size_t page_tokens =
        ((std::size_t(position) + std::size_t(kernels::kQsaKvPageTokens) - 1) /
         std::size_t(kernels::kQsaKvPageTokens)) *
        std::size_t(kernels::kQsaKvPageTokens);
    unsigned char* base = state_->base();
    for (const auto& r : ModelState::position_regions(state_->options())) {
        const std::size_t nb = std::min(r.bytes, page_tokens * r.bytes_per_token);
        if (nb > 0) {
            CUDA_CHECK(cudaMemcpyAsync(base + r.offset, src, nb, cudaMemcpyHostToDevice, stream_));
        }
        src += (nb + 255) / 256 * 256;
    }
    const kernels::GdnStepControl control{0, 0, 0, 0};
    CUDA_CHECK(cudaMemcpyAsync(state_->gdn_control(), &control, sizeof(control),
                               cudaMemcpyHostToDevice, stream_));
    for (int32_t p = 0; p < state_->num_loop_passes(); ++p) {
        if (state_->gdn_records(p).pending != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(state_->gdn_records(p).pending, 0,
                                       sizeof(kernels::GdnPendingFold), stream_));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    position_  = position;
    history_   = history;
    last_rows_ = 0;
    swa_gap_end_ = 0;  // snapshots hold complete drafter rings
}

void ModelRuntime::restore_full_from_at(const void* full_host, int32_t full_position,
                                        const void* fixed_host, int32_t target_position,
                                        const io::NgramHistory& history) {
    if (target_position < 0 || target_position > full_position ||
        full_position > options_.max_context) {
        throw std::out_of_range("restore_full_from_at: position out of range");
    }
    state_->ensure_capacity(target_position);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    const auto* fixed_src = static_cast<const unsigned char*>(fixed_host);
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(r.data, fixed_src, r.bytes, cudaMemcpyHostToDevice, stream_));
        fixed_src += (r.bytes + 255) / 256 * 256;
    }
    const std::size_t full_page_tokens =
        ((std::size_t(full_position) + std::size_t(kernels::kQsaKvPageTokens) - 1) /
         std::size_t(kernels::kQsaKvPageTokens)) *
        std::size_t(kernels::kQsaKvPageTokens);
    const std::size_t target_page_tokens =
        ((std::size_t(target_position) + std::size_t(kernels::kQsaKvPageTokens) - 1) /
         std::size_t(kernels::kQsaKvPageTokens)) *
        std::size_t(kernels::kQsaKvPageTokens);
    const auto* src     = static_cast<const unsigned char*>(full_host) + snapshot_bytes();
    unsigned char* base = state_->base();
    for (const auto& r : ModelState::position_regions(state_->options())) {
        const std::size_t full_nb = std::min(r.bytes, full_page_tokens * r.bytes_per_token);
        const std::size_t copy_nb = std::min(r.bytes, target_page_tokens * r.bytes_per_token);
        if (copy_nb > 0) {
            CUDA_CHECK(cudaMemcpyAsync(base + r.offset, src, copy_nb, cudaMemcpyHostToDevice,
                                       stream_));
        }
        src += (full_nb + 255) / 256 * 256;
    }
    const kernels::GdnStepControl control{0, 0, 0, 0};
    CUDA_CHECK(cudaMemcpyAsync(state_->gdn_control(), &control, sizeof(control),
                               cudaMemcpyHostToDevice, stream_));
    for (int32_t p = 0; p < state_->num_loop_passes(); ++p) {
        if (state_->gdn_records(p).pending != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(state_->gdn_records(p).pending, 0,
                                       sizeof(kernels::GdnPendingFold), stream_));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    position_    = target_position;
    history_     = history;
    last_rows_   = 0;
    swa_gap_end_ = 0;  // snapshots hold complete drafter rings
}

std::string ModelRuntime::summary() const {
    constexpr double kGiB = double(1ull << 30);
    std::ostringstream o;
    o << std::fixed << std::setprecision(2)
      << "dense " << double(weights_.dense_vram_bytes()) / kGiB << " GiB, "
      << "NVFP4 experts " << double(weights_.experts_vram_bytes()) / kGiB << " GiB, "
      << "state ";
    if (state_->is_vmm()) {
        o << double(state_->mapped_bytes()) / kGiB << "/" << double(state_->bytes()) / kGiB
          << " GiB (vmm), ";
    } else {
        o << double(state_->bytes()) / kGiB << " GiB, ";
    }
    o << "workspace " << double(workspace_->bytes()) / kGiB << " GiB, "
      << "PLE " << (ple_in_vram() ? "vram " : (ple_store_->is_int4() ? "int4 " : "mmap "))
      << double(ple_in_vram() ? ple_store_->table_bytes() : ple_store_->host_bytes()) / kGiB
      << " GiB, "
      << "ctx " << options_.max_context << ", chunk " << options_.prefill_chunk << ", kv "
      << (options_.kv == kernels::QsaKvFormat::K8V4   ? "k8v4"
          : options_.kv == kernels::QsaKvFormat::K8V8 ? "k8v8"
          : options_.kv == kernels::QsaKvFormat::K4V4 ? "k4v4"
                                                      : "bf16")
      << (options_.idx_keys != kernels::IdxKeys::BF16
              ? std::string(", idx keys ") + kernels::idx_keys_name(options_.idx_keys)
              : std::string())
      << ", dense " << (options_.dense_bf16 ? "bf16" : "fp8")
      << ", mtp " << (options_.mtp ? "on" : "off");
    if (dflash_weights_.loaded()) {
        o << ", dflash2 " << double(dflash_weights_.vram_bytes()) / kGiB << " GiB";
    }
    if (dmtp_weights_.loaded()) {
        o << ", dmtp " << double(dmtp_weights_.vram_bytes()) / kGiB << " GiB";
    }
    if (loop_weights_.loaded()) {
        o << ", loop T=" << loop_weights_.num_passes() << " ("
          << double(loop_weights_.vram_bytes()) / double(1 << 20) << " MiB)";
    }
    if (vision_encoder_) {
        o << ", vision " << double(vision_encoder_->vram_bytes()) / kGiB << " GiB";
    }
    return o.str();
}

}  // namespace qwengine::model
