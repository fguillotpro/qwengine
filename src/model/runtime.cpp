#include "model/runtime.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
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

}  // namespace

ModelRuntime::ModelRuntime(const RuntimeOptions& options) : options_(options) {
    if (options_.prefill_chunk < dims::kMaxStepTokens ||
        options_.prefill_chunk % dims::kMaxStepTokens != 0) {
        throw std::invalid_argument("prefill_chunk must be a positive multiple of " +
                                    std::to_string(dims::kMaxStepTokens));
    }
    if (options_.logit_rows < dims::kMaxStepTokens) options_.logit_rows = dims::kMaxStepTokens;

    const auto t0 = std::chrono::steady_clock::now();
    config_       = ModelConfig::from_model_dir(options_.model_dir);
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

    const bool has_dflash = !options_.dflash_dir.empty();
    if (has_dflash) options_.mtp = false;

    try {
        SafetensorsModel sf(options_.model_dir);
        if (const char* ov = std::getenv("QWENGINE_MTP_OVERRIDE"); ov != nullptr && ov[0] != '\0') {
            const std::size_t n_ov = sf.overlay(ov);
            spdlog::info("runtime: overlaid {} tensors from QWENGINE_MTP_OVERRIDE={}", n_ov, ov);
        }
        StateOptions est_sopt;
        est_sopt.max_context = options_.max_context;
        est_sopt.kv_format   = options_.kv;
        est_sopt.has_mtp     = options_.mtp;
        est_sopt.has_dflash  = has_dflash;
        const std::uint64_t est_state_bytes = ModelState::device_bytes(est_sopt);
        WeightsOptions wopt;
        wopt.dense_bf16         = options_.dense_bf16;
        wopt.load_mtp_experts   = options_.mtp;
        wopt.read_threads       = options_.read_threads;
        wopt.embed_vram_reserve = std::max<std::uint64_t>(4ull << 30, est_state_bytes + (2560ull << 20));
        weights_                = ModelWeights::load(sf, stream_, wopt);
        if (options_.enable_vision) {
            vision_encoder_ = VisionEncoder::try_load(sf, stream_);
        }

        if (has_dflash) {
            dflash_weights_ =
                DFlashWeights::load(options_.dflash_dir, stream_, options_.dense_bf16);
        }

        if (!options_.loop_dir.empty() && options_.loop_depth != 1) {
            LoopLoadOptions lopt;
            lopt.depth_override        = options_.loop_depth;
            lopt.cd_omega_override     = options_.loop_cd_omega;
            lopt.cd_ref_first_override = options_.loop_cd_ref_first;
            loop_weights_              = LoopWeights::load(options_.loop_dir, stream_, lopt);
        }

        if (options_.mtp || (has_dflash && options_.dflash_use_draft_head)) {
            const std::filesystem::path vocab_path = options_.model_dir / "draft-vocab.bin";
            std::error_code ec;
            const auto bytes = std::filesystem::file_size(vocab_path, ec);
            std::vector<int32_t> vocab;
            if (!ec && (bytes == 32768 * sizeof(int32_t) || bytes == 49152 * sizeof(int32_t))) {
                vocab.resize(bytes / sizeof(int32_t));
                std::ifstream in(vocab_path, std::ios::binary);
                if (!in.read(reinterpret_cast<char*>(vocab.data()), std::streamsize(bytes))) {
                    throw StartupError("cannot read " + vocab_path.string());
                }
            } else {
                // Qwen4 BPE IDs 0..N-33 are ordered by merge frequency rank; append the 32 core
                // control/special tokens (248044..248075: <|endoftext|>, <|im_end|>, </think>,
                // <tool_call>, etc.). 32,768 rows (64 MiB) or 49,152 rows (96 MiB) stay L2-resident
                // on RTX 5090 while target verification always uses the full 248,320-row lm_head.
                int32_t draft_vocab_size = kDefaultDraftVocab;
                if (has_dflash) {
                    if (const char* env = std::getenv("QWENGINE_DFLASH_DRAFT_VOCAB")) {
                        const int v = std::atoi(env);
                        if (v == 32768 || v == 49152) draft_vocab_size = v;
                    }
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
            if (has_dflash) {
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
                         has_dflash ? " + 512-token per-sequence supplement" : "");
        }

        StateOptions sopt;
        sopt.max_context     = options_.max_context;
        sopt.kv_format       = options_.kv;
        sopt.has_mtp         = options_.mtp;
        sopt.has_dflash      = has_dflash;
        sopt.loop_passes     = loop_weights_.num_passes();
        sopt.loop_core_start = loop_weights_.core_start();
        sopt.loop_core_end   = loop_weights_.core_end();
        state_               = std::make_unique<ModelState>(sopt);

        WorkspaceOptions wsopt;
        wsopt.max_tokens = options_.prefill_chunk;
        wsopt.logit_rows = options_.logit_rows;
        wsopt.max_blocks = (state_->capacity() + 3) / 4;
        wsopt.dense_bf16 = options_.dense_bf16;
        wsopt.has_dflash = has_dflash;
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
            const std::size_t ple_bytes =
                std::size_t(options_.prefill_chunk) * dims::kPleHeads * ple_store_->row_bytes();
            ple_buf_[0] = MappedHostBuffer(ple_bytes);
            ple_buf_[1] = MappedHostBuffer(ple_bytes);
            ple_store_->start_background_prewarm();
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
    ctx.state            = state_.get();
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

void ModelRuntime::reset_sequence() {
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    state_->reset(stream_);
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_    = io::NgramHistory::start(eos);
    position_   = 0;
    rope_delta_ = 0;
    last_rows_  = 0;
    reset_dflash_supplement();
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
    if (vision_embed_buf_.bytes < need_bytes) {
        vision_embed_buf_ = DeviceBuffer(need_bytes);
    }
    auto* dev_base = static_cast<__nv_bfloat16*>(vision_embed_buf_.p);
    out.embeds     = dev_base;
    out.token_positions.reserve(static_cast<std::size_t>(total_tokens));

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
    return seq_;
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
    if (!hooks) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        stage_slot_ = 0;
    }
    const int32_t total_end = position_ + int32_t(tokens.size());
    constexpr int32_t kSwaKeepRing = 2048;
    const int32_t swa_keep_from =
        (hooks && hooks->after_chunk)
            ? std::min(total_end, hooks->min_snapshot_position) - kSwaKeepRing
            : total_end - kSwaKeepRing;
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
        prefill_chunk(tokens.data() + done, T, has_next, next, hooks, vision, skip_swa);
        done += std::size_t(T);
    }
    if (!hooks) CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (vision != nullptr) {
        rope_delta_ = vision->rope_delta;
    }
}

void ModelRuntime::prefill_chunk(const int32_t* tokens, int32_t T, bool has_next, int32_t next,
                                 const PrefillHooks* hooks, const VisionPrefillInput* vision,
                                 bool skip_swa) {
    Workspace& w     = ws();
    const int32_t p0 = position_;

    const bool async_pipe = (hooks == nullptr);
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

    if (vision != nullptr && vision->mrope_t != nullptr && vision->mrope_h != nullptr &&
        vision->mrope_w != nullptr) {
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
        if (hooks && hooks->on_logits) {
            forward_->final_mixer(weights_.mixer(), w.X, T, w.mix, stream_);
            for (int32_t r0 = 0; r0 < T; r0 += options_.logit_rows) {
                const int32_t rows = std::min(options_.logit_rows, T - r0);
                forward_->lm_head(w.mix + std::size_t(r0) * dims::kHidden, rows, w.logits, stream_);
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                hooks->on_logits(p0 + r0, rows, w.logits);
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
    }
    if (!async_pipe) CUDA_CHECK(cudaStreamSynchronize(stream_));

    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_   = history_.advanced(tokens, T, eos);
    position_ += T;
    last_rows_ = T;
    if (hooks && hooks->after_chunk) hooks->after_chunk(position_);
}

std::size_t ModelRuntime::snapshot_bytes() const {
    std::size_t total = 0;
    for (const auto& r : state_->snapshot_regions()) total += (r.bytes + 255) / 256 * 256;
    return total;
}

void ModelRuntime::snapshot_to(void* host) const {
    auto* dst = static_cast<unsigned char*>(host);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(dst, r.data, r.bytes, cudaMemcpyDeviceToHost, stream_));
        dst += (r.bytes + 255) / 256 * 256;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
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
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    position_  = position;
    history_   = history;
    last_rows_ = 0;
}

std::string ModelRuntime::summary() const {
    constexpr double kGiB = double(1ull << 30);
    std::ostringstream o;
    o << std::fixed << std::setprecision(2)
      << "dense " << double(weights_.dense_vram_bytes()) / kGiB << " GiB, "
      << "NVFP4 experts " << double(weights_.experts_vram_bytes()) / kGiB << " GiB, "
      << "state " << double(state_->bytes()) / kGiB << " GiB, "
      << "workspace " << double(workspace_->bytes()) / kGiB << " GiB, "
      << "PLE " << (ple_in_vram() ? "vram " : (ple_store_->is_int4() ? "int4 " : "mmap "))
      << double(ple_in_vram() ? ple_store_->table_bytes() : ple_store_->host_bytes()) / kGiB
      << " GiB, "
      << "ctx " << options_.max_context << ", chunk " << options_.prefill_chunk << ", kv "
      << (options_.kv == kernels::QsaKvFormat::K8V4   ? "k8v4"
          : options_.kv == kernels::QsaKvFormat::K8V8 ? "k8v8"
          : options_.kv == kernels::QsaKvFormat::K4V4 ? "k4v4"
                                                      : "bf16")
      << ", dense " << (options_.dense_bf16 ? "bf16" : "fp8")
      << ", mtp " << (options_.mtp ? "on" : "off");
    if (dflash_weights_.loaded()) {
        o << ", dflash2 " << double(dflash_weights_.vram_bytes()) / kGiB << " GiB";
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
