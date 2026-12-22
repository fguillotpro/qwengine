// qwengine::Engine: public API over ModelRuntime + StepRunner + text::Frontend.
//
// Threading: one engine thread constructs and owns the runtime and performs every runtime call.
// submit() enqueues into a FIFO (max_pending_requests waiting, one active); GenerationHandle::wait()
// pumps the request's events (start, progress, timing, deltas) to the caller's OutputSink on the
// caller thread. Cancellation (handle destruction, CancellationView, sink failure) is honoured
// between prefill chunks and decode steps. Prompt rendering/tokenization runs on the caller thread
// (the frontend is immutable).
#include "qwengine/engine.h"

#include "core/model_dims.h"
#include "engine/session.h"
#include "engine/speculation.h"
#include "model/runtime.h"
#include "model/step_graph.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/prompt_lookup.h"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <mutex>
#include <random>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace qwengine {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

std::uint64_t ns_between(Clock::time_point a, Clock::time_point b) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

constexpr int kMaxLookupDrafts  = engine::SpeculationController::kMaxLookupDrafts;
constexpr int kMaxPositionStats = kMaxLookupDrafts;

struct Event {
    enum class Kind : std::uint8_t { Start, Progress, Timing, Delta } kind = Kind::Delta;
    GenerationStart start;
    PromptProgress progress;
    GenerationTimingObservation timing;
    OutputDelta delta;
};

// Thrown from the prefill hook to abort a cancelled prompt at a chunk boundary.
struct PrefillCancelled {
    std::int32_t position = 0;
};

// Thrown from the prefill hook of an uncontended time-sliced prefill to hand the engine back to
// the scheduler at a chunk boundary once another request is waiting.
struct PrefillYield {
    std::int32_t position = 0;
};

// Waits for the engine stream. A prefill chunk still running on the GPU reads host staging
// buffers (PLE rows, inputs) that are shared by all slots, so a time-sliced prefill drains the
// stream before another slot's step may rewrite them.
void sync_stream(cudaStream_t stream) {
    if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaStreamSynchronize failed: ") +
                                 cudaGetErrorString(err));
    }
}

engine::SpeculationMode to_mode(SpeculativeBackend backend) {
    switch (backend) {
    case SpeculativeBackend::None:
        return engine::SpeculationMode::None;
    case SpeculativeBackend::Mtp:
        return engine::SpeculationMode::Mtp;
    case SpeculativeBackend::DFlash:
        return engine::SpeculationMode::DFlash;
    case SpeculativeBackend::Lookup:
        return engine::SpeculationMode::Lookup;
    case SpeculativeBackend::Auto:
        return engine::SpeculationMode::Auto;
    }
    return engine::SpeculationMode::Auto;
}

std::filesystem::path resolve_tokenizer_dir(const std::filesystem::path& model_dir) {
    if (std::filesystem::exists(model_dir / "tokenizer-compat" / "tokenizer.json")) {
        return model_dir / "tokenizer-compat";
    }
    if (std::filesystem::exists(model_dir / "tokenizer" / "tokenizer.json")) {
        return model_dir / "tokenizer";
    }
    return model_dir;
}

// QWENGINE_DRAFT_SHAPE="scale/cut[,scale/cut...]" sets the drafter proposal shaping
// per draft slot (entry j -> slot j; the last entry repeats for later slots). Default 0.6/0.9 for
// every slot: +7.8% +- 1.4% accepted drafts/round at t=1.0 (108 paired requests, fresh seeds);
// "1/1" restores the unshaped proposal. Outputs stay exact (verification uses the shaped q).
void apply_draft_shape(kernels::SamplingConfig& sampling) {
    static const std::vector<std::pair<float, float>> shape = [] {
        std::vector<std::pair<float, float>> out;
        const char* env = std::getenv("QWENGINE_DRAFT_SHAPE");
        std::string spec((env != nullptr && env[0] != '\0') ? env : "0.6/0.9");
        std::size_t start = 0;
        while (start < spec.size() && out.size() < 8) {
            const std::size_t end  = std::min(spec.find(',', start), spec.size());
            const std::string item = spec.substr(start, end - start);
            start                  = end + 1;
            if (item.empty()) continue;
            const std::size_t slash = item.find('/');
            float scale = 0.0f;
            float cut   = 0.0f;
            try {
                scale = std::stof(item.substr(0, slash));
                cut   = slash == std::string::npos ? 1.0f : std::stof(item.substr(slash + 1));
            } catch (const std::exception&) {
                throw std::invalid_argument("QWENGINE_DRAFT_SHAPE: bad entry '" + item + "'");
            }
            if (!std::isfinite(scale) || !std::isfinite(cut) || !(scale > 0.0f) || !(cut > 0.0f) ||
                cut > 1.0f) {
                throw std::invalid_argument("QWENGINE_DRAFT_SHAPE: bad entry '" + item + "'");
            }
            out.emplace_back(scale, cut);
        }
        if (out.empty()) { out.emplace_back(0.6f, 0.9f); }
        spdlog::info("draft shaping: {} per-slot entries from QWENGINE_DRAFT_SHAPE={}", out.size(),
                     spec);
        return out;
    }();
    if (shape.empty()) return;
    for (std::size_t j = 0; j < 8; ++j) {
        const auto& [scale, cut]       = shape[std::min(j, shape.size() - 1)];
        sampling.draft_temp_scale[j]   = scale;
        sampling.draft_cut[j]          = cut;
    }
}

// Opt-in FLy entropy-gated relaxed verification (default 0 = strictly lossless).
// CLI --spec-relaxed takes precedence; otherwise QWENGINE_SPEC_RELAXED="tau[/min_entropy]".
void apply_spec_relaxed(kernels::SamplingConfig& sampling, const SpeculativeOptions& spec_opts) {
    float tau = spec_opts.relaxed_tau;
    float ent = spec_opts.relaxed_entropy;
    if (!(tau > 0.0f)) {
        static const std::pair<float, float> env_cfg = []() -> std::pair<float, float> {
            const char* env = std::getenv("QWENGINE_SPEC_RELAXED");
            if (env == nullptr || env[0] == '\0') return {0.0f, 1.2f};
            std::string s(env);
            const std::size_t slash = s.find('/');
            float t = 0.0f;
            float h = 1.2f;
            try {
                t = std::stof(s.substr(0, slash));
                if (slash != std::string::npos) h = std::stof(s.substr(slash + 1));
            } catch (const std::exception&) {
                throw std::invalid_argument("QWENGINE_SPEC_RELAXED: bad value '" + s + "'");
            }
            if (!std::isfinite(t) || !std::isfinite(h) || t < 0.0f || t > 5.0f || h < 0.0f) {
                throw std::invalid_argument("QWENGINE_SPEC_RELAXED: out of range '" + s + "'");
            }
            if (t > 0.0f) {
                spdlog::info("FLy relaxed speculative verification enabled via "
                             "QWENGINE_SPEC_RELAXED={} (tau={}, min_entropy={:.2f} nats)",
                             s, t, h);
            }
            return {t, h};
        }();
        tau = env_cfg.first;
        ent = env_cfg.second;
    }
    sampling.spec_relaxed_tau     = tau;
    sampling.spec_relaxed_entropy = ent;
}

std::uint64_t fnv1a_bytes(std::uint64_t h, const void* data, std::size_t n) noexcept {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

void hash_file_into(std::uint64_t& h, const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return;
    char buf[8192];
    while (ifs.read(buf, sizeof(buf)) || ifs.gcount() > 0) {
        h = fnv1a_bytes(h, buf, static_cast<std::size_t>(ifs.gcount()));
    }
}

std::uint64_t compute_kv_cache_fingerprint(const EngineOptions& options,
                                           const std::filesystem::path& dflash_dir,
                                           const model::ModelRuntime& rt) {
    std::uint64_t h = 14695981039346656037ULL;
    const std::int32_t dims_tag[4] = {dims::kLayers, dims::kHidden, dims::kQsaLayers,
                                      dims::kGdnLayers};
    h = fnv1a_bytes(h, dims_tag, sizeof(dims_tag));
    hash_file_into(h, options.model_dir / "config.json");
    if (std::filesystem::exists(options.model_dir / "model.safetensors.index.json")) {
        hash_file_into(h, options.model_dir / "model.safetensors.index.json");
    } else {
        std::error_code ec;
        std::vector<std::pair<std::string, std::uint64_t>> shards;
        for (const auto& e : std::filesystem::directory_iterator(options.model_dir, ec)) {
            if (e.is_regular_file(ec) && e.path().extension() == ".safetensors") {
                shards.emplace_back(e.path().filename().string(), e.file_size(ec));
            }
        }
        std::sort(shards.begin(), shards.end());
        for (const auto& [name, sz] : shards) {
            h = fnv1a_bytes(h, name.data(), name.size());
            h = fnv1a_bytes(h, &sz, sizeof(sz));
        }
    }
    if (!dflash_dir.empty()) {
        hash_file_into(h, dflash_dir / "config.json");
    }
    if (!options.loop_dir.empty() && rt.loop_weights().loaded()) {
        hash_file_into(h, options.loop_dir / "config.json");
        const std::int32_t passes = rt.state().num_loop_passes();
        h = fnv1a_bytes(h, &passes, sizeof(passes));
        const float omega = options.loop_cd_omega.value_or(-1.0f);
        h = fnv1a_bytes(h, &omega, sizeof(omega));
        const std::uint8_t ref_first = options.loop_cd_ref_first.has_value()
                                           ? (*options.loop_cd_ref_first ? 2u : 1u)
                                           : 0u;
        h = fnv1a_bytes(h, &ref_first, sizeof(ref_first));
    }
    return h;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Request state shared by the engine thread and the handle.

struct RequestState {
    text::PreparedText prompt;
    PromptSummary summary;
    PromptPreparationStats preparation;
    RequestOptions options;
    ResolvedSamplingParameters sampling;
    OutputConsumerMode mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;
    Clock::time_point submitted;
    Clock::time_point deadline = Clock::time_point::max();
    std::atomic<bool> cancelled{false};

    std::mutex mu;
    std::condition_variable cv;
    std::deque<Event> events;
    bool done = false;
    GenerationResult result;
    std::exception_ptr error;

    [[nodiscard]] bool streaming() const noexcept { return mode == OutputConsumerMode::Streaming; }

    void push(Event event) {
        {
            std::lock_guard lock(mu);
            events.push_back(std::move(event));
        }
        cv.notify_all();
    }

    void finish(GenerationResult value) {
        {
            std::lock_guard lock(mu);
            result = std::move(value);
            done   = true;
        }
        cv.notify_all();
    }

    void fail(std::exception_ptr exception) {
        {
            std::lock_guard lock(mu);
            error = std::move(exception);
            done  = true;
        }
        cv.notify_all();
    }
};

// ---------------------------------------------------------------------------------------------
// PreparedPrompt

class PreparedPrompt::Impl {
public:
    text::PreparedText text;
    PromptSummary summary;
};

PreparedPrompt::PreparedPrompt() noexcept = default;
PreparedPrompt::~PreparedPrompt()         = default;
PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty{};
    return impl_ ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty{};
    return impl_ ? impl_->text.stats : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

// ---------------------------------------------------------------------------------------------
// Engine::Impl

class Engine::Impl {
public:
    explicit Impl(EngineOptions engine_options);
    ~Impl();

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    void enqueue(const std::shared_ptr<RequestState>& request);

    EngineOptions options;
    text::Frontend frontend;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<RequestState>> queue;
    bool stopping  = false;
    bool active    = false;
    bool available = false;
    std::shared_ptr<RequestState> current;
    std::vector<std::shared_ptr<RequestState>> active_requests;
    RuntimeStats stats;
    LoadSummary load;
    MemorySummary memory;
    std::mt19937_64 seed_rng{std::random_device{}()};

private:
    struct ActiveRequest;

    void run(std::promise<void>* ready);
    void run_concurrent();
    void start_runtime();
    void process(RequestState& request);
    std::unique_ptr<ActiveRequest> admit_request(std::shared_ptr<RequestState> rq);
    std::int32_t restore_prefix(engine::SessionStore& linear, const std::vector<std::int32_t>& seq,
                                const std::vector<engine::VisionSpan>& seq_vision,
                                const std::vector<std::int32_t>& prompt,
                                const std::vector<engine::VisionSpan>& prompt_vision);
    bool step_prefill(ActiveRequest& ar, bool other_active);
    bool request_waiting() {
        std::lock_guard lock(mu);
        return !queue.empty();
    }
    bool step_decode(ActiveRequest& ar);
    void finish_active(ActiveRequest& ar);
    void publish_stats();

    std::thread worker_;

    // Engine-thread state.
    std::unique_ptr<model::ModelRuntime> rt_;
    std::unique_ptr<model::StepRunner> runner_;
    std::unique_ptr<engine::SpeculationController> controller_;
    struct SlotContext {
        std::vector<std::int32_t> seq;
        std::vector<engine::VisionSpan> seq_vision;
        std::unique_ptr<engine::SessionStore> linear;
        // This slot's in-context prompt-lookup index while another slot's is loaded in lookup_.
        text::PromptLookup::ContextIndex lookup_index;
        std::uint64_t last_use = 0;
        bool busy              = false;
    };
    std::unique_ptr<engine::SessionStore> sessions_;
    engine::SessionStore* active_linear_ = nullptr;
    std::vector<SlotContext> slot_ctx_;
    std::int32_t active_engine_slot_ = 0;
    std::uint64_t slot_clock_        = 0;
    text::PromptLookup lookup_;
    std::int32_t lookup_slot_ = 0;  // slot whose in-context index lookup_ holds
    // Loads `slot`'s in-context lookup index into lookup_, parking the current one in its slot, so
    // interleaved slots neither reset nor re-index it every step. The output history stays shared.
    void bind_lookup(std::int32_t slot) {
        if (slot == lookup_slot_ || slot_ctx_.empty()) return;
        lookup_.swap_context(slot_ctx_[static_cast<std::size_t>(lookup_slot_)].lookup_index);
        lookup_.swap_context(slot_ctx_[static_cast<std::size_t>(slot)].lookup_index);
        lookup_slot_ = slot;
    }
    std::vector<std::int32_t> seq_;
    std::vector<engine::VisionSpan> seq_vision_;
    RuntimeStats local_;
};

kernels::IdxKeys to_idx_keys(IdxKeyStorage keys) {
    switch (keys) {
    case IdxKeyStorage::FP8:
        return kernels::IdxKeys::FP8;
    case IdxKeyStorage::FP4:
        return kernels::IdxKeys::FP4;
    case IdxKeyStorage::BF16:
        return kernels::IdxKeys::BF16;
    }
    return kernels::IdxKeys::BF16;
}

kernels::QsaKvFormat to_qsa_kv(KvCacheStorage kv) {
    switch (kv) {
    case KvCacheStorage::K8V8:
        return kernels::QsaKvFormat::K8V8;
    case KvCacheStorage::K8V4:
        return kernels::QsaKvFormat::K8V4;
    case KvCacheStorage::K4V4:
        return kernels::QsaKvFormat::K4V4;
    case KvCacheStorage::BF16:
        return kernels::QsaKvFormat::BF16;
    }
    return kernels::QsaKvFormat::K8V8;
}

std::filesystem::path resolve_dflash_dir(const EngineOptions& options, bool strict_dflash) {
    if (!options.dflash_dir.empty()) {
        const std::string s = options.dflash_dir.string();
        if (s == "none" || s == "off") return {};
        return options.dflash_dir;
    }
    if (options.speculative.backend == SpeculativeBackend::Auto ||
        options.speculative.backend == SpeculativeBackend::DFlash) {
        const auto candidate = options.model_dir / "dflash2";
        if (std::filesystem::exists(candidate / "config.json") &&
            std::filesystem::exists(candidate / "model.safetensors")) {
            return candidate;
        }
        if (options.speculative.backend == SpeculativeBackend::DFlash) {
            if (std::filesystem::exists(candidate / "config.json")) return candidate;
            if (strict_dflash) throw StartupError("--spec dflash requires --dflash-dir PATH");
        }
    }
    return {};
}

EngineOptions resolve_initial_options(EngineOptions options) {
    if (options.model_dir.empty()) {
        throw std::invalid_argument("EngineOptions.model_dir is empty");
    }
    if (options.max_context == 0) {
        if (cudaSetDevice(options.device) != cudaSuccess) {
            throw StartupError("cannot select CUDA device " + std::to_string(options.device));
        }
        const model::ModelConfig cfg = model::ModelConfig::from_model_dir(options.model_dir);
        const std::filesystem::path dflash_dir = resolve_dflash_dir(options, /*strict_dflash=*/false);
        const bool dflash = !dflash_dir.empty() &&
                            (options.speculative.backend == SpeculativeBackend::Auto ||
                             options.speculative.backend == SpeculativeBackend::DFlash);
        const bool mtp = !dflash && (options.speculative.backend == SpeculativeBackend::Auto ||
                                     options.speculative.backend == SpeculativeBackend::Mtp);
        model::RuntimeOptions ro;
        ro.model_dir             = options.model_dir;
        ro.dflash_dir            = dflash ? dflash_dir : std::filesystem::path{};
        ro.dflash_use_draft_head = options.dflash_use_draft_head;
        ro.loop_dir              = options.loop_dir;
        ro.loop_depth            = options.loop_depth;
        ro.prefill_chunk         = static_cast<std::int32_t>(options.prefill_chunk);
        ro.kv                    = to_qsa_kv(options.kv_cache);
        ro.idx_keys              = to_idx_keys(options.idx_keys);
        ro.dense_bf16            = options.dense_bf16;
        ro.mtp                   = mtp;
        ro.slots = static_cast<std::int32_t>(std::max<std::uint32_t>(1, options.sequence_slots));
        ro.enable_vision         = options.enable_vision;
        options.max_context = static_cast<std::uint32_t>(
            model::ModelRuntime::resolve_auto_context(ro, cfg.max_positions));
        spdlog::info("engine: --ctx auto selected {} tokens ({} slot(s) at full context)",
                     options.max_context, ro.slots);
    }
    if (options.max_context >
        std::uint32_t(std::numeric_limits<std::int32_t>::max() -
                      (kernels::kQsaKvPageTokens - 1))) {
        throw std::invalid_argument("max_context exceeds the page-aligned position range");
    }
    return options;
}

Engine::Impl::Impl(EngineOptions engine_options)
    : options(resolve_initial_options(std::move(engine_options))),
      frontend([&] {
          try {
              return text::Frontend::load(
                  resolve_tokenizer_dir(options.model_dir),
                  text::FrontendOptions{options.chat_template_path, options.max_context});
          } catch (const std::exception& error) {
              throw StartupError(std::string("cannot load the model tokenizer: ") + error.what());
          }
      }()) {
    std::promise<void> ready;
    auto started = ready.get_future();
    worker_      = std::thread([this, &ready] { run(&ready); });
    try {
        started.get();
    } catch (...) {
        worker_.join();
        throw;
    }
}

Engine::Impl::~Impl() {
    {
        std::lock_guard lock(mu);
        stopping = true;
        if (current) current->cancelled.store(true);
        for (auto& req : active_requests) {
            if (req) req->cancelled.store(true);
        }
    }
    cv.notify_all();
    if (worker_.joinable()) worker_.join();
}

void Engine::Impl::enqueue(const std::shared_ptr<RequestState>& request) {
    {
        std::lock_guard lock(mu);
        if (!available || stopping) {
            throw RequestError(RequestErrorKind::Unavailable, "engine is not available");
        }
        if (queue.size() >= options.max_pending_requests) {
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
        }
        queue.push_back(request);
    }
    cv.notify_all();
}

void Engine::Impl::start_runtime() {
    const auto t0 = Clock::now();
    if (cudaSetDevice(options.device) != cudaSuccess) {
        throw StartupError("cannot select CUDA device " + std::to_string(options.device));
    }
    std::size_t free_before = 0, total = 0;
    cudaMemGetInfo(&free_before, &total);

    const std::filesystem::path dflash_dir = resolve_dflash_dir(options, /*strict_dflash=*/true);
    if (options.dflash_dir.empty() && !dflash_dir.empty()) {
        spdlog::info("auto-detected DFlash2 draft checkpoint at {}", dflash_dir.string());
    }
    const bool dflash = !dflash_dir.empty() &&
                        (options.speculative.backend == SpeculativeBackend::Auto ||
                         options.speculative.backend == SpeculativeBackend::DFlash);
    const bool mtp = !dflash && (options.speculative.backend == SpeculativeBackend::Auto ||
                                 options.speculative.backend == SpeculativeBackend::Mtp);
    model::RuntimeOptions ro;
    ro.model_dir             = options.model_dir;
    ro.dflash_dir            = dflash ? dflash_dir : std::filesystem::path{};
    ro.dflash_use_draft_head = options.dflash_use_draft_head;
    ro.loop_dir              = options.loop_dir;
    ro.loop_depth            = options.loop_depth;
    ro.loop_cd_omega         = options.loop_cd_omega;
    ro.loop_cd_ref_first     = options.loop_cd_ref_first;
    ro.max_context           = static_cast<std::int32_t>(options.max_context);
    ro.prefill_chunk         = static_cast<std::int32_t>(options.prefill_chunk);
    ro.kv            = to_qsa_kv(options.kv_cache);
    ro.idx_keys      = to_idx_keys(options.idx_keys);
    ro.dense_bf16    = options.dense_bf16;
    ro.mtp           = mtp;
    ro.enable_vision = options.enable_vision;
    ro.read_threads  = options.read_threads;
    ro.slots         = static_cast<std::int32_t>(std::max<std::uint32_t>(1, options.sequence_slots));
    ro.ple_prewarm_partial = true;  // the engine pauses the prewarm while requests run

    rt_     = std::make_unique<model::ModelRuntime>(ro);
    runner_ = std::make_unique<model::StepRunner>(*rt_, options.use_cuda_graph, mtp,
                                                  /*logit_diagnostics=*/false, dflash);
    runner_->warmup_graphs();
    const int source_cap = dflash ? engine::SpeculationController::kMaxDflashDrafts
                                  : engine::SpeculationController::kMaxMtpDrafts;
    const int max_mtp = options.speculative.max_mtp_drafts == 0
                            ? source_cap
                            : static_cast<int>(std::min<std::uint32_t>(
                                  options.speculative.max_mtp_drafts,
                                  static_cast<std::uint32_t>(source_cap)));
    const int max_look = options.speculative.max_lookup_drafts == 0
                             ? engine::SpeculationController::kMaxLookupDrafts
                             : static_cast<int>(std::min<std::uint32_t>(
                                   options.speculative.max_lookup_drafts,
                                   engine::SpeculationController::kMaxLookupDrafts));
    controller_ = std::make_unique<engine::SpeculationController>(
        to_mode(options.speculative.backend), max_mtp, max_look);
    std::uint32_t snapshot_slots = options.snapshots;
    int integrated               = 0;
    if (snapshot_slots == EngineOptions{}.snapshots &&
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, options.device) == cudaSuccess &&
        integrated != 0 && total >= (64ull << 30)) {
        // Unified-memory GPUs with ample RAM (e.g. DGX Spark 128 GB): keep more lazy prefix
        // snapshots for multi-turn agentic / tool-calling reuse.
        snapshot_slots = 32;
    }
    sessions_ = std::make_unique<engine::SessionStore>(snapshot_slots, rt_->options().mtp);
    if (options.max_branches.has_value()) {
        sessions_->set_max_branches(*options.max_branches);
    }
    if (integrated == 0 && rt_->slot_count() == 1) {
        sessions_->preallocate(rt_->snapshot_bytes());
    }
    active_linear_ = sessions_.get();
    if (rt_->slot_count() > 1) {
        slot_ctx_.reserve(static_cast<std::size_t>(rt_->slot_count()));
        for (std::int32_t i = 0; i < rt_->slot_count(); ++i) {
            SlotContext sc;
            sc.linear = std::make_unique<engine::SessionStore>(snapshot_slots, rt_->options().mtp);
            sc.linear->disable_branch_cache();
            if (integrated == 0 && i == 0) {
                sc.linear->preallocate(rt_->snapshot_bytes());
            }
            slot_ctx_.push_back(std::move(sc));
        }
        // Capture every slot's decode graphs now (warmup_graphs above covered slot 0), so a slot's
        // first request does not pay the capture (~90 ms) in its first decode steps.
        for (std::int32_t i = 1; i < rt_->slot_count(); ++i) {
            rt_->bind_slot(i);
            runner_->bind_slot(i);
            runner_->warmup_graphs();
        }
        rt_->bind_slot(0);
        runner_->bind_slot(0);
        // Each slot's KV grows on demand (VMM) up to --ctx; a request whose growth finds no VRAM
        // fails. --ctx auto budgets every slot at full context; warn when an explicit --ctx
        // does not.
        if (rt_->state().is_vmm()) {
            std::size_t free_now = 0, total_now = 0;
            cudaMemGetInfo(&free_now, &total_now);
            const std::size_t grow =
                (rt_->state().bytes() - rt_->state().mapped_bytes()) *
                static_cast<std::size_t>(rt_->slot_count());
            if (grow > free_now) {
                constexpr double kGiB = double(1ull << 30);
                spdlog::warn(
                    "{} slots at --ctx {} need up to {:.1f} GiB more state but {:.1f} GiB is "
                    "free: concurrent long contexts can fail to grow (use --ctx auto or a smaller "
                    "--ctx to budget every slot at full context)",
                    rt_->slot_count(), options.max_context, double(grow) / kGiB,
                    double(free_now) / kGiB);
            }
        }
        active_engine_slot_ = 0;
        active_linear_      = slot_ctx_[0].linear.get();
        spdlog::info("enabled {} VRAM-resident sequence slots (Tier-0 prefix cache, max_active={})",
                     rt_->slot_count(),
                     std::min<std::uint32_t>(std::max<std::uint32_t>(1, options.max_active),
                                             static_cast<std::uint32_t>(rt_->slot_count())));
    }
    std::filesystem::path disk_dir = options.kv_cache_dir;
    if (disk_dir.empty()) {
        if (const char* env = std::getenv("QWENGINE_KV_CACHE_DIR"); env != nullptr && env[0] != '\0') {
            disk_dir = env;
        }
    }
    if (!disk_dir.empty()) {
        engine::SessionStore::DiskCacheConfig dcfg;
        dcfg.dir         = disk_dir;
        dcfg.max_bytes   = options.kv_cache_max_bytes;
        dcfg.fingerprint = compute_kv_cache_fingerprint(options, dflash ? dflash_dir : std::filesystem::path{}, *rt_);
        // Bit 7: FP8, bit 6: FP4 indexer block keys (different snapshot layouts).
        dcfg.kv_format   = static_cast<std::uint8_t>(
            static_cast<unsigned>(options.kv_cache) |
            (options.idx_keys == IdxKeyStorage::FP8 ? 0x80u : 0u) |
            (options.idx_keys == IdxKeyStorage::FP4 ? 0x40u : 0u));
        dcfg.dense_bf16  = options.dense_bf16 ? 1u : 0u;
        dcfg.mtp         = mtp ? 1u : 0u;
        dcfg.dflash      = dflash ? 1u : 0u;
        dcfg.loop_passes = rt_->state().num_loop_passes();
        dcfg.max_context = static_cast<std::int32_t>(options.max_context);
        sessions_->enable_disk_cache(dcfg);
    }

    const auto& ws = rt_->weights().stats();
    std::lock_guard lock(mu);
    load.architecture         = "qwen4_moe";
    load.model_name           = "Qwen4-35B-A3B";
    load.model_dir            = options.model_dir;
    load.load_seconds         = seconds_between(t0, Clock::now());
    load.bytes_read           = ws.bytes_read;
    load.host_to_device_bytes = ws.h2d_bytes;

    memory.device               = options.device;
    memory.max_context          = options.max_context;
    memory.kv_cache             = options.kv_cache;
    memory.device_total_bytes   = total;
    memory.device_free_at_start = free_before;
    memory.dense_weight_bytes   =
        rt_->weights().dense_vram_bytes() + rt_->dflash_weights().vram_bytes() +
        rt_->loop_weights().vram_bytes() + rt_->ple_vram_bytes() + rt_->vision_vram_bytes();
    memory.expert_weight_bytes  = rt_->weights().experts_vram_bytes();
    memory.state_bytes          = rt_->state().mapped_bytes();
    memory.workspace_bytes      = rt_->workspace_buffer().bytes();
    memory.host_embed_bytes     = rt_->weights().host_bytes();
    memory.ple_table_bytes      = rt_->ple_store().table_bytes();
    memory.host_pinned_bytes    = rt_->host_pinned_bytes();
    memory.snapshot_slots       = snapshot_slots;
    available                   = true;
}

void Engine::Impl::run(std::promise<void>* ready) {
    try {
        start_runtime();
    } catch (...) {
        runner_.reset();
        rt_.reset();
        ready->set_exception(std::current_exception());
        return;
    }
    ready->set_value();

    if (options.max_active > 1 && rt_->slot_count() > 1) {
        run_concurrent();
    } else {
        for (;;) {
            std::shared_ptr<RequestState> request;
            {
                std::unique_lock lock(mu);
                cv.wait(lock, [this] { return stopping || !queue.empty(); });
                if (stopping) break;
                request = std::move(queue.front());
                queue.pop_front();
                active  = true;
                current = request;
            }
            try {
                process(*request);
            } catch (...) {
                request->fail(std::current_exception());
            }
            publish_stats();
            std::lock_guard lock(mu);
            active = false;
            current.reset();
        }
    }

    std::deque<std::shared_ptr<RequestState>> abandoned;
    {
        std::lock_guard lock(mu);
        available = false;
        abandoned.swap(queue);
    }
    for (auto& request : abandoned) {
        request->fail(std::make_exception_ptr(
            RequestError(RequestErrorKind::Unavailable, "engine is shutting down")));
    }
    active_linear_ = nullptr;
    slot_ctx_.clear();
    sessions_.reset();
    runner_.reset();
    rt_.reset();
}

void Engine::Impl::publish_stats() {
    local_.ple_lookups = rt_->ple_store().lookups();
    local_.accepted_tokens_per_round_mtp =
        local_.mtp_rounds ? static_cast<double>(local_.mtp_accepted_tokens) /
                                static_cast<double>(local_.mtp_rounds)
                          : 0.0;
    local_.accepted_tokens_per_round_lookup =
        local_.lookup_rounds ? static_cast<double>(local_.lookup_accepted_tokens) /
                                   static_cast<double>(local_.lookup_rounds)
                             : 0.0;
    std::lock_guard lock(mu);
    const std::uint32_t waiting = stats.waiting_requests;
    const bool is_active        = stats.active_request;
    stats                       = local_;
    stats.waiting_requests      = waiting;
    stats.active_request        = is_active;
    if (!slot_ctx_.empty()) {
        std::uint32_t occ  = 0;
        std::size_t pinned = sessions_->pinned_bytes();
        for (const auto& sc : slot_ctx_) {
            occ += sc.linear->occupied();
            pinned += sc.linear->pinned_bytes();
        }
        memory.snapshot_occupied = occ;
        memory.host_pinned_bytes = rt_->host_pinned_bytes() + pinned;
    } else {
        memory.snapshot_occupied = sessions_->occupied();
        memory.host_pinned_bytes = rt_->host_pinned_bytes() + sessions_->pinned_bytes();
    }
}

// Restores into the bound slot the deepest reusable prefix of `prompt` (PR #28: vision-aware, no
// text-only bypass): the slot's live snapshots (`linear`), a parked RAM branch or a disk entry.
// The slot's current sequence `seq` is parked first when its state is about to be lost. A branch
// or disk restore becomes the only snapshot of `linear`. Returns the restored position, or 0.
std::int32_t Engine::Impl::restore_prefix(engine::SessionStore& linear,
                                          const std::vector<std::int32_t>& seq,
                                          const std::vector<engine::VisionSpan>& seq_vision,
                                          const std::vector<std::int32_t>& prompt,
                                          const std::vector<engine::VisionSpan>& prompt_vision) {
    const std::size_t lcp =
        engine::common_prefix_with_vision(seq, prompt, seq_vision, prompt_vision);
    const std::int32_t live_pos = linear.preview_live_reuse(lcp, prompt.size());
    const auto branch_match     = sessions_->find_best_branch(prompt, prompt_vision);
    const auto disk_match       = sessions_->find_best_disk(prompt, prompt_vision);
    const std::int32_t ram_pos  = branch_match ? branch_match->position : 0;
    const std::int32_t disk_pos = disk_match ? disk_match->position : 0;
    const bool use_disk         = disk_pos > live_pos && disk_pos > ram_pos;
    const bool use_branch       = !use_disk && ram_pos > live_pos;
    const std::uint64_t keep_id = use_branch ? branch_match->id : 0;
    // Park the current live session before rewinding/resetting it on a diverging request.
    // With >1 VRAM-resident slots, only park when evicting a slot (not on a Tier-0 rewind).
    const bool should_park = (slot_ctx_.size() > 1)
                                 ? (use_disk || use_branch || live_pos == 0)
                                 : (use_disk || use_branch || live_pos < rt_->position());
    if (!seq.empty() && rt_->position() > 0 && should_park) {
        sessions_->park_branch(*rt_, seq, keep_id, seq_vision, &linear);
    }
    std::int32_t reused = 0;
    if (use_disk) {
        reused = sessions_->restore_disk(*rt_, disk_match->id, nullptr, &linear);
    }
    if (reused == 0 && (use_branch || (use_disk && ram_pos > live_pos))) {
        reused = sessions_->restore_branch(*rt_, branch_match->id, branch_match->position, nullptr,
                                           &linear);
    }
    if (reused == 0) {
        reused = linear.restore_best(*rt_, lcp, prompt.size());
    }
    return reused;
}

void Engine::Impl::process(RequestState& rq) {
    struct ScopedPrewarmPause {
        io::PleStore& store;
        explicit ScopedPrewarmPause(io::PleStore& s) : store(s) { store.pause_prewarm(); }
        ~ScopedPrewarmPause() { store.resume_prewarm(); }
    } prewarm_pause(rt_->ple_store());
    const auto t_begin = Clock::now();
    GenerationResult result;
    result.prompt                     = rq.summary;
    result.thinking.configured_budget = rq.options.execution.thinking.budget;
    result.speculative.backend        = options.speculative.backend;
    result.timings.prepare_seconds    = rq.preparation.seconds;

    if (rq.cancelled.load()) {
        result.finish_reason = FinishReason::Cancelled;
        rq.finish(std::move(result));
        return;
    }
    if (t_begin > rq.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout,
                           "inference request expired while waiting in the queue");
    }

    const std::vector<std::int32_t>& prompt = rq.prompt.token_ids;
    const auto n                            = static_cast<std::int32_t>(prompt.size());
    const std::int32_t capacity             = rt_->options().max_context;
    if (n == 0) throw RequestError(RequestErrorKind::InvalidRequest, "prompt is empty");
    if (n >= capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "prompt of " + std::to_string(n) + " tokens leaves no room in context " +
                               std::to_string(capacity));
    }
    const std::uint32_t requested   = rq.options.execution.requested_output_tokens;
    const auto room                 = static_cast<std::uint32_t>(capacity - n);
    const std::uint32_t effective   = std::min(requested, room);
    const FinishReason limit_reason =
        requested <= room ? FinishReason::OutputLimit : FinishReason::ContextCapacity;

    text::OutputSession session = frontend.make_output_session(
        rq.prompt, rq.options.stop, rq.options.output, rq.options.execution.thinking);
    try {
        session.validate_generation_capacity(effective);
    } catch (const std::invalid_argument& error) {
        throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient, error.what());
    }

    kernels::SamplingConfig sampling;
    sampling.temperature       = rq.sampling.temperature;
    sampling.top_k             = rq.sampling.top_k;
    sampling.top_p             = rq.sampling.top_p;
    sampling.min_p             = rq.sampling.min_p;
    sampling.presence_penalty  = rq.sampling.presence_penalty;
    sampling.frequency_penalty = rq.sampling.frequency_penalty;
    sampling.seed              = rq.sampling.seed;
    apply_draft_shape(sampling);
    apply_spec_relaxed(sampling, options.speculative);

    // Session reuse (live linear snapshots + multi-branch RAM + optional disk prefix cache).
    std::vector<engine::VisionSpan> prompt_vision;
    prompt_vision.reserve(rq.prompt.images.size());
    for (const auto& img : rq.prompt.images) {
        prompt_vision.push_back(
            engine::VisionSpan{img.token_offset, img.token_count, img.image.content_hash});
    }

    // Tier-0 VRAM slot selection when --slots > 1.
    if (slot_ctx_.size() > 1) {
        slot_ctx_[static_cast<std::size_t>(active_engine_slot_)].seq        = std::move(seq_);
        slot_ctx_[static_cast<std::size_t>(active_engine_slot_)].seq_vision = std::move(seq_vision_);
        std::int32_t chosen    = -1;
        std::int32_t best_live = 0;
        if (rq.prompt.allow_prefix_reuse && rq.options.execution.allow_prefix_reuse) {
            for (std::int32_t i = 0; i < static_cast<std::int32_t>(slot_ctx_.size()); ++i) {
                const auto& sc = slot_ctx_[static_cast<std::size_t>(i)];
                const std::size_t lcp_i =
                    engine::common_prefix_with_vision(sc.seq, prompt, sc.seq_vision, prompt_vision);
                const std::int32_t live_i = sc.linear->preview_live_reuse(lcp_i, prompt.size());
                if (live_i > best_live) {
                    best_live = live_i;
                    chosen    = i;
                }
            }
        }
        if (chosen < 0) {
            for (std::int32_t i = 0; i < static_cast<std::int32_t>(slot_ctx_.size()); ++i) {
                if (slot_ctx_[static_cast<std::size_t>(i)].seq.empty()) {
                    chosen = i;
                    break;
                }
            }
        }
        if (chosen < 0) {
            chosen = 0;
            for (std::int32_t i = 1; i < static_cast<std::int32_t>(slot_ctx_.size()); ++i) {
                if (slot_ctx_[static_cast<std::size_t>(i)].last_use <
                    slot_ctx_[static_cast<std::size_t>(chosen)].last_use) {
                    chosen = i;
                }
            }
        }
        active_engine_slot_ = chosen;
        rt_->bind_slot(chosen);
        runner_->bind_slot(chosen);
        bind_lookup(chosen);
        auto& sc       = slot_ctx_[static_cast<std::size_t>(chosen)];
        sc.last_use    = ++slot_clock_;
        seq_           = std::move(sc.seq);
        seq_vision_    = std::move(sc.seq_vision);
        active_linear_ = sc.linear.get();
    }
    runner_->set_sampling(sampling);

    std::int32_t reused = 0;
    try {
        if (rq.prompt.allow_prefix_reuse && rq.options.execution.allow_prefix_reuse) {
            reused = restore_prefix(*active_linear_, seq_, seq_vision_, prompt, prompt_vision);
        }
        if (reused == 0) {
            rt_->reset_sequence();
            active_linear_->clear();
        } else {
            ++local_.snapshot_restores;
            active_linear_->drop_above(reused);
            spdlog::info("reused {} tokens (slot {})", reused, active_engine_slot_);
        }
        // Seed the draft-vocabulary supplement from the full prompt so prompt-only IDs can be drafted.
        rt_->reset_dflash_supplement(std::span<const std::int32_t>(prompt));
    } catch (...) {
        seq_.clear();
        seq_vision_.clear();
        active_linear_->clear();
        throw;
    }
    seq_.assign(prompt.begin(), prompt.end());
    seq_vision_ = std::move(prompt_vision);
    result.reused_prompt_tokens = static_cast<std::uint32_t>(reused);
    ++local_.requests;
    local_.reused_prompt_tokens += static_cast<std::uint64_t>(reused);

    if (rq.streaming()) {
        Event start;
        start.kind  = Event::Kind::Start;
        start.start = GenerationStart{rq.summary, static_cast<std::uint32_t>(reused)};
        rq.push(std::move(start));
    }
    const auto push_progress = [&](std::int32_t position) {
        if (!rq.streaming() || !rq.observation.prompt_progress) return;
        Event e;
        e.kind     = Event::Kind::Progress;
        e.progress = PromptProgress{static_cast<std::uint32_t>(n),
                                    static_cast<std::uint32_t>(reused),
                                    static_cast<std::uint32_t>(position),
                                    ns_between(t_begin, Clock::now())};
        rq.push(std::move(e));
    };
    push_progress(reused);

    std::vector<TokenId> generated;
    const auto publish = [&](text::PublishedOutput output) {
        for (OutputDelta& delta : output) {
            if (delta.text.empty()) continue;
            (delta.channel == OutputChannel::Reasoning ? result.reasoning : result.content) +=
                delta.text;
            if (rq.streaming()) {
                Event e;
                e.kind  = Event::Kind::Delta;
                e.delta = std::move(delta);
                rq.push(std::move(e));
            }
        }
    };
    Clock::time_point t_first{};
    const auto push_timing = [&] {
        if (!rq.streaming() || !rq.observation.live_timings) return;
        Event e;
        e.kind   = Event::Kind::Timing;
        e.timing = GenerationTimingObservation{static_cast<std::uint32_t>(generated.size()),
                                               ns_between(t_begin, t_first),
                                               ns_between(t_first, Clock::now())};
        rq.push(std::move(e));
    };
    const auto feed = [&](std::span<const TokenId> tokens) {
        const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
        text::OutputDecision decision = session.preview_model(tokens, remaining, limit_reason);
        publish(session.commit_preview());
        generated.insert(generated.end(), tokens.begin(),
                         tokens.begin() + static_cast<std::ptrdiff_t>(decision.accepted_tokens));
        push_timing();
        return decision;
    };

    text::OutputDecision decision;
    std::int32_t prompt_disk_pos   = 0;
    std::int32_t prompt_disk_delta = 0;
    io::NgramHistory prompt_disk_hist{};
    std::vector<std::uint8_t> prompt_disk_payload;
    try {
        // Prefill.
        const auto t_prefill = Clock::now();
        model::PrefillHooks hooks;
        // SessionStore is an LRU ring of `slots` entries, so earlier 4096-token snapshots during a
        // long prefill are guaranteed to be evicted before prefill finishes. Only taking the tail
        // `slots` boundaries yields the identical final snapshot set while avoiding dozens/hundreds
        // of wasted PCIe D2H copies and GPU stalls (and allowing SWA ring writes to skip earlier chunks).
        const std::int32_t snap_slots = static_cast<std::int32_t>(active_linear_->slots());
        const std::int32_t min_snap_pos =
            snap_slots > 0 ? std::max<std::int32_t>(0, n - snap_slots * engine::kSnapshotInterval)
                           : n;
        hooks.min_snapshot_position = min_snap_pos;
        hooks.after_chunk = [&](std::int32_t position) {
            if (position < n && position >= min_snap_pos &&
                position % engine::kSnapshotInterval == 0) {
                active_linear_->take_staged_async(*rt_);
            }
            push_progress(position);
            if (rq.cancelled.load() && position < n) throw PrefillCancelled{position};
        };
        const bool capture_prompt_disk =
            sessions_->disk_cache_enabled() && rq.prompt.allow_prefix_reuse &&
            rq.options.execution.allow_prefix_reuse && (n - 1) >= 256 && reused < (n - 1) &&
            !sessions_->has_disk_prefix(prompt, n - 1, seq_vision_);
        try {
            model::EncodedVisionBatch encoded_vision;
            model::VisionPrefillInput vis_prefill;
            const model::VisionPrefillInput* vis_ptr = nullptr;
            if (rq.prompt.has_vision()) {
                std::vector<model::VisionImageInput> vis_inputs;
                vis_inputs.reserve(rq.prompt.images.size());
                for (const auto& pimg : rq.prompt.images) {
                    vis_inputs.push_back(model::VisionImageInput{
                        .grid_h       = pimg.image.grid_h,
                        .grid_w       = pimg.image.grid_w,
                        .patches      = pimg.image.patches_bf16.data(),
                        .token_offset = pimg.token_offset,
                        .token_count  = pimg.token_count,
                        .content_hash = pimg.image.content_hash,
                    });
                }
                encoded_vision                  = rt_->encode_vision(vis_inputs, reused);
                vis_prefill.mrope_t             = rq.prompt.mrope_t.data();
                vis_prefill.mrope_h             = rq.prompt.mrope_h.data();
                vis_prefill.mrope_w             = rq.prompt.mrope_w.data();
                vis_prefill.prompt_len          = n;
                vis_prefill.rope_delta          = rq.prompt.mrope_delta;
                vis_prefill.vision_embeds       = encoded_vision.embeds;
                vis_prefill.vision_token_pos    = encoded_vision.token_positions.data();
                vis_prefill.total_vision_tokens =
                    static_cast<std::int32_t>(encoded_vision.token_positions.size());
                vis_ptr = &vis_prefill;
            }
            if (capture_prompt_disk) {
                const auto prefix_span =
                    std::span<const std::int32_t>(prompt).subspan(std::size_t(reused),
                                                                  std::size_t((n - 1) - reused));
                rt_->prefill(prefix_span, &hooks, prompt[std::size_t(n - 1)], vis_ptr);
                const std::size_t snap_sz = rt_->full_snapshot_bytes(n - 1);
                if (snap_sz > 0) {
                    prompt_disk_payload.resize(snap_sz);
                    rt_->snapshot_full_to(prompt_disk_payload.data(), n - 1);
                    prompt_disk_pos   = n - 1;
                    prompt_disk_delta = rt_->rope_delta();
                    prompt_disk_hist  = rt_->ngram_history();
                }
                rt_->prefill(std::span<const std::int32_t>(prompt).subspan(std::size_t(n - 1), 1),
                             &hooks, std::nullopt, vis_ptr);
            } else {
                rt_->prefill(std::span<const std::int32_t>(prompt).subspan(std::size_t(reused)),
                             &hooks, std::nullopt, vis_ptr);
            }
        } catch (const PrefillCancelled& cancelled) {
            seq_.resize(std::size_t(cancelled.position) + 1);
            seq_vision_.erase(
                std::remove_if(seq_vision_.begin(), seq_vision_.end(),
                               [&](const engine::VisionSpan& s) {
                                   return s.offset > cancelled.position;
                               }),
                seq_vision_.end());
            active_linear_->drop_above(cancelled.position);
            local_.computed_prefill_tokens += std::uint64_t(cancelled.position - reused);
            result.finish_reason           = FinishReason::Cancelled;
            result.timings.prefill_seconds = seconds_between(t_prefill, Clock::now());
            result.timings.total_seconds =
                rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
            rq.finish(std::move(result));
            return;
        }
        local_.computed_prefill_tokens += std::uint64_t(n - reused);
        if (rt_->options().mtp) {
            active_linear_->take(*rt_);  // MTP first_token writes the MTP indexer ring
        } else {
            active_linear_->take_async(*rt_);  // overlap prompt-end D2H copy with first_token()
        }

        model::StepResult step         = runner_->first_token(n);
        t_first                        = Clock::now();
        result.timings.prefill_seconds = seconds_between(t_prefill, t_first);
        result.timings.prompt_wall_seconds = seconds_between(t_begin, t_first);
        result.timings.first_token_seconds =
            rq.preparation.seconds + seconds_between(rq.submitted, t_first);
        local_.prefill_seconds += result.timings.prefill_seconds;

        TokenId anchor = step.licensed[0];
        seq_.push_back(anchor);
        std::array<std::int32_t, model::kStepMaxTokens> mtp_drafts{};
        std::copy(std::begin(step.mtp_drafts), std::end(step.mtp_drafts), mtp_drafts.begin());
        std::array<float, model::kStepMaxTokens> mtp_conf{};
        std::copy(std::begin(step.mtp_conf), std::end(step.mtp_conf), mtp_conf.begin());
        std::array<float, model::kStepMaxTokens> mtp_conf_expected{};
        std::copy(std::begin(step.mtp_conf_expected), std::end(step.mtp_conf_expected),
                  mtp_conf_expected.begin());
        int mtp_available = step.mtp_count;
        decision          = feed(std::span<const TokenId>(&anchor, 1));
        // Ensure the prompt-end D2H snapshot finishes before decode steps mutate GDN/PLE state.
        active_linear_->sync_async();

        const bool lookup_enabled = options.speculative.backend == SpeculativeBackend::Auto ||
                                    options.speculative.backend == SpeculativeBackend::Lookup;
        result.speculative.accepted_per_position.assign(kMaxPositionStats, 0);
        const auto t_decode = Clock::now();
        struct {
            int width      = 0;
            double seconds = 0.0;
        } timed;
        const auto record_timed = [&] {
            if (timed.width > 0) {
                controller_->record_step(timed.width, timed.seconds, 0.0);
            }
            timed.width = 0;
        };
        while (!decision.finished()) {
            if (decision.continuation == text::ContinuationAction::ApplyTargetControl) {
                record_timed();
                const auto control_span = session.pending_control_tokens();
                const std::vector<TokenId> control(control_span.begin(), control_span.end());
                std::vector<TokenId> forced{anchor};
                forced.insert(forced.end(), control.begin(), control.end() - 1);
                for (const TokenId token : forced) {
                    if (rt_->position() + 1 > capacity) break;
                    const model::StepResult r = runner_->step(token, {});
                    ++local_.decode_steps;
                    controller_->record_step(1, r.seconds, 0.0);
                }
                seq_.insert(seq_.end(), control.begin(), control.end());
                const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
                decision             = session.preview_control(control, remaining);
                publish(session.commit_preview());
                generated.insert(generated.end(), control.begin(), control.end());
                push_timing();
                anchor        = control.back();
                mtp_available = 0;
                continue;
            }
            if (rq.cancelled.load()) {
                decision = session.preview_terminal(FinishReason::Cancelled);
                publish(session.commit_preview());
                break;
            }
            const std::int32_t pos = rt_->position();
            const auto remaining   = static_cast<std::uint32_t>(effective - generated.size());
            const std::uint32_t model_remaining = session.model_token_budget_remaining(remaining);
            if (model_remaining == 0 || pos + 1 > capacity) {
                decision = session.preview_terminal(FinishReason::ContextCapacity);
                publish(session.commit_preview());
                break;
            }
            const int kmax = std::max(
                0, std::min({kMaxLookupDrafts, static_cast<int>(model_remaining) - 1,
                             capacity - pos - 1}));

            std::array<TokenId, kMaxLookupDrafts> look{};
            int look_n   = 0;
            float look_p = 0.0F;
            if (lookup_enabled && kmax > 0) {
                look_n = static_cast<int>(lookup_.propose(
                    seq_, std::span<TokenId>(look.data(), std::size_t(kmax))));
                if (look_n > 0) look_p = std::exp(lookup_.log_probability());
            }
            const engine::SpecDecision choice =
                controller_->decide(std::min(mtp_available, kmax), look_n, look_p, 0,
                                    std::span<const float>(mtp_conf.data(), std::size_t(mtp_available)),
                                    std::span<const float>(mtp_conf_expected.data(),
                                                           std::size_t(mtp_available)));
            record_timed();
            std::span<const std::int32_t> drafts;
            if (choice.source == engine::SpecSource::Mtp) {
                drafts = std::span<const std::int32_t>(mtp_drafts.data(), std::size_t(choice.k));
            } else if (choice.source == engine::SpecSource::Lookup) {
                drafts = std::span<const std::int32_t>(look.data(), std::size_t(choice.k));
            }

            const model::StepResult r =
                runner_->step(anchor, drafts, choice.source == engine::SpecSource::Mtp);
            const int width = 1 + choice.k;
            ++local_.decode_steps;
            local_.committed_decode_tokens += static_cast<std::uint64_t>(r.count);
            timed = {width, r.seconds};
            if (look_n > 0) lookup_.observe(r.tokens());
            ++result.speculative.rounds;
            switch (choice.source) {
            case engine::SpecSource::Mtp:
                controller_->record_mtp_outcome(choice.k, r.accepted);
                ++result.speculative.mtp_rounds;
                result.speculative.mtp_drafted += std::uint64_t(choice.k);
                result.speculative.mtp_accepted += std::uint64_t(r.accepted);
                ++local_.mtp_rounds;
                local_.mtp_drafted_tokens += std::uint64_t(choice.k);
                local_.mtp_accepted_tokens += std::uint64_t(r.accepted);
                break;
            case engine::SpecSource::Lookup:
                controller_->record_lookup_outcome(0, choice.k, r.accepted);
                ++result.speculative.lookup_rounds;
                result.speculative.lookup_drafted += std::uint64_t(choice.k);
                result.speculative.lookup_accepted += std::uint64_t(r.accepted);
                ++local_.lookup_rounds;
                local_.lookup_drafted_tokens += std::uint64_t(choice.k);
                local_.lookup_accepted_tokens += std::uint64_t(r.accepted);
                break;
            case engine::SpecSource::None:
                controller_->record_plain_round();
                ++result.speculative.plain_steps;
                break;
            }
            result.speculative.drafted_tokens += std::uint64_t(choice.k);
            result.speculative.accepted_tokens += std::uint64_t(r.accepted);
            for (int i = 0; i < std::min(r.accepted, kMaxPositionStats); ++i) {
                ++result.speculative.accepted_per_position[std::size_t(i)];
            }

            const auto licensed = r.tokens();
            seq_.insert(seq_.end(), licensed.begin(), licensed.end());
            anchor = licensed.back();
            std::copy(std::begin(r.mtp_drafts), std::end(r.mtp_drafts), mtp_drafts.begin());
            std::copy(std::begin(r.mtp_conf), std::end(r.mtp_conf), mtp_conf.begin());
            std::copy(std::begin(r.mtp_conf_expected), std::end(r.mtp_conf_expected),
                      mtp_conf_expected.begin());
            mtp_available = r.mtp_count;
            decision      = feed(licensed);
            if (local_.decode_steps % 32 == 0) publish_stats();
        }
        record_timed();
        const auto t_end                       = Clock::now();
        result.timings.decode_seconds          = seconds_between(t_decode, t_end);
        result.timings.generation_wall_seconds = seconds_between(t_first, t_end);
        local_.decode_seconds += result.timings.decode_seconds;
        active_linear_->take(*rt_);  // generation end
        if (lookup_enabled && !generated.empty()) {
            lookup_.record_output(generated);
        }
    } catch (...) {
        seq_.clear();
        seq_vision_.clear();
        active_linear_->clear();
        throw;
    }

    result.generated_token_ids = std::move(generated);
    result.finish_reason       = decision.finish_reason;
    result.matched_stop_string = session.matched_stop_string();
    result.tool_calls          = session.take_tool_calls();
    result.tool_call_parse     = session.tool_call_parse_diagnostics();
    result.reasoning_tokens    = session.reasoning_tokens();
    result.thinking            = session.thinking_stats();
    result.timings.total_seconds =
        rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
    publish_stats();
    rq.finish(std::move(result));

    // Persist KV prefix snapshots to disk AFTER delivering the complete reply (zero decode cost).
    if (sessions_->disk_cache_enabled() && rq.prompt.allow_prefix_reuse &&
        rq.options.execution.allow_prefix_reuse) {
        if (!prompt_disk_payload.empty()) {
            sessions_->save_disk_raw(prompt_disk_pos, prompt_disk_hist, prompt, prompt_disk_payload,
                                     prompt_disk_delta, seq_vision_);
        }
        if (!rq.cancelled.load() && rt_->position() >= n + 256) {
            sessions_->save_disk_branch(*rt_, seq_, seq_vision_);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// I2 step-granular time-slicing scheduler (--max-active > 1)

struct Engine::Impl::ActiveRequest {
    enum class Phase { Prefill, Decode };

    std::shared_ptr<RequestState> rq;
    std::int32_t slot = -1;
    Phase phase       = Phase::Prefill;

    Clock::time_point t_begin{};
    Clock::time_point t_first{};
    Clock::time_point t_decode{};

    std::int32_t n            = 0;
    std::int32_t capacity     = 0;
    std::uint32_t effective   = 0;
    FinishReason limit_reason = FinishReason::OutputLimit;
    std::int32_t reused       = 0;
    std::int32_t prefill_pos  = 0;
    std::int32_t min_snap_pos = 0;
    bool capture_prompt_disk  = false;
    bool lookup_enabled       = false;

    std::optional<text::OutputSession> session;
    GenerationResult result;
    std::vector<TokenId> generated;
    text::OutputDecision decision;

    model::EncodedVisionBatch encoded_vision;
    model::VisionPrefillInput vis_prefill;
    bool has_vis_prefill = false;

    std::int32_t prompt_disk_pos   = 0;
    std::int32_t prompt_disk_delta = 0;
    io::NgramHistory prompt_disk_hist{};
    std::vector<std::uint8_t> prompt_disk_payload;

    TokenId anchor = 0;
    std::array<std::int32_t, model::kStepMaxTokens> mtp_drafts{};
    std::array<float, model::kStepMaxTokens> mtp_conf{};
    std::array<float, model::kStepMaxTokens> mtp_conf_expected{};
    int mtp_available = 0;
    struct {
        int width      = 0;
        double seconds = 0.0;
    } timed;

    void push_progress(std::int32_t position) const {
        if (!rq->streaming() || !rq->observation.prompt_progress) return;
        Event e;
        e.kind     = Event::Kind::Progress;
        e.progress = PromptProgress{static_cast<std::uint32_t>(n),
                                    static_cast<std::uint32_t>(reused),
                                    static_cast<std::uint32_t>(position),
                                    ns_between(t_begin, Clock::now())};
        rq->push(std::move(e));
    }

    void publish(text::PublishedOutput output) {
        for (OutputDelta& delta : output) {
            if (delta.text.empty()) continue;
            (delta.channel == OutputChannel::Reasoning ? result.reasoning : result.content) +=
                delta.text;
            if (rq->streaming()) {
                Event e;
                e.kind  = Event::Kind::Delta;
                e.delta = std::move(delta);
                rq->push(std::move(e));
            }
        }
    }

    void push_timing() const {
        if (!rq->streaming() || !rq->observation.live_timings) return;
        Event e;
        e.kind   = Event::Kind::Timing;
        e.timing = GenerationTimingObservation{static_cast<std::uint32_t>(generated.size()),
                                               ns_between(t_begin, t_first),
                                               ns_between(t_first, Clock::now())};
        rq->push(std::move(e));
    }

    text::OutputDecision feed(std::span<const TokenId> tokens) {
        const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
        text::OutputDecision d = session->preview_model(tokens, remaining, limit_reason);
        publish(session->commit_preview());
        generated.insert(generated.end(), tokens.begin(),
                         tokens.begin() + static_cast<std::ptrdiff_t>(d.accepted_tokens));
        push_timing();
        return d;
    }

    void record_timed(engine::SpeculationController& ctrl) {
        if (timed.width > 0) {
            ctrl.record_step(timed.width, timed.seconds, 0.0);
        }
        timed.width = 0;
    }
};

std::unique_ptr<Engine::Impl::ActiveRequest> Engine::Impl::admit_request(
    std::shared_ptr<RequestState> rq_ptr) {
    RequestState& rq   = *rq_ptr;
    const auto t_begin = Clock::now();
    auto ar            = std::make_unique<ActiveRequest>();
    ar->rq             = std::move(rq_ptr);
    ar->t_begin        = t_begin;
    ar->result.prompt  = rq.summary;
    ar->result.thinking.configured_budget = rq.options.execution.thinking.budget;
    ar->result.speculative.backend        = options.speculative.backend;
    ar->result.timings.prepare_seconds    = rq.preparation.seconds;

    if (rq.cancelled.load()) {
        ar->result.finish_reason = FinishReason::Cancelled;
        rq.finish(std::move(ar->result));
        return nullptr;
    }
    if (t_begin > rq.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout,
                           "inference request expired while waiting in the queue");
    }

    const std::vector<std::int32_t>& prompt = rq.prompt.token_ids;
    const auto n                            = static_cast<std::int32_t>(prompt.size());
    const std::int32_t capacity             = rt_->options().max_context;
    if (n == 0) throw RequestError(RequestErrorKind::InvalidRequest, "prompt is empty");
    if (n >= capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "prompt of " + std::to_string(n) + " tokens leaves no room in context " +
                               std::to_string(capacity));
    }
    const std::uint32_t requested = rq.options.execution.requested_output_tokens;
    const auto room               = static_cast<std::uint32_t>(capacity - n);
    ar->n                         = n;
    ar->capacity                  = capacity;
    ar->effective                 = std::min(requested, room);
    ar->limit_reason =
        requested <= room ? FinishReason::OutputLimit : FinishReason::ContextCapacity;

    ar->session.emplace(frontend.make_output_session(
        rq.prompt, rq.options.stop, rq.options.output, rq.options.execution.thinking));
    try {
        ar->session->validate_generation_capacity(ar->effective);
    } catch (const std::invalid_argument& error) {
        throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient, error.what());
    }

    kernels::SamplingConfig sampling;
    sampling.temperature       = rq.sampling.temperature;
    sampling.top_k             = rq.sampling.top_k;
    sampling.top_p             = rq.sampling.top_p;
    sampling.min_p             = rq.sampling.min_p;
    sampling.presence_penalty  = rq.sampling.presence_penalty;
    sampling.frequency_penalty = rq.sampling.frequency_penalty;
    sampling.seed              = rq.sampling.seed;
    apply_draft_shape(sampling);
    apply_spec_relaxed(sampling, options.speculative);

    std::vector<engine::VisionSpan> prompt_vision;
    prompt_vision.reserve(rq.prompt.images.size());
    for (const auto& img : rq.prompt.images) {
        prompt_vision.push_back(
            engine::VisionSpan{img.token_offset, img.token_count, img.image.content_hash});
    }

    // Select an idle VRAM-resident slot: deepest live prefix match -> empty -> LRU.
    std::int32_t chosen    = -1;
    std::int32_t best_live = 0;
    if (rq.prompt.allow_prefix_reuse && rq.options.execution.allow_prefix_reuse) {
        for (std::int32_t i = 0; i < static_cast<std::int32_t>(slot_ctx_.size()); ++i) {
            const auto& sc = slot_ctx_[static_cast<std::size_t>(i)];
            if (sc.busy) continue;
            const std::size_t lcp_i =
                engine::common_prefix_with_vision(sc.seq, prompt, sc.seq_vision, prompt_vision);
            const std::int32_t live_i = sc.linear->preview_live_reuse(lcp_i, prompt.size());
            if (live_i > best_live) {
                best_live = live_i;
                chosen    = i;
            }
        }
    }
    if (chosen < 0) {
        for (std::int32_t i = 0; i < static_cast<std::int32_t>(slot_ctx_.size()); ++i) {
            const auto& sc = slot_ctx_[static_cast<std::size_t>(i)];
            if (!sc.busy && sc.seq.empty()) {
                chosen = i;
                break;
            }
        }
    }
    if (chosen < 0) {
        for (std::int32_t i = 0; i < static_cast<std::int32_t>(slot_ctx_.size()); ++i) {
            const auto& sc = slot_ctx_[static_cast<std::size_t>(i)];
            if (sc.busy) continue;
            if (chosen < 0 || sc.last_use < slot_ctx_[static_cast<std::size_t>(chosen)].last_use) {
                chosen = i;
            }
        }
    }

    auto& sc    = slot_ctx_[static_cast<std::size_t>(chosen)];
    sc.busy     = true;
    sc.last_use = ++slot_clock_;
    ar->slot    = chosen;
    active_engine_slot_ = chosen;
    active_linear_      = sc.linear.get();

    std::int32_t reused = 0;
    try {
        rt_->bind_slot(chosen);
        runner_->bind_slot(chosen);
        runner_->set_sampling(sampling);
        if (rq.prompt.allow_prefix_reuse && rq.options.execution.allow_prefix_reuse) {
            reused = restore_prefix(*sc.linear, sc.seq, sc.seq_vision, prompt, prompt_vision);
        }
        if (reused == 0) {
            rt_->reset_sequence();
            sc.linear->clear();
        } else {
            ++local_.snapshot_restores;
            sc.linear->drop_above(reused);
            spdlog::info("reused {} tokens (slot {})", reused, chosen);
        }
        rt_->reset_dflash_supplement(std::span<const std::int32_t>(prompt));

        if (rq.prompt.has_vision()) {
            std::vector<model::VisionImageInput> vis_inputs;
            vis_inputs.reserve(rq.prompt.images.size());
            for (const auto& pimg : rq.prompt.images) {
                vis_inputs.push_back(model::VisionImageInput{
                    .grid_h       = pimg.image.grid_h,
                    .grid_w       = pimg.image.grid_w,
                    .patches      = pimg.image.patches_bf16.data(),
                    .token_offset = pimg.token_offset,
                    .token_count  = pimg.token_count,
                    .content_hash = pimg.image.content_hash,
                });
            }
            ar->encoded_vision                  = rt_->encode_vision(vis_inputs, reused);
            ar->vis_prefill.mrope_t             = rq.prompt.mrope_t.data();
            ar->vis_prefill.mrope_h             = rq.prompt.mrope_h.data();
            ar->vis_prefill.mrope_w             = rq.prompt.mrope_w.data();
            ar->vis_prefill.prompt_len          = n;
            ar->vis_prefill.rope_delta          = rq.prompt.mrope_delta;
            ar->vis_prefill.vision_embeds       = ar->encoded_vision.embeds;
            ar->vis_prefill.vision_token_pos    = ar->encoded_vision.token_positions.data();
            ar->vis_prefill.total_vision_tokens =
                static_cast<std::int32_t>(ar->encoded_vision.token_positions.size());
            ar->has_vis_prefill = true;
        }
    } catch (...) {
        sc.seq.clear();
        sc.seq_vision.clear();
        sc.linear->clear();
        sc.busy = false;
        throw;
    }

    sc.seq.assign(prompt.begin(), prompt.end());
    sc.seq_vision = std::move(prompt_vision);
    ar->reused                      = reused;
    ar->prefill_pos                 = reused;
    ar->result.reused_prompt_tokens = static_cast<std::uint32_t>(reused);
    ++local_.requests;
    local_.reused_prompt_tokens += static_cast<std::uint64_t>(reused);

    const std::int32_t snap_slots = static_cast<std::int32_t>(sc.linear->slots());
    ar->min_snap_pos =
        snap_slots > 0 ? std::max<std::int32_t>(0, n - snap_slots * engine::kSnapshotInterval) : n;
    ar->capture_prompt_disk =
        sessions_->disk_cache_enabled() && rq.prompt.allow_prefix_reuse &&
        rq.options.execution.allow_prefix_reuse && (n - 1) >= 256 && reused < (n - 1) &&
        !sessions_->has_disk_prefix(prompt, n - 1, sc.seq_vision);
    ar->lookup_enabled = options.speculative.backend == SpeculativeBackend::Auto ||
                         options.speculative.backend == SpeculativeBackend::Lookup;
    ar->result.speculative.accepted_per_position.assign(kMaxPositionStats, 0);

    if (rq.streaming()) {
        Event start;
        start.kind  = Event::Kind::Start;
        start.start = GenerationStart{rq.summary, static_cast<std::uint32_t>(reused)};
        rq.push(std::move(start));
    }
    ar->push_progress(reused);
    return ar;
}

bool Engine::Impl::step_prefill(ActiveRequest& ar, bool other_active) {
    auto& sc                                = slot_ctx_[static_cast<std::size_t>(ar.slot)];
    RequestState& rq                        = *ar.rq;
    const std::vector<std::int32_t>& prompt = rq.prompt.token_ids;
    active_engine_slot_                     = ar.slot;
    active_linear_                          = sc.linear.get();
    rt_->bind_slot(ar.slot);
    runner_->bind_slot(ar.slot);

    const auto finish_cancelled = [&](std::int32_t cancel_pos) {
        if (cancel_pos > 0) {
            sc.seq.resize(std::size_t(cancel_pos) + 1);
        } else {
            sc.seq.clear();
        }
        sc.seq_vision.erase(
            std::remove_if(sc.seq_vision.begin(), sc.seq_vision.end(),
                           [&](const engine::VisionSpan& s) { return s.offset > cancel_pos; }),
            sc.seq_vision.end());
        sc.linear->drop_above(cancel_pos);
        ar.result.finish_reason = FinishReason::Cancelled;
        ar.result.timings.total_seconds =
            rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
        sc.busy = false;
        publish_stats();
        rq.finish(std::move(ar.result));
    };

    if (rq.cancelled.load()) {
        finish_cancelled(ar.prefill_pos);
        return true;
    }

    // Without competing work the rest of the prompt runs as one pipelined prefill, exactly as in
    // process(): no per-chunk stream sync, and the chunk hook hands the engine back to the
    // scheduler (PrefillYield) only once a new request is waiting. While other requests are
    // active a turn prefills at most min(chunk, 1024) tokens and drains the stream before the
    // next slot runs.
    const bool solo   = !other_active;
    const auto t_turn = Clock::now();
    model::PrefillHooks hooks;
    hooks.min_snapshot_position = ar.min_snap_pos;
    // The drafter SWA skip follows the end of the whole prompt (n - 1 for the disk capture's
    // first call), however many turns the prefill is split over.
    hooks.sequence_end = ar.capture_prompt_disk ? ar.n - 1 : ar.n;
    hooks.after_chunk  = [&](std::int32_t position) {
        if (position < ar.n && position >= ar.min_snap_pos &&
            position % engine::kSnapshotInterval == 0) {
            sc.linear->take_staged_async(*rt_);
        }
        ar.push_progress(position);
        if (rq.cancelled.load() && position < ar.n) throw PrefillCancelled{position};
        if (solo && position < ar.n && request_waiting()) throw PrefillYield{position};
    };

    const model::VisionPrefillInput* vis_ptr = ar.has_vis_prefill ? &ar.vis_prefill : nullptr;
    const std::int32_t turn_budget =
        std::min<std::int32_t>(static_cast<std::int32_t>(options.prefill_chunk), 1024);
    const std::int32_t next_end =
        solo ? ar.n : std::min<std::int32_t>(ar.n, ar.prefill_pos + turn_budget);
    const std::int32_t prev_pos = ar.prefill_pos;
    const auto end_partial_turn = [&](std::int32_t position) {
        // Drain the stream and any staged snapshot before another slot runs, so it cannot
        // overwrite the shared host staging buffers or absorb this turn's GPU time.
        sync_stream(rt_->stream());
        sc.linear->sync_async();
        ar.prefill_pos  = position;
        const double dt = seconds_between(t_turn, Clock::now());
        ar.result.timings.prefill_seconds += dt;
        local_.prefill_seconds += dt;
        local_.computed_prefill_tokens += std::uint64_t(position - prev_pos);
    };

    try {
        if (next_end < ar.n) {
            const auto span = std::span<const std::int32_t>(prompt).subspan(
                std::size_t(ar.prefill_pos), std::size_t(next_end - ar.prefill_pos));
            rt_->prefill(span, &hooks, prompt[std::size_t(next_end)], vis_ptr);
            end_partial_turn(next_end);
            return false;
        }

        // Final prefill chunk + first_token() MUST run atomically (ws.X holds the last row); the
        // hooks never yield at the prompt end.
        // An earlier turn may have stopped exactly at n - 1 (its last chunk already saw
        // prompt[n - 1] as the next token), so the capture only needs the position, not a prefill.
        if (ar.capture_prompt_disk) {
            if (ar.prefill_pos < ar.n - 1) {
                const auto prefix_span = std::span<const std::int32_t>(prompt).subspan(
                    std::size_t(ar.prefill_pos), std::size_t((ar.n - 1) - ar.prefill_pos));
                rt_->prefill(prefix_span, &hooks, prompt[std::size_t(ar.n - 1)], vis_ptr);
            }
            const std::size_t snap_sz = rt_->full_snapshot_bytes(ar.n - 1);
            if (snap_sz > 0) {
                ar.prompt_disk_payload.resize(snap_sz);
                rt_->snapshot_full_to(ar.prompt_disk_payload.data(), ar.n - 1);
                ar.prompt_disk_pos   = ar.n - 1;
                ar.prompt_disk_delta = rt_->rope_delta();
                ar.prompt_disk_hist  = rt_->ngram_history();
            }
            rt_->prefill(std::span<const std::int32_t>(prompt).subspan(std::size_t(ar.n - 1), 1),
                         &hooks, std::nullopt, vis_ptr);
        } else {
            const auto tail_span = std::span<const std::int32_t>(prompt).subspan(
                std::size_t(ar.prefill_pos), std::size_t(ar.n - ar.prefill_pos));
            rt_->prefill(tail_span, &hooks, std::nullopt, vis_ptr);
        }
    } catch (const PrefillYield& yielded) {
        end_partial_turn(yielded.position);
        return false;
    } catch (const PrefillCancelled& cancelled) {
        // Earlier chunks of this turn may still be running: drain them before the next slot runs.
        sync_stream(rt_->stream());
        const double dt = seconds_between(t_turn, Clock::now());
        ar.result.timings.prefill_seconds += dt;
        local_.prefill_seconds += dt;
        local_.computed_prefill_tokens += std::uint64_t(cancelled.position - prev_pos);
        finish_cancelled(cancelled.position);
        return true;
    }

    ar.prefill_pos = ar.n;
    local_.computed_prefill_tokens += std::uint64_t(ar.n - prev_pos);
    if (rt_->options().mtp) {
        sc.linear->take(*rt_);
    } else {
        sc.linear->take_async(*rt_);
    }

    const model::StepResult step = runner_->first_token(ar.n);
    ar.t_first                   = Clock::now();
    const double dt              = seconds_between(t_turn, ar.t_first);
    ar.result.timings.prefill_seconds += dt;
    local_.prefill_seconds += dt;
    ar.result.timings.prompt_wall_seconds = seconds_between(ar.t_begin, ar.t_first);
    ar.result.timings.first_token_seconds =
        rq.preparation.seconds + seconds_between(rq.submitted, ar.t_first);

    ar.anchor = step.licensed[0];
    sc.seq.push_back(ar.anchor);
    std::copy(std::begin(step.mtp_drafts), std::end(step.mtp_drafts), ar.mtp_drafts.begin());
    std::copy(std::begin(step.mtp_conf), std::end(step.mtp_conf), ar.mtp_conf.begin());
    std::copy(std::begin(step.mtp_conf_expected), std::end(step.mtp_conf_expected),
              ar.mtp_conf_expected.begin());
    ar.mtp_available = step.mtp_count;
    ar.decision      = ar.feed(std::span<const TokenId>(&ar.anchor, 1));
    sc.linear->sync_async();

    ar.t_decode = Clock::now();
    ar.phase    = ActiveRequest::Phase::Decode;
    if (ar.decision.finished()) {
        finish_active(ar);
        return true;
    }
    return false;
}

bool Engine::Impl::step_decode(ActiveRequest& ar) {
    auto& sc           = slot_ctx_[static_cast<std::size_t>(ar.slot)];
    // One controller for every slot, as in process(): its latency model and acceptance rates
    // carry over between requests, and a time-sliced step runs alone on the GPU.
    auto& ctrl         = *controller_;
    RequestState& rq   = *ar.rq;
    active_engine_slot_ = ar.slot;
    active_linear_      = sc.linear.get();
    rt_->bind_slot(ar.slot);
    runner_->bind_slot(ar.slot);
    bind_lookup(ar.slot);

    if (ar.decision.continuation == text::ContinuationAction::ApplyTargetControl) {
        ar.record_timed(ctrl);
        const auto control_span = ar.session->pending_control_tokens();
        const std::vector<TokenId> control(control_span.begin(), control_span.end());
        std::vector<TokenId> forced{ar.anchor};
        forced.insert(forced.end(), control.begin(), control.end() - 1);
        for (const TokenId token : forced) {
            if (rt_->position() + 1 > ar.capacity) break;
            const model::StepResult r = runner_->step(token, {});
            ++local_.decode_steps;
            local_.decode_seconds += r.seconds;
            ctrl.record_step(1, r.seconds, 0.0);
        }
        sc.seq.insert(sc.seq.end(), control.begin(), control.end());
        const auto remaining = static_cast<std::uint32_t>(ar.effective - ar.generated.size());
        ar.decision          = ar.session->preview_control(control, remaining);
        ar.publish(ar.session->commit_preview());
        ar.generated.insert(ar.generated.end(), control.begin(), control.end());
        ar.push_timing();
        ar.anchor        = control.back();
        ar.mtp_available = 0;
        if (ar.decision.finished()) {
            finish_active(ar);
            return true;
        }
        return false;
    }

    if (rq.cancelled.load()) {
        ar.decision = ar.session->preview_terminal(FinishReason::Cancelled);
        ar.publish(ar.session->commit_preview());
        finish_active(ar);
        return true;
    }

    const std::int32_t pos = rt_->position();
    const auto remaining   = static_cast<std::uint32_t>(ar.effective - ar.generated.size());
    const std::uint32_t model_remaining = ar.session->model_token_budget_remaining(remaining);
    if (model_remaining == 0 || pos + 1 > ar.capacity) {
        ar.decision = ar.session->preview_terminal(FinishReason::ContextCapacity);
        ar.publish(ar.session->commit_preview());
        finish_active(ar);
        return true;
    }

    const int kmax = std::max(
        0, std::min({kMaxLookupDrafts, static_cast<int>(model_remaining) - 1,
                     ar.capacity - pos - 1}));

    std::array<TokenId, kMaxLookupDrafts> look{};
    int look_n   = 0;
    float look_p = 0.0F;
    if (ar.lookup_enabled && kmax > 0) {
        look_n = static_cast<int>(
            lookup_.propose(sc.seq, std::span<TokenId>(look.data(), std::size_t(kmax))));
        if (look_n > 0) look_p = std::exp(lookup_.log_probability());
    }
    const engine::SpecDecision choice = ctrl.decide(
        std::min(ar.mtp_available, kmax), look_n, look_p, 0,
        std::span<const float>(ar.mtp_conf.data(), std::size_t(ar.mtp_available)),
        std::span<const float>(ar.mtp_conf_expected.data(), std::size_t(ar.mtp_available)));
    ar.record_timed(ctrl);
    std::span<const std::int32_t> drafts;
    if (choice.source == engine::SpecSource::Mtp) {
        drafts = std::span<const std::int32_t>(ar.mtp_drafts.data(), std::size_t(choice.k));
    } else if (choice.source == engine::SpecSource::Lookup) {
        drafts = std::span<const std::int32_t>(look.data(), std::size_t(choice.k));
    }

    const model::StepResult r =
        runner_->step(ar.anchor, drafts, choice.source == engine::SpecSource::Mtp);
    const int width = 1 + choice.k;
    ++local_.decode_steps;
    local_.committed_decode_tokens += static_cast<std::uint64_t>(r.count);
    local_.decode_seconds += r.seconds;
    ar.timed = {width, r.seconds};
    if (look_n > 0) lookup_.observe(r.tokens());
    ++ar.result.speculative.rounds;
    switch (choice.source) {
    case engine::SpecSource::Mtp:
        ctrl.record_mtp_outcome(choice.k, r.accepted);
        ++ar.result.speculative.mtp_rounds;
        ar.result.speculative.mtp_drafted += std::uint64_t(choice.k);
        ar.result.speculative.mtp_accepted += std::uint64_t(r.accepted);
        ++local_.mtp_rounds;
        local_.mtp_drafted_tokens += std::uint64_t(choice.k);
        local_.mtp_accepted_tokens += std::uint64_t(r.accepted);
        break;
    case engine::SpecSource::Lookup:
        ctrl.record_lookup_outcome(0, choice.k, r.accepted);
        ++ar.result.speculative.lookup_rounds;
        ar.result.speculative.lookup_drafted += std::uint64_t(choice.k);
        ar.result.speculative.lookup_accepted += std::uint64_t(r.accepted);
        ++local_.lookup_rounds;
        local_.lookup_drafted_tokens += std::uint64_t(choice.k);
        local_.lookup_accepted_tokens += std::uint64_t(r.accepted);
        break;
    case engine::SpecSource::None:
        ctrl.record_plain_round();
        ++ar.result.speculative.plain_steps;
        break;
    }
    ar.result.speculative.drafted_tokens += std::uint64_t(choice.k);
    ar.result.speculative.accepted_tokens += std::uint64_t(r.accepted);
    for (int i = 0; i < std::min(r.accepted, kMaxPositionStats); ++i) {
        ++ar.result.speculative.accepted_per_position[std::size_t(i)];
    }

    const auto licensed = r.tokens();
    sc.seq.insert(sc.seq.end(), licensed.begin(), licensed.end());
    ar.anchor = licensed.back();
    std::copy(std::begin(r.mtp_drafts), std::end(r.mtp_drafts), ar.mtp_drafts.begin());
    std::copy(std::begin(r.mtp_conf), std::end(r.mtp_conf), ar.mtp_conf.begin());
    std::copy(std::begin(r.mtp_conf_expected), std::end(r.mtp_conf_expected),
              ar.mtp_conf_expected.begin());
    ar.mtp_available = r.mtp_count;
    ar.decision      = ar.feed(licensed);
    if (local_.decode_steps % 32 == 0) publish_stats();

    if (ar.decision.finished()) {
        finish_active(ar);
        return true;
    }
    return false;
}

void Engine::Impl::finish_active(ActiveRequest& ar) {
    auto& sc         = slot_ctx_[static_cast<std::size_t>(ar.slot)];
    RequestState& rq = *ar.rq;
    ar.record_timed(*controller_);
    const auto t_end                          = Clock::now();
    ar.result.timings.decode_seconds          = seconds_between(ar.t_decode, t_end);
    ar.result.timings.generation_wall_seconds = seconds_between(ar.t_first, t_end);
    sc.linear->take(*rt_);
    if (ar.lookup_enabled && !ar.generated.empty()) {
        lookup_.record_output(ar.generated);
    }

    ar.result.generated_token_ids = std::move(ar.generated);
    ar.result.finish_reason       = ar.decision.finish_reason;
    ar.result.matched_stop_string = ar.session->matched_stop_string();
    ar.result.tool_calls          = ar.session->take_tool_calls();
    ar.result.tool_call_parse     = ar.session->tool_call_parse_diagnostics();
    ar.result.reasoning_tokens    = ar.session->reasoning_tokens();
    ar.result.thinking            = ar.session->thinking_stats();
    ar.result.timings.total_seconds =
        rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
    publish_stats();
    rq.finish(std::move(ar.result));

    if (sessions_->disk_cache_enabled() && rq.prompt.allow_prefix_reuse &&
        rq.options.execution.allow_prefix_reuse) {
        if (!ar.prompt_disk_payload.empty()) {
            sessions_->save_disk_raw(ar.prompt_disk_pos, ar.prompt_disk_hist, rq.prompt.token_ids,
                                     ar.prompt_disk_payload, ar.prompt_disk_delta, sc.seq_vision);
        }
        if (!rq.cancelled.load() && rt_->position() >= ar.n + 256) {
            sessions_->save_disk_branch(*rt_, sc.seq, sc.seq_vision);
        }
    }
    sc.busy = false;
}

void Engine::Impl::run_concurrent() {
    const std::size_t max_act = static_cast<std::size_t>(std::min<std::uint32_t>(
        std::max<std::uint32_t>(1, options.max_active),
        static_cast<std::uint32_t>(rt_->slot_count())));
    std::vector<std::unique_ptr<ActiveRequest>> active_list;
    active_list.reserve(max_act);
    bool prewarm_paused = false;

    const auto sync_shared_active = [&] {
        std::lock_guard lock(mu);
        active = !active_list.empty();
        active_requests.clear();
        active_requests.reserve(active_list.size());
        for (const auto& ar : active_list) {
            if (stopping) ar->rq->cancelled.store(true);
            active_requests.push_back(ar->rq);
        }
        current = active_list.empty() ? nullptr : active_list.front()->rq;
    };

    const auto admit_waiting = [&] {
        for (;;) {
            std::shared_ptr<RequestState> next_rq;
            {
                std::unique_lock lock(mu);
                if (active_list.empty()) {
                    if (prewarm_paused) {
                        lock.unlock();
                        rt_->ple_store().resume_prewarm();
                        prewarm_paused = false;
                        lock.lock();
                    }
                    cv.wait(lock, [this] { return stopping || !queue.empty(); });
                    if (stopping) return false;
                }
                if (stopping || active_list.size() >= max_act || queue.empty()) break;
                next_rq = std::move(queue.front());
                queue.pop_front();
            }
            if (!prewarm_paused) {
                rt_->ple_store().pause_prewarm();
                prewarm_paused = true;
            }
            try {
                if (auto ar = admit_request(next_rq)) {
                    active_list.push_back(std::move(ar));
                    sync_shared_active();
                }
            } catch (...) {
                next_rq->fail(std::current_exception());
                publish_stats();
            }
        }
        return true;
    };

    std::size_t cursor = 0;
    for (;;) {
        if (!admit_waiting()) break;
        if (active_list.empty()) continue;

        if (cursor >= active_list.size()) cursor = 0;
        auto& ar               = *active_list[cursor];
        const bool other_act   = active_list.size() > 1;
        bool retired           = false;
        try {
            if (ar.phase == ActiveRequest::Phase::Prefill) {
                retired = step_prefill(ar, other_act);
            } else {
                retired = step_decode(ar);
            }
        } catch (...) {
            // A failed turn may leave work queued on the stream (and a staged snapshot in flight)
            // that still reads this slot's buffers: drain both before the slot is reused.
            cudaStreamSynchronize(rt_->stream());
            auto& sc = slot_ctx_[static_cast<std::size_t>(ar.slot)];
            sc.seq.clear();
            sc.seq_vision.clear();
            try {
                sc.linear->clear();
            } catch (const std::exception& error) {
                spdlog::error("slot {}: dropping snapshots after a failed request: {}", ar.slot,
                              error.what());
            }
            sc.busy = false;
            ar.rq->fail(std::current_exception());
            publish_stats();
            retired = true;
        }

        if (retired) {
            active_list.erase(active_list.begin() + static_cast<std::ptrdiff_t>(cursor));
            sync_shared_active();
            if (active_list.empty()) {
                cursor = 0;
                if (prewarm_paused) {
                    rt_->ple_store().resume_prewarm();
                    prewarm_paused = false;
                }
            } else if (cursor >= active_list.size()) {
                cursor = 0;
            }
        } else {
            cursor = (cursor + 1) % active_list.size();
        }
    }

    if (prewarm_paused) {
        rt_->ple_store().resume_prewarm();
    }
    sync_shared_active();
}

// ---------------------------------------------------------------------------------------------
// GenerationHandle

class GenerationHandle::Impl {
public:
    Impl(std::shared_ptr<const void> engine_impl, std::shared_ptr<RequestState> request_state)
        : engine(std::move(engine_impl)), state(std::move(request_state)) {}

    ~Impl() {
        if (!consumed) state->cancelled.store(true);
    }

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    std::shared_ptr<const void> engine;
    std::shared_ptr<RequestState> state;
    bool consumed = false;
};

GenerationHandle::GenerationHandle() noexcept = default;
GenerationHandle::~GenerationHandle()         = default;
GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr && !impl_->consumed; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty{};
    return impl_ ? impl_->state->sampling : empty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (!impl_ || impl_->consumed) throw std::logic_error("generation handle is empty or consumed");
    RequestState& st = *impl_->state;
    if (st.streaming() != (sink != nullptr)) {
        throw std::invalid_argument("GenerationHandle wait sink does not match its consumer mode");
    }
    impl_->consumed = true;
    try {
        std::unique_lock lock(st.mu);
        for (;;) {
            while (!st.events.empty()) {
                Event event = std::move(st.events.front());
                st.events.pop_front();
                lock.unlock();
                switch (event.kind) {
                case Event::Kind::Start:
                    sink->start(event.start);
                    break;
                case Event::Kind::Progress:
                    sink->progress(event.progress);
                    break;
                case Event::Kind::Timing:
                    sink->timing(event.timing);
                    break;
                case Event::Kind::Delta:
                    sink->publish(std::move(event.delta));
                    break;
                }
                lock.lock();
            }
            if (st.done) break;
            st.cv.wait_for(lock, std::chrono::milliseconds(20));
            if (!st.done && st.events.empty()) {
                lock.unlock();
                if (cancellation.requested()) st.cancelled.store(true);
                lock.lock();
            }
        }
        if (st.error) std::rethrow_exception(st.error);
        return std::move(st.result);
    } catch (...) {
        st.cancelled.store(true);
        throw;
    }
}

// ---------------------------------------------------------------------------------------------
// Engine

Engine::Engine(EngineOptions options) : impl_(std::make_shared<Impl>(std::move(options))) {}
Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare(std::move(input), control);
    impl->summary = PromptSummary{impl->text.starts_in_reasoning,
                                  static_cast<std::uint32_t>(impl->text.token_ids.size())};
    return PreparedPrompt(std::move(impl));
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_reuse) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare_tokens(std::move(token_ids), allow_prefix_reuse);
    impl->summary = PromptSummary{false, static_cast<std::uint32_t>(impl->text.token_ids.size())};
    return PreparedPrompt(std::move(impl));
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    return impl_->frontend.tokenize_text(text);
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    return impl_->frontend.count_tokens(std::move(input), control);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    return impl_->frontend.sampling_defaults();
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (!prompt) throw std::invalid_argument("prepared prompt is empty");
    auto state         = std::make_shared<RequestState>();
    state->submitted   = Clock::now();
    state->prompt      = std::move(prompt.impl_->text);
    state->summary     = prompt.impl_->summary;
    state->preparation = state->prompt.stats;
    state->mode        = consumer_mode;
    state->observation = observation;
    state->deadline =
        pending_deadline != std::chrono::steady_clock::time_point{}
            ? pending_deadline
            : state->submitted + std::chrono::milliseconds(impl_->options.pending_timeout_ms);
    std::uint64_t seed = 0;
    if (impl_->options.seed) {
        seed = *impl_->options.seed;
    } else {
        std::lock_guard lock(impl_->mu);
        seed = impl_->seed_rng();
    }
    state->sampling = impl_->frontend.resolve_sampling(options.execution.sampling,
                                                       state->summary.starts_in_reasoning, seed);
    state->options  = std::move(options);
    prompt.impl_.reset();

    if (state->options.execution.requested_output_tokens == 0) {
        GenerationResult result;
        result.prompt                     = state->summary;
        result.finish_reason              = FinishReason::OutputLimit;
        result.thinking.configured_budget = state->options.execution.thinking.budget;
        result.timings.prepare_seconds    = state->preparation.seconds;
        result.timings.total_seconds      = state->preparation.seconds;
        if (state->streaming()) {
            Event start;
            start.kind  = Event::Kind::Start;
            start.start = GenerationStart{state->summary, 0};
            state->push(std::move(start));
        }
        state->finish(std::move(result));
    } else {
        impl_->enqueue(state);
    }
    return GenerationHandle(std::make_unique<GenerationHandle::Impl>(impl_, std::move(state)));
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    GenerationHandle handle =
        submit(std::move(prompt), std::move(options),
               sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate);
    return handle.wait(sink, cancellation);
}

const EngineOptions& Engine::options() const { return impl_->options; }

LoadSummary Engine::load_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->load;
}

MemorySummary Engine::memory_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->memory;
}

RuntimeStats Engine::runtime_stats() const {
    std::lock_guard lock(impl_->mu);
    RuntimeStats stats     = impl_->stats;
    stats.waiting_requests = static_cast<std::uint32_t>(impl_->queue.size());
    stats.active_request   = impl_->active;
    return stats;
}

bool Engine::is_available() const {
    std::lock_guard lock(impl_->mu);
    return impl_->available;
}

void Engine::reset_memory_peaks() noexcept {}

}  // namespace qwengine
