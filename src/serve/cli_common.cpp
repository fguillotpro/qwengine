// Number parsing adapted from cinference:src/serve/serve_options.cpp @ 383e5db. See NOTICE.
#include "serve/cli_common.h"

#include <cerrno>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace qwengine::serve {

LogLevel parse_log_level(std::string_view value) {
    if (value == "trace") return LogLevel::Trace;
    if (value == "debug") return LogLevel::Debug;
    if (value == "info") return LogLevel::Info;
    if (value == "warning" || value == "warn") return LogLevel::Warning;
    if (value == "error") return LogLevel::Error;
    if (value == "critical") return LogLevel::Critical;
    if (value == "off") return LogLevel::Off;
    throw std::invalid_argument("invalid log level: " + std::string(value));
}

int parse_nonnegative_int(const char* text, const char* label) {
    char* end        = nullptr;
    errno            = 0;
    const long value = std::strtol(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

float parse_float_in(const char* text, const char* label, float lo, float hi) {
    char* end           = nullptr;
    const double value  = std::strtod(text, &end);
    const float rounded = static_cast<float>(value);  // bounds compare in float (0.05 == 0.05F)
    if (end == text || *end != '\0' || !(rounded >= lo) || !(rounded <= hi)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return rounded;
}

std::uint64_t parse_u64(const char* text, const char* label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

KvCacheStorage parse_kv_storage(std::string_view value) {
    if (value == "k8v8") return KvCacheStorage::K8V8;
    if (value == "k8v4") return KvCacheStorage::K8V4;
    if (value == "k4v4") return KvCacheStorage::K4V4;
    if (value == "bf16") return KvCacheStorage::BF16;
    throw std::invalid_argument("invalid --kv (expected k8v8|k8v4|k4v4|bf16): " + std::string(value));
}

SpeculativeBackend parse_spec_backend(std::string_view value) {
    if (value == "auto") return SpeculativeBackend::Auto;
    if (value == "mtp") return SpeculativeBackend::Mtp;
    if (value == "dflash") return SpeculativeBackend::DFlash;
    if (value == "lookup") return SpeculativeBackend::Lookup;
    if (value == "none") return SpeculativeBackend::None;
    throw std::invalid_argument("invalid --spec (expected auto|mtp|dflash|lookup|none): " +
                                std::string(value));
}

bool parse_dense_bf16(std::string_view value) {
    if (value == "fp8") return false;
    if (value == "bf16") return true;
    throw std::invalid_argument("invalid --dense (expected fp8|bf16): " + std::string(value));
}

namespace {

std::uint32_t parse_u32(const char* text, const char* label) {
    return static_cast<std::uint32_t>(parse_nonnegative_int(text, label));
}

} // namespace

bool parse_engine_flag(std::string_view arg, const RequireValue& value, EngineOptions& options) {
    if (arg == "--model-dir" || arg == "--pack") {
        options.model_dir = value(arg == "--pack" ? "--pack" : "--model-dir");
    } else if (arg == "--dflash-dir") {
        options.dflash_dir = value("--dflash-dir");
    } else if (arg == "--dflash-draft-head") {
        options.dflash_use_draft_head = true;
    } else if (arg == "--dflash-full-head") {
        options.dflash_use_draft_head = false;
    } else if (arg == "--loop" || arg == "--loop-dir") {
        options.loop_dir = value(arg == "--loop" ? "--loop" : "--loop-dir");
    } else if (arg == "--loop-depth") {
        const int depth = parse_nonnegative_int(value("--loop-depth"), "loop-depth");
        if (depth < 1 || depth > 8) throw std::invalid_argument("--loop-depth must be in [1,8]");
        options.loop_depth = depth;
    } else if (arg == "--loop-cd-omega" || arg == "--loopcd-omega") {
        options.loop_cd_omega = parse_float_in(
            value(arg == "--loop-cd-omega" ? "--loop-cd-omega" : "--loopcd-omega"),
            "loop-cd-omega", 0.0F, 2.0F);
    } else if (arg == "--loop-cd-ref" || arg == "--loopcd-ref") {
        const std::string_view ref = value(arg == "--loop-cd-ref" ? "--loop-cd-ref" : "--loopcd-ref");
        if (ref == "first") options.loop_cd_ref_first = true;
        else if (ref == "prev") options.loop_cd_ref_first = false;
        else throw std::invalid_argument("invalid --loop-cd-ref (expected first|prev): " +
                                         std::string(ref));
    } else if (arg == "--ctx") {
        const char* raw = value("--ctx");
        if (std::string_view(raw) == "auto") {
            options.max_context = 0;
        } else {
            options.max_context = parse_u32(raw, "ctx");
            if (options.max_context == 0) {
                throw std::invalid_argument("--ctx must be positive or 'auto'");
            }
        }
    } else if (arg == "--prefill-chunk") {
        options.prefill_chunk = parse_u32(value("--prefill-chunk"), "prefill-chunk");
    } else if (arg == "--spec") {
        options.speculative.backend = parse_spec_backend(value("--spec"));
    } else if (arg == "--spec-relaxed") {
        const std::string raw(value("--spec-relaxed"));
        const std::size_t slash = raw.find('/');
        if (slash == std::string::npos) {
            options.speculative.relaxed_tau =
                parse_float_in(raw.c_str(), "spec-relaxed", 0.0F, 5.0F);
        } else {
            const std::string tau_s = raw.substr(0, slash);
            const std::string ent_s = raw.substr(slash + 1);
            options.speculative.relaxed_tau =
                parse_float_in(tau_s.c_str(), "spec-relaxed tau", 0.0F, 5.0F);
            options.speculative.relaxed_entropy =
                parse_float_in(ent_s.c_str(), "spec-relaxed entropy", 0.0F, 10.0F);
        }
    } else if (arg == "--kv") {
        options.kv_cache = parse_kv_storage(value("--kv"));
    } else if (arg == "--idx-keys") {
        const std::string_view keys = value("--idx-keys");
        if (keys == "bf16") {
            options.idx_keys = IdxKeyStorage::BF16;
        } else if (keys == "fp8") {
            options.idx_keys = IdxKeyStorage::FP8;
        } else if (keys == "fp4") {
            options.idx_keys = IdxKeyStorage::FP4;
        } else {
            throw std::invalid_argument("invalid --idx-keys (expected bf16|fp8|fp4): " +
                                        std::string(keys));
        }
    } else if (arg == "--dense") {
        options.dense_bf16 = parse_dense_bf16(value("--dense"));
    } else if (arg == "--no-cuda-graph") {
        options.use_cuda_graph = false;
    } else if (arg == "--no-vision") {
        options.enable_vision = false;
    } else if (arg == "--read-threads") {
        options.read_threads = parse_nonnegative_int(value("--read-threads"), "read-threads");
    } else if (arg == "--snapshots") {
        options.snapshots = parse_u32(value("--snapshots"), "snapshots");
    } else if (arg == "--branches") {
        const std::uint32_t branches = parse_u32(value("--branches"), "branches");
        if (branches > 256) {
            throw std::invalid_argument("--branches must be in [0,256]");
        }
        options.max_branches = branches;
    } else if (arg == "--slots") {
        const std::uint32_t slots = parse_u32(value("--slots"), "slots");
        if (slots < 1 || slots > 16) {
            throw std::invalid_argument("--slots must be in [1,16]");
        }
        options.sequence_slots = slots;
    } else if (arg == "--max-active") {
        const std::uint32_t ma = parse_u32(value("--max-active"), "max-active");
        if (ma < 1 || ma > 16) {
            throw std::invalid_argument("--max-active must be in [1,16]");
        }
        options.max_active = ma;
    } else if (arg == "--max-batch") {
        const std::uint32_t mb = parse_u32(value("--max-batch"), "max-batch");
        if (mb < 1 || mb > 8) {
            throw std::invalid_argument("--max-batch must be in [1,8]");
        }
        options.max_batch = mb;
    } else if (arg == "--prefill-share") {
        options.prefill_share = parse_float_in(value("--prefill-share"), "prefill-share", 0.05F, 1.0F);
    } else if (arg == "--prefill-burst-ms") {
        options.prefill_burst_ms = parse_u32(value("--prefill-burst-ms"), "prefill-burst-ms");
    } else if (arg == "--kv-cache-dir") {
        options.kv_cache_dir = value("--kv-cache-dir");
    } else if (arg == "--kv-cache-max-gb") {
        const std::uint64_t gb = parse_u64(value("--kv-cache-max-gb"), "kv-cache-max-gb");
        if (gb == 0 || gb > 1024) {
            throw std::invalid_argument("--kv-cache-max-gb must be in [1,1024]");
        }
        options.kv_cache_max_bytes = gb << 30;
    } else if (arg == "--device") {
        options.device = parse_nonnegative_int(value("--device"), "device");
    } else if (arg == "--chat-template") {
        options.chat_template_path = value("--chat-template");
    } else {
        return false;
    }
    return true;
}

bool parse_sampling_flag(std::string_view arg, const RequireValue& value,
                         SamplingOverrides& overrides) {
    if (arg == "--temperature") {
        overrides.temperature = parse_float_in(value("--temperature"), "temperature", 0.0F, 2.0F);
    } else if (arg == "--top-p") {
        overrides.top_p = parse_float_in(value("--top-p"), "top-p", 0.0F, 1.0F);
    } else if (arg == "--top-k") {
        const int top_k = parse_nonnegative_int(value("--top-k"), "top-k");
        if (top_k > 20) throw std::invalid_argument("top-k must be in [0,20]");
        overrides.top_k = top_k;
    } else if (arg == "--min-p") {
        overrides.min_p = parse_float_in(value("--min-p"), "min-p", 0.0F, 1.0F);
    } else if (arg == "--presence-penalty") {
        overrides.presence_penalty =
            parse_float_in(value("--presence-penalty"), "presence-penalty", -2.0F, 2.0F);
    } else if (arg == "--frequency-penalty") {
        overrides.frequency_penalty =
            parse_float_in(value("--frequency-penalty"), "frequency-penalty", -2.0F, 2.0F);
    } else if (arg == "--seed") {
        overrides.seed = parse_u64(value("--seed"), "seed");
    } else {
        return false;
    }
    return true;
}

void validate_engine_options(const EngineOptions& options) {
    if (options.model_dir.empty()) throw std::invalid_argument("--model-dir is required");
    if (options.prefill_chunk == 0 || options.prefill_chunk % 8 != 0) {
        throw std::invalid_argument("--prefill-chunk must be a positive multiple of 8");
    }
    if (options.read_threads < 1 || options.read_threads > 64) {
        throw std::invalid_argument("--read-threads must be in [1,64]");
    }
    if (options.snapshots == 0) throw std::invalid_argument("--snapshots must be positive");
    if (options.max_branches.has_value() && *options.max_branches > 256) {
        throw std::invalid_argument("--branches must be in [0,256]");
    }
    if (options.sequence_slots < 1 || options.sequence_slots > 16) {
        throw std::invalid_argument("--slots must be in [1,16]");
    }
    if (options.max_active < 1 || options.max_active > 16) {
        throw std::invalid_argument("--max-active must be in [1,16]");
    }
    if (options.max_active > options.sequence_slots) {
        throw std::invalid_argument("--max-active cannot exceed --slots");
    }
    if (options.max_batch < 1 || options.max_batch > 8) {
        throw std::invalid_argument("--max-batch must be in [1,8]");
    }
    if (options.max_batch > options.max_active) {
        throw std::invalid_argument(
            "--max-batch cannot exceed --max-active (batched steps run the active requests)");
    }
}

std::string engine_flags_usage() {
    return "  --model-dir PATH          Qwen4-35B-A3B-NVFP4 directory (required; alias --pack)\n"
           "  --dflash-dir PATH         DFlash2 draft checkpoint dir (auto-detected at <model-dir>/dflash2; 'none' to disable)\n"
           "  --dflash-full-head        use full 248K lm_head for DFlash2 unary top-16 (default: 32K + 512 supplement)\n"
           "  --loop PATH               recurrent-depth loop adapter dir (e.g. Looped-Qwen4-35B-A3B; alias --loop-dir)\n"
           "  --loop-depth N            core loop passes (1=off, 2, 3; default: adapter default)\n"
           "  --loop-cd-omega F         LoopCD-Hidden extrapolation weight [0,2] (default: adapter default)\n"
           "  --loop-cd-ref first|prev  LoopCD-Hidden reference pass (default: adapter default)\n"
           "  --ctx N|auto              max context tokens, or 'auto' from free VRAM (default 131072)\n"
           "  --prefill-chunk N         prefill chunk tokens, multiple of 8 (default 4096)\n"
           "  --spec auto|mtp|dflash|lookup|none  speculative decoding source (default auto)\n"
           "  --spec-relaxed TAU[/H]    opt-in FLy entropy-gated relaxed verify (0=lossless default; e.g. 0.5/1.2)\n"
           "  --kv k8v8|k8v4|k4v4|bf16  KV cache storage (default k8v8)\n"
           "  --idx-keys bf16|fp8|fp4   QSA indexer block keys (64/32/18 B per token per layer; default bf16)\n"
           "  --dense fp8|bf16          dense weights (bf16 = validation mode; default fp8)\n"
           "  --no-cuda-graph           eager decode steps\n"
           "  --no-vision               disable Qwen4-VL vision encoder (saves ~852 MiB VRAM)\n"
           "  --read-threads N          safetensors loader threads (default 8)\n"
           "  --snapshots N             session snapshot slots (default 6)\n"
           "  --branches N              max parked RAM branch snapshots [0,256] (default 16; 0=off)\n"
           "  --slots N                 VRAM-resident sequence slots [1,16] (default 1); each\n"
           "                            slot's KV grows on demand up to --ctx; --ctx auto budgets\n"
           "                            one slot at full context and VRAM admission the rest\n"
           "  --max-active N            max interleaved active requests [1,slots] (default 1)\n"
           "  --max-batch N             decode up to N active requests in one batched step\n"
           "                            [1,min(8,max-active)] (default 1 = one request per step)\n"
           "  --prefill-share F         with --max-active > 1: once a prompt has prefilled for\n"
           "                            --prefill-burst-ms, its prefill takes at most this share of\n"
           "                            the GPU while other requests decode [0.05,1] (default 1 =\n"
           "                            prefill turns never wait; 0.5 = about half speed for them)\n"
           "  --prefill-burst-ms N      prefill time per prompt before --prefill-share applies\n"
           "                            (default 500)\n"
           "  --kv-cache-dir PATH       persist KV prefix snapshots on disk across restarts (off by default)\n"
           "  --kv-cache-max-gb N       max disk KV prefix cache size in GiB [1,1024] (default 8)\n"
           "  --device N                CUDA device (default 0)\n"
           "  --chat-template FILE      override <model-dir>/tokenizer-compat/chat_template.jinja\n";
}

std::string sampling_flags_usage() {
    return "  --temperature F [0,2]  --top-p F [0,1]  --top-k N [0,20]  --min-p F [0,1]\n"
           "  --presence-penalty F [-2,2]  --frequency-penalty F [-2,2]  --seed N\n";
}

} // namespace qwengine::serve
