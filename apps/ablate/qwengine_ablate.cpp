// Persistent JSON-line GPU worker for Heretic-style directional abliteration of Qwen4-35B-A3B.
// Loads the model once into VRAM and serves tokenize / capture_reads / set_ablation / generate /
// logprobs_topk / kld_against commands over stdin/stdout (all diagnostics go to stderr).

#include "ablate_kernels.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "kernels/head/head.h"
#include "model/runtime.h"
#include "model/step_graph.h"
#include "model/step_kernels.h"
#include "text/frontend.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using json  = nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr int32_t kThinkEndToken = 248069;

double elapsed_sec(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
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

template <typename T>
std::vector<T> read_bin(const std::string& path, std::size_t expected_elems = 0) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open binary file for read: " + path);
    const std::streamsize bytes = in.tellg();
    if (bytes < 0 || std::size_t(bytes) % sizeof(T) != 0) {
        throw std::runtime_error("invalid binary file size: " + path);
    }
    const std::size_t n = std::size_t(bytes) / sizeof(T);
    if (expected_elems > 0 && n != expected_elems) {
        throw std::runtime_error("unexpected element count in " + path + ": got " +
                                 std::to_string(n) + ", expected " +
                                 std::to_string(expected_elems));
    }
    std::vector<T> out(n);
    in.seekg(0);
    if (bytes > 0 && !in.read(reinterpret_cast<char*>(out.data()), bytes)) {
        throw std::runtime_error("failed reading binary file: " + path);
    }
    return out;
}

template <typename T>
void write_bin(const std::string& path, const std::vector<T>& data) {
    std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open binary file for write: " + path);
    if (!data.empty()) {
        out.write(reinterpret_cast<const char*>(data.data()),
                  std::streamsize(data.size() * sizeof(T)));
    }
    if (!out) throw std::runtime_error("failed writing binary file: " + path);
}

qwengine::ChatRole parse_role(std::string_view role) {
    if (role == "system") return qwengine::ChatRole::System;
    if (role == "developer") return qwengine::ChatRole::Developer;
    if (role == "user") return qwengine::ChatRole::User;
    if (role == "assistant") return qwengine::ChatRole::Assistant;
    if (role == "tool") return qwengine::ChatRole::Tool;
    throw std::invalid_argument("unknown role: " + std::string(role));
}

struct CliArgs {
    std::filesystem::path model_dir;
    std::filesystem::path dflash_dir;
    bool dflash_use_draft_head = true;
    std::filesystem::path loop_dir;
    int32_t loop_depth         = 0;
    std::optional<float> loop_cd_omega;
    std::optional<bool> loop_cd_ref_first;
    int32_t max_context        = 16384;
    int32_t prefill_chunk      = 2048;
    qwengine::kernels::QsaKvFormat kv = qwengine::kernels::QsaKvFormat::K8V8;
    bool dense_bf16 = false;
    bool mtp        = true;
    bool graphs     = true;
    int read_threads = 8;
};

CliArgs parse_args(int argc, char** argv) {
    CliArgs args;
    for (int i = 1; i < argc; ++i) {
        std::string_view a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + flag);
            return argv[++i];
        };
        if (a == "--model-dir") {
            args.model_dir = need("--model-dir");
        } else if (a == "--dflash-dir") {
            args.dflash_dir = need("--dflash-dir");
        } else if (a == "--no-dflash-draft-head") {
            args.dflash_use_draft_head = false;
        } else if (a == "--loop" || a == "--loop-dir") {
            args.loop_dir = need(a == "--loop" ? "--loop" : "--loop-dir");
        } else if (a == "--loop-depth") {
            args.loop_depth = std::stoi(need("--loop-depth"));
        } else if (a == "--loop-cd-omega" || a == "--loopcd-omega") {
            args.loop_cd_omega = std::stof(need("--loop-cd-omega"));
        } else if (a == "--loop-cd-ref" || a == "--loopcd-ref") {
            const std::string v = need("--loop-cd-ref");
            if (v == "first") args.loop_cd_ref_first = true;
            else if (v == "prev") args.loop_cd_ref_first = false;
            else throw std::invalid_argument("unknown --loop-cd-ref: " + v);
        } else if (a == "--ctx") {
            args.max_context = std::stoi(need("--ctx"));
        } else if (a == "--prefill-chunk") {
            args.prefill_chunk = std::stoi(need("--prefill-chunk"));
        } else if (a == "--kv") {
            const std::string v = need("--kv");
            if (v == "k8v8") args.kv = qwengine::kernels::QsaKvFormat::K8V8;
            else if (v == "k8v4") args.kv = qwengine::kernels::QsaKvFormat::K8V4;
            else if (v == "k4v4") args.kv = qwengine::kernels::QsaKvFormat::K4V4;
            else if (v == "bf16") args.kv = qwengine::kernels::QsaKvFormat::BF16;
            else throw std::invalid_argument("unknown --kv: " + v);
        } else if (a == "--dense-bf16") {
            args.dense_bf16 = true;
        } else if (a == "--no-mtp") {
            args.mtp = false;
        } else if (a == "--no-graphs") {
            args.graphs = false;
        } else if (a == "--read-threads") {
            args.read_threads = std::stoi(need("--read-threads"));
        } else {
            throw std::invalid_argument("unknown option: " + std::string(a));
        }
    }
    if (args.model_dir.empty()) throw std::invalid_argument("--model-dir is required");
    return args;
}

void cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": cublas error " + std::to_string(int(st)));
    }
}

class AblationWorker {
public:
    explicit AblationWorker(const CliArgs& args)
        : model_dir_(args.model_dir),
          frontend_(qwengine::text::Frontend::load(
              resolve_tokenizer_dir(args.model_dir),
              qwengine::text::FrontendOptions{{}, std::uint32_t(args.max_context)})),
          rt_([&] {
              qwengine::model::RuntimeOptions ropt;
              ropt.model_dir             = args.model_dir;
              ropt.dflash_dir            = args.dflash_dir;
              ropt.dflash_use_draft_head = args.dflash_use_draft_head;
              ropt.loop_dir              = args.loop_dir;
              ropt.loop_depth            = args.loop_depth;
              ropt.loop_cd_omega         = args.loop_cd_omega;
              ropt.loop_cd_ref_first     = args.loop_cd_ref_first;
              ropt.max_context           = args.max_context;
              ropt.prefill_chunk         = args.prefill_chunk;
              ropt.kv                    = args.kv;
              ropt.dense_bf16            = args.dense_bf16;
              ropt.mtp                   = args.mtp && args.dflash_dir.empty();
              ropt.logit_rows            = 16;
              ropt.read_threads          = args.read_threads;
              return ropt;
          }()),
          runner_(rt_, args.graphs, rt_.options().mtp, false, rt_.has_dflash()) {
        using namespace qwengine::dims;
        cublas_check(cublasCreate(&cublas_), "cublasCreate");
        cublas_check(cublasSetStream(cublas_, rt_.stream()), "cublasSetStream");
        // Allocate persistent rank-2 ablation buffers in VRAM.
        d_dir_attn_  = qwengine::DeviceBuffer(sizeof(float) * kLayers * kHidden);
        d_dir_mlp_   = qwengine::DeviceBuffer(sizeof(float) * kLayers * kHidden);
        d_w_attn_    = qwengine::DeviceBuffer(sizeof(float) * kLayers);
        d_w_mlp_     = qwengine::DeviceBuffer(sizeof(float) * kLayers);
        d_dir2_attn_ = qwengine::DeviceBuffer(sizeof(float) * kLayers * kHidden);
        d_dir2_mlp_  = qwengine::DeviceBuffer(sizeof(float) * kLayers * kHidden);
        d_w2_attn_   = qwengine::DeviceBuffer(sizeof(float) * kLayers);
        d_w2_mlp_    = qwengine::DeviceBuffer(sizeof(float) * kLayers);
        d_dir_attn_.fill(0);
        d_dir_mlp_.fill(0);
        d_w_attn_.fill(0);
        d_w_mlp_.fill(0);
        d_dir2_attn_.fill(0);
        d_dir2_mlp_.fill(0);
        d_w2_attn_.fill(0);
        d_w2_mlp_.fill(0);
        ab_.dir_attn  = static_cast<const float*>(d_dir_attn_.p);
        ab_.w_attn    = static_cast<const float*>(d_w_attn_.p);
        ab_.dir_mlp   = static_cast<const float*>(d_dir_mlp_.p);
        ab_.w_mlp     = static_cast<const float*>(d_w_mlp_.p);
        ab_.dir2_attn = static_cast<const float*>(d_dir2_attn_.p);
        ab_.w2_attn   = static_cast<const float*>(d_w2_attn_.p);
        ab_.dir2_mlp  = static_cast<const float*>(d_dir2_mlp_.p);
        ab_.w2_mlp    = static_cast<const float*>(d_w2_mlp_.p);

        // Allocate reusable top-K / KLD GPU buffers (max logit_rows = 16, max K = 256).
        const std::size_t max_rows = std::size_t(rt_.options().logit_rows);
        d_topk_vals_ = qwengine::DeviceBuffer(sizeof(float) * max_rows * kMaxK);
        d_topk_ids_  = qwengine::DeviceBuffer(sizeof(int32_t) * max_rows * kMaxK);
        d_argmax_    = qwengine::DeviceBuffer(sizeof(int32_t) * max_rows);

        default_stops_.insert(rt_.config().eos_token_ids.begin(), rt_.config().eos_token_ids.end());
        if (default_stops_.empty()) default_stops_.insert(kEosToken);
        for (auto id : frontend_.default_stop_policy().token_ids) default_stops_.insert(id);

        // Greedy sampling config.
        qwengine::kernels::SamplingConfig greedy;
        greedy.temperature = 0.0f;
        runner_.set_sampling(greedy);
    }

    ~AblationWorker() {
        if (cublas_) cublasDestroy(cublas_);
    }

    json handle(const json& req) {
        const std::string cmd = req.at("cmd").get<std::string>();
        if (cmd == "ping") return {{"ok", true}, {"summary", rt_.summary()}};
        if (cmd == "tokenize") return cmd_tokenize(req);
        if (cmd == "capture_reads") return cmd_capture_reads(req);
        if (cmd == "capture_proj_cov") return cmd_capture_proj_cov(req);
        if (cmd == "capture_proj_rows") return cmd_capture_proj_rows(req);
        if (cmd == "set_ablation") return cmd_set_ablation(req);
        if (cmd == "patch_weights") return cmd_patch_weights(req);
        if (cmd == "reset_weights") return cmd_reset_weights();
        if (cmd == "generate") return cmd_generate(req);
        if (cmd == "logprobs_topk") return cmd_logprobs_topk(req);
        if (cmd == "kld_against") return cmd_kld_against(req);
        if (cmd == "score_prompt_logits") return cmd_score_prompt_logits(req);
        if (cmd == "dump_anchors") return cmd_dump_anchors(req);
        throw std::invalid_argument("unknown cmd: " + cmd);
    }

private:
    static constexpr int32_t kMaxK = 256;

    json cmd_tokenize(const json& req) {
        const bool raw = req.value("raw", false);
        json out_ids   = json::array();
        json out_think = json::array();

        if (raw) {
            for (const auto& s : req.at("texts")) {
                auto ids = frontend_.tokenize_text(s.get<std::string>());
                out_ids.push_back(std::move(ids));
                out_think.push_back(false);
            }
            return {{"ok", true}, {"ids", std::move(out_ids)}, {"starts_in_reasoning", std::move(out_think)}};
        }

        qwengine::PromptOptions opts;
        if (req.contains("enable_thinking") && !req["enable_thinking"].is_null()) {
            opts.enable_thinking = req["enable_thinking"].get<bool>();
        }
        if (req.contains("reasoning_effort") && !req["reasoning_effort"].is_null()) {
            const std::string e = req["reasoning_effort"].get<std::string>();
            auto parsed = qwengine::parse_reasoning_effort(e);
            if (!parsed) throw std::invalid_argument("invalid reasoning_effort: " + e);
            opts.reasoning_effort = *parsed;
        }

        if (req.contains("messages_list")) {
            for (const auto& msgs : req.at("messages_list")) {
                qwengine::PromptInput inp;
                inp.options = opts;
                for (const auto& m : msgs) {
                    qwengine::ChatMessage cm;
                    cm.role    = parse_role(m.at("role").get<std::string>());
                    cm.content = m.value("content", "");
                    inp.messages.push_back(std::move(cm));
                }
                auto prep = frontend_.prepare(std::move(inp));
                out_ids.push_back(std::move(prep.token_ids));
                out_think.push_back(prep.starts_in_reasoning);
            }
        } else {
            const std::string sys = req.value("system", "");
            for (const auto& p : req.at("prompts")) {
                qwengine::PromptInput inp;
                inp.options = opts;
                if (!sys.empty()) {
                    inp.messages.push_back({.role = qwengine::ChatRole::System, .content = sys});
                }
                inp.messages.push_back(
                    {.role = qwengine::ChatRole::User, .content = p.get<std::string>()});
                auto prep = frontend_.prepare(std::move(inp));
                out_ids.push_back(std::move(prep.token_ids));
                out_think.push_back(prep.starts_in_reasoning);
            }
        }
        return {{"ok", true}, {"ids", std::move(out_ids)}, {"starts_in_reasoning", std::move(out_think)}};
    }

    json cmd_capture_reads(const json& req) {
        using namespace qwengine::dims;
        const auto t0 = Clock::now();
        const auto& prompts = req.at("prompts_ids");
        const std::string out_mix = req.at("out_mix").get<std::string>();
        const std::string out_x   = req.at("out_x").get<std::string>();
        if (prompts.empty()) throw std::invalid_argument("capture_reads: empty prompts_ids");

        std::vector<double> sum_mix(std::size_t(kLayers) * 2 * kHidden, 0.0);
        std::vector<double> sum_x(std::size_t(kLayers) * kHidden, 0.0);
        std::vector<__nv_bfloat16> h_mix(kHidden);
        std::vector<float> h_x(kStreamHidden);
        int32_t target_len = 0;

        rt_.forward().set_gr_read_hook([&](int32_t layer, int32_t kind, int32_t T) {
            if (rt_.position() + T != target_len) return;
            const __nv_bfloat16* dev_row =
                rt_.ws().mix + std::size_t(T - 1) * std::size_t(kHidden);
            CUDA_CHECK(cudaMemcpy(h_mix.data(), dev_row, sizeof(__nv_bfloat16) * kHidden,
                                  cudaMemcpyDeviceToHost));
            double* dst = sum_mix.data() + (std::size_t(layer) * 2 + std::size_t(kind)) * kHidden;
            for (int32_t d = 0; d < kHidden; ++d) dst[d] += double(__bfloat162float(h_mix[d]));
        });

        qwengine::model::PrefillHooks hooks;
        hooks.after_layer = [&](int32_t layer, int32_t p0, int32_t T) {
            if (layer < 0 || p0 + T != target_len) return;
            const float* dev_row = rt_.ws().X + std::size_t(T - 1) * std::size_t(kStreamHidden);
            CUDA_CHECK(cudaMemcpy(h_x.data(), dev_row, sizeof(float) * kStreamHidden,
                                  cudaMemcpyDeviceToHost));
            double* dst = sum_x.data() + std::size_t(layer) * kHidden;
            for (int32_t d = 0; d < kHidden; ++d) {
                dst[d] += 0.25 * (double(h_x[d]) + double(h_x[kHidden + d]) +
                                  double(h_x[2 * kHidden + d]) + double(h_x[3 * kHidden + d]));
            }
        };

        std::size_t count = 0;
        try {
            for (const auto& pids : prompts) {
                auto ids   = pids.get<std::vector<int32_t>>();
                target_len = int32_t(ids.size());
                if (target_len == 0) continue;
                rt_.reset_sequence();
                rt_.prefill(ids, &hooks);
                ++count;
            }
        } catch (...) {
            rt_.forward().set_gr_read_hook({});
            throw;
        }
        rt_.forward().set_gr_read_hook({});

        const double inv = count > 0 ? 1.0 / double(count) : 0.0;
        std::vector<float> mean_mix(sum_mix.size());
        std::vector<float> mean_x(sum_x.size());
        for (std::size_t i = 0; i < sum_mix.size(); ++i) mean_mix[i] = float(sum_mix[i] * inv);
        for (std::size_t i = 0; i < sum_x.size(); ++i) mean_x[i] = float(sum_x[i] * inv);
        write_bin(out_mix, mean_mix);
        write_bin(out_x, mean_x);
        return {{"ok", true}, {"count", count}, {"seconds", elapsed_sec(t0)}};
    }

    json cmd_set_ablation(const json& req) {
        using namespace qwengine::dims;
        cudaStream_t s = rt_.stream();
        CUDA_CHECK(cudaStreamSynchronize(s));
        if (req.value("clear", false)) {
            if (ablation_bound_) {
                rt_.forward().set_ablation(nullptr);
                runner_.reset_graphs();
                ablation_bound_ = false;
            }
            return {{"ok", true}, {"bound", false}};
        }

        if (req.contains("dir_attn") && !req["dir_attn"].is_null()) {
            auto v = read_bin<float>(req["dir_attn"].get<std::string>(), kLayers * kHidden);
            CUDA_CHECK(cudaMemcpy(d_dir_attn_.p, v.data(), v.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }
        if (req.contains("dir_mlp") && !req["dir_mlp"].is_null()) {
            auto v = read_bin<float>(req["dir_mlp"].get<std::string>(), kLayers * kHidden);
            CUDA_CHECK(cudaMemcpy(d_dir_mlp_.p, v.data(), v.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }
        if (req.contains("dir2_attn") && !req["dir2_attn"].is_null()) {
            auto v = read_bin<float>(req["dir2_attn"].get<std::string>(), kLayers * kHidden);
            CUDA_CHECK(cudaMemcpy(d_dir2_attn_.p, v.data(), v.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }
        if (req.contains("dir2_mlp") && !req["dir2_mlp"].is_null()) {
            auto v = read_bin<float>(req["dir2_mlp"].get<std::string>(), kLayers * kHidden);
            CUDA_CHECK(cudaMemcpy(d_dir2_mlp_.p, v.data(), v.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }
        if (req.contains("w_attn") || req.contains("w2_attn")) {
            if (req.contains("w_attn")) {
                h_w_attn_ = req["w_attn"].get<std::vector<float>>();
                if (int32_t(h_w_attn_.size()) != kLayers) throw std::invalid_argument("w_attn must have 40 floats");
                CUDA_CHECK(cudaMemcpy(d_w_attn_.p, h_w_attn_.data(), h_w_attn_.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));
            }
            if (req.contains("w2_attn")) {
                h_w2_attn_ = req["w2_attn"].get<std::vector<float>>();
                if (int32_t(h_w2_attn_.size()) != kLayers) throw std::invalid_argument("w2_attn must have 40 floats");
                CUDA_CHECK(cudaMemcpy(d_w2_attn_.p, h_w2_attn_.data(), h_w2_attn_.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));
            } else if (!req.contains("w2_attn") && req.contains("w_attn")) {
                h_w2_attn_.assign(kLayers, 0.0f);
                d_w2_attn_.fill(0);
            }
            uint64_t mask = 0;
            for (int32_t i = 0; i < kLayers; ++i) {
                if (h_w_attn_[std::size_t(i)] != 0.0f || h_w2_attn_[std::size_t(i)] != 0.0f) {
                    mask |= (uint64_t(1) << i);
                }
            }
            ab_.attn_mask = mask;
        }
        if (req.contains("w_mlp") || req.contains("w2_mlp")) {
            if (req.contains("w_mlp")) {
                h_w_mlp_ = req["w_mlp"].get<std::vector<float>>();
                if (int32_t(h_w_mlp_.size()) != kLayers) throw std::invalid_argument("w_mlp must have 40 floats");
                CUDA_CHECK(cudaMemcpy(d_w_mlp_.p, h_w_mlp_.data(), h_w_mlp_.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));
            }
            if (req.contains("w2_mlp")) {
                h_w2_mlp_ = req["w2_mlp"].get<std::vector<float>>();
                if (int32_t(h_w2_mlp_.size()) != kLayers) throw std::invalid_argument("w2_mlp must have 40 floats");
                CUDA_CHECK(cudaMemcpy(d_w2_mlp_.p, h_w2_mlp_.data(), h_w2_mlp_.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));
            } else if (!req.contains("w2_mlp") && req.contains("w_mlp")) {
                h_w2_mlp_.assign(kLayers, 0.0f);
                d_w2_mlp_.fill(0);
            }
            uint64_t mask = 0;
            for (int32_t i = 0; i < kLayers; ++i) {
                if (h_w_mlp_[std::size_t(i)] != 0.0f || h_w2_mlp_[std::size_t(i)] != 0.0f) {
                    mask |= (uint64_t(1) << i);
                }
            }
            ab_.mlp_mask = mask;
        }
        if (!ablation_bound_) {
            rt_.forward().set_ablation(&ab_);
            runner_.reset_graphs();
            ablation_bound_ = true;
        }
        return {{"ok", true}, {"bound", true}};
    }

    json cmd_generate(const json& req) {
        const auto t0 = Clock::now();
        const auto& prompts     = req.at("prompts_ids");
        const int32_t max_new   = req.value("max_new", 96);
        const bool return_ids   = req.value("return_ids", false);
        const auto starts_think = req.value("starts_in_reasoning", std::vector<bool>{});

        std::unordered_set<int32_t> stops = default_stops_;
        if (req.contains("stop_ids")) {
            stops.clear();
            for (const auto& sid : req["stop_ids"]) stops.insert(sid.get<int32_t>());
        }

        qwengine::kernels::SamplingConfig scfg;
        scfg.temperature       = req.value("temperature", 0.0f);
        scfg.top_k             = req.value("top_k", 20);
        scfg.top_p             = req.value("top_p", 1.0f);
        scfg.min_p             = req.value("min_p", 0.0f);
        scfg.presence_penalty  = req.value("presence_penalty", 0.0f);
        scfg.frequency_penalty = req.value("frequency_penalty", 0.0f);
        scfg.seed              = req.value("seed", std::uint64_t{42});

        json texts      = json::array();
        json contents   = json::array();
        json reasonings = json::array();
        json gen_lens   = json::array();
        json out_ids    = json::array();

        const bool use_spec     = req.value("spec", true);
        int64_t total_gen = 0;
        for (std::size_t idx = 0; idx < prompts.size(); ++idx) {
            auto ids = prompts[idx].get<std::vector<int32_t>>();
            rt_.reset_sequence();
            qwengine::kernels::SamplingConfig pcfg = scfg;
            pcfg.seed = scfg.seed + static_cast<std::uint64_t>(idx);
            runner_.set_sampling(pcfg);
            rt_.prefill(ids);

            std::vector<int32_t> gen;
            gen.reserve(std::size_t(max_new));
            bool stopped = false;

            auto r = runner_.first_token(int32_t(ids.size()));
            if (stops.count(r.licensed[0])) {
                stopped = true;
            } else if (max_new > 0) {
                gen.push_back(r.licensed[0]);
            }

            int32_t anchor = r.licensed[0];
            while (!stopped && int32_t(gen.size()) < max_new) {
                const int32_t rem_ctx = rt_.options().max_context - rt_.position();
                if (rem_ctx <= 0) break;
                int32_t k = 0;
                if (use_spec && (runner_.mtp() || runner_.dflash()) && r.mtp_count > 0 && rem_ctx > 1) {
                    k = std::min<int32_t>(r.mtp_count, rem_ctx - 1);
                }
                r = runner_.step(anchor, std::span<const int32_t>(r.mtp_drafts, std::size_t(k)),
                                 k > 0);
                for (int32_t j = 0; j < r.count; ++j) {
                    const int32_t tok = r.licensed[j];
                    if (stops.count(tok)) {
                        stopped = true;
                        break;
                    }
                    gen.push_back(tok);
                    if (int32_t(gen.size()) >= max_new) break;
                }
                anchor = r.licensed[r.count - 1];
            }

            auto safe_decode = [&](std::span<const int32_t> sp, bool skip_spec) -> std::string {
                // If generation hit max_new mid-UTF-8 multibyte sequence, trim up to 4 trailing tokens.
                for (std::size_t trim = 0; trim <= 4 && trim <= sp.size(); ++trim) {
                    try {
                        return frontend_.decode(sp.subspan(0, sp.size() - trim), skip_spec);
                    } catch (const std::exception&) {
                    }
                }
                return "";
            };

            total_gen += int64_t(gen.size());
            const std::string full = safe_decode(gen, /*skip_special_tokens=*/false);
            const bool in_think =
                idx < starts_think.size() ? starts_think[idx] : false;
            auto it = std::find(gen.begin(), gen.end(), kThinkEndToken);
            std::string reasoning, content;
            if (it != gen.end()) {
                const std::size_t pos = std::size_t(it - gen.begin());
                reasoning = safe_decode(std::span<const int32_t>(gen.data(), pos), true);
                content   = safe_decode(
                    std::span<const int32_t>(gen.data() + pos + 1, gen.size() - pos - 1), true);
            } else if (in_think) {
                reasoning = safe_decode(gen, true);
                content   = "";
            } else {
                content = safe_decode(gen, true);
            }

            texts.push_back(full);
            contents.push_back(content);
            reasonings.push_back(reasoning);
            gen_lens.push_back(gen.size());
            if (return_ids) out_ids.push_back(std::move(gen));
        }

        const double secs = elapsed_sec(t0);
        json resp = {
            {"ok", true},
            {"texts", std::move(texts)},
            {"contents", std::move(contents)},
            {"reasonings", std::move(reasonings)},
            {"gen_lens", std::move(gen_lens)},
            {"total_tokens", total_gen},
            {"seconds", secs},
            {"tokens_per_sec", secs > 0 ? double(total_gen) / secs : 0.0},
        };
        if (return_ids) resp["ids"] = std::move(out_ids);
        return resp;
    }

    json cmd_logprobs_topk(const json& req) {
        using namespace qwengine::dims;
        const auto t0           = Clock::now();
        const int32_t K         = req.value("k", 64);
        const std::string fvals = req.at("out_vals").get<std::string>();
        const std::string fids  = req.at("out_ids").get<std::string>();
        if (K <= 0 || K > kMaxK) throw std::invalid_argument("k must be in [1, 256]");

        const auto& seqs = req.at("seqs");
        std::size_t total_pos = 0;
        for (const auto& s : seqs) {
            const int32_t lo = s.at("logit_start").get<int32_t>();
            const int32_t hi = s.at("logit_end").get<int32_t>();
            if (hi < lo) throw std::invalid_argument("logit_end < logit_start");
            total_pos += std::size_t(hi - lo);
        }

        std::vector<float> all_vals(total_pos * std::size_t(K));
        std::vector<int32_t> all_ids(total_pos * std::size_t(K));
        std::size_t cursor = 0;

        for (const auto& s : seqs) {
            auto ids         = s.at("ids").get<std::vector<int32_t>>();
            const int32_t lo = s.at("logit_start").get<int32_t>();
            const int32_t hi = s.at("logit_end").get<int32_t>();
            if (lo >= hi) continue;

            qwengine::model::PrefillHooks hooks;
            hooks.on_logits = [&](int32_t pos0, int32_t rows, const float* logits) {
                const int32_t a = std::max(pos0, lo);
                const int32_t b = std::min(pos0 + rows, hi);
                if (a >= b) return;
                const int32_t cnt = b - a;
                const float* src  = logits + std::size_t(a - pos0) * std::size_t(kVocab);
                qwengine::model::step_log_softmax_topk(
                    src, cnt, kVocab, K, static_cast<float*>(d_topk_vals_.p),
                    static_cast<int32_t*>(d_topk_ids_.p), rt_.stream());
                CUDA_CHECK(cudaMemcpyAsync(all_vals.data() + cursor * std::size_t(K),
                                           d_topk_vals_.p,
                                           sizeof(float) * std::size_t(cnt) * std::size_t(K),
                                           cudaMemcpyDeviceToHost, rt_.stream()));
                CUDA_CHECK(cudaMemcpyAsync(all_ids.data() + cursor * std::size_t(K), d_topk_ids_.p,
                                           sizeof(int32_t) * std::size_t(cnt) * std::size_t(K),
                                           cudaMemcpyDeviceToHost, rt_.stream()));
                CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
                cursor += std::size_t(cnt);
            };

            rt_.reset_sequence();
            rt_.prefill(ids, &hooks);
        }

        if (cursor != total_pos) {
            throw std::runtime_error("logprobs_topk cursor mismatch: " + std::to_string(cursor) +
                                     " vs " + std::to_string(total_pos));
        }
        write_bin(fvals, all_vals);
        write_bin(fids, all_ids);
        return {{"ok", true}, {"positions", total_pos}, {"k", K}, {"seconds", elapsed_sec(t0)}};
    }

    json cmd_kld_against(const json& req) {
        using namespace qwengine::dims;
        const auto t0           = Clock::now();
        const int32_t K         = req.value("k", 64);
        const std::string fvals   = req.at("ref_vals").get<std::string>();
        const std::string fids    = req.at("ref_ids").get<std::string>();
        const std::string out_pos = req.value("out_per_pos", "");
        if (K <= 0 || K > kMaxK) throw std::invalid_argument("k must be in [1, 256]");

        const auto& seqs = req.at("seqs");
        std::size_t total_pos = 0;
        for (const auto& s : seqs) {
            const int32_t lo = s.at("logit_start").get<int32_t>();
            const int32_t hi = s.at("logit_end").get<int32_t>();
            if (hi < lo) throw std::invalid_argument("logit_end < logit_start");
            total_pos += std::size_t(hi - lo);
        }

        const auto ref_vals = read_bin<float>(fvals, total_pos * std::size_t(K));
        const auto ref_ids  = read_bin<int32_t>(fids, total_pos * std::size_t(K));

        const std::size_t max_rows = std::size_t(rt_.options().logit_rows);
        std::vector<float> cur_lp(max_rows * std::size_t(K));
        std::vector<int32_t> cur_argmax(max_rows);

        double sum_kld  = 0.0;
        int64_t agree   = 0;
        std::size_t cursor = 0;
        std::vector<float> per_pos;
        if (!out_pos.empty()) per_pos.resize(total_pos, 0.0f);

        for (const auto& s : seqs) {
            auto ids         = s.at("ids").get<std::vector<int32_t>>();
            const int32_t lo = s.at("logit_start").get<int32_t>();
            const int32_t hi = s.at("logit_end").get<int32_t>();
            if (lo >= hi) continue;

            qwengine::model::PrefillHooks hooks;
            hooks.on_logits = [&](int32_t pos0, int32_t rows, const float* logits) {
                const int32_t a = std::max(pos0, lo);
                const int32_t b = std::min(pos0 + rows, hi);
                if (a >= b) return;
                const int32_t cnt = b - a;
                const int32_t* h_ids = ref_ids.data() + cursor * std::size_t(K);
                CUDA_CHECK(cudaMemcpyAsync(d_topk_ids_.p, h_ids,
                                           sizeof(int32_t) * std::size_t(cnt) * std::size_t(K),
                                           cudaMemcpyHostToDevice, rt_.stream()));
                const float* src = logits + std::size_t(a - pos0) * std::size_t(kVocab);
                qwengine::model::step_log_softmax_gather(
                    src, cnt, kVocab, static_cast<const int32_t*>(d_topk_ids_.p), K,
                    static_cast<float*>(d_topk_vals_.p), static_cast<int32_t*>(d_argmax_.p),
                    rt_.stream());
                CUDA_CHECK(cudaMemcpyAsync(cur_lp.data(), d_topk_vals_.p,
                                           sizeof(float) * std::size_t(cnt) * std::size_t(K),
                                           cudaMemcpyDeviceToHost, rt_.stream()));
                CUDA_CHECK(cudaMemcpyAsync(cur_argmax.data(), d_argmax_.p,
                                           sizeof(int32_t) * std::size_t(cnt),
                                           cudaMemcpyDeviceToHost, rt_.stream()));
                CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));

                for (int32_t r = 0; r < cnt; ++r) {
                    const std::size_t row_off = (cursor + std::size_t(r)) * std::size_t(K);
                    if (cur_argmax[std::size_t(r)] == ref_ids[row_off]) ++agree;
                    double p_sum = 0.0;
                    double q_sum = 0.0;
                    double kl    = 0.0;
                    for (int32_t k = 0; k < K; ++k) {
                        const double lp = double(ref_vals[row_off + std::size_t(k)]);
                        const double lq = double(cur_lp[std::size_t(r) * std::size_t(K) + std::size_t(k)]);
                        const double p  = std::exp(lp);
                        p_sum += p;
                        q_sum += std::exp(lq);
                        kl += p * (lp - lq);
                    }
                    const double p_tail = std::max(0.0, 1.0 - p_sum);
                    if (p_tail > 1e-12) {
                        const double q_tail = std::max(1e-12, 1.0 - q_sum);
                        kl += p_tail * std::log(p_tail / q_tail);
                    }
                    const double kl_pos = std::max(0.0, kl);
                    sum_kld += kl_pos;
                    if (!per_pos.empty()) per_pos[cursor + std::size_t(r)] = float(kl_pos);
                }
                cursor += std::size_t(cnt);
            };

            rt_.reset_sequence();
            rt_.prefill(ids, &hooks);
        }

        if (cursor != total_pos) {
            throw std::runtime_error("kld_against cursor mismatch");
        }
        if (!out_pos.empty()) write_bin(out_pos, per_pos);
        return {
            {"ok", true},
            {"mean_kld", total_pos > 0 ? sum_kld / double(total_pos) : 0.0},
            {"top1_agree", total_pos > 0 ? double(agree) / double(total_pos) : 1.0},
            {"positions", total_pos},
            {"seconds", elapsed_sec(t0)},
        };
    }

    // -----------------------------------------------------------------------------------------
    // Extended research commands: covariance capture, per-row capture, exact in-place weight
    // patching (BF16 -> FP8-row), and fast prompt-logit scoring.

    json cmd_capture_proj_cov(const json& req) {
        using namespace qwengine::dims;
        const auto t0              = Clock::now();
        const auto& seqs           = req.at("seqs");
        const auto layers          = req.at("layers").get<std::vector<int32_t>>();
        const std::string kind     = req.at("kind").get<std::string>();
        const std::string out_cov  = req.at("out_cov").get<std::string>();
        const std::string out_mean = req.at("out_mean").get<std::string>();
        if (layers.empty()) throw std::invalid_argument("capture_proj_cov: empty layers");

        int32_t K = 0;
        int hook_mode = 0;  // 0=proj_in(0), 1=proj_in(1)+gate, 2=proj_in(1) raw, 3=gr_read(0), 4=gr_read(1)
        if (kind == "attn_out") { K = kGdnValueDim; hook_mode = 0; }
        else if (kind == "shared_down") { K = kSharedInter; hook_mode = 1; }
        else if (kind == "shared_down_raw") { K = kSharedInter; hook_mode = 2; }
        else if (kind == "attn_mix") { K = kHidden; hook_mode = 3; }
        else if (kind == "mlp_mix") { K = kHidden; hook_mode = 4; }
        else throw std::invalid_argument("capture_proj_cov: unknown kind: " + kind);

        std::array<int32_t, kLayers> layer_slot;
        layer_slot.fill(-1);
        for (std::size_t i = 0; i < layers.size(); ++i) {
            if (layers[i] < 0 || layers[i] >= kLayers) throw std::invalid_argument("invalid layer");
            layer_slot[std::size_t(layers[i])] = int32_t(i);
        }

        const std::size_t n_slots = layers.size();
        const std::size_t kk      = std::size_t(K) * std::size_t(K);
        const int32_t max_chunk   = rt_.options().prefill_chunk;

        qwengine::DeviceBuffer d_cov(n_slots * kk * sizeof(float));
        qwengine::DeviceBuffer d_sum(n_slots * std::size_t(K) * sizeof(float));
        qwengine::DeviceBuffer d_x_f32(std::size_t(max_chunk) * std::size_t(K) * sizeof(float));
        qwengine::DeviceBuffer d_ones(std::size_t(max_chunk) * sizeof(float));
        d_cov.fill(0);
        d_sum.fill(0);
        qwengine::ablate::fill_f32(static_cast<float*>(d_ones.p), 1.0f, std::size_t(max_chunk), rt_.stream());

        int32_t cur_lo = 0, cur_hi = 0;
        const float one = 1.0f;

        auto accumulate = [&](int32_t slot, const __nv_bfloat16* x_dev, int32_t T, bool apply_shared_gate) {
            const int32_t pos0 = rt_.position();
            const int32_t a    = std::max(pos0, cur_lo);
            const int32_t b    = std::min(pos0 + T, cur_hi);
            if (a >= b) return;
            const int32_t cnt = b - a;
            const int32_t off = a - pos0;
            const float* gate = apply_shared_gate
                                    ? (rt_.ws().router + std::size_t(off) * kRouterStride + kExperts)
                                    : nullptr;
            auto* xf = static_cast<float*>(d_x_f32.p);
            qwengine::ablate::bf16_to_f32_rows(x_dev + std::size_t(off) * std::size_t(K), xf, cnt, K,
                                               gate, kRouterStride, rt_.stream());
            float* cov_p = static_cast<float*>(d_cov.p) + std::size_t(slot) * kk;
            float* sum_p = static_cast<float*>(d_sum.p) + std::size_t(slot) * std::size_t(K);
            cublas_check(cublasSgemm(cublas_, CUBLAS_OP_N, CUBLAS_OP_T, K, K, cnt, &one, xf, K, xf, K,
                                     &one, cov_p, K),
                         "capture_proj_cov sgemm");
            cublas_check(cublasSgemv(cublas_, CUBLAS_OP_N, K, cnt, &one, xf, K,
                                     static_cast<const float*>(d_ones.p), 1, &one, sum_p, 1),
                         "capture_proj_cov sgemv");
        };

        if (hook_mode <= 2) {
            const int32_t want_kind = (hook_mode == 0) ? 0 : 1;
            const bool use_gate     = (hook_mode == 1);
            rt_.forward().set_proj_in_hook(
                [&, want_kind, use_gate](int32_t layer, int32_t knd, const __nv_bfloat16* x,
                                         int32_t /*xK*/, int32_t T) {
                    if (knd != want_kind) return;
                    const int32_t slot = layer_slot[std::size_t(layer)];
                    if (slot < 0) return;
                    accumulate(slot, x, T, use_gate);
                });
        } else {
            const int32_t want_kind = (hook_mode == 3) ? 0 : 1;
            rt_.forward().set_gr_read_hook([&, want_kind](int32_t layer, int32_t knd, int32_t T) {
                if (knd != want_kind) return;
                const int32_t slot = layer_slot[std::size_t(layer)];
                if (slot < 0) return;
                accumulate(slot, rt_.ws().mix, T, false);
            });
        }

        int64_t total_tokens = 0;
        try {
            for (const auto& s : seqs) {
                auto ids = s.at("ids").get<std::vector<int32_t>>();
                const int32_t len = int32_t(ids.size());
                cur_lo = std::max<int32_t>(0, s.value("start", 0));
                cur_hi = std::min<int32_t>(len, s.value("end", len));
                if (cur_lo >= cur_hi) continue;
                total_tokens += int64_t(cur_hi - cur_lo);
                rt_.reset_sequence();
                rt_.prefill(ids);
            }
        } catch (...) {
            rt_.forward().set_proj_in_hook({});
            rt_.forward().set_gr_read_hook({});
            throw;
        }
        rt_.forward().set_proj_in_hook({});
        rt_.forward().set_gr_read_hook({});

        if (total_tokens > 0) {
            const float inv = float(1.0 / double(total_tokens));
            qwengine::ablate::scale_f32_inplace(static_cast<float*>(d_cov.p), inv, n_slots * kk,
                                                rt_.stream());
            qwengine::ablate::scale_f32_inplace(static_cast<float*>(d_sum.p), inv,
                                                n_slots * std::size_t(K), rt_.stream());
        }
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));

        std::vector<float> h_cov(n_slots * kk);
        std::vector<float> h_mean(n_slots * std::size_t(K));
        CUDA_CHECK(cudaMemcpy(h_cov.data(), d_cov.p, h_cov.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_mean.data(), d_sum.p, h_mean.size() * sizeof(float), cudaMemcpyDeviceToHost));
        write_bin(out_cov, h_cov);
        write_bin(out_mean, h_mean);
        return {{"ok", true}, {"tokens", total_tokens}, {"layers", layers.size()}, {"K", K},
                {"seconds", elapsed_sec(t0)}};
    }

    json cmd_capture_proj_rows(const json& req) {
        using namespace qwengine::dims;
        const auto t0              = Clock::now();
        const auto& seqs           = req.at("seqs");
        const auto layers          = req.at("layers").get<std::vector<int32_t>>();
        const std::string kind     = req.at("kind").get<std::string>();
        const std::string out_rows = req.at("out_rows").get<std::string>();
        if (layers.empty()) throw std::invalid_argument("capture_proj_rows: empty layers");

        int32_t K = 0;
        int hook_mode = 0;  // 0=attn_out, 1=shared_down+gate, 2=shared_down_raw, 3=attn_mix, 4=mlp_mix, 5=after_x, 6=after_x4
        if (kind == "attn_out") { K = kGdnValueDim; hook_mode = 0; }
        else if (kind == "shared_down") { K = kSharedInter; hook_mode = 1; }
        else if (kind == "shared_down_raw") { K = kSharedInter; hook_mode = 2; }
        else if (kind == "attn_mix") { K = kHidden; hook_mode = 3; }
        else if (kind == "mlp_mix") { K = kHidden; hook_mode = 4; }
        else if (kind == "after_x") { K = kHidden; hook_mode = 5; }
        else if (kind == "after_x4") { K = kStreamHidden; hook_mode = 6; }
        else throw std::invalid_argument("capture_proj_rows: unknown kind: " + kind);

        std::array<int32_t, kLayers> layer_slot;
        layer_slot.fill(-1);
        for (std::size_t i = 0; i < layers.size(); ++i) {
            if (layers[i] < 0 || layers[i] >= kLayers) throw std::invalid_argument("invalid layer");
            layer_slot[std::size_t(layers[i])] = int32_t(i);
        }

        std::size_t total_rows = 0;
        for (const auto& s : seqs) total_rows += s.at("positions").size();

        const std::size_t n_slots = layers.size();
        std::vector<float> out(n_slots * total_rows * std::size_t(K), 0.0f);
        std::vector<__nv_bfloat16> h_bf16(static_cast<std::size_t>(K));
        std::vector<float> h_x4(kStreamHidden);

        std::vector<std::pair<int32_t, std::size_t>> cur_pos;  // (token_pos, global_row_idx)
        auto copy_bf16_rows = [&](int32_t slot, const __nv_bfloat16* x_dev, int32_t T, bool use_gate) {
            const int32_t pos0 = rt_.position();
            for (const auto& [p, row_idx] : cur_pos) {
                if (p < pos0 || p >= pos0 + T) continue;
                const int32_t loc = p - pos0;
                CUDA_CHECK(cudaMemcpy(h_bf16.data(), x_dev + std::size_t(loc) * std::size_t(K),
                                      sizeof(__nv_bfloat16) * std::size_t(K), cudaMemcpyDeviceToHost));
                float scale = 1.0f;
                if (use_gate) {
                    float g_logit = 0.0f;
                    CUDA_CHECK(cudaMemcpy(&g_logit,
                                          rt_.ws().router + std::size_t(loc) * kRouterStride + kExperts,
                                          sizeof(float), cudaMemcpyDeviceToHost));
                    scale = 1.0f / (1.0f + std::exp(-g_logit));
                }
                float* dst = out.data() + (std::size_t(slot) * total_rows + row_idx) * std::size_t(K);
                for (int32_t d = 0; d < K; ++d) dst[d] = __bfloat162float(h_bf16[std::size_t(d)]) * scale;
            }
        };

        qwengine::model::PrefillHooks hooks;
        if (hook_mode <= 2) {
            const int32_t want_kind = (hook_mode == 0) ? 0 : 1;
            const bool use_gate     = (hook_mode == 1);
            rt_.forward().set_proj_in_hook(
                [&, want_kind, use_gate](int32_t layer, int32_t knd, const __nv_bfloat16* x,
                                         int32_t /*xK*/, int32_t T) {
                    if (knd != want_kind) return;
                    const int32_t slot = layer_slot[std::size_t(layer)];
                    if (slot >= 0) copy_bf16_rows(slot, x, T, use_gate);
                });
        } else if (hook_mode <= 4) {
            const int32_t want_kind = (hook_mode == 3) ? 0 : 1;
            rt_.forward().set_gr_read_hook([&, want_kind](int32_t layer, int32_t knd, int32_t T) {
                if (knd != want_kind) return;
                const int32_t slot = layer_slot[std::size_t(layer)];
                if (slot >= 0) copy_bf16_rows(slot, rt_.ws().mix, T, false);
            });
        } else {
            hooks.after_layer = [&](int32_t layer, int32_t p0, int32_t T) {
                if (layer < 0) return;
                const int32_t slot = layer_slot[std::size_t(layer)];
                if (slot < 0) return;
                for (const auto& [p, row_idx] : cur_pos) {
                    if (p < p0 || p >= p0 + T) continue;
                    const int32_t loc = p - p0;
                    CUDA_CHECK(cudaMemcpy(h_x4.data(),
                                          rt_.ws().X + std::size_t(loc) * std::size_t(kStreamHidden),
                                          sizeof(float) * kStreamHidden, cudaMemcpyDeviceToHost));
                    float* dst = out.data() + (std::size_t(slot) * total_rows + row_idx) * std::size_t(K);
                    if (hook_mode == 5) {
                        for (int32_t d = 0; d < kHidden; ++d) {
                            dst[d] = 0.25f * (h_x4[d] + h_x4[kHidden + d] +
                                              h_x4[2 * kHidden + d] + h_x4[3 * kHidden + d]);
                        }
                    } else {
                        std::memcpy(dst, h_x4.data(), sizeof(float) * kStreamHidden);
                    }
                }
            };
        }

        std::size_t cursor = 0;
        try {
            for (const auto& s : seqs) {
                auto ids = s.at("ids").get<std::vector<int32_t>>();
                auto pos = s.at("positions").get<std::vector<int32_t>>();
                cur_pos.clear();
                for (int32_t p : pos) {
                    if (p < 0) p += int32_t(ids.size());
                    cur_pos.emplace_back(p, cursor++);
                }
                if (ids.empty() || cur_pos.empty()) continue;
                rt_.reset_sequence();
                rt_.prefill(ids, (hook_mode >= 5) ? &hooks : nullptr);
            }
        } catch (...) {
            rt_.forward().set_proj_in_hook({});
            rt_.forward().set_gr_read_hook({});
            throw;
        }
        rt_.forward().set_proj_in_hook({});
        rt_.forward().set_gr_read_hook({});

        write_bin(out_rows, out);
        return {{"ok", true}, {"rows", total_rows}, {"layers", layers.size()}, {"K", K},
                {"seconds", elapsed_sec(t0)}};
    }

    struct WeightTargetSpec {
        bool is_fp8 = true;
        qwengine::model::Fp8Weight fp8{};
        qwengine::model::Bf16Weight bf16{};
        int32_t n = 0;
        int32_t k = 0;
        std::vector<std::string> safetensor_keys;
    };

    WeightTargetSpec resolve_weight_target(int32_t layer, const std::string& target) {
        using namespace qwengine::dims;
        if (layer < 0 || layer >= kLayers) throw std::invalid_argument("invalid layer");
        const auto& L = rt_.weights().layer(layer);
        const std::string pfx = "model.language_model.layers." + std::to_string(layer) + ".";
        WeightTargetSpec sp;
        if (target == "attn_out") {
            sp.is_fp8 = true;
            sp.fp8    = L.qsa ? L.attn.o : L.gdn.out;
            sp.n      = sp.fp8.n;
            sp.k      = sp.fp8.k;
            sp.safetensor_keys = {pfx + (L.qsa ? "self_attn.o_proj.weight"
                                               : "linear_attn.out_proj.weight")};
        } else if (target == "shared_down") {
            sp.is_fp8 = true;
            sp.fp8    = L.moe.shared_down;
            sp.n      = sp.fp8.n;
            sp.k      = sp.fp8.k;
            sp.safetensor_keys = {pfx + "mlp.shared_expert.down_proj.weight"};
        } else if (target == "shared_gate_up") {
            sp.is_fp8 = true;
            sp.fp8    = L.moe.shared_gate_up;
            sp.n      = sp.fp8.n;
            sp.k      = sp.fp8.k;
            sp.safetensor_keys = {pfx + "mlp.shared_expert.gate_proj.weight",
                                  pfx + "mlp.shared_expert.up_proj.weight"};
        } else if (target == "router") {
            sp.is_fp8 = false;
            sp.bf16   = L.moe.router;
            sp.n      = kRouterRows;
            sp.k      = sp.bf16.k;
            sp.safetensor_keys = {pfx + "mlp.gate.weight", pfx + "mlp.shared_expert_gate.weight"};
        } else {
            throw std::invalid_argument("unknown weight target: " + target);
        }
        return sp;
    }

    const std::vector<uint16_t>& get_orig_bf16(int32_t layer, const std::string& target,
                                               const WeightTargetSpec& sp) {
        const std::string key = std::to_string(layer) + ":" + target;
        auto it = orig_bf16_cache_.find(key);
        if (it != orig_bf16_cache_.end()) return it->second;
        if (!st_model_) {
            st_model_ = std::make_unique<qwengine::SafetensorsModel>(model_dir_);
        }
        const std::size_t elems = std::size_t(sp.n) * std::size_t(sp.k);
        std::vector<uint16_t> buf(elems);
        std::size_t done = 0;
        for (const auto& tname : sp.safetensor_keys) {
            const auto ref = st_model_->at(tname);
            if (ref->dtype != "BF16") {
                throw std::runtime_error("expected BF16 tensor for " + tname);
            }
            const std::size_t cnt = std::size_t(ref->numel());
            if (done + cnt > elems) throw std::runtime_error("size overflow reading " + tname);
            ref.file->read(*ref.tensor, buf.data() + done);
            done += cnt;
        }
        if (done != elems) throw std::runtime_error("element count mismatch for " + key);
        return orig_bf16_cache_.emplace(key, std::move(buf)).first->second;
    }

    void upload_weight_bf16(const WeightTargetSpec& sp, const __nv_bfloat16* d_bf16) {
        if (sp.is_fp8) {
            rt_.mutable_weights().update_fp8_weight(sp.fp8, d_bf16, rt_.stream());
        } else {
            rt_.mutable_weights().update_bf16_weight(sp.bf16, d_bf16, rt_.stream());
        }
    }

    json cmd_reset_weights() {
        const auto t0 = Clock::now();
        cudaStream_t s = rt_.stream();
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::size_t count = 0;
        for (const auto& key : dirty_weights_) {
            const auto colon = key.find(':');
            const int32_t layer = std::stoi(key.substr(0, colon));
            const std::string target = key.substr(colon + 1);
            const auto sp = resolve_weight_target(layer, target);
            const auto& orig = orig_bf16_cache_.at(key);
            const std::size_t bytes = orig.size() * sizeof(uint16_t);
            if (d_patch_bf16_.bytes < bytes) d_patch_bf16_ = qwengine::DeviceBuffer(bytes);
            CUDA_CHECK(cudaMemcpyAsync(d_patch_bf16_.p, orig.data(), bytes, cudaMemcpyHostToDevice, s));
            upload_weight_bf16(sp, static_cast<const __nv_bfloat16*>(d_patch_bf16_.p));
            ++count;
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
        dirty_weights_.clear();
        return {{"ok", true}, {"restored", count}, {"seconds", elapsed_sec(t0)}};
    }

    json cmd_patch_weights(const json& req) {
        const auto t0 = Clock::now();
        if (req.value("reset_first", false)) cmd_reset_weights();
        cudaStream_t s = rt_.stream();
        CUDA_CHECK(cudaStreamSynchronize(s));

        const auto& edits = req.at("edits");
        std::size_t applied = 0;
        for (const auto& e : edits) {
            const int32_t layer      = e.at("layer").get<int32_t>();
            const std::string target = e.at("target").get<std::string>();
            const std::string mode   = e.value("mode", "lowrank");
            const std::string key    = std::to_string(layer) + ":" + target;
            const auto sp            = resolve_weight_target(layer, target);
            const std::size_t elems  = std::size_t(sp.n) * std::size_t(sp.k);
            const std::size_t bytes  = elems * sizeof(uint16_t);

            if (d_patch_bf16_.bytes < bytes) d_patch_bf16_ = qwengine::DeviceBuffer(bytes);

            if (mode == "reset") {
                const auto& orig = get_orig_bf16(layer, target, sp);
                CUDA_CHECK(cudaMemcpyAsync(d_patch_bf16_.p, orig.data(), bytes,
                                           cudaMemcpyHostToDevice, s));
                upload_weight_bf16(sp, static_cast<const __nv_bfloat16*>(d_patch_bf16_.p));
                dirty_weights_.erase(key);
            } else if (mode == "bf16_file") {
                const auto w = read_bin<uint16_t>(e.at("file").get<std::string>(), elems);
                (void)get_orig_bf16(layer, target, sp);
                CUDA_CHECK(cudaMemcpyAsync(d_patch_bf16_.p, w.data(), bytes,
                                           cudaMemcpyHostToDevice, s));
                upload_weight_bf16(sp, static_cast<const __nv_bfloat16*>(d_patch_bf16_.p));
                dirty_weights_.insert(key);
            } else if (mode == "lowrank") {
                const int32_t R     = e.value("rank", 1);
                const float scale   = e.value("scale", 1.0f);
                const auto U = read_bin<float>(e.at("U_file").get<std::string>(), std::size_t(sp.n) * std::size_t(R));
                const auto V = read_bin<float>(e.at("V_file").get<std::string>(), std::size_t(sp.k) * std::size_t(R));
                const auto& orig = get_orig_bf16(layer, target, sp);

                if (d_patch_orig_.bytes < bytes) d_patch_orig_ = qwengine::DeviceBuffer(bytes);
                if (d_patch_delta_.bytes < elems * sizeof(float)) {
                    d_patch_delta_ = qwengine::DeviceBuffer(elems * sizeof(float));
                }
                const std::size_t u_bytes = U.size() * sizeof(float);
                const std::size_t v_bytes = V.size() * sizeof(float);
                if (d_patch_U_.bytes < u_bytes) d_patch_U_ = qwengine::DeviceBuffer(u_bytes);
                if (d_patch_V_.bytes < v_bytes) d_patch_V_ = qwengine::DeviceBuffer(v_bytes);

                CUDA_CHECK(cudaMemcpyAsync(d_patch_orig_.p, orig.data(), bytes, cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(d_patch_U_.p, U.data(), u_bytes, cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(d_patch_V_.p, V.data(), v_bytes, cudaMemcpyHostToDevice, s));

                // Row-major delta[N, K] = U[N, R] @ V[K, R]^T  <=>  col-major delta_cm[K, N] = V_cm^T @ U_cm
                const float one = 1.0f, zero = 0.0f;
                cublas_check(cublasSgemm(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, sp.k, sp.n, R, &one,
                                         static_cast<const float*>(d_patch_V_.p), R,
                                         static_cast<const float*>(d_patch_U_.p), R, &zero,
                                         static_cast<float*>(d_patch_delta_.p), sp.k),
                             "patch_weights sgemm");
                qwengine::ablate::bf16_sub_f32_to_bf16(
                    static_cast<const __nv_bfloat16*>(d_patch_orig_.p),
                    static_cast<const float*>(d_patch_delta_.p), scale,
                    static_cast<__nv_bfloat16*>(d_patch_bf16_.p), elems, s);
                upload_weight_bf16(sp, static_cast<const __nv_bfloat16*>(d_patch_bf16_.p));
                dirty_weights_.insert(key);
            } else {
                throw std::invalid_argument("unknown patch mode: " + mode);
            }
            ++applied;
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
        return {{"ok", true}, {"applied", applied}, {"dirty", dirty_weights_.size()},
                {"seconds", elapsed_sec(t0)}};
    }

    json cmd_score_prompt_logits(const json& req) {
        using namespace qwengine::dims;
        const auto t0       = Clock::now();
        const auto& prompts = req.at("prompts_ids");
        const auto tok_ids  = req.at("token_ids").get<std::vector<int32_t>>();
        const int32_t K     = int32_t(tok_ids.size());
        if (K <= 0 || K > kMaxK) throw std::invalid_argument("token_ids size must be in [1, 256]");

        CUDA_CHECK(cudaMemcpyAsync(d_topk_ids_.p, tok_ids.data(), sizeof(int32_t) * std::size_t(K),
                                   cudaMemcpyHostToDevice, rt_.stream()));
        std::vector<float> h_lp(static_cast<std::size_t>(K));
        int32_t h_arg = 0;

        json out_lp   = json::array();
        json out_top1 = json::array();
        for (const auto& pids : prompts) {
            auto ids = pids.get<std::vector<int32_t>>();
            const int32_t last_pos = int32_t(ids.size()) - 1;
            bool got = false;
            qwengine::model::PrefillHooks hooks;
            hooks.on_logits = [&](int32_t pos0, int32_t rows, const float* logits) {
                if (last_pos < pos0 || last_pos >= pos0 + rows) return;
                const float* src = logits + std::size_t(last_pos - pos0) * std::size_t(kVocab);
                qwengine::model::step_log_softmax_gather(
                    src, 1, kVocab, static_cast<const int32_t*>(d_topk_ids_.p), K,
                    static_cast<float*>(d_topk_vals_.p), static_cast<int32_t*>(d_argmax_.p),
                    rt_.stream());
                CUDA_CHECK(cudaMemcpyAsync(h_lp.data(), d_topk_vals_.p, sizeof(float) * std::size_t(K),
                                           cudaMemcpyDeviceToHost, rt_.stream()));
                CUDA_CHECK(cudaMemcpyAsync(&h_arg, d_argmax_.p, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, rt_.stream()));
                CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
                got = true;
            };
            rt_.reset_sequence();
            rt_.prefill(ids, &hooks);
            if (!got) throw std::runtime_error("score_prompt_logits: missed last_pos");
            out_lp.push_back(h_lp);
            out_top1.push_back(h_arg);
        }
        return {{"ok", true}, {"logprobs", std::move(out_lp)}, {"top1_ids", std::move(out_top1)},
                {"seconds", elapsed_sec(t0)}};
    }

    json cmd_dump_anchors(const json& req) {
        using namespace qwengine::dims;
        const auto t0       = Clock::now();
        const int32_t layer = req.value("layer", 11);
        const bool as_bf16  = req.value("as_bf16", true);
        if (layer < 0 || layer >= kLayers) throw std::invalid_argument("dump_anchors: invalid layer");

        const auto& seqs = req.at("seqs");
        std::vector<float> h_chunk_f32;
        std::vector<uint16_t> h_chunk_bf16;
        int64_t total_tokens = 0;

        for (const auto& s : seqs) {
            auto ids                = s.at("ids").get<std::vector<int32_t>>();
            const std::string out_p = s.at("out_file").get<std::string>();
            std::filesystem::path p(out_p);
            if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
            std::ofstream out(out_p, std::ios::binary);
            if (!out) throw std::runtime_error("dump_anchors: cannot open " + out_p);

            qwengine::model::PrefillHooks hooks;
            hooks.stop_after_layer = layer;
            hooks.after_layer = [&](int32_t l, int32_t /*pos0*/, int32_t T) {
                if (l != layer) return;
                const std::size_t elems = std::size_t(T) * std::size_t(kStreamHidden);
                h_chunk_f32.resize(elems);
                CUDA_CHECK(cudaMemcpyAsync(h_chunk_f32.data(), rt_.ws().X, elems * sizeof(float),
                                           cudaMemcpyDeviceToHost, rt_.stream()));
                CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
                if (as_bf16) {
                    h_chunk_bf16.resize(elems);
                    for (std::size_t i = 0; i < elems; ++i) {
                        uint32_t bits;
                        std::memcpy(&bits, &h_chunk_f32[i], sizeof(bits));
                        bits += 0x7FFFu + ((bits >> 16) & 1u);
                        h_chunk_bf16[i] = static_cast<uint16_t>(bits >> 16);
                    }
                    out.write(reinterpret_cast<const char*>(h_chunk_bf16.data()),
                              std::streamsize(elems * sizeof(uint16_t)));
                } else {
                    out.write(reinterpret_cast<const char*>(h_chunk_f32.data()),
                              std::streamsize(elems * sizeof(float)));
                }
                if (!out) throw std::runtime_error("dump_anchors: write failed for " + out_p);
            };

            rt_.reset_sequence();
            rt_.prefill(ids, &hooks);
            total_tokens += int64_t(ids.size());
        }

        const double secs = elapsed_sec(t0);
        return {
            {"ok", true},
            {"seqs", seqs.size()},
            {"total_tokens", total_tokens},
            {"tokens_per_sec", secs > 0 ? double(total_tokens) / secs : 0.0},
            {"seconds", secs},
        };
    }

    std::filesystem::path model_dir_;
    qwengine::text::Frontend frontend_;
    qwengine::model::ModelRuntime rt_;
    qwengine::model::StepRunner runner_;
    cublasHandle_t cublas_ = nullptr;
    std::unique_ptr<qwengine::SafetensorsModel> st_model_;
    std::unordered_map<std::string, std::vector<uint16_t>> orig_bf16_cache_;
    std::unordered_set<std::string> dirty_weights_;
    qwengine::DeviceBuffer d_patch_orig_;
    qwengine::DeviceBuffer d_patch_bf16_;
    qwengine::DeviceBuffer d_patch_delta_;
    qwengine::DeviceBuffer d_patch_U_;
    qwengine::DeviceBuffer d_patch_V_;
    qwengine::DeviceBuffer d_dir_attn_;
    qwengine::DeviceBuffer d_dir_mlp_;
    qwengine::DeviceBuffer d_w_attn_;
    qwengine::DeviceBuffer d_w_mlp_;
    qwengine::DeviceBuffer d_dir2_attn_;
    qwengine::DeviceBuffer d_dir2_mlp_;
    qwengine::DeviceBuffer d_w2_attn_;
    qwengine::DeviceBuffer d_w2_mlp_;
    std::vector<float> h_w_attn_  = std::vector<float>(qwengine::dims::kLayers, 0.0f);
    std::vector<float> h_w2_attn_ = std::vector<float>(qwengine::dims::kLayers, 0.0f);
    std::vector<float> h_w_mlp_   = std::vector<float>(qwengine::dims::kLayers, 0.0f);
    std::vector<float> h_w2_mlp_  = std::vector<float>(qwengine::dims::kLayers, 0.0f);
    qwengine::model::RuntimeAblation ab_{};
    bool ablation_bound_ = false;
    qwengine::DeviceBuffer d_topk_vals_;
    qwengine::DeviceBuffer d_topk_ids_;
    qwengine::DeviceBuffer d_argmax_;
    std::unordered_set<int32_t> default_stops_;
};

}  // namespace

int main(int argc, char** argv) {
    try {
        auto sink   = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        auto logger = std::make_shared<spdlog::logger>("ablate", std::move(sink));
        logger->set_level(spdlog::level::info);
        logger->set_pattern("%H:%M:%S.%e %^%l%$ %v");
        spdlog::set_default_logger(logger);

        const CliArgs args = parse_args(argc, argv);
        AblationWorker worker(args);

        std::cout << json({{"ready", true}}).dump() << '\n' << std::flush;

        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            try {
                const json req = json::parse(line);
                if (req.value("cmd", "") == "quit") {
                    std::cout << json({{"ok", true}}).dump() << '\n' << std::flush;
                    break;
                }
                const json resp = worker.handle(req);
                std::cout << resp.dump() << '\n' << std::flush;
            } catch (const std::exception& e) {
                std::cout << json({{"ok", false}, {"error", e.what()}}).dump() << '\n'
                          << std::flush;
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "fatal: " << e.what() << '\n';
        return 1;
    }
}
