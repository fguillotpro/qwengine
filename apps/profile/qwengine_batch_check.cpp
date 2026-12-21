// Batched-decode check: BatchRunner against StepRunner on the same prompts.
//
// With B rows, slots 0..B-1 run batched steps and slots B..2B-1 run the same prompts through
// StepRunner::step (k = 0), teacher-forced on the reference tokens so a single divergence does
// not end the comparison. Per step it compares each row's token and its logits (the reference
// logits are taken from the workspace after every StepRunner step, so DFlash2 must be off for
// that part: its draft head reuses the logits buffer). With --dflash-dir it instead compares
// tokens and, at the end, every slot's DFlash2 K/V ring rows written during the steps.
// Then it times batched steps against B serial StepRunner steps (information only).

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/head/head.h"
#include "model/batch_runner.h"
#include "model/runtime.h"
#include "model/step_graph.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#if QWENGINE_HAVE_CUPTI
#include <cupti.h>
#endif
#include <cxxabi.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <span>
#include <utility>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::model;
namespace k = qwengine::kernels;

// --profile: CUPTI kernel activity (concurrent-kernel records, graph launches included).
namespace prof {
struct Rec {
  std::string name;
  uint64_t start = 0, end = 0;
  uint32_t stream = 0;
};
std::mutex g_mu;
std::vector<Rec> g_recs;
std::vector<Rec> g_api;  // runtime API calls (host timeline)

#if QWENGINE_HAVE_CUPTI
void CUPTIAPI buffer_requested(uint8_t** buf, size_t* size, size_t* max_records) {
  *size        = std::size_t(32) << 20;
  *buf         = static_cast<uint8_t*>(std::aligned_alloc(8, *size));
  *max_records = 0;
}

void CUPTIAPI buffer_completed(CUcontext, uint32_t, uint8_t* buf, size_t, size_t valid) {
  CUpti_Activity* r = nullptr;
  std::lock_guard<std::mutex> lock(g_mu);
  while (cuptiActivityGetNextRecord(buf, valid, &r) == CUPTI_SUCCESS) {
    if (r->kind == CUPTI_ACTIVITY_KIND_RUNTIME) {
      const auto* ar   = reinterpret_cast<const CUpti_ActivityAPI*>(r);
      const char* name = nullptr;
      cuptiGetCallbackName(CUPTI_CB_DOMAIN_RUNTIME_API, ar->cbid, &name);
      g_api.push_back({name != nullptr ? name : "?", ar->start, ar->end});
      continue;
    }
    if (r->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL && r->kind != CUPTI_ACTIVITY_KIND_KERNEL) continue;
    const auto* kr = reinterpret_cast<const CUpti_ActivityKernel13*>(r);
    g_recs.push_back({kr->name != nullptr ? kr->name : "?", kr->start, kr->end, kr->streamId});
  }
  std::free(buf);
}

void cupti_check(CUptiResult r, const char* what) {
  if (r != CUPTI_SUCCESS) {
    const char* msg = nullptr;
    cuptiGetResultString(r, &msg);
    throw std::runtime_error(std::string(what) + ": " + (msg ? msg : "?"));
  }
}

bool g_enabled = false;
void enable() {
  if (g_enabled) return;
  g_enabled = true;
  cupti_check(cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed), "cupti callbacks");
  cupti_check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "cupti enable");
  if (std::getenv("QWENGINE_PROFILE_API") != nullptr) {
    cupti_check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME), "cupti enable runtime");
  }
}
void flush() { cuptiActivityFlushAll(1); }
#else
bool g_enabled = false;
void enable() { throw std::runtime_error("--profile: built without CUPTI"); }
void flush() {}
#endif

// Drops everything recorded so far.
void reset() {
  CUDA_CHECK(cudaDeviceSynchronize());
  flush();
  std::lock_guard<std::mutex> lock(g_mu);
  g_recs.clear();
  g_api.clear();
}

std::vector<Rec> take_api() {
  std::lock_guard<std::mutex> lock(g_mu);
  std::vector<Rec> out;
  out.swap(g_api);
  return out;
}

std::vector<Rec> take() {
  CUDA_CHECK(cudaDeviceSynchronize());
  flush();
  std::lock_guard<std::mutex> lock(g_mu);
  std::vector<Rec> out;
  out.swap(g_recs);
  return out;
}

// Kernel function name without namespaces, template arguments or parameters.
std::string base_name(const std::string& mangled) {
  std::string n = mangled;
  if (n.rfind("_Z", 0) == 0) {
    int status = 0;
    char* d    = abi::__cxa_demangle(n.c_str(), nullptr, nullptr, &status);
    if (status == 0 && d != nullptr) n = d;
    std::free(d);
  }
  if (n.rfind("void ", 0) == 0) n = n.substr(5);
  for (std::size_t at; (at = n.find("(anonymous namespace)::")) != std::string::npos;) {
    n.erase(at, 23);
  }
  n = n.substr(0, n.find_first_of("<("));
  const std::size_t colon = n.rfind("::");
  return colon == std::string::npos ? n : n.substr(colon + 2);
}

const char* category(const std::string& n) {
  auto has = [&](const char* sub) { return n.find(sub) != std::string::npos; };
  if (has("dflash")) return "drafter";
  if (has("moe_") || has("wgemm") || has("quantize_act_nvfp4") || has("prefill_route") ||
      has("prefill_combine") || has("prefill_topk") || has("nvfp4_experts")) return "moe";
  if (has("gdn") || has("conv_decode") || has("conv_record") || has("gating") || has("chunk_") ||
      has("conv_prefill")) return "gdn";
  if (has("qsa_") || has("indexer_") || has("batch_row_positions") || has("kv_append")) return "attention";
  if (has("ple_")) return "ple";
  if (has("speculative") || has("sampling") || has("argmax") || has("accept") || has("greedy") ||
      has("token_counts") || has("topk")) return "accept/sample";
  if (has("fp8_") || has("bf16_") || has("int8_") || has("h64_") || has("gemv") || has("gemm") ||
      has("quantize_") || has("gr_norm_down") || has("nvjet") || has("splitKreduce") ||
      n == "Kernel2") return "dense";
  if (has("gr_norm") || has("mixer") || has("norm")) return "norm/mixer";
  return "other";
}

// Kernel times are exclusive: each instant of GPU activity goes to the earliest-started kernel still
// running. A PDL dependent that is resident early (waiting on its predecessor) is charged only
// from its predecessor's end, and work overlapped on another stream behind an older kernel is
// free, so the categories add up to the busy time.
struct Summary {
  std::map<std::string, double> by_cat;                         // exclusive us
  std::map<std::string, std::pair<double, int64_t>> by_kernel;  // exclusive us, launches
  std::map<std::string, std::pair<double, int64_t>> by_full;    // per template instance
  // Per template instance: own time from the later of its start and its same-stream
  // predecessor's end (drops PDL early residency and other streams' overlap), us.
  std::map<std::string, double> own_full;
  std::map<std::string, std::pair<double, int64_t>> gaps;       // idle "prev -> next": us, count
  double busy_us = 0;                                           // union of kernel intervals
  double sum_us  = 0;                                           // plain sum of durations
};

// Demangled name with template arguments, without the parameter list, at most 150 characters.
std::string full_name(const std::string& mangled) {
  std::string n = mangled;
  if (n.rfind("_Z", 0) == 0) {
    int status = 0;
    char* d    = abi::__cxa_demangle(n.c_str(), nullptr, nullptr, &status);
    if (status == 0 && d != nullptr) n = d;
    std::free(d);
  }
  if (n.rfind("void ", 0) == 0) n = n.substr(5);
  for (const char* drop : {"(anonymous namespace)::", "qwengine::kernels::", "detail::"}) {
    const std::size_t len = std::strlen(drop);
    for (std::size_t at; (at = n.find(drop)) != std::string::npos;) n.erase(at, len);
  }
  int depth = 0;
  for (std::size_t i = 0; i < n.size(); ++i) {
    if (n[i] == '<') ++depth;
    else if (n[i] == '>') --depth;
    else if (n[i] == '(' && depth == 0) {
      n.resize(i);
      break;
    }
  }
  if (n.size() > 150) n.resize(150);
  return n;
}

Summary summarize(const std::vector<Rec>& recs) {
  Summary s;
  std::vector<std::string> base(recs.size());
  std::vector<double> excl(recs.size(), 0.0);
  // Sweep: (time, kind 0 = end before 1 = start, index).
  std::vector<std::tuple<uint64_t, int, std::size_t>> ev;
  ev.reserve(2 * recs.size());
  for (std::size_t i = 0; i < recs.size(); ++i) {
    base[i] = base_name(recs[i].name);
    s.sum_us += double(recs[i].end - recs[i].start) * 1e-3;
    ev.emplace_back(recs[i].start, 1, i);
    ev.emplace_back(recs[i].end, 0, i);
  }
  std::sort(ev.begin(), ev.end());
  std::set<std::pair<uint64_t, std::size_t>> active;  // (start, index)
  uint64_t t_prev = 0;
  std::size_t last_ended = recs.size();
  for (const auto& [t, kind, i] : ev) {
    if (!active.empty() && t > t_prev) {
      const double dt = double(t - t_prev) * 1e-3;
      excl[active.begin()->second] += dt;
      s.busy_us += dt;
    } else if (active.empty() && kind == 1 && last_ended < recs.size() && t > t_prev &&
               t - t_prev < 2000000) {  // idle gap inside a capture (not between rounds' host work)
      auto& gp = s.gaps[base[last_ended] + " -> " + base[i]];
      gp.first += double(t - t_prev) * 1e-3;
      gp.second += 1;
    }
    t_prev = t;
    if (kind == 1) active.emplace(recs[i].start, i);
    else {
      active.erase({recs[i].start, i});
      last_ended = i;
    }
  }
  for (std::size_t i = 0; i < recs.size(); ++i) {
    s.by_cat[category(base[i])] += excl[i];
    auto& k = s.by_kernel[base[i]];
    k.first += excl[i];
    k.second += 1;
    auto& f = s.by_full[full_name(recs[i].name)];
    f.first += excl[i];
    f.second += 1;
  }
  std::map<uint32_t, std::vector<std::size_t>> per_stream;
  for (std::size_t i = 0; i < recs.size(); ++i) per_stream[recs[i].stream].push_back(i);
  for (auto& [stream, idx] : per_stream) {
    std::sort(idx.begin(), idx.end(),
              [&](std::size_t a, std::size_t b) { return recs[a].start < recs[b].start; });
    uint64_t prev_end = 0;
    for (const std::size_t i : idx) {
      const uint64_t from = std::max(recs[i].start, prev_end);
      if (recs[i].end > from) s.own_full[full_name(recs[i].name)] += double(recs[i].end - from) * 1e-3;
      prev_end = std::max(prev_end, recs[i].end);
    }
  }
  return s;
}
}  // namespace prof

enum class Mode { Greedy, Sampled, Mixed };

struct RowStats {
  int steps = 0, token_mismatch = 0, argmax_mismatch = 0;
  float max_abs = 0.0f;           // max |logit_batched - logit_ref|
  float min_gap_at_mismatch = 1e30f;  // ref top-2 gap where the argmax differed
};

std::vector<int32_t> make_prompt(int32_t n, uint32_t seed) {
  std::vector<int32_t> p(static_cast<std::size_t>(n));
  uint32_t x = seed * 2654435761u + 12345u;
  for (auto& t : p) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    t = 1000 + int32_t(x % 60000u);
  }
  return p;
}

k::SamplingConfig config_for(Mode mode, int32_t b) {
  k::SamplingConfig c{};
  const bool sampled = mode == Mode::Sampled || (mode == Mode::Mixed && (b % 2) == 1);
  if (sampled) {
    c.temperature      = 0.8f;
    c.top_k            = 20;
    c.top_p            = 0.95f;
    c.presence_penalty = 0.3f;
    c.seed             = 1000ull + uint64_t(b);
  }
  return c;
}

void argmax_gap(const float* l, int32_t n, int32_t* best, float* gap) {
  int32_t i0 = 0;
  float v0 = -INFINITY, v1 = -INFINITY;
  for (int32_t i = 0; i < n; ++i) {
    if (l[i] > v0) {
      v1 = v0;
      v0 = l[i];
      i0 = i;
    } else if (l[i] > v1) {
      v1 = l[i];
    }
  }
  *best = i0;
  *gap  = v0 - v1;
}

// draft_stream >= 0: the slot draws its draft uniforms from that stream (a reference slot replaying
// sequence b uses stream b, the batched slot b's own stream).
void prefill_slot(ModelRuntime& rt, StepRunner& steps, int32_t slot, const std::vector<int32_t>& prompt,
                  const k::SamplingConfig& cfg, int32_t* first, int32_t draft_stream = -1) {
  rt.bind_slot(slot);
  steps.bind_slot(slot);
  if (draft_stream >= 0) rt.set_draft_stream(uint32_t(draft_stream));
  steps.set_sampling(cfg);
  rt.reset_sequence();
  rt.reset_dflash_supplement(prompt);
  rt.prefill(prompt);
  const StepResult r = steps.first_token(int32_t(prompt.size()));
  *first             = r.licensed[0];
}

int run_check(ModelRuntime& rt, StepRunner& steps, BatchRunner& batch, int32_t B, int32_t n_steps,
              int32_t prompt_len, Mode mode, bool dflash) {
  const char* mode_name = mode == Mode::Greedy ? "greedy" : mode == Mode::Sampled ? "sampled" : "mixed";
  const int32_t V       = dims::kVocab;
  std::vector<int32_t> anchor(static_cast<std::size_t>(B)), start(static_cast<std::size_t>(B));
  for (int32_t b = 0; b < B; ++b) {
    const auto prompt = make_prompt(prompt_len + 37 * b, uint32_t(b + 1));
    const auto cfg    = config_for(mode, b);
    int32_t f_bat = 0, f_ref = 0;
    prefill_slot(rt, steps, b, prompt, cfg, &f_bat);
    prefill_slot(rt, steps, B + b, prompt, cfg, &f_ref, b);
    if (f_bat != f_ref) std::printf("  row %d: first tokens differ (%d vs %d)\n", b, f_bat, f_ref);
    anchor[std::size_t(b)] = f_ref;
    start[std::size_t(b)]  = int32_t(prompt.size());
  }
  std::vector<float> ref_logits(std::size_t(B) * V), bat_logits(std::size_t(B) * V);
  std::vector<int32_t> ref_tok(static_cast<std::size_t>(B));
  std::vector<RowStats> st(static_cast<std::size_t>(B));
  const bool compare_logits = !dflash;
  for (int32_t i = 0; i < n_steps; ++i) {
    for (int32_t b = 0; b < B; ++b) {
      rt.bind_slot(B + b);
      steps.bind_slot(B + b);
      const StepResult r = steps.step(anchor[std::size_t(b)], {});
      ref_tok[std::size_t(b)] = r.licensed[0];
      if (compare_logits) {
        CUDA_CHECK(cudaMemcpy(ref_logits.data() + std::size_t(b) * V, rt.ws().logits,
                              sizeof(float) * V, cudaMemcpyDeviceToHost));
      }
    }
    std::vector<BatchRow> rows(static_cast<std::size_t>(B));
    for (int32_t b = 0; b < B; ++b) rows[std::size_t(b)] = {b, anchor[std::size_t(b)]};
    const BatchStepResult br = batch.step(rows);
    if (compare_logits) {
      CUDA_CHECK(cudaMemcpy(bat_logits.data(), rt.ws().logits, sizeof(float) * B * V,
                            cudaMemcpyDeviceToHost));
    }
    for (int32_t b = 0; b < B; ++b) {
      RowStats& s = st[std::size_t(b)];
      ++s.steps;
      if (br.tokens[b] != ref_tok[std::size_t(b)]) ++s.token_mismatch;
      if (compare_logits) {
        const float* lr = ref_logits.data() + std::size_t(b) * V;
        const float* lb = bat_logits.data() + std::size_t(b) * V;
        for (int32_t v = 0; v < V; ++v) s.max_abs = std::max(s.max_abs, std::fabs(lr[v] - lb[v]));
        int32_t ar = 0, ab = 0;
        float gr = 0, gb = 0;
        argmax_gap(lr, V, &ar, &gr);
        argmax_gap(lb, V, &ab, &gb);
        if (ar != ab) {
          ++s.argmax_mismatch;
          s.min_gap_at_mismatch = std::min(s.min_gap_at_mismatch, gr);
        }
      }
      anchor[std::size_t(b)] = ref_tok[std::size_t(b)];  // teacher forcing on the reference
    }
  }
  int total_mismatch = 0;
  for (int32_t b = 0; b < B; ++b) {
    const RowStats& s = st[std::size_t(b)];
    total_mismatch += s.token_mismatch;
    std::printf("  %s B=%d row %d: %d steps, token mismatches %d", mode_name, B, b, s.steps,
                s.token_mismatch);
    if (compare_logits) {
      std::printf(", max|dlogit| %.3g, argmax mismatches %d", double(s.max_abs), s.argmax_mismatch);
      if (s.argmax_mismatch > 0) std::printf(" (min ref top-2 gap %.3g)", double(s.min_gap_at_mismatch));
    }
    std::printf("\n");
  }
  if (dflash) {
    // Every ring row written since the prompt: positions start .. start + n_steps (the last
    // anchor's row is written by the next step, so compare up to start + n_steps - 1).
    std::vector<__nv_bfloat16> rb(static_cast<std::size_t>(k::kDflashKvDim)),
        rr(static_cast<std::size_t>(k::kDflashKvDim));
    for (int32_t b = 0; b < B; ++b) {
      float max_abs = 0, max_ref = 0;
      int64_t differing = 0, total = 0;
      const ModelState& sb = rt.slot_state(b);
      const ModelState& sr = rt.slot_state(B + b);
      for (int32_t l = 0; l < k::kDflashNumTaps; ++l) {
        for (int kv = 0; kv < 2; ++kv) {
          const __nv_bfloat16* pb = kv == 0 ? sb.dflash_k_ring(l) : sb.dflash_v_ring(l);
          const __nv_bfloat16* pr = kv == 0 ? sr.dflash_k_ring(l) : sr.dflash_v_ring(l);
          for (int32_t p = start[std::size_t(b)] - 1; p < start[std::size_t(b)] + n_steps; ++p) {
            const std::size_t off = std::size_t(p & (k::kDflashRingCapacity - 1)) * k::kDflashKvDim;
            CUDA_CHECK(cudaMemcpy(rb.data(), pb + off, sizeof(__nv_bfloat16) * k::kDflashKvDim,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(rr.data(), pr + off, sizeof(__nv_bfloat16) * k::kDflashKvDim,
                                  cudaMemcpyDeviceToHost));
            for (int32_t d = 0; d < k::kDflashKvDim; ++d) {
              const float x = __bfloat162float(rb[std::size_t(d)]);
              const float y = __bfloat162float(rr[std::size_t(d)]);
              max_abs       = std::max(max_abs, std::fabs(x - y));
              max_ref       = std::max(max_ref, std::fabs(y));
              differing += x != y;
              ++total;
            }
          }
        }
      }
      std::printf("  dflash ring row %d: %lld/%lld values differ, max|d| %.3g (max|ref| %.3g)\n", b,
                  static_cast<long long>(differing), static_cast<long long>(total), double(max_abs),
                  double(max_ref));
    }
  }
  return total_mismatch;
}

void run_timing(ModelRuntime& rt, StepRunner& steps, BatchRunner& batch, int32_t B, int32_t iters) {
  std::vector<int32_t> anchor(static_cast<std::size_t>(2 * B));
  for (int32_t s = 0; s < 2 * B; ++s) {
    const auto prompt = make_prompt(512, uint32_t(100 + s));
    prefill_slot(rt, steps, s, prompt, k::SamplingConfig{}, &anchor[std::size_t(s)]);
  }
  double serial = 0, batched = 0;
  for (int32_t i = 0; i < iters + 4; ++i) {
    double t_ser = 0;
    for (int32_t b = 0; b < B; ++b) {
      rt.bind_slot(B + b);
      steps.bind_slot(B + b);
      const StepResult r = steps.step(anchor[std::size_t(B + b)], {});
      anchor[std::size_t(B + b)] = r.licensed[0];
      t_ser += r.seconds;
    }
    std::vector<BatchRow> rows(static_cast<std::size_t>(B));
    for (int32_t b = 0; b < B; ++b) rows[std::size_t(b)] = {b, anchor[std::size_t(b)]};
    const BatchStepResult br = batch.step(rows);
    for (int32_t b = 0; b < B; ++b) anchor[std::size_t(b)] = br.tokens[b];
    if (i >= 4) {
      serial += t_ser;
      batched += br.seconds;
    }
  }
  std::printf("  timing B=%d: %d serial StepRunner steps %.1f us, one batched step %.1f us "
              "(%.2fx)\n", B, B, serial / iters * 1e6, batched / iters * 1e6, serial / batched);
}

// ---------------------------------------------------------------------------------------------
// Batched verify (stage 2C). Sequences 0..N-1 live in slots 0..N-1 ("bat") and again in slots
// N..2N-1 ("ref"). ref always runs StepRunner::step; bat runs a list of phases, each either StepRunner
// over the first `active` sequences or BatchRunner::verify over them at width W. Each round both
// sides offer the first k of their own previous DFlash2 drafts (k = (round + b) % W, varying per
// round and sequence). No teacher forcing: the first difference per sequence is reported.
//
// 2.1's small-T dense kernels share per-token FP32 arithmetic only within T <= 4 (SIMT/GEMV);
// several shapes (DFlash fc [2048 x 10240], shared-expert SwiGLU, QSA o_proj) switch to a K-split
// MMA for T = 5..8. So:
//   strict set: every forward has <= 4 rows on both sides. bat must equal ref exactly (committed
//     tokens, next drafts, draft confidences); only the LM head (GEMV at T = 1, K-split above)
//     differs, by ~1e-6 in the logits, which could flip a token only at an exact near-tie.
//   wide set: the batched phases run 8..32 rows while ref runs k + 1 <= W, so the drafter context
//     (fc at 8+ rows) and the target differ by float rounding (K-split MMA at 5..16 rows, tiled
//     GEMM above): draft confidences drift and the draft lists diverge. Greedy sequences must still commit the same token stream (barring
//     near-ties of the target); sampled sequences are only reported.
// A greedy wide-set stream may split where the reference's top-1 and top-2 logits are closer than
// this. The 8..32-row forwards round differently (draft confidences drift ~1e-3 relative in one
// step, and the KV cache drifts with them); measured 2026-12-19 on the random-token prompts with
// --B 8: splits at gaps 0.0005..0.20 on the first step after the prompt and up to 0.34 a few tokens
// later. A state or indexing bug shows up as splits on confident tokens (gaps of several logits).
constexpr float kNearTieLogitGap = 0.5f;

struct SeqSide {
  int32_t anchor = 0;
  std::vector<int32_t> drafts;  // previous result's DFlash2 drafts
  std::vector<int32_t> stream;  // committed tokens
  std::vector<float> gap;       // target top-1 minus top-2 logit of each committed token (StepRunner)
  int64_t tokens = 0;
};

struct VerifyPhase {
  int32_t active = 1;
  int32_t W      = 4;
  bool batched   = false;
};

void take_result(SeqSide& side, const StepResult& r) {
  side.anchor = r.licensed[r.count - 1];
  side.drafts.assign(r.mtp_drafts, r.mtp_drafts + r.mtp_count);
  side.stream.insert(side.stream.end(), r.licensed, r.licensed + r.count);
  side.gap.insert(side.gap.end(), r.target_gap, r.target_gap + r.count);
  side.tokens += r.count;
}

bool same_result(const StepResult& a, const StepResult& b) {
  if (a.count != b.count || a.accepted != b.accepted || a.mtp_count != b.mtp_count) return false;
  for (int32_t i = 0; i < a.count; ++i) {
    if (a.licensed[i] != b.licensed[i]) return false;
  }
  for (int32_t i = 0; i < a.mtp_count; ++i) {
    if (a.mtp_drafts[i] != b.mtp_drafts[i] || a.mtp_conf[i] != b.mtp_conf[i] ||
        a.mtp_conf_expected[i] != b.mtp_conf_expected[i]) {
      return false;
    }
  }
  return true;
}

int run_verify_check(ModelRuntime& rt, StepRunner& steps, BatchRunner& batch, int32_t phase_rounds,
                     int32_t prompt_len, Mode mode, int32_t N, std::span<const VerifyPhase> phases,
                     bool strict) {
  const char* mode_name = mode == Mode::Greedy ? "greedy" : mode == Mode::Sampled ? "sampled" : "mixed";
  const char* set_name  = strict ? "strict" : "wide";
  // Slot b (batched side) and slot N + b (StepRunner reference) take the same steps in the same
  // order, the draft RNG counter is per slot (ModelRuntime::next_seq) and slot N + b uses slot b's
  // draft stream, so their sampled drafts use the same seq values and sampled results can be
  // compared exactly.
  std::vector<SeqSide> bat(N), ref(N);
  std::vector<bool> greedy(N, false);
  for (int32_t b = 0; b < N; ++b) {
    const auto prompt = make_prompt(prompt_len + 41 * b, uint32_t(7 * b + 3));
    k::SamplingConfig cfg = config_for(mode, b);
    if (mode != Mode::Greedy && (b % 2) == 1) cfg.temperature = 1.0f;  // card-like rows
    greedy[std::size_t(b)] = cfg.temperature <= 0.0f;
    int32_t f_bat = 0, f_ref = 0;
    prefill_slot(rt, steps, b, prompt, cfg, &f_bat);
    bat[std::size_t(b)].anchor = f_bat;
    prefill_slot(rt, steps, N + b, prompt, cfg, &f_ref, b);
    ref[std::size_t(b)].anchor = f_ref;
    if (f_bat != f_ref) std::printf("  seq %d: first tokens differ\n", b);
  }
  std::vector<int32_t> first_diff(N, -1);
  std::vector<float> conf_drift(N, 0.0f);  // max |conf| difference while the draft lists agree
  int32_t batched_rounds = 0;
  const auto n_phases = static_cast<int32_t>(phases.size());
  for (int32_t round = 0; round < n_phases * phase_rounds; ++round) {
    const int32_t phase    = round / phase_rounds;
    const VerifyPhase& ph  = phases[std::size_t(phase)];
    const int32_t active   = ph.active;
    const int32_t W        = ph.W;
    std::vector<StepResult> rref(N), rbat(N);
    std::vector<int32_t> kk(N, 0);
    for (int32_t b = 0; b < active; ++b) {
      SeqSide& r = ref[std::size_t(b)];
      kk[std::size_t(b)] = std::min<int32_t>((round + b) % W, int32_t(r.drafts.size()));
      rt.bind_slot(N + b);
      steps.bind_slot(N + b);
      rref[std::size_t(b)] =
          steps.step(r.anchor, std::span<const int32_t>(r.drafts.data(), std::size_t(kk[std::size_t(b)])), true);
    }
    if (ph.batched) {
      std::vector<BatchVerifyEntry> entries(static_cast<std::size_t>(active));
      for (int32_t b = 0; b < active; ++b) {
        SeqSide& x          = bat[std::size_t(b)];
        BatchVerifyEntry& e = entries[std::size_t(b)];
        e.slot              = b;
        e.anchor            = x.anchor;
        e.k                 = std::min<int32_t>(kk[std::size_t(b)], int32_t(x.drafts.size()));
        std::copy_n(x.drafts.begin(), e.k, e.drafts);
        e.dflash_drafts = true;
      }
      const BatchVerifyResult vr = batch.verify(entries, W);
      for (int32_t b = 0; b < active; ++b) rbat[std::size_t(b)] = vr.results[b];
      ++batched_rounds;
    } else {
      for (int32_t b = 0; b < active; ++b) {
        SeqSide& x = bat[std::size_t(b)];
        rt.bind_slot(b);
        steps.bind_slot(b);
        const int32_t kb = std::min<int32_t>(kk[std::size_t(b)], int32_t(x.drafts.size()));
        rbat[std::size_t(b)] =
            steps.step(x.anchor, std::span<const int32_t>(x.drafts.data(), std::size_t(kb)), true);
      }
    }
    for (int32_t b = 0; b < active; ++b) {
      const StepResult& x = rbat[std::size_t(b)];
      const StepResult& y = rref[std::size_t(b)];
      if (first_diff[std::size_t(b)] < 0 && !same_result(x, y)) {
        first_diff[std::size_t(b)] = round;
        std::printf("  %s %s seq %d: first difference at round %d (phase %d: %s %dx%d, k %d): "
                    "count %d/%d, last token %d/%d\n",
                    set_name, mode_name, b, round, phase, ph.batched ? "verify" : "StepRunner",
                    active, W, kk[std::size_t(b)], x.count, y.count, x.licensed[x.count - 1],
                    y.licensed[y.count - 1]);
        std::printf("    accepted %d/%d, drafts %d/%d:", x.accepted, y.accepted, x.mtp_count,
                    y.mtp_count);
        for (int32_t i = 0; i < std::max(x.mtp_count, y.mtp_count); ++i) {
          std::printf(" [%d] %d/%d conf %.6g/%.6g", i, x.mtp_drafts[i], y.mtp_drafts[i],
                      double(x.mtp_conf[i]), double(y.mtp_conf[i]));
        }
        std::printf("\n");
      }
      // Drift of the draft confidences while both sides still offer the same drafts.
      if (x.count == y.count && x.mtp_count == y.mtp_count &&
          std::equal(x.licensed, x.licensed + x.count, y.licensed) &&
          std::equal(x.mtp_drafts, x.mtp_drafts + x.mtp_count, y.mtp_drafts)) {
        for (int32_t i = 0; i < x.mtp_count; ++i) {
          conf_drift[std::size_t(b)] =
              std::max(conf_drift[std::size_t(b)], std::fabs(x.mtp_conf[i] - y.mtp_conf[i]));
        }
      }
      take_result(bat[std::size_t(b)], x);
      take_result(ref[std::size_t(b)], y);
    }
  }
  int diffs = 0;
  for (int32_t b = 0; b < N; ++b) {
    const SeqSide& x = bat[std::size_t(b)];
    const SeqSide& y = ref[std::size_t(b)];
    const std::size_t common = std::min(x.stream.size(), y.stream.size());
    const std::size_t same =
        std::size_t(std::mismatch(x.stream.begin(), x.stream.begin() + std::ptrdiff_t(common),
                                  y.stream.begin()).first - x.stream.begin());
    const bool identical = first_diff[std::size_t(b)] < 0;
    // A greedy stream may split only where the reference's top two logits nearly tie.
    const float split_gap = same < common ? y.gap[same] : 0.0f;
    const bool stream_ok  = same == common || split_gap < kNearTieLogitGap;
    if (strict) {
      diffs += !identical;
    } else if (greedy[std::size_t(b)]) {
      diffs += !stream_ok;
    }
    if (same < common) {
      std::printf("  %s %s verify seq %d: streams split at token %zu (%d/%d), reference top-2 logit "
                  "gap %.4f%s\n",
                  set_name, mode_name, b, same, x.stream[same], y.stream[same], double(split_gap),
                  greedy[std::size_t(b)] ? (stream_ok ? " (near-tie)" : " (NOT a near-tie)") : "");
    }
    std::printf("  %s %s verify seq %d (%s): %lld/%lld tokens, %s; token stream %zu/%zu identical%s; "
                "max conf drift %.3g\n",
                set_name, mode_name, b, greedy[std::size_t(b)] ? "greedy" : "sampled",
                static_cast<long long>(x.tokens), static_cast<long long>(y.tokens),
                identical ? "identical to StepRunner (tokens, drafts, conf)" : "differs", same,
                common, !strict && !greedy[std::size_t(b)] ? " (sampled: report only)" : "",
                double(conf_drift[std::size_t(b)]));
  }
  std::printf("  %s %s verify: %d batched rounds\n", set_name, mode_name, batched_rounds);
  return diffs;
}

void run_verify_timing(ModelRuntime& rt, StepRunner& steps, BatchRunner& batch, int32_t B, int32_t W,
                       int32_t iters) {
  std::vector<SeqSide> side(static_cast<std::size_t>(2 * B));
  for (int32_t sl = 0; sl < 2 * B; ++sl) {
    const auto prompt = make_prompt(512, uint32_t(200 + sl % B));
    k::SamplingConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_p       = 0.95f;
    cfg.top_k       = 20;
    cfg.seed        = 77 + uint64_t(sl);
    int32_t first   = 0;
    prefill_slot(rt, steps, sl, prompt, cfg, &first);
    side[std::size_t(sl)].anchor = first;
  }
  double serial = 0, batched = 0;
  int64_t tok_serial = 0, tok_batched = 0;
  for (int32_t i = 0; i < iters + 4; ++i) {
    double t_ser = 0;
    int64_t n_ser = 0;
    for (int32_t b = 0; b < B; ++b) {
      SeqSide& x = side[std::size_t(B + b)];
      rt.bind_slot(B + b);
      steps.bind_slot(B + b);
      const int32_t kb = std::min<int32_t>(W - 1, int32_t(x.drafts.size()));
      const StepResult r =
          steps.step(x.anchor, std::span<const int32_t>(x.drafts.data(), std::size_t(kb)), true);
      take_result(x, r);
      t_ser += r.seconds;
      n_ser += r.count;
    }
    std::vector<BatchVerifyEntry> entries(static_cast<std::size_t>(B));
    for (int32_t b = 0; b < B; ++b) {
      SeqSide& x = side[std::size_t(b)];
      BatchVerifyEntry& e = entries[std::size_t(b)];
      e.slot   = b;
      e.anchor = x.anchor;
      e.k      = std::min<int32_t>(W - 1, int32_t(x.drafts.size()));
      std::copy_n(x.drafts.begin(), e.k, e.drafts);
      e.dflash_drafts = true;
    }
    const BatchVerifyResult vr = batch.verify(entries, W);
    int64_t n_bat = 0;
    for (int32_t b = 0; b < B; ++b) {
      take_result(side[std::size_t(b)], vr.results[b]);
      n_bat += vr.results[b].count;
    }
    if (i >= 4) {
      serial += t_ser;
      batched += vr.seconds;
      tok_serial += n_ser;
      tok_batched += n_bat;
    }
  }
  const double draft_ms = batch.time_drafting(B, W, 50, batch.batched_drafting());
  std::printf("  verify timing B=%d W=%d: %d serial StepRunner steps %.1f us (%.2f tok/ms), one "
              "batched verify %.1f us (%.2f tok/ms), %.2fx; drafting %d entries %.1f us (%s)\n",
              B, W, B, serial / iters * 1e6, double(tok_serial) / (serial * 1e3),
              batched / iters * 1e6, double(tok_batched) / (batched * 1e3),
              (double(tok_batched) / batched) / (double(tok_serial) / serial), B, draft_ms * 1e3,
              batch.batched_drafting() ? "batched" : "entry by entry");
}

// --profile: B slots at --prompt-len context, `rounds` batched verify rounds of width W (each
// with its drafting), kernel time per category from CUPTI; then the drafting alone.
void run_profile(ModelRuntime& rt, StepRunner& steps, BatchRunner& batch, int32_t B, int32_t W,
                 int32_t rounds, int32_t prompt_len) {
  std::vector<SeqSide> side(static_cast<std::size_t>(B));
  for (int32_t sl = 0; sl < B; ++sl) {
    const auto prompt = make_prompt(prompt_len + 37 * sl, uint32_t(300 + sl));
    k::SamplingConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_p       = 0.95f;
    cfg.top_k       = 20;
    cfg.seed        = 91 + uint64_t(sl);
    int32_t first   = 0;
    prefill_slot(rt, steps, sl, prompt, cfg, &first);
    side[std::size_t(sl)].anchor = first;
  }
  double launch_call = 0, ple_host = 0;
  auto round = [&](double* wall, double* gpu_wall, int64_t* toks) {
    std::vector<BatchVerifyEntry> entries(static_cast<std::size_t>(B));
    for (int32_t b = 0; b < B; ++b) {
      SeqSide& x          = side[std::size_t(b)];
      BatchVerifyEntry& e = entries[std::size_t(b)];
      e.slot              = b;
      e.anchor            = x.anchor;
      e.k                 = std::min<int32_t>(W - 1, int32_t(x.drafts.size()));
      std::copy_n(x.drafts.begin(), e.k, e.drafts);
      e.dflash_drafts = true;
    }
    const auto t0              = std::chrono::steady_clock::now();
    const BatchVerifyResult vr = batch.verify(entries, W);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    for (int32_t b = 0; b < B; ++b) {
      take_result(side[std::size_t(b)], vr.results[b]);
      *toks += vr.results[b].count;
    }
    *wall += dt;
    *gpu_wall += vr.seconds;
    launch_call += vr.launch_seconds;
    ple_host += vr.ple_seconds;
  };
  double wall = 0, gpu_wall = 0;
  int64_t toks = 0;
  for (int32_t i = 0; i < 6; ++i) round(&wall, &gpu_wall, &toks);
  if (!prof::g_enabled) {
    // Before CUPTI is attached (it can slow graph launches): plain round times.
    wall = gpu_wall = launch_call = ple_host = 0;
    toks                                     = 0;
    for (int32_t i = 0; i < rounds; ++i) round(&wall, &gpu_wall, &toks);
    std::printf("profile B=%d W=%d without CUPTI: %.1f us/round wall, %.1f us/round launch to sync "
                "(graph launch call %.1f us, host PLE rows staged at %.1f us), %.2f tokens/round, "
                "%.0f tok/s\n",
                B, W, wall / rounds * 1e6, gpu_wall / rounds * 1e6, launch_call / rounds * 1e6,
                ple_host / rounds * 1e6, double(toks) / rounds, double(toks) / wall);
    prof::enable();
    for (int32_t i = 0; i < 4; ++i) round(&wall, &gpu_wall, &toks);
  }
  wall = gpu_wall = 0;
  toks            = 0;
  prof::reset();
  for (int32_t i = 0; i < rounds; ++i) round(&wall, &gpu_wall, &toks);
  const std::vector<prof::Rec> round_recs = prof::take();
  const std::vector<prof::Rec> api         = prof::take_api();
  const prof::Summary all                  = prof::summarize(round_recs);
  constexpr int32_t kDraftIters = 40;
  const double draft_ms        = batch.time_drafting(B, W, kDraftIters, batch.batched_drafting());
  // time_drafting launches its graph kDraftIters + 1 times; capture a second, clean run.
  prof::reset();
  (void)batch.time_drafting(B, W, kDraftIters, batch.batched_drafting());
  const prof::Summary dr = prof::summarize(prof::take());
  const double nd        = kDraftIters + 1;
  const double R         = rounds;
  std::printf("profile B=%d W=%d ctx~%d: %.1f us/round wall (verify() call), %.1f us/round launch to "
              "sync, GPU busy %.1f us/round, kernel sum %.1f us/round, %.0f kernels/round; %.2f "
              "tokens/round, %.0f tok/s; drafting alone %.1f us (GPU busy %.1f us)\n",
              B, W, prompt_len, wall / R * 1e6, gpu_wall / R * 1e6, all.busy_us / R, all.sum_us / R,
              double(round_recs.size()) / R, double(toks) / R, double(toks) / wall, draft_ms * 1e3,
              dr.busy_us / nd);
  // Drafter kernels inside a round = the drafting-alone capture per launch (its dense projections
  // run the same FP8 kernels as the model, so they are moved out of "dense" by name).
  std::map<std::string, double> cat;
  for (const auto& [c, us] : all.by_cat) cat[c] += us / R;
  double drafter_total = 0;
  for (const auto& [name, v] : dr.by_kernel) {
    const double per = v.first / nd;
    drafter_total += per;
    cat[prof::category(name)] -= per;
  }
  cat["drafter"] += drafter_total;
  std::printf("  %-14s %9s %6s\n", "category", "us/round", "share");
  std::vector<std::pair<double, std::string>> order;
  for (const auto& [c, us] : cat) order.emplace_back(us, c);
  std::sort(order.rbegin(), order.rend());
  for (const auto& [us, c] : order) {
    std::printf("  %-14s %9.1f %5.1f%%\n", c.c_str(), us, 100.0 * us / (all.busy_us / R));
  }
  std::vector<std::pair<double, std::string>> ks;
  for (const auto& [name, v] : all.by_kernel) ks.emplace_back(v.first, name);
  std::sort(ks.rbegin(), ks.rend());
  std::printf("  top kernels (us/round, launches/round, category):\n");
  for (std::size_t i = 0; i < ks.size() && i < 32; ++i) {
    const auto& v = all.by_kernel.at(ks[i].second);
    std::printf("    %8.1f %6.1f  %-13s %s\n", ks[i].first / R, double(v.second) / R,
                prof::category(ks[i].second), ks[i].second.c_str());
  }
  std::printf("  top kernel instances (us/round, launches/round, own us/launch):\n");
  std::vector<std::pair<double, std::string>> fk;
  for (const auto& [name, v] : all.by_full) fk.emplace_back(v.first, name);
  std::sort(fk.rbegin(), fk.rend());
  for (std::size_t i = 0; i < fk.size() && i < 40; ++i) {
    const auto& v = all.by_full.at(fk[i].second);
    std::printf("    %8.1f %6.1f %7.2f  %s\n", fk[i].first / R, double(v.second) / R,
                (all.own_full.count(fk[i].second) ? all.own_full.at(fk[i].second) : 0.0) /
                    double(v.second),
                fk[i].second.c_str());
  }
  // Expert-grouped MoE work list of the last layer of the last verify step (B x W > 8 rows).
  if (const auto& g = rt.ws().moe_grouped; g.n_items != nullptr && B * W > 8) {
    int32_t n_items = 0;
    std::vector<int32_t> idx(std::size_t(B * W) * 8);
    CUDA_CHECK(cudaMemcpy(&n_items, g.n_items, sizeof(n_items), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(idx.data(), g.idx, idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::set<int32_t> used(idx.begin(), idx.end());
    std::printf("  moe last layer: %d rows, %zu distinct experts, %d work items\n", B * W,
                used.size(), n_items);
  }
  std::printf("  drafting-alone kernels (us/launch, launches/launch):\n");
  std::vector<std::pair<double, std::string>> dk;
  for (const auto& [name, v] : dr.by_full) dk.emplace_back(v.first, name);
  std::sort(dk.rbegin(), dk.rend());
  for (std::size_t i = 0; i < dk.size() && i < 24; ++i) {
    const auto& v = dr.by_full.at(dk[i].second);
    std::printf("    %8.1f %6.1f  %s\n", dk[i].first / nd, double(v.second) / nd, dk[i].second.c_str());
  }
  double idle = 0;
  for (const auto& [name, v] : all.gaps) idle += v.first;
  std::printf("  idle gaps inside rounds: %.1f us/round; largest (us/round, count/round):\n", idle / R);
  std::vector<std::pair<double, std::string>> gk;
  for (const auto& [name, v] : all.gaps) gk.emplace_back(v.first, name);
  std::sort(gk.rbegin(), gk.rend());
  for (std::size_t i = 0; i < gk.size() && i < 12; ++i) {
    const auto& v = all.gaps.at(gk[i].second);
    std::printf("    %8.1f %6.1f  %s\n", gk[i].first / R, double(v.second) / R, gk[i].second.c_str());
  }
  if (!api.empty()) {
    std::map<std::string, std::pair<double, int64_t>> by_api;
    for (const prof::Rec& a : api) {
      auto& v = by_api[a.name];
      v.first += double(a.end - a.start) * 1e-3;
      v.second += 1;
    }
    std::printf("  runtime API (us/round, calls/round):\n");
    std::vector<std::pair<double, std::string>> ak;
    for (const auto& [name, v] : by_api) ak.emplace_back(v.first, name);
    std::sort(ak.rbegin(), ak.rend());
    for (std::size_t i = 0; i < ak.size() && i < 10; ++i) {
      const auto& v = by_api.at(ak[i].second);
      std::printf("    %8.1f %6.1f  %s\n", ak[i].first / R, double(v.second) / R, ak[i].second.c_str());
    }
    // Graph launch call vs the first kernel that starts after it.
    std::vector<uint64_t> starts;
    for (const prof::Rec& r : round_recs) starts.push_back(r.start);
    std::sort(starts.begin(), starts.end());
    double lag = 0, dur = 0;
    int n = 0;
    for (const prof::Rec& a : api) {
      if (a.name.find("GraphLaunch") == std::string::npos) continue;
      const auto it = std::lower_bound(starts.begin(), starts.end(), a.start);
      if (it == starts.end()) continue;
      lag += double(*it - a.start) * 1e-3;
      dur += double(a.end - a.start) * 1e-3;
      ++n;
    }
    if (n > 0) {
      std::printf("  cudaGraphLaunch: %d calls, %.1f us each, first kernel %.1f us after the call\n",
                  n, dur / n, lag / n);
    }
    // The same for StepRunner (2.1's single-sequence step) on slot 0 at width W.
    SeqSide& x = side[0];
    for (int32_t i = 0; i < 4; ++i) {
      rt.bind_slot(0);
      steps.bind_slot(0);
      const int32_t kb = std::min<int32_t>(W - 1, int32_t(x.drafts.size()));
      take_result(x, steps.step(x.anchor, std::span<const int32_t>(x.drafts.data(), std::size_t(kb)), true));
    }
    prof::reset();
    double step_secs = 0;
    for (int32_t i = 0; i < 20; ++i) {
      const int32_t kb = std::min<int32_t>(W - 1, int32_t(x.drafts.size()));
      const StepResult r =
          steps.step(x.anchor, std::span<const int32_t>(x.drafts.data(), std::size_t(kb)), true);
      step_secs += r.seconds;
      take_result(x, r);
    }
    const std::vector<prof::Rec> step_recs = prof::take();
    const std::vector<prof::Rec> step_api  = prof::take_api();
    std::vector<uint64_t> ss;
    for (const prof::Rec& r : step_recs) ss.push_back(r.start);
    std::sort(ss.begin(), ss.end());
    double slag = 0, sdur = 0;
    int sn = 0;
    for (const prof::Rec& a : step_api) {
      if (a.name.find("GraphLaunch") == std::string::npos) continue;
      const auto it = std::lower_bound(ss.begin(), ss.end(), a.start);
      if (it == ss.end()) continue;
      slag += double(*it - a.start) * 1e-3;
      sdur += double(a.end - a.start) * 1e-3;
      ++sn;
    }
    const prof::Summary st = prof::summarize(step_recs);
    std::printf("  StepRunner step W=%d: %.1f us/step, GPU busy %.1f us/step, %zu kernels/step; "
                "%d graph launches, %.1f us each, first kernel %.1f us after the call\n",
                W, step_secs / 20 * 1e6, st.busy_us / 20, step_recs.size() / 20, sn,
                sn ? sdur / sn : 0.0, sn ? slag / sn : 0.0);
  }
  if (std::getenv("QWENGINE_PROFILE_FULL") != nullptr) {
    std::printf("  round kernels by instance (us/round, launches/round):\n");
    std::vector<std::pair<double, std::string>> fk;
    for (const auto& [name, v] : all.by_full) fk.emplace_back(v.first, name);
    std::sort(fk.rbegin(), fk.rend());
    for (std::size_t i = 0; i < fk.size() && i < 40; ++i) {
      const auto& v = all.by_full.at(fk[i].second);
      std::printf("    %8.1f %6.1f  %s\n", fk[i].first / R, double(v.second) / R, fk[i].second.c_str());
    }
  }
}

// Batched drafter check: after each batched verify round (entries in a scrambled slot order,
// unequal ring fill, slots crossing and beyond the 2048-row ring, greedy and sampled rows), the
// batched drafter must reproduce the entry-by-entry drafter's drafts and draft distributions
// bit for bit on that round's inputs. Then times both for B = 1..8.
int run_draft_check(ModelRuntime& rt, StepRunner& steps, BatchRunner& batch, int32_t rounds) {
  constexpr int32_t N = 8;
  const int32_t lens[N] = {130, 2044, 700, 3000, 1900, 2040, 64, 4100};
  std::vector<SeqSide> side(N);
  for (int32_t sl = 0; sl < N; ++sl) {
    k::SamplingConfig cfg = config_for(Mode::Mixed, sl);
    if (sl == 3 || sl == 7) cfg.temperature = 1.0f;
    prefill_slot(rt, steps, sl, make_prompt(lens[sl], uint32_t(31 * sl + 5)), cfg,
                 &side[std::size_t(sl)].anchor);
  }
  const int32_t Bs[] = {8, 5, 3, 8, 2, 7, 4, 6, 1, 8};
  const int32_t Ws[] = {1, 4, 3, 2, 4, 1, 4, 3, 4, 4};
  uint32_t lcg = 12345;
  int64_t total_diff = 0;
  int32_t checked = 0;
  for (int32_t round = 0; round < rounds; ++round) {
    const int32_t B = Bs[round % 10];
    const int32_t W = std::min(Ws[round % 10], BatchRunner::kMaxVerifyRows / B);
    std::vector<int32_t> order(N);
    for (int32_t i = 0; i < N; ++i) order[std::size_t(i)] = i;
    for (int32_t i = N - 1; i > 0; --i) {  // Fisher-Yates with a fixed LCG: scrambled slots
      lcg = lcg * 1664525u + 1013904223u;
      std::swap(order[std::size_t(i)], order[std::size_t((lcg >> 8) % uint32_t(i + 1))]);
    }
    std::vector<BatchVerifyEntry> entries(static_cast<std::size_t>(B));
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sl    = order[std::size_t(b)];
      SeqSide& x          = side[std::size_t(sl)];
      BatchVerifyEntry& e = entries[std::size_t(b)];
      e.slot              = sl;
      e.anchor            = x.anchor;
      e.k                 = std::min<int32_t>(W - 1, int32_t(x.drafts.size()));
      std::copy_n(x.drafts.begin(), e.k, e.drafts);
      e.dflash_drafts = true;
    }
    const BatchVerifyResult vr = batch.verify(entries, W);
    std::string where;
    for (int32_t b = 0; b < B; ++b) {
      take_result(side[std::size_t(order[std::size_t(b)])], vr.results[b]);
      rt.bind_slot(order[std::size_t(b)]);
      where += " " + std::to_string(order[std::size_t(b)]) + "@" + std::to_string(rt.position());
    }
    const int64_t diff = batch.compare_drafting(B, W);
    total_diff += diff;
    ++checked;
    std::printf("  draft check round %d: B=%d W=%d slots@position%s: %s\n", round, B, W,
                where.c_str(), diff == 0 ? "batched == entry by entry" : "DIFFERS");
    if (diff != 0) std::printf("    %lld bytes differ\n", static_cast<long long>(diff));
  }
  for (int32_t B = 1; B <= N; ++B) {
    const double e_ms = batch.time_drafting(B, 1, 50, false);
    const double b_ms = batch.time_drafting(B, 1, 50, true);
    std::printf("  drafting B=%d: entry by entry %.1f us, batched %.1f us (%.2fx)\n", B,
                e_ms * 1e3, b_ms * 1e3, e_ms / b_ms);
  }
  std::printf("draft check: %d rounds, %lld differing bytes\n", checked,
              static_cast<long long>(total_diff));
  return total_diff == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    auto sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
    spdlog::set_default_logger(std::make_shared<spdlog::logger>("batch-check", std::move(sink)));
    RuntimeOptions opt;
    opt.max_context   = 8192;
    opt.prefill_chunk = 4096;
    opt.mtp           = false;
    int32_t max_b = 4, n_steps = 48, prompt_len = 300, iters = 30;
    bool graphs = true, verify = false, strict_only = false, draft_check = false;
    std::vector<std::pair<int32_t, int32_t>> profile_bw;  // --profile B:W[,B:W...]
    int32_t rounds = 12;
    for (int i = 1; i < argc; ++i) {
      const std::string_view a = argv[i];
      const auto next          = [&]() -> const char* {
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + std::string(a));
        return argv[++i];
      };
      if (a == "--model-dir") opt.model_dir = next();
      else if (a == "--dflash-dir") opt.dflash_dir = next();
      else if (a == "--ctx") opt.max_context = std::stoi(next());
      else if (a == "--B") max_b = std::stoi(next());
      else if (a == "--steps") n_steps = std::stoi(next());
      else if (a == "--prompt-len") prompt_len = std::stoi(next());
      else if (a == "--iters") iters = std::stoi(next());
      else if (a == "--no-graphs") graphs = false;
      else if (a == "--verify") verify = true;
      else if (a == "--strict-only") strict_only = true;
      else if (a == "--draft-check") draft_check = true;
      else if (a == "--profile") {
        std::string_view rest = next();
        while (!rest.empty()) {
          const std::size_t comma = rest.find(',');
          const std::string item(rest.substr(0, comma));
          rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
          int b = 0, w = 0;
          if (std::sscanf(item.c_str(), "%d:%d", &b, &w) != 2) throw std::invalid_argument("--profile B:W");
          profile_bw.emplace_back(b, w);
        }
      }
      else if (a == "--rounds") rounds = std::stoi(next());
      else if (a == "--kv") {
        const std::string_view v = next();
        if (v == "k8v8") opt.kv = k::QsaKvFormat::K8V8;
        else if (v == "k8v4") opt.kv = k::QsaKvFormat::K8V4;
        else if (v == "k4v4") opt.kv = k::QsaKvFormat::K4V4;
        else if (v == "bf16") opt.kv = k::QsaKvFormat::BF16;
        else throw std::invalid_argument("unknown --kv: " + std::string(v));
      } else {
        throw std::invalid_argument("unknown arg: " + std::string(a));
      }
    }
    if (max_b < 2 || max_b > kBatchMaxRows) throw std::invalid_argument("--B must be 2..8");
    opt.slots = 2 * max_b;
    ModelRuntime rt(opt);
    const bool dflash = rt.has_dflash();
    // Logit diagnostics (target top-2 gaps) let the verify check tell near-ties from differences.
    StepRunner steps(rt, graphs, false, /*logit_diagnostics=*/verify, dflash);
    BatchRunner batch(rt, steps, graphs);
    if (!profile_bw.empty()) {
      if (!dflash) throw std::invalid_argument("--profile needs --dflash-dir");
      std::printf("profile: ple %s, drafter %s, graphs %s\n", rt.ple_in_vram() ? "in VRAM" : "host",
                  batch.batched_drafting() ? "batched" : "entry by entry", graphs ? "on" : "off");
      for (const auto& [b, w] : profile_bw) {
        if (b < 1 || b > max_b || b * w > BatchRunner::kMaxVerifyRows) {
          throw std::invalid_argument("--profile: B <= --B and B * W <= 32");
        }
        run_profile(rt, steps, batch, b, w, rounds, prompt_len);
      }
      return 0;
    }
    if (draft_check) {
      if (!dflash) throw std::invalid_argument("--draft-check needs --dflash-dir");
      if (max_b < 8) throw std::invalid_argument("--draft-check needs --B 8");
      std::printf("draft check: %d rounds, graphs %s\n", rounds, graphs ? "on" : "off");
      return run_draft_check(rt, steps, batch, rounds) == 0 ? 0 : 3;
    }
    if (verify) {
      if (!dflash) throw std::invalid_argument("--verify needs --dflash-dir");
      if (max_b < 4) throw std::invalid_argument("--verify needs --B 4 or more");
      std::printf("verify check: phases of %d rounds, graphs %s\n", rounds, graphs ? "on" : "off");
      // strict: <= 4 rows per forward (2.1's per-token-identical small-T kernels) on both sides;
      // wide: 8 rows (2x4, 4x2), 16 (4x4) and 32 (4x8; with --B 8 also 8x2, 8x4), greedy token
      // streams compared.
      const VerifyPhase strict_phases[] = {{1, 4, false}, {2, 2, true}, {1, 4, true},
                                           {4, 1, true},  {1, 4, false}};
      std::vector<VerifyPhase> wide_phases = {{1, 4, false}, {2, 4, true}, {4, 2, true},
                                              {4, 4, true},  {4, 8, true}};
      if (max_b >= 8) {
        wide_phases.push_back({8, 2, true});
        wide_phases.push_back({8, 4, true});
      }
      wide_phases.push_back({1, 4, false});
      // Both sets use slots 0..N-1 and N..2N-1, so each pair keeps the same draft RNG history.
      const int32_t n_seqs = std::min(max_b, 8);
      int diffs = 0;
      for (Mode m : {Mode::Greedy, Mode::Sampled, Mode::Mixed}) {
        diffs += run_verify_check(rt, steps, batch, rounds, prompt_len, m, n_seqs, strict_phases, true);
      }
      if (strict_only) {
        std::printf("verify check (strict only): %d sequences differ\n", diffs);
        return diffs == 0 ? 0 : 3;
      }
      for (Mode m : {Mode::Greedy, Mode::Sampled, Mode::Mixed}) {
        diffs += run_verify_check(rt, steps, batch, rounds, prompt_len, m, n_seqs, wide_phases, false);
      }
      for (const auto& bw : {std::pair{2, 1}, std::pair{2, 2}, std::pair{2, 3}, std::pair{2, 4},
                             std::pair{3, 1}, std::pair{3, 2}, std::pair{3, 3}, std::pair{3, 4},
                             std::pair{4, 1}, std::pair{4, 2}, std::pair{4, 3}, std::pair{4, 4},
                             std::pair{6, 2}, std::pair{6, 3}, std::pair{8, 1}, std::pair{8, 2},
                             std::pair{8, 3}, std::pair{8, 4}}) {
        if (bw.first <= max_b && bw.first * bw.second <= BatchRunner::kMaxVerifyRows) {
          run_verify_timing(rt, steps, batch, bw.first, bw.second, iters);
        }
      }
      std::printf("verify check: %d sequences differ (strict: any difference; wide: greedy streams "
                  "beyond near-ties, top-2 logit gap < %.2f)\n",
                  diffs, double(kNearTieLogitGap));
      return diffs == 0 ? 0 : 3;
    }
    std::printf("batch check: B<=%d, %d steps, prompts %d+37b tokens, %s, graphs %s\n", max_b,
                n_steps, prompt_len, dflash ? "DFlash2 (tokens + rings)" : "no drafter (tokens + logits)",
                graphs ? "on" : "off");
    int mismatches = 0;
    for (int32_t B : {2, max_b}) {
      for (Mode m : {Mode::Greedy, Mode::Sampled, Mode::Mixed}) {
        mismatches += run_check(rt, steps, batch, B, n_steps, prompt_len, m, dflash);
      }
      if (B == max_b) break;
    }
    for (int32_t B : {2, max_b}) {
      run_timing(rt, steps, batch, B, iters);
      if (B == max_b) break;
    }
    std::printf("batch check: %d token mismatches\n", mismatches);
    return mismatches == 0 ? 0 : 3;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
