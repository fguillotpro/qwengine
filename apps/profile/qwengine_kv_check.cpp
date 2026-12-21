// qwengine-kv-check: KV-format quality on long real text. Teacher-forces a token file (int32 ids)
// through the target model and, at positions spread over position buckets, takes the next-token
// distribution (the last row of a prefill that ends there). --save writes those logits (the
// reference run, normally --kv bf16); --ref compares a run against them: per bucket the mean KL
// divergence KL(ref || run), top-1 agreement and the mean NLL of the true next token (run and
// reference). --dump-idx FILE --dump-at P1,P2,... instead writes, for every QSA layer at each
// position, the indexer state of the last query row (q, all block keys, the selected blocks) for
// offline block-selection studies. --dump-sel FILE --sel-at P1,P2,... --sel-rows T writes, for every
// QSA layer, the selected blocks of each of the T consecutive query rows ending at each P (one
// prefill call of T rows): selection traces for block-cache hit-rate and prefill-union studies.
#include "core/device.h"
#include "core/model_dims.h"
#include "model/runtime.h"
#include "model/step_graph.h"

#include <cuda_runtime.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <sstream>
#include <string_view>
#include <vector>

namespace {
using namespace qwengine;
using namespace qwengine::model;
namespace k = qwengine::kernels;

std::vector<int32_t> read_tokens(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + path);
  const auto bytes = static_cast<std::size_t>(f.tellg());
  if (bytes == 0 || bytes % sizeof(int32_t) != 0) {
    throw std::runtime_error(path + ": not an int32 token file (" + std::to_string(bytes) + " bytes)");
  }
  std::vector<int32_t> ids(bytes / sizeof(int32_t));
  f.seekg(0);
  if (!f.read(reinterpret_cast<char*>(ids.data()), std::streamsize(ids.size() * sizeof(int32_t)))) {
    throw std::runtime_error("cannot read " + path);
  }
  for (const int32_t id : ids) {
    if (id < 0 || id >= dims::kVocab) throw std::runtime_error(path + ": token id out of range");
  }
  return ids;
}

// A reference file (--save) starts with this header and the sampled positions, so --ref refuses
// logits taken at other positions, over another vocabulary or from another token file. Files
// without it (older --save runs) are accepted when their size matches, with a warning.
constexpr char kRefMagic[8] = {'Q', 'K', 'V', 'R', 'E', 'F', '1', '\0'};
struct RefHeader {
  char magic[8];
  int32_t vocab;
  int32_t count;
  uint64_t tokens_hash;
};

uint64_t fnv1a(const std::vector<int32_t>& ids) {
  uint64_t h = 1469598103934665603ULL;
  const auto* p = reinterpret_cast<const unsigned char*>(ids.data());
  for (std::size_t i = 0; i < ids.size() * sizeof(int32_t); ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

// log-softmax in place; returns the argmax.
int32_t log_softmax(std::vector<float>& x) {
  int32_t best = 0;
  for (int32_t i = 1; i < int32_t(x.size()); ++i)
    if (x[std::size_t(i)] > x[std::size_t(best)]) best = i;
  const double m = x[std::size_t(best)];
  double s       = 0.0;
  for (const float v : x) s += std::exp(double(v) - m);
  const float lse = float(m + std::log(s));
  for (float& v : x) v -= lse;
  return best;
}

struct Bucket {
  int32_t lo, hi;
  int32_t n = 0, top1 = 0;
  double kl = 0.0, nll = 0.0, nll_ref = 0.0;
  std::vector<double> kls;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    auto sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
    spdlog::set_default_logger(std::make_shared<spdlog::logger>("kv-check", std::move(sink)));
    RuntimeOptions opt;
    opt.max_context   = 204800;
    opt.prefill_chunk = 4096;
    opt.mtp           = false;
    opt.slots         = 1;
    std::string tokens_path, save_path, ref_path, dump_path, sel_path, kv_name = "k8v8";
    std::vector<int32_t> dump_at, sel_at;
    int32_t sel_rows = 4096;
    int32_t per_bucket = 64, max_pos = 200000;
    for (int i = 1; i < argc; ++i) {
      const std::string_view a = argv[i];
      const auto next          = [&]() -> const char* {
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + std::string(a));
        return argv[++i];
      };
      if (a == "--model-dir") opt.model_dir = next();
      else if (a == "--tokens") tokens_path = next();
      else if (a == "--save") save_path = next();
      else if (a == "--ref") ref_path = next();
      else if (a == "--per-bucket") per_bucket = std::stoi(next());
      else if (a == "--max-pos") max_pos = std::stoi(next());
      else if (a == "--idx-keys") {
        const std::string_view keys = next();
        if (keys == "bf16") opt.idx_keys = k::IdxKeys::BF16;
        else if (keys == "fp8") opt.idx_keys = k::IdxKeys::FP8;
        else if (keys == "fp4") opt.idx_keys = k::IdxKeys::FP4;
        else throw std::invalid_argument("--idx-keys bf16|fp8|fp4");
      } else if (a == "--dump-idx") dump_path = next();
      else if (a == "--dump-at") {
        std::stringstream list(next());
        for (std::string item; std::getline(list, item, ',');) dump_at.push_back(std::stoi(item));
      }
      else if (a == "--dump-sel") sel_path = next();
      else if (a == "--sel-rows") sel_rows = std::stoi(next());
      else if (a == "--sel-at") {
        std::stringstream list(next());
        for (std::string item; std::getline(list, item, ',');) sel_at.push_back(std::stoi(item));
      }
      else if (a == "--kv") {
        kv_name = next();
        if (kv_name == "k8v8") opt.kv = k::QsaKvFormat::K8V8;
        else if (kv_name == "k8v4") opt.kv = k::QsaKvFormat::K8V4;
        else if (kv_name == "k4v4") opt.kv = k::QsaKvFormat::K4V4;
        else if (kv_name == "bf16") opt.kv = k::QsaKvFormat::BF16;
        else throw std::invalid_argument("unknown --kv: " + kv_name);
      } else {
        throw std::invalid_argument("unknown arg: " + std::string(a));
      }
    }
    if (tokens_path.empty()) throw std::invalid_argument("--tokens is required");
    const std::vector<int32_t> ids = read_tokens(tokens_path);
    max_pos           = std::min<int32_t>(max_pos, int32_t(ids.size()) - 1);
    opt.max_context   = std::max(opt.max_context, max_pos + 8);

    std::vector<Bucket> buckets;
    for (const auto [lo, hi] : {std::pair{1024, 4096}, {4096, 16384}, {16384, 32768}, {32768, 65536},
                                {65536, 131072}, {131072, 200001}}) {
      if (lo < max_pos) buckets.push_back({lo, std::min(hi, max_pos + 1)});
    }
    std::vector<int32_t> positions;  // the logits after prefilling ids[0, p) predict ids[p]
    for (const Bucket& b : buckets) {
      for (int32_t j = 0; j < per_bucket; ++j) {
        positions.push_back(b.lo + int32_t((int64_t(b.hi - b.lo) * (2 * j + 1)) / (2 * per_bucket)));
      }
    }
    if (dump_path.empty() && positions.empty()) {
      throw std::invalid_argument("no positions to sample: the token file needs over 1024 tokens "
                                  "and --per-bucket must be positive");
    }

    ModelRuntime rt(opt);
    StepRunner steps(rt, /*use_graphs=*/false, false, false, false);
    k::SamplingConfig cfg{};
    steps.set_sampling(cfg);
    rt.reset_sequence();

    if (!sel_path.empty()) {
      // Record per QSA layer and position: int32 {first query position, layer, rows T, 512},
      // counts [T] int32, selected [T][512] int32 (ascending block ids, counts[t] valid).
      std::ofstream dump(sel_path, std::ios::binary);
      if (!dump) throw std::runtime_error("cannot open " + sel_path);
      std::sort(sel_at.begin(), sel_at.end());
      int32_t at = 0, first = 0, dumped = 0;
      std::map<int32_t, int32_t> layer_first;  // a prefill over the chunk size calls the hook per chunk
      std::vector<int32_t> buf;
      const auto hook = [&](int32_t layer, const __nv_bfloat16*, const void*, const int32_t* selected,
                            const int32_t* counts, int32_t T) {
        int32_t& row0  = layer_first.try_emplace(layer, first).first->second;
        int32_t head[4] = {row0, layer, T, 512};
        row0 += T;
        buf.resize(std::size_t(T) * 513);
        CUDA_CHECK(cudaMemcpy(buf.data(), counts, sizeof(int32_t) * std::size_t(T),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(buf.data() + T, selected, sizeof(int32_t) * std::size_t(T) * 512,
                              cudaMemcpyDeviceToHost));
        dump.write(reinterpret_cast<const char*>(head), sizeof(head));
        dump.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size() * 4));
      };
      for (const int32_t p : sel_at) {
        if (p - sel_rows < at || p > max_pos) continue;
        rt.forward().set_qsa_index_hook({});
        if (p - sel_rows > at)
          rt.prefill(std::span<const int32_t>(ids.data() + at, std::size_t(p - sel_rows - at)));
        first = p - sel_rows;
        layer_first.clear();
        rt.forward().set_qsa_index_hook(hook);
        rt.prefill(std::span<const int32_t>(ids.data() + first, std::size_t(sel_rows)));
        at = p;
        ++dumped;
      }
      rt.forward().set_qsa_index_hook({});
      dump.flush();
      if (!dump) throw std::runtime_error("write failed: " + sel_path);
      std::printf("kv-check %s: selections of %d rows dumped at %d of %zu positions\n", kv_name.c_str(),
                  sel_rows, dumped, sel_at.size());
      return 0;
    }

    if (!dump_path.empty()) {
      // Record per QSA layer: int32 {query position, layer, blocks, count, key bytes per block},
      // q_idx [4][128] bf16, block keys [blocks][key bytes] (FP4: 72 = the NVFP4 groups of 16
      // blocks, ceil(blocks / 16) * 1152 bytes), selected [512] int32.
      std::ofstream dump(dump_path, std::ios::binary);
      if (!dump) throw std::runtime_error("cannot open " + dump_path);
      std::sort(dump_at.begin(), dump_at.end());
      const auto kKeyBytes = static_cast<int32_t>(k::indexer_key_bytes(opt.idx_keys));
      int32_t at = 0, query = 0;
      std::vector<char> buf;
      const auto hook = [&](int32_t layer, const __nv_bfloat16* q, const void* keys,
                                          const int32_t* selected, const int32_t* counts, int32_t T) {
        const int32_t blocks = (query + 1) / 4;
        int32_t head[5]      = {query, layer, blocks, 0, kKeyBytes};
        CUDA_CHECK(cudaMemcpy(&head[3], counts + (T - 1), sizeof(int32_t), cudaMemcpyDeviceToHost));
        const std::size_t key_bytes =
            opt.idx_keys == k::IdxKeys::FP4
                ? std::size_t((blocks + k::kIdxFp4GroupBlocks - 1) / k::kIdxFp4GroupBlocks) * k::kIdxFp4GroupBytes
                : std::size_t(blocks) * kKeyBytes;
        buf.resize(1024 + key_bytes + 512 * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpy(buf.data(), q + std::size_t(T - 1) * 512, 1024, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(buf.data() + 1024, keys, key_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(buf.data() + 1024 + key_bytes,
                              selected + std::size_t(T - 1) * 512, 512 * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        dump.write(reinterpret_cast<const char*>(head), sizeof(head));
        dump.write(buf.data(), std::streamsize(buf.size()));
      };
      for (const int32_t p : dump_at) {
        if (p <= at || p > max_pos) continue;
        rt.forward().set_qsa_index_hook({});
        rt.prefill(std::span<const int32_t>(ids.data() + at, std::size_t(p - 1 - at)));
        query = p - 1;
        rt.forward().set_qsa_index_hook(hook);
        rt.prefill(std::span<const int32_t>(ids.data() + p - 1, 1));
        at = p;
      }
      dump.flush();
      if (!dump) throw std::runtime_error("cannot write " + dump_path);
      std::printf("kv-check %s: indexer state dumped at %zu positions\n", kv_name.c_str(),
                  dump_at.size());
      return 0;
    }

    const int32_t V = dims::kVocab;
    std::vector<float> logits(static_cast<std::size_t>(V)), ref(static_cast<std::size_t>(V));
    const bool saving = !save_path.empty(), comparing = !ref_path.empty();
    const RefHeader header = [&] {
      RefHeader h{};
      std::copy(std::begin(kRefMagic), std::end(kRefMagic), h.magic);
      h.vocab       = V;
      h.count       = int32_t(positions.size());
      h.tokens_hash = fnv1a(ids);
      return h;
    }();
    const std::size_t logits_bytes = positions.size() * sizeof(float) * std::size_t(V);
    std::ofstream save;
    std::ifstream refin;
    if (saving) {
      save.open(save_path, std::ios::binary | std::ios::trunc);
      if (!save) throw std::runtime_error("cannot open " + save_path);
      save.write(reinterpret_cast<const char*>(&header), sizeof(header));
      save.write(reinterpret_cast<const char*>(positions.data()),
                 std::streamsize(positions.size() * sizeof(int32_t)));
      if (!save) throw std::runtime_error("cannot write " + save_path);
    }
    if (comparing) {
      refin.open(ref_path, std::ios::binary | std::ios::ate);
      if (!refin) throw std::runtime_error("cannot open " + ref_path);
      const auto bytes = static_cast<std::size_t>(refin.tellg());
      refin.seekg(0);
      RefHeader got{};
      const bool has_header =
          bytes >= sizeof(got) && refin.read(reinterpret_cast<char*>(&got), sizeof(got)) &&
          std::equal(std::begin(kRefMagic), std::end(kRefMagic), got.magic);
      if (has_header) {
        if (got.vocab != V || got.count != header.count) {
          throw std::runtime_error(ref_path + ": reference holds " + std::to_string(got.count) +
                                   " positions over vocab " + std::to_string(got.vocab) +
                                   "; this run samples " + std::to_string(header.count) +
                                   " (use the same --per-bucket and --max-pos)");
        }
        if (got.tokens_hash != header.tokens_hash) {
          throw std::runtime_error(ref_path + ": reference was taken from another token file");
        }
        std::vector<int32_t> ref_pos(positions.size());
        if (!refin.read(reinterpret_cast<char*>(ref_pos.data()),
                        std::streamsize(ref_pos.size() * sizeof(int32_t))) ||
            ref_pos != positions) {
          throw std::runtime_error(ref_path + ": reference positions differ from this run's");
        }
        if (bytes != sizeof(got) + positions.size() * sizeof(int32_t) + logits_bytes) {
          throw std::runtime_error(ref_path + ": truncated or oversized reference");
        }
      } else {
        if (bytes != logits_bytes) {
          throw std::runtime_error(ref_path + ": " + std::to_string(bytes) + " bytes, expected " +
                                   std::to_string(logits_bytes) + " for " +
                                   std::to_string(positions.size()) + " positions");
        }
        refin.clear();
        refin.seekg(0);
        spdlog::warn("{}: reference without a header: its positions and token file are unchecked",
                     ref_path);
      }
    }
    int32_t at = 0;
    for (const int32_t p : positions) {
      rt.prefill(std::span<const int32_t>(ids.data() + at, std::size_t(p - at)));
      at = p;
      (void)steps.first_token(p);
      CUDA_CHECK(cudaMemcpy(logits.data(), rt.ws().logits, sizeof(float) * std::size_t(V),
                            cudaMemcpyDeviceToHost));
      if (saving) {
        save.write(reinterpret_cast<const char*>(logits.data()), std::streamsize(sizeof(float) * V));
        if (!save) throw std::runtime_error("cannot write " + save_path);
      }
      if (!comparing) continue;
      if (!refin.read(reinterpret_cast<char*>(ref.data()), std::streamsize(sizeof(float) * V))) {
        throw std::runtime_error("cannot read " + ref_path);
      }
      const int32_t a1 = log_softmax(logits), r1 = log_softmax(ref);
      double kl = 0.0;
      for (int32_t i = 0; i < V; ++i) {
        const double lr = ref[std::size_t(i)];
        if (lr > -40.0) kl += std::exp(lr) * (lr - double(logits[std::size_t(i)]));
      }
      for (Bucket& b : buckets) {
        if (p < b.lo || p >= b.hi) continue;
        ++b.n;
        b.top1 += a1 == r1 ? 1 : 0;
        b.kl += kl;
        b.kls.push_back(kl);
        b.nll -= logits[std::size_t(ids[std::size_t(p)])];
        b.nll_ref -= ref[std::size_t(ids[std::size_t(p)])];
      }
    }
    if (saving) {
      save.close();
      if (!save) throw std::runtime_error("cannot write " + save_path);
    }
    if (!comparing) {
      std::printf("kv-check %s: %zu positions %s\n", kv_name.c_str(), positions.size(),
                  saving ? "saved" : "run (no --save or --ref)");
      return 0;
    }
    std::printf("kv-check %s%s vs reference (%d positions per bucket)\n", kv_name.c_str(),
                opt.idx_keys != k::IdxKeys::BF16 ? (std::string(" idx-") + k::idx_keys_name(opt.idx_keys)).c_str() : "",
                per_bucket);
    std::printf("%-15s %10s %10s %8s %9s %9s %8s\n", "positions", "mean KL", "p95 KL", "top-1",
                "NLL", "NLL ref", "dNLL");
    for (Bucket& b : buckets) {
      if (b.n == 0) continue;
      std::sort(b.kls.begin(), b.kls.end());
      const double p95 = b.kls[std::min(b.kls.size() - 1, std::size_t(0.95 * double(b.kls.size())))];
      const std::string label = std::to_string(b.lo / 1024) + "k-" + std::to_string(b.hi / 1024) + "k";
      std::printf("%-15s %10.5f %10.5f %7.1f%% %9.4f %9.4f %+8.4f\n", label.c_str(), b.kl / b.n, p95,
                  100.0 * b.top1 / b.n, b.nll / b.n, b.nll_ref / b.n, (b.nll - b.nll_ref) / b.n);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "qwengine-kv-check: %s\n", e.what());
    return 1;
  }
}
