#pragma once

// Activation buffers and kernel scratch for one forward invocation of up to `max_tokens` tokens
// (the prefill chunk; decode/verify graphs use the leading rows of the same buffers). GDN and QSA
// scratch share one region because a layer is one or the other; the MTP layer reuses the main
// scratch after the main layers finished.
#include "core/arena.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::model {

struct WorkspaceOptions {
  int32_t max_tokens = 4096;   // prefill chunk (>= 16; ModelRuntime raises it to batch_rows)
  int32_t logit_rows = 16;     // rows of the FP32 logits buffer (>= 16)
  int32_t max_blocks = 32768;  // indexer blocks (KV capacity / 4)
  bool dense_bf16 = false;     // size the BF16 linear workspaces too
  bool has_dflash = false;     // allocate DFlash2 tap + block scratch
  bool has_dmtp = false;       // DMTP scratch (also carves the DFlash2 block, taps for all rows)
  bool has_loop = false;       // allocate recurrent-depth loop buffers
  int32_t loop_rank = 128;     // max(entry_rank, mixer_rank)
  // Rows of a batched decode/verify step over several sequence slots (model/batch_runner.h; 0 =
  // single sequence): B <= kMaxBatchSeqs sequences x W rows, B * W <= batch_rows. Widens the QSA
  // attention split and batched acceptance workspaces, which batched steps size per row.
  int32_t batch_rows = 0;
  static constexpr int32_t kMaxBatchSeqs = 8;
  // Rows of a batched step with --slots > 1 (logit_rows is raised to it).
  static constexpr int32_t kBatchRows = 32;
};

struct Workspace {
  WorkspaceOptions options;

  // Inputs (device).
  int32_t* tokens = nullptr;            // [max_tokens + 1], next prompt token for MTP
  int32_t* positions = nullptr;         // [max_tokens]
  int32_t* mrope_pos = nullptr;         // [3 * (max_tokens + 4)], 3D mRoPE positions for vision prefill
  int32_t* vision_chunk_pos = nullptr;  // [max_tokens], local chunk indices of image tokens
  uint32_t* seq = nullptr;              // [1]

  // Residual streams and GR.
  float* X = nullptr;            // [T][4][2560]
  __nv_bfloat16* Xn = nullptr;   // [T][10240]
  float* inj = nullptr;          // [T][4]
  __nv_bfloat16* r = nullptr;    // [T][384], cols 320.. zero
  __nv_bfloat16* mix = nullptr;  // [T][2560]
  __nv_bfloat16* emb = nullptr;  // [T][2560]

  // GDN scratch (aliases the QSA scratch).
  __nv_bfloat16* qkvz = nullptr;      // [T][16384]
  float* ab = nullptr;                // [T][96]
  __nv_bfloat16* conv_out = nullptr;  // [T][10240]
  float* g = nullptr;                 // [T][48]
  float* beta = nullptr;              // [T][48]
  __nv_bfloat16* core = nullptr;      // [T][6144]
  __nv_bfloat16* normed = nullptr;    // [T][6144]

  // QSA scratch.
  __nv_bfloat16* qkv = nullptr;    // [T][13312]
  __nv_bfloat16* q = nullptr;      // [T][24][256]
  __nv_bfloat16* k = nullptr;      // [T][2][256]
  __nv_bfloat16* idx = nullptr;    // [T][640]
  __nv_bfloat16* q_idx = nullptr;  // [T][4][128]
  int32_t* selected = nullptr;     // [T][512]
  int32_t* counts = nullptr;       // [T]
  __nv_bfloat16* attn = nullptr;   // [T][6144]

  // MoE.
  float* router = nullptr;            // [T][513]
  __nv_bfloat16* shared_h = nullptr;  // [T][640]
  float* y_shared = nullptr;          // [T][2560]
  kernels::MoeDecodeWorkspace moe_decode{};
  kernels::MoeGroupedWorkspace moe_grouped{};  // batched verify steps of more than 8 rows only
  void* gr_down_ws = nullptr;  // gr_down_ksplit (batched steps of more than 8 rows; zeroed once)
  kernels::MoePrefillWorkspace moe_prefill{};

  // PLE.
  __nv_bfloat16* E = nullptr;         // [T][2560]
  __nv_bfloat16* K = nullptr;         // [T][10240]
  __nv_bfloat16* V = nullptr;         // [T][2560]
  __nv_bfloat16* c_record = nullptr;  // [T][10240]

  // MTP.
  float* X_mtp = nullptr;           // [T][4][2560]
  __nv_bfloat16* hid_n = nullptr;   // [T][10240]
  __nv_bfloat16* h = nullptr;       // [T*4][2560]
  __nv_bfloat16* e = nullptr;       // [T][2560]
  __nv_bfloat16* emb_n = nullptr;   // [T][2560]

  // Head.
  float* logits = nullptr;  // [logit_rows][248320]

  // DFlash2 (only populated when options.has_dflash is true).
  int32_t dflash_max_ctx_rows = 0;        // min(max_tokens, kDflashRingCapacity)
  __nv_bfloat16* dflash_feat = nullptr;   // [dflash_max_ctx_rows][10240]
  __nv_bfloat16* dflash_ctx = nullptr;    // [dflash_max_ctx_rows][2048]
  // [dflash_ctx_kv_rows][512]: >= dflash_max_ctx_rows, and >= kDflashLayers x the rows of a
  // decode/verify step (dflash_context_proj).
  int32_t dflash_ctx_kv_rows = 0;
  __nv_bfloat16* dflash_ctx_kv = nullptr;
  __nv_bfloat16* dflash_x = nullptr;      // [8][2048]
  __nv_bfloat16* dflash_n = nullptr;      // [8][2048]
  __nv_bfloat16* dflash_conv_proj = nullptr;  // [8][512]
  __nv_bfloat16* dflash_conv_in = nullptr;    // [8][2048]
  __nv_bfloat16* dflash_qkv = nullptr;        // [8][2560]
  __nv_bfloat16* dflash_q = nullptr;          // [8][2048]
  __nv_bfloat16* dflash_k = nullptr;          // [8][256]
  __nv_bfloat16* dflash_v = nullptr;          // [8][256]
  __nv_bfloat16* dflash_attn_out = nullptr;   // [8][2048]
  __nv_bfloat16* dflash_sub_out = nullptr;    // [8][2048]
  __nv_bfloat16* dflash_mlp_h = nullptr;      // [8][6144]
  float* dflash_attn_ws = nullptr;            // split-K attention partials
  unsigned long long* dflash_topk_ws = nullptr;  // 2-stage top-16 partials
  float* dflash_topk_vals = nullptr;          // [7][16]
  int32_t* dflash_topk_ids = nullptr;         // [7][16]
  float* dflash_g = nullptr;                  // [7][256]
  int32_t* dflash_frontier = nullptr;         // [1]
  int32_t* dflash_supp_ids = nullptr;         // [512] out-of-draft-vocab recently-used token ids
  int32_t* dflash_supp_count = nullptr;       // [1] active supplement count (<= 512)
  float* dflash_supp_logits = nullptr;        // [7][512] supplement logits

  // DMTP (options.has_dmtp). Reuses dflash_feat (taps, all rows), dflash_ctx (fc output),
  // dflash_conv_proj / conv_in / sub_out and dflash_topk_ws.
  __nv_bfloat16* dmtp_ctx_n = nullptr;   // [max_tokens][2048] hidden_norm(fc(feat))
  __nv_bfloat16* dmtp_ctx_kv = nullptr;  // [max_tokens][1024] K | V of one layer
  float* dmtp_S = nullptr;               // [8][4][2048] FP32 hyper-connection streams
  __nv_bfloat16* dmtp_m = nullptr;       // [8][2048] HC mix output
  __nv_bfloat16* dmtp_qkvg = nullptr;    // [8][9216]
  __nv_bfloat16* dmtp_q = nullptr;       // [8][4096]
  __nv_bfloat16* dmtp_k = nullptr;       // [8][512]
  __nv_bfloat16* dmtp_v = nullptr;       // [8][512]
  __nv_bfloat16* dmtp_attn = nullptr;    // [8][4096] gated attention output
  __nv_bfloat16* dmtp_mlp_h = nullptr;   // [8][512]
  __nv_bfloat16* dmtp_out = nullptr;     // [8][2048] final hc_mixer output
  float* dmtp_attn_ws = nullptr;         // split-K partials
  float* dmtp_topk_vals = nullptr;       // [7][16]: row 0 = T1, rows 1..6 = block rows 1..6
  int32_t* dmtp_topk_ids = nullptr;      // [7][16]
  float* dmtp_g = nullptr;               // [6][256] selector projection
  int32_t* dmtp_t1 = nullptr;            // [4]
  int32_t* dmtp_frontier = nullptr;      // [4]
  __nv_bfloat16* dmtp_cond_n = nullptr;      // [2048]
  __nv_bfloat16* dmtp_cond_r = nullptr;      // [256]
  __nv_bfloat16* dmtp_cond_delta = nullptr;  // [2048]

  // Loop adapter scratch (only populated when options.has_loop is true; cat/mid/delta alias GDN/QSA).
  float* loop_anchor = nullptr;         // FP32 [T][8192]
  float* loop_s_prev = nullptr;         // FP32 [T][8192]
  float* loop_s_ref = nullptr;          // FP32 [T][8192] (s_0 for LoopCD-Hidden ref="first")
  __nv_bfloat16* loop_cat = nullptr;    // BF16 [T][16384]
  __nv_bfloat16* loop_mid = nullptr;    // BF16 [T][loop_rank]
  __nv_bfloat16* loop_delta = nullptr;  // BF16 [T][8192]

  // Kernel scratch.
  void* linear_ws = nullptr;   std::size_t linear_ws_bytes = 0;
  void* gdn_ws = nullptr;      std::size_t gdn_ws_bytes = 0;
  void* ple_ws = nullptr;      std::size_t ple_ws_bytes = 0;
  void* score_ws = nullptr;    std::size_t score_ws_bytes = 0;
  void* attn_ws = nullptr;     std::size_t attn_ws_bytes = 0;
  void* sample_ws = nullptr;   std::size_t sample_ws_bytes = 0;
  void* accept_ws = nullptr;   std::size_t accept_ws_bytes = 0;
};

class WorkspaceBuffer {
 public:
  static std::size_t device_bytes(const WorkspaceOptions& options);
  // Non-owning view into a placement loan; does not initialize/overwrite resident experts.
  static Workspace view(const WorkspaceOptions& options, void* memory, std::size_t bytes);
  // Initialize GR padding each time the loan changes from expert storage to scratch.
  static void initialize(const Workspace& workspace, cudaStream_t stream);
  explicit WorkspaceBuffer(const WorkspaceOptions& options);
  WorkspaceBuffer(const WorkspaceBuffer&) = delete;
  WorkspaceBuffer& operator=(const WorkspaceBuffer&) = delete;

  [[nodiscard]] Workspace& get() noexcept { return ws_; }
  [[nodiscard]] const Workspace& get() const noexcept { return ws_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return buffer_.bytes; }

 private:
  DeviceBuffer buffer_;
  Workspace ws_;
};

}  // namespace qwengine::model
