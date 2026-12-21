#pragma once

// QSA (sparse attention) kernels for the 12 QSA layers and the MTP layer of Qwen3.8-Flash-Next.
//
// Per QSA layer and step the model runs, in order:
//   1. qsa_qk_norm_rope      qkv[T][13312] -> q[T][24][256], k[T][2][256]
//   2. qsa_kv_append         k, v (= qkv cols 12800.., ld 13312) -> paged KV cache
//   3. indexer_prepare       idx[T][640] -> q_idx[T][4][128]; block keys + raw-key ring
//   4. indexer_score_topk    q_idx, block keys -> selected[T][512] blocks, counts[T]
//   5. qsa_attention         q, cache, selection, gate (qkv) -> out[T][6144] (o_proj input)
//
// Conventions (all kernels):
//   * Single sequence. `positions[t]` (device int32) is the absolute position of token t;
//     positions inside one call are consecutive (positions[t] = positions[0] + t). They are read
//     on the device, so a CUDA graph captured for a fixed T replays at any position.
//   * `tokens` (T) is a host scalar baked into a captured graph (one graph per width).
//   * Kernels never allocate or synchronize; scratch comes from caller-provided workspace.
//   * RMSNorm multipliers are the pack's FP32 effective multipliers (1 + w already applied).
//   * RoPE: NeoX rotation of dims [0, 64) of each head, pairs (i, i + 32), angle
//     float(float(pos) * inv_freq[i]) with inv_freq the HF float32 table (theta 1e7, dim 64).
#include "kernels/common/batch.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

// ---------------------------------------------------------------------------------------------
// 1. Query/key RMSNorm + RoPE.
// ---------------------------------------------------------------------------------------------
// qkv: bf16 [T][13312] (q_proj interleaved per head: query = cols h*512 .. h*512+255,
// gate = h*512+256 .. h*512+511; k = cols 12288..12799 as [2][256]; v = cols 12800..13311).
// q_norm/k_norm: FP32 [256] multipliers. Output q bf16 [T][24][256], k bf16 [T][2][256]:
//   x_n = bf16(x * rsqrt(mean(x^2) + 1e-6) * mult);  out = bf16(rope(x_n, positions[t])).
void qsa_qk_norm_rope(const __nv_bfloat16* qkv, const float* q_norm, const float* k_norm,
                      const int32_t* positions, int32_t tokens, __nv_bfloat16* q_out,
                      __nv_bfloat16* k_out, cudaStream_t stream,
                      const int32_t* mrope_pos = nullptr, int32_t mrope_ld = 0,
                      const int32_t* rope_delta_dev = nullptr);

// ---------------------------------------------------------------------------------------------
// 2. Paged KV cache (one per QSA layer). Single sequence with an identity page table: token
//    position p lives in page p / 64 at page offset p % 64. Each plane is laid out
//    [page][kv_head (2)][64 tokens][leading], cinference's PageMajor layout, so a real block table
//    can be introduced later without changing the codecs.
//      K8V4 (default, 402 B per token per KV head; cinference Fp8KeyNvfp4Value):
//        k      uint8 E4M3 codes [pages][2][64][256]   of H·k (normalized Sylvester H256)
//        k_scale FP16           [pages][2][64]        scale = fp16(absmax / 448)
//        v      uint8 packed E2M1 [pages][2][64][128] of H·v (element 2j low nibble)
//        v_scale uint8 E4M3     [pages][2][64][16]    per 16-element group, scale = absmax / 6
//      K8V8 (516 B per token per KV head): K exactly as K8V4; V like K:
//        v      uint8 E4M3 codes [pages][2][64][256]   of H·v
//        v_scale FP16           [pages][2][64]        scale = fp16(absmax / 448) per (token, head)
//      BF16 (validation option): k, v bf16 [pages][2][64][256]; k_scale = v_scale = nullptr.
// ---------------------------------------------------------------------------------------------
enum class QsaKvFormat : int32_t { K8V4 = 0, BF16 = 1, K8V8 = 2, K4V4 = 3 };

struct QsaKvCache {
    QsaKvFormat format = QsaKvFormat::K8V4;
    int32_t capacity_tokens = 0;  // multiple of 64
    void* k = nullptr;
    void* v = nullptr;
    void* k_scale = nullptr;
    void* v_scale = nullptr;
};

inline constexpr int32_t kQsaKvPageTokens = 64;

// Bytes per token per layer (both KV heads): K8V4 804, K8V8 1032, BF16 2048.
size_t qsa_kv_bytes_per_token(QsaKvFormat format);
// Bytes of one layer's cache for `capacity_tokens` (rounded up to whole 64-token pages).
size_t qsa_kv_layer_bytes(QsaKvFormat format, int32_t capacity_tokens);
// Carves the planes out of one allocation of qsa_kv_layer_bytes(format, capacity) bytes
// (base 256-byte aligned). capacity_tokens is rounded up to a page multiple.
QsaKvCache qsa_kv_cache_view(QsaKvFormat format, void* base, int32_t capacity_tokens);
// Byte extents of those planes in address order: k, k_scale, v, v_scale (BF16: k, v; then two
// empty planes). Each is position-major: tokens < n use its first pages(n) * 64 * bytes / tokens.
struct QsaKvPlane {
    std::size_t offset = 0;
    std::size_t bytes = 0;
};
std::array<QsaKvPlane, 4> qsa_kv_planes(QsaKvFormat format, int32_t capacity_tokens);

// Writes token t's K/V at positions[t]. k: bf16 [T][2][256] (ld 512); v: bf16 rows with
// v + t * v_ld + head * 256 (v_ld = 13312 to read in place from qkv).
void qsa_kv_append(const QsaKvCache& cache, const __nv_bfloat16* k, const __nv_bfloat16* v,
                   int64_t v_ld, const int32_t* positions, int32_t tokens, cudaStream_t stream);

// Fused Q/K RMSNorm + RoPE + paged KV append for all KV formats (K8V8, K8V4, K4V4, BF16) in one
// 20-CTA/token launch without materializing ws.k (`k_scratch` unused, retained for ABI compat).
void qsa_qk_norm_rope_kv_append(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                                const float* q_norm, const float* k_norm, const int32_t* positions,
                                int32_t tokens, __nv_bfloat16* q_out, __nv_bfloat16* k_scratch,
                                cudaStream_t stream, const int32_t* mrope_pos = nullptr,
                                int32_t mrope_ld = 0, const int32_t* rope_delta_dev = nullptr);

// ---------------------------------------------------------------------------------------------
// 3. Indexer prepare.
// ---------------------------------------------------------------------------------------------
// Per-layer indexer state:
//   ring        bf16 [16][128]          raw key of position p at slot p % 16
//   block_keys  bf16 [max_blocks][128]  block b = RoPE(k_norm(bf16(mean_fp32(raw[4b..4b+3]))), 4b)
// Zero-initialize nothing: every slot is written before it is read.
// Narrower block keys (opt-in; every indexer call on the state must agree), behind the same
// `__nv_bfloat16*` pointer:
//   FP8: E4M3 bytes [max_blocks][128], the bf16 key rounded to nearest (saturating; no scale,
//        since scores are only ranked). 32 instead of 64 bytes per token.
//   FP4: NVFP4 in groups of 16 blocks (64 tokens, one KV page): 16 x 64 bytes of E2M1 codes (byte
//        j of a block = dims 2j | 2j+1 << 4), then 16 x 8 E4M3 scales (scale s covers dims
//        [16s, 16s + 16)); scale = E4M3(amax / 6), code = E2M1(x / scale), both round to
//        nearest. 1152 bytes per group: 18 bytes per token. Capacities are whole 64-token pages, so
//        every group is complete and the plane stays position-major at page granularity.
enum class IdxKeys : int32_t { BF16 = 0, FP8 = 1, FP4 = 2 };
inline constexpr int kIdxFp4GroupBlocks = 16;
inline constexpr int kIdxFp4CodeBytes   = 64;  // per block
inline constexpr int kIdxFp4ScaleBytes  = 8;   // per block
inline constexpr int kIdxFp4GroupBytes  = kIdxFp4GroupBlocks * (kIdxFp4CodeBytes + kIdxFp4ScaleBytes);
// Bytes per block (FP4: the average; the plane is laid out in 1152-byte groups of 16 blocks).
constexpr size_t indexer_key_bytes(IdxKeys keys) {
    return keys == IdxKeys::FP8 ? 128 : keys == IdxKeys::FP4 ? 72 : 256;
}
const char* idx_keys_name(IdxKeys keys);  // "bf16" | "fp8" | "fp4"
// Ring + block keys for capacity/4 blocks.
size_t indexer_state_bytes(int32_t capacity_tokens, IdxKeys keys = IdxKeys::BF16);

// idx: bf16 [T][640] = 4 query heads x 128 | raw key x 128. q_norm/k_norm: FP32 [128].
// Outputs q_idx bf16 [T][4][128] = bf16(rope(bf16(rmsnorm(q_h) * q_norm), positions[t])).
// For every position p in the batch with p % 4 == 3, writes block_keys[p / 4]; raw keys of
// in-batch positions come from `idx`, earlier ones from the ring. Afterwards the ring holds the
// raw keys of the batch's last min(T, 16) positions.
//
// Rollback safety. A verify batch of T tokens at positions p0 .. p0+T-1 may later commit only
// n >= 1 of them; the next batch starts at p0+n and reads the ring only for positions in
// [4*floor((p0+n)/4), p0+n), i.e. at most 3 positions back, all >= p0+n-3 >= p0-2.
//   * Positions >= p0 among them are committed (< p0+n) and were written correctly by this batch.
//   * Positions p0-2 .. p0-1 sit in slots (p0-2) % 16, (p0-1) % 16, which this batch overwrites
//     only if p0+j == p0-k (mod 16) for some j < T, k <= 2, i.e. j >= 14: never for T <= 14.
// Block keys of rejected positions are garbage but are rewritten when the positions are
// re-processed, before any later query can select them (a query at p only scores b < (p+1)/4).
// So verify batches of up to 14 tokens are rollback safe; qwengine uses <= 9 (graph widths) and the
// plan's bound of 12 holds. Prefill batches (any T) are always fully committed.
void indexer_prepare(const __nv_bfloat16* idx, const int32_t* positions, int32_t tokens,
                     const float* q_norm, const float* k_norm, __nv_bfloat16* ring,
                     __nv_bfloat16* block_keys, __nv_bfloat16* q_idx, cudaStream_t stream,
                     const int32_t* mrope_pos = nullptr, int32_t mrope_ld = 0,
                     const int32_t* rope_delta_dev = nullptr, IdxKeys keys = IdxKeys::BF16);

// ---------------------------------------------------------------------------------------------
// 4. Indexer score + top-k.
// ---------------------------------------------------------------------------------------------
// For query t at position p: nb = (p + 1) / 4 complete blocks; score_b = sum_h relu(q_h . k_b)
// / sqrt(128) (FP32, from bf16 inputs; FP8 / FP4 keys: f16 q and the dequantized key, both exact);
// select the top min(512, nb) blocks (exact ties -> lower block id), written sorted ascending to
// selected[t][0 .. counts[t]) (int32 [T][512]).
// When nb <= 512 every block is selected (dense; scores are not computed): selected = 0..nb-1,
// counts = nb. The attention kernel recognizes the dense case from positions alone.
// `max_blocks` is a host bound >= nb of every query in the call (decode graphs: capacity / 4;
// prefill: (last position + 1) / 4); it sizes the grid and the scores workspace row stride.
// Queries are processed 256 at a time through an FP32 scores workspace [min(T,256)][max_blocks
// rounded up to 4]. Selection is exact: a sampled threshold compacts ~1-2K candidates per query,
// with a full radix-select fallback (taken when sampling misjudges the threshold, or always when
// nb > 65536, i.e. contexts above 256K).
size_t indexer_score_workspace_bytes(int32_t tokens, int32_t max_blocks);
void indexer_score_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* block_keys,
                        const int32_t* positions, int32_t tokens, int32_t max_blocks,
                        void* workspace, size_t workspace_bytes, int32_t* selected,
                        int32_t* counts, cudaStream_t stream, IdxKeys keys = IdxKeys::BF16);

// ---------------------------------------------------------------------------------------------
// 5. Sparse attention.
// ---------------------------------------------------------------------------------------------
// Query t at position p attends to the keys of its selected blocks (4 tokens each) plus the tail
// [4*nb, p] (dense: all of 0..p when nb <= 512), at most 2051 keys. One CTA per (token, KV head,
// split) covers that KV head's 12 query heads (padded to 16 MMA rows); keys/values are gathered
// from the paged cache into shared memory, 32 keys per step, with FP32 online softmax
// (scale 1/16); probabilities enter the P.V MMA as hi + lo halves (~2^-17 relative or better).
// BF16 cache: bf16 MMA. K8V4: the query is Hadamard-rotated and held as FP16 hi + lo, K enters
// the f16 MMA as its exact E4M3 codes with the per-key FP16 scale applied to the FP32 score, V as
// exact FP16 (E2M1 code * E4M3 group scale); the output is inverse-rotated. Results match an FP64
// oracle over the stored (dequantized) cache to ~1e-5 of rms beyond the final bf16 rounding.
// Output: out[t][h*256+d] = bf16(attn * sigmoid(gate)), gate = qkv cols h*512+256+d (ld 13312).
// For small T the key range is split across `qsa_attention_splits(T)` CTAs with an FP32 merge.
// qsa_attention_workspace_bytes(max_tokens) covers every call with 1..max_tokens tokens.
int32_t qsa_attention_splits(int32_t tokens);
size_t qsa_attention_workspace_bytes(int32_t max_tokens);
void qsa_attention(const QsaKvCache& cache, const __nv_bfloat16* q, const __nv_bfloat16* qkv,
                   const int32_t* positions, const int32_t* selected, const int32_t* counts,
                   int32_t tokens, void* workspace, size_t workspace_bytes, __nv_bfloat16* out,
                   cudaStream_t stream, int32_t first_pos = -1);

// ---------------------------------------------------------------------------------------------
// Batched (multi-sequence) decode/verify; see kernels/common/batch.h. B sequences x W rows
// (1 <= W <= kMaxBatchWidth), row r = b*W + j at position seqs[b].position + j with RoPE position
// + seqs[b].rope_delta. qkv, idx, q, q_idx, selected, counts and out use the row layout of the
// single-sequence calls with T = B*W. Each slot keeps its own KV cache (2.1's layout and codecs,
// one `format` per call) and indexer state; `views` is one QSA layer's table (a row of
// model::BatchStateViews::qsa(cache)), indexed by BatchSeq::slot. Every active sequence gets
// exactly the single-sequence result for T = W on its own state (positions p0 .. p0+W-1,
// rope_delta_dev -> its delta), so the sequences may have any mix of lengths. Padding entries
// (valid == 0) touch no state; their attention output rows are zero.
// ---------------------------------------------------------------------------------------------
struct alignas(16) QsaSlotView {
    void* k = nullptr;                    // QsaKvCache planes of the slot's layer cache
    void* v = nullptr;
    void* k_scale = nullptr;
    void* v_scale = nullptr;
    __nv_bfloat16* ring = nullptr;        // [16][128]
    __nv_bfloat16* block_keys = nullptr;  // [capacity / 4][128]
    int32_t capacity_tokens = 0;
    int32_t reserved[3] = {};             // explicit tail: no indeterminate padding bytes
};
static_assert(sizeof(QsaSlotView) == 64);

// qsa_qk_norm_rope_kv_append per sequence.
void qsa_qk_norm_rope_kv_append_batched(QsaKvFormat format, const QsaSlotView* views,
                                        const BatchSeq* seqs, int32_t B, int32_t W,
                                        const __nv_bfloat16* qkv, const float* q_norm,
                                        const float* k_norm, __nv_bfloat16* q_out,
                                        cudaStream_t stream);

// indexer_prepare per sequence (one CTA each, the single-CTA form 2.1 uses for T <= 16).
void indexer_prepare_batched(const __nv_bfloat16* idx, const QsaSlotView* views,
                             const BatchSeq* seqs, int32_t B, int32_t W, const float* q_norm,
                             const float* k_norm, __nv_bfloat16* q_idx, cudaStream_t stream,
                             IdxKeys keys = IdxKeys::BF16);

// Per-row positions of a batch: row_positions[b*W + j] = seqs[b].position + j, or -1 for the rows
// of padding entries (device int32 [B*W]). indexer_score_topk_batched reuses 2.1's select kernel,
// which reads row positions with read-only loads ahead of pdl_wait(), so like the descriptor they
// must be in place before the step's kernel chain starts: fill them on the host together with
// `seqs`, or call this (an ordinary launch, after `seqs` is written) before the chain.
void batch_row_positions(const BatchSeq* seqs, int32_t B, int32_t W, int32_t* row_positions,
                         cudaStream_t stream);

// indexer_score_topk per sequence. `max_blocks` is a host bound >= every slot's nb (decode graphs:
// the largest capacity / 4). Scores workspace: [B*W][max_blocks rounded up to 4] FP32.
// `row_positions` must match `seqs` (see batch_row_positions); padding rows select nothing.
size_t indexer_score_batched_workspace_bytes(int32_t B, int32_t W, int32_t max_blocks);
void indexer_score_topk_batched(const __nv_bfloat16* q_idx, const QsaSlotView* views,
                                const BatchSeq* seqs, const int32_t* row_positions, int32_t B,
                                int32_t W, int32_t max_blocks, void* workspace,
                                size_t workspace_bytes, int32_t* selected, int32_t* counts,
                                cudaStream_t stream, IdxKeys keys = IdxKeys::BF16);

// qsa_attention per sequence with 2.1's split-K geometry for T = W (qsa_attention_splits(W)
// splits, every sequence's key range split exactly as in its single-sequence call) and 2.1's
// merge kernel over all B*W rows. Bit-exact to 2.1 whenever qsa_attention_splits(W) > 1, i.e. on
// any GPU with at least 2*W SMs.
size_t qsa_attention_batched_workspace_bytes(int32_t B, int32_t W);
void qsa_attention_batched(QsaKvFormat format, const QsaSlotView* views, const BatchSeq* seqs,
                           int32_t B, int32_t W, const __nv_bfloat16* q,
                           const __nv_bfloat16* qkv, const int32_t* selected,
                           const int32_t* counts, void* workspace, size_t workspace_bytes,
                           __nv_bfloat16* out, cudaStream_t stream);

}  // namespace qwengine::kernels
