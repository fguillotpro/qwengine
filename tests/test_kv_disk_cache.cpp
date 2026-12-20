#include "engine/session.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <optional>
#include <vector>

namespace fs = std::filesystem;
using namespace qwengine;
using namespace qwengine::engine;

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

SessionStore::DiskCacheConfig make_cfg(const fs::path& dir, std::uint64_t max_bytes = 16ULL << 20,
                                       std::uint64_t fp = 0x123456789abcdef0ULL) {
    SessionStore::DiskCacheConfig cfg;
    cfg.dir         = dir;
    cfg.max_bytes   = max_bytes;
    cfg.fingerprint = fp;
    cfg.kv_format   = 0;
    cfg.dense_bf16  = 0;
    cfg.mtp         = 0;
    cfg.dflash      = 1;
    cfg.loop_passes = 1;
    cfg.max_context = 131072;
    return cfg;
}

}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / "qwengine_test_kv_disk_cache";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);

    // 0. Reuse rule. A snapshot at p holds the state after tokens [0, p): it serves a prompt whose
    //    first p tokens match (p <= lcp) and leaves at least one prompt token to feed
    //    (p <= len - 1). With an MTP layer token p must match too (p <= lcp - 1).
    {
        const std::vector<std::int32_t> pos{120, 300};
        using Index = std::optional<std::size_t>;
        require(select_snapshot(pos, 300, 400, false) == Index{1},
                "snapshot ending exactly at the divergence point is accepted");
        require(select_snapshot(pos, 299, 400, false) == Index{0},
                "snapshot past the divergence point is skipped");
        require(select_snapshot(pos, 400, 300, false) == Index{0},
                "snapshot covering the whole prompt is skipped");
        require(!select_snapshot(pos, 0, 400, false).has_value(), "no common prefix, no snapshot");
        require(select_snapshot(pos, 300, 400, true) == Index{0},
                "MTP layer: snapshot ending at the divergence point is skipped");
        require(select_snapshot(pos, 301, 400, true) == Index{1},
                "MTP layer: snapshot one token before the divergence point is accepted");
        require(!select_snapshot(pos, 1, 400, true).has_value(), "MTP layer: lcp 1, no snapshot");
        require(reuse_limit(0, 400, false) == 0 && reuse_limit(10, 0, false) == 0 &&
                    reuse_limit(10, 400, false) == 10 && reuse_limit(10, 400, true) == 9 &&
                    reuse_limit(400, 400, false) == 399,
                "reuse_limit bounds");
    }

    // 1. Save two prefixes (pos=300 and pos=600) + verify dedup and persistence across restart.
    std::vector<std::int32_t> tok_a(700);
    std::iota(tok_a.begin(), tok_a.end(), 1000);
    std::vector<std::uint8_t> pay_300(4096, 0x3Au);
    std::vector<std::uint8_t> pay_600(8192, 0x6Bu);
    pay_600[0] = 0xDE;
    pay_600.back() = 0xAD;

    {
        SessionStore store(4);
        store.enable_disk_cache(make_cfg(dir));
        require(store.disk_cache_enabled(), "disk cache enabled");
        require(store.disk_entry_count() == 0, "empty initial dir");

        require(store.save_disk_raw(300, io::NgramHistory{11, 22}, tok_a, pay_300),
                "save pos=300");
        require(store.save_disk_raw(300, io::NgramHistory{11, 22}, tok_a, pay_300),
                "dedup pos=300");
        require(store.disk_entry_count() == 1, "dedup kept 1 entry");
        require(store.has_disk_prefix(tok_a, 300), "has_disk_prefix true");
        require(!store.has_disk_prefix(tok_a, 301), "has_disk_prefix false for other pos");

        require(store.save_disk_raw(600, io::NgramHistory{33, 44}, tok_a, pay_600),
                "save pos=600");
        require(store.disk_entry_count() == 2, "two entries saved");
    }

    // Drop a stale .tmp file and a truncated .qwkv file to test crash resilience.
    {
        std::ofstream tmp(dir / "stale.qwkv.tmp.99", std::ios::binary);
        tmp << "partial";
    }
    {
        std::ofstream bad(dir / "corrupt.qwkv", std::ios::binary);
        bad << "QWKVC001truncated";
    }

    // 2. Restart: reload into fresh SessionStore, verify deepest match, exact prompt hit, and payload.
    {
        SessionStore reloaded(4);
        reloaded.enable_disk_cache(make_cfg(dir));
        require(reloaded.disk_entry_count() == 2, "reloaded 2 valid entries");
        require(!fs::exists(dir / "stale.qwkv.tmp.99"), "stale tmp removed on startup");

        // Exact prompt of length 601 (lcp=601 -> limit=600 -> hits pos=600).
        std::vector<std::int32_t> exact_601(tok_a.begin(), tok_a.begin() + 601);
        auto m1 = reloaded.find_best_disk(exact_601);
        require(m1.has_value() && m1->position == 600, "exact prompt hits pos=600");

        // Diverging at token 450 (lcp=450 -> limit=450 -> skips 600, hits 300).
        std::vector<std::int32_t> div_450 = tok_a;
        div_450[450] = 999999;
        auto m2 = reloaded.find_best_disk(div_450);
        require(m2.has_value() && m2->position == 300, "diverging prompt hits pos=300");

        // Diverging at token 600, the unfed token stored with the pos=600 entry: tokens [0, 600)
        // all match (lcp=600 -> limit=600 -> hits 600; with an MTP layer limit=599 -> hits 300).
        std::vector<std::int32_t> div_600 = tok_a;
        div_600[600] = 999999;
        auto m3 = reloaded.find_best_disk(div_600);
        require(m3.has_value() && m3->position == 600,
                "prompt diverging at the snapshot hits pos=600");
        SessionStore with_mtp(4, /*mtp_layer=*/true);
        with_mtp.enable_disk_cache(make_cfg(dir));
        auto m4 = with_mtp.find_best_disk(div_600);
        require(m4.has_value() && m4->position == 300,
                "MTP layer: prompt diverging at the snapshot hits pos=300");

        // Unrelated prompt misses cleanly.
        std::vector<std::int32_t> other(500, 42);
        require(!reloaded.find_best_disk(other).has_value(), "unrelated prompt misses");

        // Load payload and verify bit-exact equality.
        std::int32_t pos = 0;
        io::NgramHistory hist{};
        std::vector<std::uint8_t> loaded_pay;
        require(reloaded.load_disk_raw(m1->id, pos, hist, loaded_pay), "load_disk_raw ok");
        require(pos == 600 && hist.prev1 == 33 && hist.prev2 == 44, "restored metadata exact");
        require(loaded_pay == pay_600, "restored payload bit-exact");
    }

    // 3. Compatibility checks: fingerprint, kv_format, dflash, loop_passes, max_context.
    {
        SessionStore bad_fp(4);
        bad_fp.enable_disk_cache(make_cfg(dir, 16ULL << 20, 0xdeadbeefULL));
        require(bad_fp.disk_entry_count() == 0, "fingerprint mismatch rejected");

        auto cfg_kv = make_cfg(dir);
        cfg_kv.kv_format = 1;
        SessionStore bad_kv(4);
        bad_kv.enable_disk_cache(cfg_kv);
        require(bad_kv.disk_entry_count() == 0, "kv_format mismatch rejected");

        auto cfg_ctx = make_cfg(dir);
        cfg_ctx.max_context = 500;
        SessionStore small_ctx(4);
        small_ctx.enable_disk_cache(cfg_ctx);
        require(small_ctx.disk_entry_count() == 1, "entries > max_context filtered out");
    }

    // 4. Corrupt CRC detection on existing file.
    {
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (entry.path().extension() == ".qwkv" &&
                entry.path().filename() != "corrupt.qwkv") {
                std::fstream f(entry.path(), std::ios::binary | std::ios::in | std::ios::out);
                f.seekp(80);  // flip a token byte right after DiskHeader (80 bytes)
                char b = 0;
                f.read(&b, 1);
                b ^= 0x55;
                f.seekp(80);
                f.write(&b, 1);
                break;
            }
        }
        SessionStore checked(4);
        checked.enable_disk_cache(make_cfg(dir));
        require(checked.disk_entry_count() == 1, "corrupted token/CRC file rejected");
    }

    // 5. LRU eviction under tight max_bytes cap.
    const fs::path lru_dir = dir / "lru";
    fs::create_directories(lru_dir);
    {
        // Each entry ~ 72 + 257*4 + 10000 = 11100 B; cap = 25000 B holds at most 2 entries.
        SessionStore lru(4);
        lru.enable_disk_cache(make_cfg(lru_dir, 25000));
        std::vector<std::uint8_t> pay(10000, 0x11u);
        for (int k = 0; k < 3; ++k) {
            std::vector<std::int32_t> t(300, 5000 + k);
            require(lru.save_disk_raw(256, io::NgramHistory{k, k + 1}, t, pay), "lru save");
        }
        require(lru.disk_entry_count() == 2, "LRU cap kept 2 entries");
        require(lru.disk_bytes() <= 25000, "LRU cap enforced byte limit");
        std::vector<std::int32_t> t0(300, 5000);
        std::vector<std::int32_t> t2(300, 5002);
        require(!lru.find_best_disk(t0).has_value(), "oldest entry evicted");
        require(lru.find_best_disk(t2).has_value(), "newest entry kept");
    }

    // 6. Multimodal disk KV persistence: image hash isolation + rope_delta restore.
    const fs::path vis_dir = dir / "vision";
    fs::create_directories(vis_dir);
    {
        std::vector<std::int32_t> toks(400, 777);
        std::vector<VisionSpan> vis_a{VisionSpan{16, 64, 0x1122334455667788ULL}};
        std::vector<VisionSpan> vis_b{VisionSpan{16, 64, 0x99AABBCCDDEEFF00ULL}};
        std::vector<std::uint8_t> pay(1024, 0x7Au);
        {
            SessionStore s1(4);
            s1.enable_disk_cache(make_cfg(vis_dir));
            require(s1.save_disk_raw(300, io::NgramHistory{11, 22}, toks, pay, -48, vis_a),
                    "save multimodal disk snapshot");
            require(s1.has_disk_prefix(toks, 300, vis_a), "has_disk_prefix matches same image");
            require(!s1.has_disk_prefix(toks, 300, vis_b), "has_disk_prefix rejects different image");
        }
        {
            SessionStore s2(4);
            s2.enable_disk_cache(make_cfg(vis_dir));
            require(s2.disk_entry_count() == 1, "reloaded multimodal snapshot");
            require(!s2.find_best_disk(toks, vis_b).has_value(),
                    "different image hash does not hit multimodal snapshot");
            require(!s2.find_best_disk(toks).has_value(),
                    "text-only prompt does not hit multimodal snapshot");
            auto m = s2.find_best_disk(toks, vis_a);
            require(m.has_value() && m->position == 300, "matching image hash hits snapshot");
            std::int32_t pos = 0, delta = 0;
            io::NgramHistory hist{};
            std::vector<std::uint8_t> loaded;
            std::vector<VisionSpan> loaded_vis;
            require(s2.load_disk_raw(m->id, pos, hist, loaded, &delta, &loaded_vis),
                    "load multimodal snapshot");
            require(pos == 300 && delta == -48 && loaded == pay && loaded_vis == vis_a,
                    "restored multimodal rope_delta, vision spans, and payload");
        }
    }

    // 7. Parked RAM branch prompt-end checkpoint fallback + configurable max_branches (Issue #29).
    {
        SessionStore store(4);
        require(store.max_branches() == 16, "default max_branches is 16");
        store.set_max_branches(6);
        require(store.max_branches() == 6, "set_max_branches updates limit");

        // Turn 1 of 5 rotating conversations: prompt 300 tokens, generated 40 tokens (pos=340).
        // Prompt-end checkpoint at 300 allows reuse even if follow-up diverges in the generated tail.
        std::vector<std::uint8_t> full_pay(4096, 0xAAu);
        std::vector<std::uint8_t> ckpt_pay(512, 0xBBu);
        for (int c = 0; c < 5; ++c) {
            std::vector<std::int32_t> seq(341);
            std::iota(seq.begin(), seq.end(), 10000 * (c + 1));
            SessionStore::BranchCheckpoint ck;
            ck.position    = 300;
            ck.rope_delta  = 0;
            ck.history     = io::NgramHistory{c, c + 1};
            ck.fixed_state = ckpt_pay;
            require(store.park_branch_raw(340, 0, io::NgramHistory{c + 10, c + 11}, seq, full_pay,
                                          0, {}, std::move(ck)),
                    "park branch with prompt-end checkpoint");
        }
        require(store.branch_count() == 5, "all 5 rotating branches retained");
        require(store.branch_bytes() == 5 * (4096 + 512), "branch_bytes tracks payload + checkpoint");

        // Follow-up matching full answer (lcp=340) hits gen-end 340.
        std::vector<std::int32_t> follow_full(380);
        std::iota(follow_full.begin(), follow_full.begin() + 340, 20000);
        std::iota(follow_full.begin() + 340, follow_full.end(), 99000);
        auto m_full = store.find_best_branch(follow_full);
        require(m_full.has_value() && m_full->position == 340,
                "follow-up matching full answer hits gen-end 340");

        // Follow-up diverging inside generated tail (e.g. stripped thinking / EOS diff at token 305)
        // falls back to the prompt-end checkpoint at 300 instead of returning nullopt.
        std::vector<std::int32_t> follow_div = follow_full;
        follow_div[305]                      = 888888;
        auto m_ckpt                          = store.find_best_branch(follow_div);
        require(m_ckpt.has_value() && m_ckpt->position == 300,
                "follow-up diverging in generated tail hits prompt-end checkpoint 300");

        // Parking Turn 2 of conversation 1 (extends prompt-end 300, diverges at 305, ends at 420)
        // deduplicates Turn 1 in place rather than keeping both turns in RAM.
        std::vector<std::int32_t> turn2(421);
        std::copy(follow_div.begin(), follow_div.begin() + 380, turn2.begin());
        std::iota(turn2.begin() + 380, turn2.end(), 77000);
        SessionStore::BranchCheckpoint ck2{380, 0, io::NgramHistory{1, 2}, ckpt_pay};
        require(store.park_branch_raw(420, 0, io::NgramHistory{3, 4}, turn2, full_pay, 0, {},
                                      std::move(ck2)),
                "park turn 2 deduplicates turn 1");
        require(store.branch_count() == 5, "turn 2 replaced turn 1 in place");
        auto m_t2 = store.find_best_branch(turn2);
        require(m_t2.has_value() && m_t2->position == 420, "turn 2 matched at 420");
    }

    fs::remove_all(dir, ec);
    std::printf("PASS test_kv_disk_cache (reuse rule, restart, prefix match, fingerprint, CRC, "
                "LRU, vision, branch checkpoint)\n");
    return 0;
}
