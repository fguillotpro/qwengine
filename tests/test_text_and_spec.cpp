// Host unit tests for Qwen4 frontend (chat template, tokenizer, reasoning/tool-call output
// session), speculation controller widths, and CLI option parsing.
#include "engine/speculation.h"
#include "qwengine/types.h"
#include "serve/anthropic_messages.h"
#include "serve/cli_common.h"
#include "serve/openai_chat.h"
#include "serve/serve_options.h"
#include "serve/translate.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/prompt_lookup.h"
#include "text/tool_call_parser.h"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qwengine;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_reasoning_effort_and_cli() {
    require(parse_reasoning_effort("xhigh") == ReasoningEffort::XHigh, "parse xhigh");
    require(parse_reasoning_effort("high") == ReasoningEffort::High, "parse high");
    require(parse_reasoning_effort("low") == ReasoningEffort::Low, "parse low");
    require(parse_reasoning_effort("off") == ReasoningEffort::None, "parse off");
    require(parse_reasoning_effort("none") == ReasoningEffort::None, "parse none");
    require(reasoning_effort_name(ReasoningEffort::None) == "off", "name off");

    EngineOptions opts;
    const char* argv[] = {"--model-dir", "/tmp/fake", "--prefill-chunk", "512", "--ctx", "8192"};
    int i = 0;
    while (i < 6) {
        std::string_view arg = argv[i++];
        auto val = [&](const char*) { return argv[i++]; };
        require(serve::parse_engine_flag(arg, val, opts), "parse_engine_flag");
    }
    serve::validate_engine_options(opts);
    require(opts.model_dir == "/tmp/fake" && opts.prefill_chunk == 512 && opts.max_context == 8192,
            "parsed EngineOptions");

    // --ctx auto sets max_context == 0 and passes validate_engine_options; --ctx 0 throws.
    {
        EngineOptions auto_opts;
        const char* auto_argv[] = {"--model-dir", "/tmp/fake", "--ctx", "auto"};
        int j = 0;
        while (j < 4) {
            std::string_view arg = auto_argv[j++];
            auto val = [&](const char*) { return auto_argv[j++]; };
            require(serve::parse_engine_flag(arg, val, auto_opts), "parse --ctx auto");
        }
        serve::validate_engine_options(auto_opts);
        require(auto_opts.max_context == 0, "--ctx auto sets max_context = 0");

        bool threw_zero = false;
        try {
            EngineOptions bad_opts;
            const char* z = "0";
            serve::parse_engine_flag("--ctx", [&](const char*) { return z; }, bad_opts);
        } catch (const std::invalid_argument&) {
            threw_zero = true;
        }
        require(threw_zero, "--ctx 0 rejected");
    }

    // --slots N accepts [1,16] (default 1) and rejects 0 / 17.
    {
        EngineOptions s_opts;
        require(s_opts.sequence_slots == 1, "--slots default is 1");
        const char* four = "4";
        require(serve::parse_engine_flag("--slots", [&](const char*) { return four; }, s_opts),
                "parse --slots 4");
        require(s_opts.sequence_slots == 4, "--slots sets sequence_slots = 4");
        for (const char* bad : {"0", "17"}) {
            bool threw = false;
            try {
                EngineOptions bad_s;
                serve::parse_engine_flag("--slots", [&](const char*) { return bad; }, bad_s);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            require(threw, "--slots out-of-range rejected");
        }
    }

    // --slots and --max-active parsing and validation.
    {
        EngineOptions ma_opts;
        const char* ma_argv[] = {"--model-dir", "/tmp/fake", "--slots", "4", "--max-active", "4"};
        int j = 0;
        while (j < 6) {
            std::string_view arg = ma_argv[j++];
            auto val = [&](const char*) { return ma_argv[j++]; };
            require(serve::parse_engine_flag(arg, val, ma_opts), "parse --slots/--max-active");
        }
        serve::validate_engine_options(ma_opts);
        require(ma_opts.sequence_slots == 4 && ma_opts.max_active == 4,
                "parsed sequence_slots=4 max_active=4");

        // --max-active > --slots must fail validation.
        bool threw_gt = false;
        try {
            EngineOptions bad_ma;
            bad_ma.model_dir      = "/tmp/fake";
            bad_ma.sequence_slots = 2;
            bad_ma.max_active     = 3;
            serve::validate_engine_options(bad_ma);
        } catch (const std::invalid_argument&) {
            threw_gt = true;
        }
        require(threw_gt, "--max-active > --slots rejected");
    }

    // --branches N accepts [0,256] and rejects 257.
    {
        EngineOptions b_opts;
        require(!b_opts.max_branches.has_value(), "--branches unset by default");
        const char* eight = "8";
        require(serve::parse_engine_flag("--branches", [&](const char*) { return eight; }, b_opts),
                "parse --branches 8");
        require(b_opts.max_branches.has_value() && *b_opts.max_branches == 8,
                "--branches sets max_branches = 8");
        const char* zero = "0";
        require(serve::parse_engine_flag("--branches", [&](const char*) { return zero; }, b_opts),
                "parse --branches 0");
        require(b_opts.max_branches.has_value() && *b_opts.max_branches == 0,
                "--branches 0 disables branch parking");
        bool threw_hi = false;
        try {
            EngineOptions bad_b;
            const char* hi = "257";
            serve::parse_engine_flag("--branches", [&](const char*) { return hi; }, bad_b);
        } catch (const std::invalid_argument&) {
            threw_hi = true;
        }
        require(threw_hi, "--branches 257 rejected");
    }
    std::cout << "  reasoning_effort & cli_common ok\n";
}

void test_speculation_controller() {
    static_assert(engine::SpeculationController::kMaxWidth == 8);
    static_assert(engine::SpeculationController::kMaxLookupDrafts == 7);
    engine::SpeculationController ctrl(engine::SpeculationMode::Auto);
    ctrl.record_step(1, 0.0040, 0.0);
    ctrl.record_step(4, 0.0045, 0.0);
    auto d = ctrl.decide(3, 7, 0.2f);
    require(d.width() >= 1 && d.width() <= 8, "speculation width within 1..8");
    require(d.source == engine::SpecSource::Mtp, "expected MTP when lookup prob is low");

    // Causal confidence trim: width narrows on low-confidence draws while Auto source selection
    // stays strictly invariant to realized draft draws (no slot-0 distribution bias).
    engine::SpeculationController df(engine::SpeculationMode::Auto,
                                     engine::SpeculationController::kMaxDflashDrafts);
    const std::array<float, 7> hi_q{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    const std::array<float, 7> lo_q{0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
    const std::array<float, 7> mid_exp{0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
    auto d_hi = df.decide(7, 7, 0.72f, 8, hi_q, hi_q);
    auto d_lo = df.decide(7, 7, 0.72f, 8, lo_q, mid_exp);
    require(d_hi.source == d_lo.source, "Auto source selection must be invariant to draft draws");
    if (d_hi.source == engine::SpecSource::Mtp) {
        require(d_hi.k == 7 && d_lo.k == 2, "expected full width on hi_q and kmin=2 on lo_q");
    }
    std::cout << "  speculation_controller ok\n";
}

void test_prompt_lookup_suffix_cache() {
    text::PromptLookup pl;
    require(pl.history_enabled(), "suffix cache enabled by default");

    // 1. Record two distinct outputs and ensure cross-request hit works after context reset
    //    without bleeding across request boundaries.
    std::vector<TokenId> resp1;
    for (TokenId t = 1000; t < 1030; ++t) resp1.push_back(t);  // 30 tokens
    std::vector<TokenId> resp2;
    for (TokenId t = 2000; t < 2020; ++t) resp2.push_back(t);  // 20 tokens
    pl.record_output(resp1);
    pl.record_output(resp2);

    // Fresh request context ending in tokens 1000..1023 (24-token exact match with resp1).
    std::vector<TokenId> ctx{5, 6, 7, 8};
    ctx.insert(ctx.end(), resp1.begin(), resp1.begin() + 24);
    std::array<TokenId, 7> out{};
    std::uint32_t n = pl.propose(ctx, out);
    // Only 6 tokens remain in resp1 (1024..1029) — must NOT bleed into resp2 (2000)!
    require(n == 6, "cross-request hit stops cleanly at request boundary");
    require(pl.last_proposal_from_history(), "proposal came from cross-request cache");
    for (std::uint32_t i = 0; i < n; ++i) {
        require(out[i] == 1024 + static_cast<TokenId>(i), "cross-request proposed token mismatch");
    }
    const float p_long = std::exp(pl.log_probability());
    require(p_long > 0.78F, "24-token exact cross-request match should have high probability");

    // 2. Short 4-token cross-request match starts conservative (~0.20) so it won't steal rounds
    //    from DFlash2 until observe() confirms hits.
    std::vector<TokenId> ctx_short{99, 98, 2000, 2001, 2002, 2003};
    n = pl.propose(ctx_short, out);
    require(n == 7 && pl.last_proposal_from_history(), "4-token cross-request match");
    require(out[0] == 2004 && out[6] == 2010, "4-token continuation tokens");
    const float p_short_init = std::exp(pl.log_probability());
    require(p_short_init <= 0.25F, "fresh 4-token cross-request match must stay conservative");
    pl.observe(std::span<const TokenId>(out.data(), 7));
    n = pl.propose(ctx_short, out);
    require(std::exp(pl.log_probability()) > 0.55F, "observe() raises history estimate on hits");

    // 3. In-context priority on equal matches, history priority on strong match vs 2-token noise.
    std::vector<TokenId> ctx_local;
    for (TokenId t = 1000; t < 1030; ++t) ctx_local.push_back(t);
    ctx_local.push_back(55555);  // separator
    for (TokenId t = 1000; t < 1024; ++t) ctx_local.push_back(t);
    n = pl.propose(ctx_local, out);
    require(n == 7 && !pl.last_proposal_from_history(),
            "in-context match should beat equal-length history match");

    // In-context only has a 2-token match (1022, 1023 -> 777), while history has a 24-token match.
    std::vector<TokenId> ctx_weak_local{1022, 1023, 777, 888};
    ctx_weak_local.insert(ctx_weak_local.end(), resp1.begin(), resp1.begin() + 24);
    n = pl.propose(ctx_weak_local, out);
    require(n == 6 && pl.last_proposal_from_history(),
            "24-token cross-request match should beat 2-token in-context coincidence");

    // 4. Disable toggle stops history proposals cleanly.
    pl.set_history_enabled(false);
    n = pl.propose(ctx, out);
    require(n == 0, "disabling history suppresses cross-request proposals");
    pl.set_history_enabled(true);

    // 5. Ring wraparound safety: overwrite > kHistoryCapacity tokens; old resp1 must be rejected,
    //    and a sequence straddling the physical ring boundary (65535 -> 0) must match bit-exact.
    std::vector<TokenId> filler(2048);
    for (std::size_t chunk = 0; chunk < (text::PromptLookup::kHistoryCapacity / 2048) + 2;
         ++chunk) {
        for (std::size_t i = 0; i < filler.size(); ++i) {
            filler[i] = static_cast<TokenId>(100000 + chunk * 2048 + i);
        }
        pl.record_output(filler);
    }
    n = pl.propose(ctx, out);
    require(n == 0, "evicted pre-wraparound entry must be rejected");

    // Chunk 31 straddles physical index 65535 -> 0 (prior writes: 30 + 1 + 20 + 1 + 31*2049 = 63571,
    // so chunk 31 spans logical [63571, 65619), crossing 65536 at offset 1965 inside chunk 31!).
    std::vector<TokenId> ctx_straddle{42, 43};
    const TokenId straddle_base = 100000 + 31 * 2048 + 1960;
    for (TokenId t = 0; t < 10; ++t) ctx_straddle.push_back(straddle_base + t);
    n = pl.propose(ctx_straddle, out);
    require(n == 7 && pl.last_proposal_from_history(),
            "match straddling physical ring wraparound boundary succeeds");
    for (std::uint32_t i = 0; i < 7; ++i) {
        require(out[i] == straddle_base + 10 + static_cast<TokenId>(i),
                "straddle wraparound continuation token mismatch");
    }

    // Record a fresh sequence right after wraparound and verify exact match.
    std::vector<TokenId> wrapped;
    for (TokenId t = 50000; t < 50020; ++t) wrapped.push_back(t);
    pl.record_output(wrapped);
    std::vector<TokenId> ctx_wrap{42, 43};
    ctx_wrap.insert(ctx_wrap.end(), wrapped.begin(), wrapped.begin() + 10);
    n = pl.propose(ctx_wrap, out);
    require(n == 7 && pl.last_proposal_from_history(), "post-wraparound match succeeds");
    for (std::uint32_t i = 0; i < 7; ++i) {
        require(out[i] == 50010 + static_cast<TokenId>(i), "post-wraparound token mismatch");
    }

    std::cout << "  prompt_lookup suffix_cache ok\n";
}

void test_anthropic_messages_adapter() {
    serve::RequestLimits limits;
    limits.default_max_tokens = 256;

    // 1. Null / non-string optional fields do not throw nlohmann::json::type_error, and
    //    interleaved [text, tool_result, text] blocks preserve chronological order.
    {
        const serve::RequestJson body = serve::RequestJson::parse(R"({
            "model": null,
            "stream": null,
            "max_tokens": 128,
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "before"},
                    {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": null, "content": "ok"},
                    {"type": "text", "text": "after"}
                ]}
            ]
        })");
        const auto req = serve::parse_anthropic_messages_request(body, limits);
        require(req.model.empty() && !req.stream, "null model/stream defaults");
        require(req.generation.max_tokens == 128, "parsed max_tokens");
        require(req.generation.messages.size() == 3, "interleaved user/tool/user turn count");
        require(req.generation.messages[0].role == ChatRole::User &&
                    req.generation.messages[0].content[0].text == "before",
                "first user block before tool_result");
        require(req.generation.messages[1].role == ChatRole::Tool &&
                    req.generation.messages[1].tool_call_id == "toolu_1",
                "tool_result turn in chronological order");
        require(req.generation.messages[2].role == ChatRole::User &&
                    req.generation.messages[2].content[0].text == "after",
                "trailing user block after tool_result");
    }

    // 2. json_schema + output_config.effort resolves cleanly without 400 conflict.
    {
        const serve::RequestJson body = serve::RequestJson::parse(R"({
            "model": "qwen4",
            "max_tokens": 64,
            "output_config": {
                "effort": "high",
                "format": {"type": "json_schema", "schema": {"type": "object"}}
            },
            "messages": [{"role": "user", "content": "Return JSON"}]
        })");
        const auto req = serve::parse_anthropic_messages_request(body, limits);
        require(req.json_schema.has_value(), "json_schema parsed");
        require(req.generation.enable_thinking == false, "json_schema disables thinking");
        require(!req.generation.reasoning_effort.has_value(),
                "json_schema clears conflicting reasoning_effort");
        const auto sem = serve::resolve_prompt_semantics(req.generation, serve::ServeOptions{});
        require(sem.enable_thinking == false, "resolved prompt semantics disables thinking");
    }

    // 3. max_tokens <= 0 is rejected as invalid_request_error (400).
    {
        bool threw = false;
        try {
            const serve::RequestJson body = serve::RequestJson::parse(R"({
                "model": "qwen4",
                "max_tokens": 0,
                "messages": [{"role": "user", "content": "hi"}]
            })");
            (void)serve::parse_anthropic_messages_request(body, limits);
        } catch (const serve::ApiException& e) {
            threw = (e.error().status == 400);
        }
        require(threw, "max_tokens=0 should throw 400 ApiException");
    }

    // 4. Empty json_mode stream omits empty text block and emits Anthropic error format cleanly.
    {
        serve::AnthropicStream s("msg_test", "qwen4", /*json_mode=*/true);
        serve::GenerationOutcome empty_out;
        const auto events = s.finish(empty_out, std::string("{}"));
        for (const auto& ev : events) {
            require(ev.find("content_block_start") == std::string::npos,
                    "empty json_mode finish should not emit empty text block");
        }
        serve::ApiError auth_err;
        auth_err.status  = 401;
        auth_err.message = "bad key";
        const auto err_json = nlohmann::json::parse(serve::make_anthropic_error_body(auth_err));
        require(err_json.at("type") == "error" &&
                    err_json.at("error").at("type") == "authentication_error",
                "401 maps to Anthropic authentication_error");
    }
    std::cout << "  anthropic_messages ok\n";
}

void test_qwen4_frontend_if_present() {
    const std::filesystem::path tok_dir = "/mnt/data/qwen4/nvfp4/tokenizer-compat";
    if (!std::filesystem::exists(tok_dir / "tokenizer.json")) {
        std::cout << "  qwen4 frontend skipped (model dir not present)\n";
        return;
    }
    auto fe = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 8192});

    // 1. Default (high) reasoning starts in reasoning.
    PromptInput in_high;
    in_high.messages.push_back({ChatRole::User, "Hello!"});
    auto p_high = fe.prepare(in_high);
    require(p_high.starts_in_reasoning, "default reasoning_effort=high should start in reasoning");
    require(p_high.rendered.find("Reasoning effort is set to high.") != std::string::npos,
            "default system prompt should state effort=high");

    // 2. reasoning_effort=off disables thinking.
    PromptInput in_off;
    in_off.messages.push_back({ChatRole::User, "Hello!"});
    in_off.options.reasoning_effort = ReasoningEffort::None;
    auto p_off = fe.prepare(in_off);
    require(!p_off.starts_in_reasoning, "effort=off should not start in reasoning");
    require(p_off.rendered.find("Reasoning effort is set to off.") != std::string::npos,
            "effort=off system prompt mismatch");

    // 3. OutputSession splits </think> and parses <tool_call> even though both are special=true.
    PromptInput in_tool;
    in_tool.messages.push_back({ChatRole::User, "What is the weather in NYC?"});
    in_tool.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})");
    auto p_tool = fe.prepare(in_tool);
    require(p_tool.starts_in_reasoning, "tool prompt starts in reasoning");

    auto sess = fe.make_output_session(p_tool, StopPolicy{}, OutputOptions{}, ThinkingControlOptions{});
    const std::string sim =
        "Let me check.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call><|im_end|>";
    auto ids = fe.tokenize_text(sim);
    std::string reasoning, content;
    for (TokenId id : ids) {
        auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), 64, FinishReason::OutputLimit);
        for (const auto& delta : sess.commit_preview()) {
            (delta.channel == OutputChannel::Reasoning ? reasoning : content) += delta.text;
        }
        if (dec.finished()) break;
    }
    auto calls = sess.take_tool_calls();
    require(reasoning == "Let me check.", "reasoning channel mismatch");
    require(calls.size() == 1 && calls[0].name == "get_weather", "tool call parse failed");
    require(calls[0].arguments_json.find("NYC") != std::string::npos, "tool call args mismatch");

    // 4. Explicit temperature=0 clears default non-thinking presence_penalty unless explicitly set.
    {
        SamplingOverrides ov_def{};
        auto r_def = fe.resolve_sampling(ov_def, /*thinking=*/false, 1);
        require(r_def.temperature == 0.7F && r_def.presence_penalty == 1.5F,
                "default non-thinking preset mismatch");
        SamplingOverrides ov_g{};
        ov_g.temperature = 0.0F;
        auto r_g = fe.resolve_sampling(ov_g, /*thinking=*/false, 1);
        require(r_g.temperature == 0.0F && r_g.presence_penalty == 0.0F,
                "explicit temperature=0 should not inherit default presence_penalty");
        SamplingOverrides ov_gp{};
        ov_gp.temperature      = 0.0F;
        ov_gp.presence_penalty = 1.5F;
        auto r_gp = fe.resolve_sampling(ov_gp, /*thinking=*/false, 1);
        require(r_gp.temperature == 0.0F && r_gp.presence_penalty == 1.5F,
                "explicit presence_penalty with temperature=0 must be respected");
    }
    std::cout << "  qwen4 frontend + reasoning + tool-call parsing ok\n";
}

void test_tool_call_parser_recovery() {
    const std::vector<std::string> tools{
        R"({"type":"function","function":{"name":"grep","parameters":{"type":"object","properties":{"pattern":{"type":"string"},"include":{"type":"string"}},"required":["pattern"]}}})"};
    auto contract = text::build_tool_call_output_contract(tools, true);
    require(contract != nullptr, "tool contract built");

    const auto make_block = [](const std::string& pattern) {
        return "<tool_call>\n<function=grep>\n<parameter=pattern>\n" + pattern +
               "\n</parameter>\n<parameter=include>\n*.py\n</parameter>\n</function>\n</tool_call>";
    };

    // 1. Clean parallel calls.
    {
        const auto out =
            text::parse_qwen_tool_call_output(make_block("A") + make_block("B") + make_block("C"), 64, *contract);
        require(out.is_tool_call_response && out.tool_calls.size() == 3, "clean parallel calls");
        require(out.diagnostics.fallback_reason == ToolCallParseFallbackReason::None, "clean fallback none");
    }

    // 2. Stray tags between valid <tool_call> blocks do not discard the turn.
    {
        const std::string text =
            "Searching." + make_block("A") + make_block("B") + "</parameter></think>" + make_block("C");
        const auto out = text::parse_qwen_tool_call_output(text, 64, *contract);
        require(out.is_tool_call_response && out.tool_calls.size() == 3,
                "recover all 3 calls across stray inter-block tags");
        require(out.content == "Searching.", "preserve prefix content before first tool call");
        require(out.diagnostics.fallback_reason == ToolCallParseFallbackReason::None, "recovered fallback none");
    }

    // 3. Stray trailing tag after the final valid call is ignored.
    {
        const auto out = text::parse_qwen_tool_call_output(make_block("A") + "</think>", 64, *contract);
        require(out.is_tool_call_response && out.tool_calls.size() == 1,
                "recover call with stray trailing tag");
    }

    // 4. Malformed first block with zero valid calls still falls back cleanly.
    {
        const auto out = text::parse_qwen_tool_call_output("<tool_call>broken", 64, *contract);
        require(!out.is_tool_call_response && out.tool_calls.empty(), "malformed first call falls back");
        require(out.diagnostics.fallback_reason == ToolCallParseFallbackReason::MalformedStructure,
                "malformed first call reason");
    }
    std::cout << "  tool-call parser recovery ok\n";
}

// A request can forbid writing its KV to --kv-cache-dir; RAM/VRAM prefix reuse stays on.
// A mistyped opt-out must be refused, never read as "cache it".
void test_kv_disk_cache_opt_out() {
    serve::RequestLimits limits;
    limits.default_max_tokens = 64;
    const serve::ServeOptions server{};
    const auto options_for = [&](const serve::GenerationRequest& generation) {
        const auto semantics = serve::resolve_prompt_semantics(generation, server);
        return serve::to_request_options(generation, server, semantics);
    };
    const auto refused = [](auto&& parse) {
        try {
            parse();
        } catch (const serve::ApiException&) {
            return true;
        }
        return false;
    };
    const std::string openai_base = R"("model":"m","messages":[{"role":"user","content":"hi"}])";
    const std::string anthropic_base = R"("model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}])";

    for (const std::string& extra : {std::string(), std::string(R"(,"kv_disk_cache":null)"),
                                     std::string(R"(,"kv_disk_cache":true)")}) {
        const auto oa = serve::parse_chat_completion_request(
            serve::RequestJson::parse("{" + openai_base + extra + "}"), limits);
        require(oa.generation.kv_disk_cache, "openai: disk cache allowed by default");
        const auto opts = options_for(oa.generation);
        require(opts.execution.allow_disk_cache && opts.execution.allow_prefix_reuse,
                "openai: default keeps disk cache and prefix reuse");
        const auto an = serve::parse_anthropic_messages_request(
            serve::RequestJson::parse("{" + anthropic_base + extra + "}"), limits);
        require(an.generation.kv_disk_cache, "anthropic: disk cache allowed by default");
    }

    const auto oa = serve::parse_chat_completion_request(
        serve::RequestJson::parse("{" + openai_base + R"(,"kv_disk_cache":false})"), limits);
    require(!oa.generation.kv_disk_cache, "openai: kv_disk_cache=false parsed");
    const auto oa_opts = options_for(oa.generation);
    require(!oa_opts.execution.allow_disk_cache, "openai: opt-out reaches the engine");
    require(oa_opts.execution.allow_prefix_reuse, "openai: opt-out keeps RAM prefix reuse");

    const auto an = serve::parse_anthropic_messages_request(
        serve::RequestJson::parse("{" + anthropic_base + R"(,"kv_disk_cache":false})"), limits);
    require(!an.generation.kv_disk_cache, "anthropic: kv_disk_cache=false parsed");
    require(!options_for(an.generation).execution.allow_disk_cache,
            "anthropic: opt-out reaches the engine");

    for (const char* bad : {R"("false")", "0", "{}"}) {
        const std::string tail = std::string(R"(,"kv_disk_cache":)") + bad + "}";
        require(refused([&] {
                    serve::parse_chat_completion_request(
                        serve::RequestJson::parse("{" + openai_base + tail), limits);
                }),
                "openai: mistyped kv_disk_cache refused");
        require(refused([&] {
                    serve::parse_anthropic_messages_request(
                        serve::RequestJson::parse("{" + anthropic_base + tail), limits);
                }),
                "anthropic: mistyped kv_disk_cache refused");
    }
    std::cout << "  kv_disk_cache per-request opt-out ok\n";
}

}  // namespace

int main() {
    std::cout << "[test_text_and_spec]\n";
    test_reasoning_effort_and_cli();
    test_speculation_controller();
    test_prompt_lookup_suffix_cache();
    test_anthropic_messages_adapter();
    test_kv_disk_cache_opt_out();
    test_tool_call_parser_recovery();
    test_qwen4_frontend_if_present();
    std::cout << "PASS\n";
    return 0;
}
