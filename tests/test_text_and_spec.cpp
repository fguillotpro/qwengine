// Host unit tests for Qwen4 frontend (chat template, tokenizer, reasoning/tool-call output
// session), speculation controller widths, and CLI option parsing.
#include "engine/speculation.h"
#include "qwengine/types.h"
#include "serve/anthropic_messages.h"
#include "serve/cli_common.h"
#include "serve/translate.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/tool_call_parser.h"

#include <cstdlib>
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

void test_exec_tool_alias() {
    using namespace qwengine::text;
    using Reason = ToolCallParseFallbackReason;
    const std::string canonical =
        R"({"type":"function","function":{"name":"exec_command","parameters":{"properties":{"cmd":{"type":"string"},"timeout_ms":{"type":"integer"}}}}})";
    const std::string wrong_type =
        R"({"type":"function","function":{"name":"exec_command","parameters":{"properties":{"cmd":{"type":"integer"}}}}})";
    const std::string malformed =
        R"({"type":"function","function":{"name":"exec_command","parameters":{"properties":{"cmd":{"type":true}}}}})";
    const std::string exact =
        R"({"type":"function","function":{"name":"exec","parameters":{"properties":{"cmd":{"type":"integer"},"timeout_ms":{"type":"integer"}}}}})";
    const std::string call =
        "<tool_call><function=exec><parameter=cmd>123</parameter>"
        "<parameter=timeout_ms>42</parameter></function></tool_call>";
    const auto parse = [&](const std::string& output, std::vector<std::string> tools) {
        return parse_qwen_tool_call_output(output, 64, *build_tool_call_output_contract(tools, true));
    };
    const auto check_fallback = [&](const std::string& output, std::vector<std::string> tools,
                                    Reason reason) {
        const auto result = parse(output, tools);
        require(!result.is_tool_call_response && result.tool_calls.empty() &&
                    result.content == output && result.diagnostics.fallback_reason == reason,
                "invalid exec alias must fall back verbatim");
    };

    const auto aliased = parse(call, {canonical});
    require(aliased.tool_calls.size() == 1 && aliased.tool_calls[0].name == "exec_command" &&
                aliased.tool_calls[0].arguments_json == R"({"cmd":"123","timeout_ms":42})",
            "exec alias must use the canonical tool contract");
    const auto exact_match = parse(call, {canonical, exact});
    require(exact_match.tool_calls.size() == 1 && exact_match.tool_calls[0].name == "exec" &&
                exact_match.tool_calls[0].arguments_json == R"({"cmd":123,"timeout_ms":42})",
            "exact exec declaration must take precedence");

    check_fallback(call, {}, Reason::UndeclaredTool);
    check_fallback(call, {wrong_type}, Reason::UndeclaredTool);
    check_fallback(call, {malformed}, Reason::UndeclaredTool);
    check_fallback(call, {canonical, wrong_type}, Reason::UndeclaredTool);
    check_fallback(call, {canonical, canonical}, Reason::UndeclaredTool);
    check_fallback("<tool_call><function=exec><parameter=timeout_ms>42</parameter>"
                   "</function></tool_call>", {canonical}, Reason::UndeclaredTool);
    check_fallback("<tool_call><function=exec>text(await tools.exec_command({}))"
                   "</function></tool_call>", {canonical}, Reason::MalformedStructure);
    check_fallback("<tool_call><function=exec><parameter=cmd>first</parameter>"
                   "<parameter=cmd>second</parameter></function></tool_call>",
                   {canonical}, Reason::DuplicateParameter);
    check_fallback("<exec><cmd>123</cmd></exec>", {canonical}, Reason::None);
}

void test_nameless_shell_tool_call() {
    using namespace qwengine::text;
    using Reason = ToolCallParseFallbackReason;
    const auto tool = [](std::string name, std::string schema) {
        return R"({"type":"function","function":{"name":")" + name +
               R"(","parameters":)" + schema + "}}";
    };
    const std::string schema =
        R"({"properties":{"cmd":{"type":"string"},"tty":{"type":"boolean"},"timeout_ms":{"type":"integer"},"workdir":{"type":"string"},"legacy":{"$ref":"#/opaque"}}})";
    const std::string shell = tool("exec_command", schema);
    const std::string alias = tool("exec", schema);
    const std::string cmd_only = tool("run_shell", R"({"properties":{"cmd":{"type":"string"}}})");
    const std::string no_cmd = tool("configure", R"({"properties":{"tty":{"type":"boolean"},"timeout_ms":{"type":"integer"}}})");
    const std::string opaque = tool("maybe_shell", R"({"$ref":"#/opaque"})");
    const std::string opaque_fields = tool("maybe_shell", R"({"properties":{"cmd":{"$ref":"#/opaque"},"tty":{"$ref":"#/opaque"},"timeout_ms":{"$ref":"#/opaque"}}})");
    const std::string wrong_cmd = tool("exec_command", R"({"properties":{"cmd":{"type":"integer"}}})");
    const std::string opaque_shell = tool("exec_command", R"({"$ref":"#/opaque","properties":{"cmd":{"type":"string"}}})");
    const std::string command = "<tool_call><parameter=cmd>123</parameter>";
    const std::string tty = "<parameter=tty>TRUE</parameter>";
    const std::string timeout = "<parameter=timeout_ms>42</parameter>";
    const std::string close = "</tool_call>";
    const std::string call = command + tty + timeout + close;
    const auto parse = [](const std::string& output, std::vector<std::string> tools) {
        return parse_qwen_tool_call_output(output, 64, *build_tool_call_output_contract(tools, true));
    };
    const auto check_fallback = [&](const std::string& output, std::vector<std::string> tools,
                                    Reason reason = Reason::UndeclaredTool) {
        const auto result = parse(output, tools);
        if (result.is_tool_call_response || !result.tool_calls.empty() ||
            result.content != output || result.diagnostics.fallback_reason != reason) {
            std::cerr << "Invalid nameless call did not fall back verbatim: " << output << '\n';
            std::exit(1);
        }
    };

    const auto recovered = parse("Running now.\n" + call, {shell, cmd_only, no_cmd});
    require(recovered.is_tool_call_response && recovered.content == "Running now." &&
                recovered.tool_calls.size() == 1 &&
                recovered.tool_calls[0].name == "exec_command" &&
                recovered.tool_calls[0].arguments_json == R"({"cmd":"123","tty":true,"timeout_ms":42})",
            "nameless shell call must recover with typed arguments");
    const auto empty_string = parse(command + "<parameter=workdir></parameter>" + close, {shell});
    require(empty_string.tool_calls.size() == 1 &&
                empty_string.tool_calls[0].arguments_json == R"({"cmd":"123","workdir":""})",
            "declared string policy must retain an empty optional string");

    check_fallback(call, {});
    check_fallback(call, {alias});
    check_fallback(command + close, {wrong_cmd});
    check_fallback(command + close, {opaque_shell});
    check_fallback(call, {shell, shell});
    check_fallback(call, {shell, wrong_cmd});
    check_fallback(call, {shell, alias});
    check_fallback(command + close, {shell, cmd_only});
    check_fallback(call, {shell, opaque});
    check_fallback(call, {shell, opaque_fields});
    check_fallback("<tool_call>" + tty + close, {shell});
    check_fallback("<tool_call><parameter=cmd>\n \t\n</parameter>" + close, {shell});
    check_fallback(command + "<parameter=unknown>foo</parameter>" + close, {shell});
    check_fallback(command + "<parameter=legacy>foo</parameter>" + close, {shell});
    check_fallback(command + "<parameter=tty>yes</parameter>" + close, {shell});
    check_fallback(command + "<parameter=timeout_ms>2.5</parameter>" + close, {shell});
    check_fallback(command + "<parameter=timeout_ms></parameter>" + close, {shell});
    check_fallback(call + command, {shell}, Reason::MalformedStructure);
    check_fallback(command + "</function>" + close, {shell}, Reason::MalformedStructure);
    check_fallback(command + tty + tty + close, {shell}, Reason::DuplicateParameter);
    check_fallback("<tool_call><parameter=cmd>echo</tool_call></parameter>" + close,
                   {shell}, Reason::MalformedStructure);
    check_fallback(call + "<tool_call><function=unknown></function></tool_call>", {shell});
    check_fallback(call + " trailing text", {shell}, Reason::TrailingContent);

    const std::string named_call =
        "<tool_call><function=exec_command><parameter=cmd>123</parameter>"
        "<parameter=tty>yes</parameter><parameter=timeout_ms></parameter></function></tool_call>";
    const auto named = parse(named_call, {shell, shell});
    require(named.tool_calls.size() == 1 &&
                named.tool_calls[0].arguments_json == R"({"cmd":"123","tty":"yes"})" &&
                named.diagnostics.schema_mismatch_arguments == 1 &&
                named.diagnostics.empty_arguments_omitted == 1,
            "exact name with identical declarations must use declared normalization");
    const auto conflicting = parse(named_call, {shell, wrong_cmd, shell});
    require(conflicting.tool_calls.size() == 1 &&
                conflicting.tool_calls[0].arguments_json == R"({"cmd":123,"tty":"yes","timeout_ms":""})" &&
                conflicting.diagnostics.schema_mismatch_arguments == 0 &&
                conflicting.diagnostics.empty_arguments_omitted == 0,
            "exact name with conflicting declarations must use legacy normalization");
}

void test_truncated_tool_batch() {
    using namespace qwengine::text;
    const std::vector<std::string> tools{
        R"({"type":"function","function":{"name":"exec_command","parameters":{"properties":{"cmd":{"type":"string"}}}}})"};
    const auto contract = build_tool_call_output_contract(tools, true);
    const std::string open = "<tool_call><parameter=cmd>";
    const std::string truncated = open + std::string(719 - open.size(), 'x');
    const std::string complete = open + "echo ok</parameter></tool_call>";
    const auto decode = [&](std::string_view body, bool capacity_limited, bool enabled = true) {
        ToolCallOutputDecoder decoder(enabled ? contract : nullptr, 64);
        std::string visible = decoder.feed("Working");
        visible += decoder.feed("\n");
        visible += decoder.feed(body.substr(0, 3));
        visible += decoder.feed(body.substr(3));
        auto terminal = decoder.finish(capacity_limited);
        terminal.content.insert(0, visible);
        return terminal;
    };

    const auto cut = decode(truncated, true);
    require(cut.content == "Working" && cut.tool_calls.empty() &&
                cut.diagnostics.marker_seen && cut.diagnostics.structured_call_count == 0,
            "capacity cut inside a 719-byte nameless tool region must keep only the visible prefix");
    for (const std::string& incomplete : {truncated, open + "literal </tool_call>",
                                          std::string("<tool_cal")}) {
        const auto mixed = decode(complete + incomplete, true);
        require(mixed.content == "Working" && mixed.tool_calls.empty(),
                "truncated mixed tool batch must emit neither XML nor calls");
    }
    const auto batch = decode(complete + complete, true);
    require(batch.content == "Working" && batch.tool_calls.size() == 2 &&
                batch.tool_calls[0].name == "exec_command" &&
                batch.tool_calls[0].arguments_json == R"({"cmd":"echo ok"})",
            "complete batch at capacity must keep both calls and nameless repair");
    require(decode(truncated, false).content == "Working\n" + truncated,
            "normal stop must restore malformed XML verbatim");
    require(decode(truncated, true, false).content == "Working\n" + truncated,
            "tool-disabled output must preserve XML verbatim");
    require(decode("<tool_cal", true).content == "Working\n" &&
                decode("<tool_cal", false).content == "Working\n<tool_cal",
            "recognizable partial tool marker must be suppressed only at capacity");
    require(decode("All done.", false).content == "Working\nAll done." &&
                decode("Compare <", true).content == "Working\nCompare <" &&
                decode("Compare <t", true).content == "Working\nCompare <t",
            "ordinary text must keep its trailing bytes");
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
    const char* tokenizer_dir = std::getenv("QWENGINE_TEST_TOKENIZER_DIR");
    const std::filesystem::path tok_dir =
        tokenizer_dir != nullptr ? tokenizer_dir : "/mnt/data/qwen4/nvfp4/tokenizer-compat";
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

    const auto check_capacity = [&](std::span<const TokenId> tokens, FinishReason limit,
                                    bool between_rounds, std::string_view expected) {
        auto session =
            fe.make_output_session(p_tool, StopPolicy{}, OutputOptions{}, ThinkingControlOptions{});
        const auto size = static_cast<std::uint32_t>(tokens.size());
        const auto decision = session.preview_model(tokens, size + between_rounds, limit);
        require(decision.finish_reason == (between_rounds ? FinishReason::None : limit),
                "model preview must retain the actual finish reason");
        std::string visible;
        const auto publish = [&] {
            for (const auto& delta : session.commit_preview()) {
                if (delta.channel == OutputChannel::Content) { visible += delta.text; }
            }
        };
        publish();
        if (between_rounds) {
            require(session.preview_terminal(limit).finish_reason == limit,
                    "between-round preview must retain the actual finish reason");
            publish();
        }
        require(visible == expected && session.take_tool_calls().empty(),
                "capacity terminal must suppress unfinished tool XML and preserve plain content");
    };
    const std::string open = "<tool_call><function=get_weather><parameter=city>";
    const std::string raw_xml = open + std::string(719 - open.size(), 'x');
    auto capped = fe.tokenize_text("Thinking.</think>Working\n" + raw_xml);
    constexpr std::size_t output_cap = 192;
    require(capped.size() <= output_cap, "719-byte regression fixture must fit in the output cap");
    capped.insert(capped.begin(), output_cap - capped.size(), capped.front());
    check_capacity(capped, FinishReason::OutputLimit, false, "Working");
    check_capacity(fe.tokenize_text("Thinking.</think>Working\n<tool_call><parameter=city>NYC"),
                   FinishReason::ContextCapacity, true, "Working");
    check_capacity(fe.tokenize_text("Thinking.</think>Compare <"),
                   FinishReason::OutputLimit, false, "Compare <");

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

}  // namespace

int main() {
    std::cout << "[test_text_and_spec]\n";
    test_exec_tool_alias();
    test_nameless_shell_tool_call();
    test_truncated_tool_batch();
    test_reasoning_effort_and_cli();
    test_speculation_controller();
    test_anthropic_messages_adapter();
    test_qwen4_frontend_if_present();
    std::cout << "PASS\n";
    return 0;
}
