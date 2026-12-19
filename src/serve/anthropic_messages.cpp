#include "serve/anthropic_messages.h"

#include "serve/request_validation.h"

#include <qwengine/types.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>

namespace qwengine::serve {
namespace {

using Json = RequestJson;

std::string str_field(const Json& obj, const char* key, const std::string& fallback = {}) {
    if (obj.contains(key) && obj.at(key).is_string()) { return obj.at(key).get<std::string>(); }
    return fallback;
}

bool bool_field(const Json& obj, const char* key, bool fallback = false) {
    if (obj.contains(key) && obj.at(key).is_boolean()) { return obj.at(key).get<bool>(); }
    return fallback;
}

std::string random_hex(std::size_t n) {
    static thread_local std::mt19937_64 rng{std::random_device{}() ^
                                            static_cast<std::uint64_t>(
                                                std::chrono::steady_clock::now().time_since_epoch().count())};
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(n, '0');
    for (auto& c : out) { c = kHex[rng() & 15u]; }
    return out;
}

// Text of a content value that may be a string or an array of blocks (text, image, ...).
std::string flatten_text(const Json& content) {
    if (content.is_null()) { return {}; }
    if (content.is_string()) { return content.get<std::string>(); }
    std::string out;
    if (!content.is_array()) { return out; }
    for (const Json& block : content) {
        if (!block.is_object()) { continue; }
        const std::string type = str_field(block, "type");
        if (type == "text" && block.contains("text") && block.at("text").is_string()) {
            if (!out.empty()) { out += "\n"; }
            out += block.at("text").get<std::string>();
        } else if (type == "image" || type == "document") {
            if (!out.empty()) { out += "\n"; }
            out += "[" + type + " omitted: this server reads text only]";
        }
    }
    return out;
}

void add_text_part(ChatTurn& turn, const std::string& text) {
    if (text.empty()) { return; }
    ContentPart part;
    part.text     = text;
    part.type_raw = "text";
    turn.content.push_back(std::move(part));
}

void parse_system(const Json& body, GenerationRequest& out, std::string& system_text) {
    if (!body.contains("system") || body.at("system").is_null()) { return; }
    system_text = flatten_text(body.at("system"));
}

void parse_messages(const Json& body, GenerationRequest& out) {
    if (!body.contains("messages") || !body.at("messages").is_array()) {
        bad_request("messages must be an array", "messages");
    }
    for (const Json& msg : body.at("messages")) {
        if (!msg.is_object() || !msg.contains("role") || !msg.at("role").is_string()) {
            bad_request("each message needs a string role", "messages");
        }
        const std::string role = msg.at("role").get<std::string>();
        const Json content     = msg.contains("content") ? msg.at("content") : Json();
        if (role == "user") {
            ChatTurn user;
            user.role = ChatRole::User;
            if (content.is_string()) {
                add_text_part(user, content.get<std::string>());
            } else if (content.is_array()) {
                for (const Json& block : content) {
                    if (!block.is_object()) { continue; }
                    const std::string type = str_field(block, "type");
                    if (type == "tool_result") {
                        if (!user.content.empty()) {
                            out.messages.push_back(std::move(user));
                            user      = ChatTurn{};
                            user.role = ChatRole::User;
                        }
                        ChatTurn tool;
                        tool.role         = ChatRole::Tool;
                        tool.tool_call_id = str_field(block, "tool_use_id");
                        std::string text  = block.contains("content") ? flatten_text(block.at("content"))
                                                                      : std::string();
                        if (bool_field(block, "is_error", false)) { text = "Error: " + text; }
                        add_text_part(tool, text.empty() ? std::string("(no output)") : text);
                        out.messages.push_back(std::move(tool));
                    } else if (type == "text") {
                        add_text_part(user, str_field(block, "text"));
                    } else if (type == "image") {
                        if (block.contains("source") && block.at("source").is_object()) {
                            const Json& src        = block.at("source");
                            const std::string kind = str_field(src, "type");
                            if (kind == "base64") {
                                const std::string data = str_field(src, "data");
                                if (data.empty()) {
                                    bad_request("image source.data must not be empty", "messages");
                                }
                                const std::string media = str_field(src, "media_type", "image/png");
                                ContentPart part;
                                part.type_raw  = "image_url";
                                part.is_image  = true;
                                part.image_url = "data:" + media + ";base64," + data;
                                user.content.push_back(std::move(part));
                            } else if (kind == "url") {
                                const std::string url = str_field(src, "url");
                                if (url.empty()) {
                                    bad_request("image source.url must not be empty", "messages");
                                }
                                ContentPart part;
                                part.type_raw  = "image_url";
                                part.is_image  = true;
                                part.image_url = url;
                                user.content.push_back(std::move(part));
                            } else {
                                add_text_part(user, "[image omitted: unsupported source type]");
                            }
                        } else {
                            add_text_part(user, "[image omitted: missing source]");
                        }
                    } else if (type == "document") {
                        add_text_part(user, "[document omitted: this server reads text only]");
                    }
                }
            } else {
                bad_request("user content must be a string or an array of blocks", "messages");
            }
            if (!user.content.empty()) { out.messages.push_back(std::move(user)); }
        } else if (role == "assistant") {
            ChatTurn assistant;
            assistant.role = ChatRole::Assistant;
            if (content.is_string()) {
                add_text_part(assistant, content.get<std::string>());
            } else if (content.is_array()) {
                for (const Json& block : content) {
                    if (!block.is_object()) { continue; }
                    const std::string type = str_field(block, "type");
                    if (type == "text") {
                        add_text_part(assistant, str_field(block, "text"));
                    } else if (type == "thinking") {
                        assistant.reasoning_content += str_field(block, "thinking");
                    } else if (type == "tool_use") {
                        ToolCall call;
                        call.id             = str_field(block, "id");
                        call.name           = str_field(block, "name");
                        call.arguments_json = block.contains("input") ? block.at("input").dump() : "{}";
                        assistant.tool_calls.push_back(std::move(call));
                    }
                }
            }
            out.messages.push_back(std::move(assistant));
        } else {
            bad_request("role must be 'user' or 'assistant'", "messages");
        }
    }
    if (out.messages.empty()) { bad_request("messages must not be empty", "messages"); }
}

void parse_tools(const Json& body, GenerationRequest& out) {
    if (!body.contains("tools") || !body.at("tools").is_array()) { return; }
    for (const Json& item : body.at("tools")) {
        if (!item.is_object() || !item.contains("name") || !item.at("name").is_string()) { continue; }
        // Anthropic server tools (web_search_..., code_execution_...) carry a versioned type and no
        // input_schema; the local engine cannot run them, so they are left out.
        if (item.contains("type") && item.at("type").is_string() &&
            item.at("type").get<std::string>() != "custom" && !item.contains("input_schema")) {
            continue;
        }
        ToolDefinition tool;
        tool.name = item.at("name").get<std::string>();
        if (!valid_tool_name(tool.name, out.tool_name_max_length)) { continue; }
        if (item.contains("description") && item.at("description").is_string()) {
            tool.description = item.at("description").get<std::string>();
        }
        tool.input_schema_json =
            item.contains("input_schema") && item.at("input_schema").is_object()
                ? item.at("input_schema").dump()
                : Json{{"type", "object"}, {"properties", Json::object()}}.dump();
        out.tools.push_back(std::move(tool));
    }
}

void parse_tool_choice(const Json& body, GenerationRequest& out) {
    if (!body.contains("tool_choice") || !body.at("tool_choice").is_object()) { return; }
    const std::string type = str_field(body.at("tool_choice"), "type", "auto");
    // "any" and {"type":"tool"} cannot be guaranteed by the engine; they degrade to auto.
    out.tool_choice.mode = type == "none" ? ToolChoiceMode::None : ToolChoiceMode::Auto;
}

void parse_thinking(const Json& body, GenerationRequest& out) {
    if (body.contains("thinking") && body.at("thinking").is_object()) {
        const Json& t          = body.at("thinking");
        const std::string type = str_field(t, "type");
        if (type == "disabled") {
            out.enable_thinking = false;
        } else if (type == "enabled" || type == "adaptive") {
            out.enable_thinking = true;
            if (t.contains("budget_tokens") && t.at("budget_tokens").is_number_unsigned()) {
                const auto raw      = t.at("budget_tokens").get<std::uint64_t>();
                out.thinking_budget = static_cast<std::uint32_t>(
                    std::min<std::uint64_t>(raw, std::numeric_limits<std::uint32_t>::max()));
            }
        }
    }
    if (body.contains("output_config") && body.at("output_config").is_object()) {
        const Json& oc = body.at("output_config");
        if (oc.contains("effort") && oc.at("effort").is_string()) {
            if (auto e = qwengine::parse_reasoning_effort(oc.at("effort").get<std::string>())) {
                const bool enables = *e != qwengine::ReasoningEffort::None;
                if (!out.enable_thinking || *out.enable_thinking == enables) {
                    out.reasoning_effort = *e;
                }
            }
        }
    }
}

std::optional<std::string> parse_json_schema(const Json& body) {
    const Json* fmt = nullptr;
    if (body.contains("output_config") && body.at("output_config").is_object() &&
        body.at("output_config").contains("format")) {
        fmt = &body.at("output_config").at("format");
    } else if (body.contains("output_format")) {
        fmt = &body.at("output_format");
    }
    if (fmt == nullptr || !fmt->is_object()) { return std::nullopt; }
    const std::string type = str_field(*fmt, "type");
    if (type != "json_schema" && type != "json") { return std::nullopt; }
    if (fmt->contains("schema")) { return fmt->at("schema").dump(); }
    if (fmt->contains("json_schema") && fmt->at("json_schema").is_object() &&
        fmt->at("json_schema").contains("schema")) {
        return fmt->at("json_schema").at("schema").dump();
    }
    return std::string("{}");
}

void parse_sampling(const Json& body, GenerationRequest& out) {
    out.sampling.temperature = optional_number(body, "temperature");
    out.sampling.top_p       = optional_number(body, "top_p");
    out.sampling.top_k       = optional_int(body, "top_k");
    if (body.contains("stop_sequences") && body.at("stop_sequences").is_array()) {
        for (const Json& s : body.at("stop_sequences")) {
            if (s.is_string() && !s.get<std::string>().empty()) {
                out.stop_strings.push_back(s.get<std::string>());
            }
        }
    }
}

// First complete JSON object/array in `text` (the model may wrap it in prose or a code fence).
std::string extract_json(const std::string& text) {
    for (std::size_t start = 0; start < text.size(); ++start) {
        if (text[start] != '{' && text[start] != '[') { continue; }
        int depth      = 0;
        bool in_string = false;
        bool escaped   = false;
        for (std::size_t i = start; i < text.size(); ++i) {
            const char c = text[i];
            if (in_string) {
                if (escaped) { escaped = false; }
                else if (c == '\\') { escaped = true; }
                else if (c == '"') { in_string = false; }
                continue;
            }
            if (c == '"') { in_string = true; }
            else if (c == '{' || c == '[') { ++depth; }
            else if (c == '}' || c == ']') {
                if (--depth == 0) {
                    std::string candidate = text.substr(start, i - start + 1);
                    if (nlohmann::json::accept(candidate)) { return candidate; }
                    break;
                }
            }
        }
    }
    return text;
}

const char* stop_reason(const GenerationOutcome& outcome) {
    if (!outcome.tool_calls.empty()) { return "tool_use"; }
    switch (outcome.finish_reason) {
    case qwengine::FinishReason::StopString: return "stop_sequence";
    case qwengine::FinishReason::OutputLimit:
    case qwengine::FinishReason::ContextCapacity: return "max_tokens";
    default: return "end_turn";
    }
}

nlohmann::json usage_json(const GenerationOutcome& outcome) {
    const int reused = static_cast<int>(outcome.metrics.reused_prompt_tokens);
    return nlohmann::json{{"input_tokens", std::max(0, outcome.prompt_tokens - reused)},
                          {"cache_creation_input_tokens", 0},
                          {"cache_read_input_tokens", reused},
                          {"output_tokens", outcome.completion_tokens}};
}

nlohmann::json tool_use_block(const qwengine::GeneratedToolCall& call) {
    nlohmann::json input = nlohmann::json::object();
    try {
        input = nlohmann::json::parse(call.arguments_json.empty() ? "{}" : call.arguments_json);
        if (!input.is_object()) { input = nlohmann::json{{"value", input}}; }
    } catch (const std::exception&) {
        input = nlohmann::json{{"raw_arguments", call.arguments_json}};
    }
    return nlohmann::json{{"type", "tool_use"},
                          {"id", "toolu_" + random_hex(24)},
                          {"name", call.name},
                          {"input", std::move(input)}};
}

std::string sse(const char* event, const nlohmann::json& data) {
    return std::string("event: ") + event + "\ndata: " + data.dump() + "\n\n";
}

} // namespace

AnthropicRequest parse_anthropic_messages_request(const RequestJson& body,
                                                  const RequestLimits& limits) {
    if (!body.is_object()) { bad_request("request body must be a JSON object"); }
    AnthropicRequest out;
    out.model  = str_field(body, "model");
    out.stream = bool_field(body, "stream", false);
    std::string system_text;
    parse_system(body, out.generation, system_text);
    parse_tools(body, out.generation);
    parse_tool_choice(body, out.generation);
    parse_messages(body, out.generation);
    parse_sampling(body, out.generation);
    parse_thinking(body, out.generation);
    out.json_schema = parse_json_schema(body);
    if (out.json_schema) {
        if (!system_text.empty()) { system_text += "\n\n"; }
        system_text += "Answer with a single JSON value that matches this JSON Schema, and nothing "
                       "else (no prose, no code fence):\n" + *out.json_schema;
        out.generation.enable_thinking = false;
        out.generation.reasoning_effort.reset();
        out.generation.thinking_budget.reset();
    }
    if (!system_text.empty()) {
        ChatTurn sys;
        sys.role = ChatRole::System;
        add_text_part(sys, system_text);
        out.generation.messages.insert(out.generation.messages.begin(), std::move(sys));
    }
    const std::optional<int> max_tokens = optional_int(body, "max_tokens");
    if (max_tokens && *max_tokens <= 0) {
        bad_request("max_tokens must be positive", "max_tokens");
    }
    out.generation.max_tokens = max_tokens ? *max_tokens : limits.default_max_tokens;
    // Strict: a mistyped opt-out is refused, never read as consent to cache on disk.
    out.generation.kv_disk_cache = optional_bool(body, "kv_disk_cache", true);
    return out;
}

std::string anthropic_message_id() { return "msg_" + random_hex(24); }

std::string make_anthropic_error_body(const ApiError& error) {
    std::string type = error.type;
    if (error.status == 401) { type = "authentication_error"; }
    else if (error.status == 404) { type = "not_found_error"; }
    else if (error.status == 429) { type = "rate_limit_error"; }
    else if (error.status == 503) { type = "overloaded_error"; }
    else if (error.status >= 500) { type = "api_error"; }
    else { type = "invalid_request_error"; }
    return nlohmann::json{{"type", "error"}, {"error", {{"type", type}, {"message", error.message}}}}.dump();
}

std::string make_anthropic_message_response(const std::string& id, const std::string& model,
                                            const GenerationOutcome& outcome,
                                            const std::optional<std::string>& json_schema) {
    nlohmann::json content = nlohmann::json::array();
    if (!outcome.reasoning.empty() && !json_schema) {
        content.push_back({{"type", "thinking"}, {"thinking", outcome.reasoning}, {"signature", ""}});
    }
    const std::string text = json_schema ? extract_json(outcome.text) : outcome.text;
    if (!text.empty()) { content.push_back({{"type", "text"}, {"text", text}}); }
    for (const auto& call : outcome.tool_calls) { content.push_back(tool_use_block(call)); }
    nlohmann::json body{{"id", id},
                        {"type", "message"},
                        {"role", "assistant"},
                        {"model", model},
                        {"content", std::move(content)},
                        {"stop_reason", stop_reason(outcome)},
                        {"stop_sequence", outcome.matched_stop_string ? nlohmann::json(*outcome.matched_stop_string)
                                                                      : nlohmann::json(nullptr)},
                        {"usage", usage_json(outcome)}};
    return body.dump();
}

AnthropicStream::AnthropicStream(std::string id, std::string model, bool json_mode)
    : id_(std::move(id)), model_(std::move(model)), json_mode_(json_mode) {}

std::string AnthropicStream::start(int prompt_tokens) {
    nlohmann::json message{{"id", id_},
                           {"type", "message"},
                           {"role", "assistant"},
                           {"model", model_},
                           {"content", nlohmann::json::array()},
                           {"stop_reason", nullptr},
                           {"stop_sequence", nullptr},
                           {"usage", {{"input_tokens", prompt_tokens},
                                      {"cache_creation_input_tokens", 0},
                                      {"cache_read_input_tokens", 0},
                                      {"output_tokens", 0}}}};
    return sse("message_start", {{"type", "message_start"}, {"message", std::move(message)}});
}

std::string AnthropicStream::open_block(const nlohmann::json& block) {
    ++index_;
    return sse("content_block_start",
               {{"type", "content_block_start"}, {"index", index_}, {"content_block", block}});
}

std::string AnthropicStream::close_block() {
    std::string out;
    if (open_ == Open::Thinking) {
        out += sse("content_block_delta", {{"type", "content_block_delta"},
                                           {"index", index_},
                                           {"delta", {{"type", "signature_delta"}, {"signature", ""}}}});
    }
    if (open_ != Open::None) {
        out += sse("content_block_stop", {{"type", "content_block_stop"}, {"index", index_}});
    }
    open_ = Open::None;
    return out;
}

std::string AnthropicStream::reasoning_delta(const std::string& text) {
    if (json_mode_ || text.empty()) { return {}; }
    std::string out;
    if (open_ != Open::Thinking) {
        out += close_block();
        out += open_block({{"type", "thinking"}, {"thinking", ""}, {"signature", ""}});
        open_ = Open::Thinking;
    }
    out += sse("content_block_delta", {{"type", "content_block_delta"},
                                       {"index", index_},
                                       {"delta", {{"type", "thinking_delta"}, {"thinking", text}}}});
    return out;
}

std::string AnthropicStream::content_delta(const std::string& text) {
    if (json_mode_ || text.empty()) { return {}; } // JSON answers are sent whole at the end
    std::string out;
    if (open_ != Open::Text) {
        out += close_block();
        out += open_block({{"type", "text"}, {"text", ""}});
        open_ = Open::Text;
    }
    out += sse("content_block_delta", {{"type", "content_block_delta"},
                                       {"index", index_},
                                       {"delta", {{"type", "text_delta"}, {"text", text}}}});
    return out;
}

std::vector<std::string> AnthropicStream::finish(const GenerationOutcome& outcome,
                                                 const std::optional<std::string>& json_schema) {
    std::vector<std::string> out;
    if (json_mode_) {
        const std::string text = extract_json(outcome.text);
        if (!text.empty()) {
            out.push_back(open_block({{"type", "text"}, {"text", ""}}));
            out.push_back(sse("content_block_delta", {{"type", "content_block_delta"},
                                                      {"index", index_},
                                                      {"delta", {{"type", "text_delta"}, {"text", text}}}}));
            out.push_back(sse("content_block_stop", {{"type", "content_block_stop"}, {"index", index_}}));
        }
    } else {
        const std::string closing = close_block();
        if (!closing.empty()) { out.push_back(closing); }
    }
    (void)json_schema;
    for (const auto& call : outcome.tool_calls) {
        nlohmann::json block = tool_use_block(call);
        const std::string args = block.at("input").dump();
        block["input"]         = nlohmann::json::object();
        out.push_back(open_block(block));
        out.push_back(sse("content_block_delta",
                          {{"type", "content_block_delta"},
                           {"index", index_},
                           {"delta", {{"type", "input_json_delta"}, {"partial_json", args}}}}));
        out.push_back(sse("content_block_stop", {{"type", "content_block_stop"}, {"index", index_}}));
    }
    out.push_back(sse("message_delta",
                      {{"type", "message_delta"},
                       {"delta", {{"stop_reason", stop_reason(outcome)},
                                  {"stop_sequence", outcome.matched_stop_string
                                                        ? nlohmann::json(*outcome.matched_stop_string)
                                                        : nlohmann::json(nullptr)}}},
                       {"usage", usage_json(outcome)}}));
    out.push_back(sse("message_stop", {{"type", "message_stop"}}));
    return out;
}

std::string AnthropicStream::error_event(const ApiError& error) {
    return "event: error\ndata: " + make_anthropic_error_body(error) + "\n\n";
}

} // namespace qwengine::serve
