#pragma once

// Anthropic Messages API (POST /v1/messages, /v1/messages/count_tokens) wire adapter, added for
// clients such as Claude Code that speak only the Anthropic protocol. It maps onto the same
// protocol-neutral GenerationRequest/GenerationOutcome the OpenAI adapter uses, so no external
// translation proxy is needed.

#include "serve/generation_service.h"
#include "serve/request.h"
#include "serve/request_json.h"

#include <nlohmann/json.hpp>

#include <optional>
#include <string>
#include <vector>

namespace qwengine::serve {

struct AnthropicRequest {
    std::string model;
    GenerationRequest generation;
    bool stream = false;
    // Set when the client asked for structured output (output_config.format / output_format with
    // a JSON schema). The engine has no constrained decoding, so the schema is given to the model
    // as an instruction and the first JSON value in the answer is returned.
    std::optional<std::string> json_schema;
};

AnthropicRequest parse_anthropic_messages_request(const RequestJson& body,
                                                  const RequestLimits& limits);

// Builds the non-streamed Message object.
std::string make_anthropic_message_response(const std::string& id, const std::string& model,
                                            const GenerationOutcome& outcome,
                                            const std::optional<std::string>& json_schema);

std::string make_anthropic_error_body(const ApiError& error);
std::string anthropic_message_id();

// Streaming encoder: returns complete SSE events ("event: x\ndata: {...}\n\n").
class AnthropicStream {
public:
    AnthropicStream(std::string id, std::string model, bool json_mode);

    std::string start(int prompt_tokens);
    std::string reasoning_delta(const std::string& text);
    std::string content_delta(const std::string& text);
    std::vector<std::string> finish(const GenerationOutcome& outcome,
                                    const std::optional<std::string>& json_schema);
    static std::string error_event(const ApiError& error);

private:
    std::string close_block();
    std::string open_block(const nlohmann::json& block);

    std::string id_;
    std::string model_;
    bool json_mode_ = false;
    int index_      = -1;
    enum class Open { None, Thinking, Text } open_ = Open::None;
};

} // namespace qwengine::serve
