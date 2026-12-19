// Anthropic Messages API routes (/v1/messages, /v1/messages/count_tokens) over the same
// GenerationService the OpenAI route uses. Mirrors openai_chat_http.cpp.
#include "serve/http_server.h"

#include "serve/anthropic_messages.h"
#include "serve/http_transport.h"

#include <spdlog/spdlog.h>

#include <atomic>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace qwengine::serve {
namespace {

ApiError internal_error(const std::string& message) {
    ApiError error;
    error.status  = 500;
    error.type    = "api_error";
    error.message = message;
    return error;
}

void write_anthropic_error(httplib::Response& res, const ApiError& error) {
    res.status = error.status;
    res.set_content(make_anthropic_error_body(error), "application/json");
}

} // namespace

void HttpServer::handle_anthropic_count_tokens(const httplib::Request& req, httplib::Response& res) {
    try {
        RequestLimits limits;
        limits.default_max_tokens = options_.default_max_tokens;
        const AnthropicRequest request = parse_anthropic_messages_request(parse_json_body(req), limits);
        const int tokens = service_->count_prompt_tokens(request.generation,
                                                         [&req] { return client_disconnected(req); });
        res.set_content(nlohmann::json{{"input_tokens", tokens}}.dump(), "application/json");
    } catch (const ApiException& exception) {
        write_anthropic_error(res, exception.error());
    } catch (const std::exception& exception) {
        write_anthropic_error(res, internal_error(exception.what()));
    }
}

void HttpServer::handle_anthropic_messages(const httplib::Request& req, httplib::Response& res) {
    AnthropicRequest request;
    try {
        RequestLimits limits;
        limits.default_max_tokens = options_.default_max_tokens;
        request = parse_anthropic_messages_request(parse_json_body(req), limits);
    } catch (const ApiException& exception) {
        write_anthropic_error(res, exception.error());
        return;
    } catch (const std::exception& exception) {
        write_anthropic_error(res, internal_error(exception.what()));
        return;
    }

    const std::uint64_t req_id = ++request_seq_;
    PreparedRequest prepared;
    try {
        const qwengine::GenerationObservationOptions observation{
            .phase_timings   = true,
            .live_timings    = false,
            .prompt_progress = false,
        };
        prepared = service_->prepare(request.generation,
                                     request.stream ? GenerationConsumerMode::Streaming
                                                    : GenerationConsumerMode::Aggregate,
                                     observation, [&req] { return client_disconnected(req); });
    } catch (const ApiException& exception) {
        logger_->info("request {} rejected: {} ({})", req_id, exception.error().message,
                      exception.error().status);
        write_anthropic_error(res, exception.error());
        return;
    } catch (const std::exception& exception) {
        logger_->error("request {} rejected: {}", req_id, exception.what());
        write_anthropic_error(res, internal_error(exception.what()));
        return;
    }

    const std::string model = options_.model_id;
    const std::string id    = anthropic_message_id();
    auto lifecycle          = std::make_shared<RequestLifecycle>(
        *this, req_id,
        "messages stream=" + std::string(request.stream ? "true" : "false") +
            " messages=" + std::to_string(request.generation.messages.size()) +
            " tools=" + std::to_string(request.generation.tools.size()) +
            " prompt_tokens=" + std::to_string(prepared.prompt_tokens) +
            " max_tokens=" + std::to_string(request.generation.max_tokens) +
            (request.json_schema ? " json_schema" : "") +
            (request.generation.kv_disk_cache ? "" : " kv_disk_cache=off"));

    if (!request.stream) {
        GenerationOutcome outcome;
        try {
            outcome = service_->run(prepared, nullptr, [&req] { return client_disconnected(req); });
        } catch (const ApiException& exception) {
            lifecycle->failure(exception.error().message);
            write_anthropic_error(res, exception.error());
            return;
        } catch (const std::exception& exception) {
            lifecycle->failure(exception.what());
            write_anthropic_error(res, internal_error(exception.what()));
            return;
        }
        lifecycle->done(outcome);
        try {
            set_owned_json_content(res, make_anthropic_message_response(id, model, outcome, request.json_schema),
                                   prepared.lifetime);
        } catch (const std::exception& exception) {
            lifecycle->response_failure(exception.what());
            write_anthropic_error(res, internal_error(exception.what()));
        }
        return;
    }

    try {
        auto stream      = std::make_shared<HttpGenerationStream>(std::move(prepared));
        auto encoder     = std::make_shared<AnthropicStream>(id, model, request.json_schema.has_value());
        auto json_schema = request.json_schema;

        prepare_sse_response(res);
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, stream, encoder, lifecycle, json_schema](std::size_t, httplib::DataSink& sink) -> bool {
                if (stream->started.exchange(true, std::memory_order_acq_rel)) {
                    sink.done();
                    return true;
                }
                SseTransport transport(sink, stream->cancelled);
                const auto send_error = [&](const ApiError& error) {
                    try {
                        render_and_write(transport, [&] { return AnthropicStream::error_event(error); });
                        sink.done();
                        return true;
                    } catch (...) {
                        lifecycle->response_failure("client disconnected");
                        return false;
                    }
                };
                try {
                    render_and_write(transport, [&] { return encoder->start(stream->prepared.prompt_tokens); });
                } catch (const ClientDisconnected&) {
                    lifecycle->failure("client disconnected");
                    return false;
                } catch (const ResponseRenderFailure& exception) {
                    lifecycle->failure(exception.what());
                    return send_error(internal_error(exception.what()));
                }

                GenerationOutcome outcome;
                try {
                    StreamSink output;
                    output.on_content = [&](const std::string& text) {
                        const std::string event = encoder->content_delta(text);
                        if (!event.empty()) { render_and_write(transport, [&] { return event; }); }
                    };
                    output.on_reasoning = [&](const std::string& text) {
                        const std::string event = encoder->reasoning_delta(text);
                        if (!event.empty()) { render_and_write(transport, [&] { return event; }); }
                    };
                    output.is_cancelled = [&] { return transport.poll(); };
                    outcome             = service_->run(stream->prepared, &output);
                } catch (const ClientDisconnected&) {
                    lifecycle->failure("client disconnected");
                    return false;
                } catch (const ResponseRenderFailure& exception) {
                    lifecycle->failure(exception.what());
                    return send_error(internal_error(exception.what()));
                } catch (const ApiException& exception) {
                    lifecycle->failure(exception.error().message);
                    return send_error(exception.error());
                } catch (const std::exception& exception) {
                    lifecycle->failure(exception.what());
                    return send_error(internal_error(exception.what()));
                }

                lifecycle->done(outcome);
                try {
                    transport.write(encoder->finish(outcome, json_schema));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) {
                    lifecycle->response_failure("client disconnected");
                    return false;
                } catch (const std::exception& exception) {
                    lifecycle->response_failure(exception.what());
                    return send_error(internal_error(exception.what()));
                }
            },
            [stream, lifecycle](bool successful) {
                stream->cancelled.store(true, std::memory_order_release);
                if (!successful || !stream->started.load(std::memory_order_acquire)) {
                    lifecycle->failure("client disconnected");
                }
            });
    } catch (const std::exception& exception) {
        lifecycle->failure(exception.what());
        write_anthropic_error(res, internal_error(exception.what()));
    }
}

} // namespace qwengine::serve
