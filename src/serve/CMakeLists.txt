# Modified for qwengine from cinference:src/serve/CMakeLists.txt @ 383e5db. See NOTICE.
# qwengine_serve_protocol: engine-independent OpenAI wire handling, option parsing, transport and
# app helpers (tests and the apps link it).
add_library(qwengine_serve_protocol STATIC
  cli_common.cpp
  serve_options.cpp
  request_validation.cpp
  openai_common.cpp
  openai_chat_request.cpp
  openai_chat_response.cpp
  translate.cpp
  generation_outcome.cpp
  http_transport.cpp
  app_support.cpp
)
qwengine_internal_includes(qwengine_serve_protocol)
target_include_directories(qwengine_serve_protocol PUBLIC
  ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(qwengine_serve_protocol
  PUBLIC qwengine_text Threads::Threads qwengine::json qwengine::httplib spdlog::spdlog)

# qwengine_serve: the HTTP server and generation service over the Engine.
if(TARGET qwengine_engine)
  add_library(qwengine_serve STATIC
    generation_service.cpp
    http_server.cpp
    openai_chat_http.cpp
    anthropic_messages.cpp
    anthropic_messages_http.cpp
  )
  qwengine_internal_includes(qwengine_serve)
  target_link_libraries(qwengine_serve PUBLIC qwengine_serve_protocol qwengine_engine)
endif()
