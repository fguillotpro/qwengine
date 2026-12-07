# Modified for qwengine from cinference:src/text/CMakeLists.txt @ 383e5db. See NOTICE.
# qwengine_unicode: utf8proc-backed helpers shared with the vendored llama-jinja runtime.
add_library(qwengine_unicode STATIC
  unicode.cpp
  ${PROJECT_SOURCE_DIR}/third_party/utf8proc/utf8proc.c
)
qwengine_internal_includes(qwengine_unicode)
target_compile_definitions(qwengine_unicode PUBLIC UTF8PROC_STATIC)

# llama-jinja (third_party, EXCLUDE_FROM_ALL target ninfer_jinja) uses text/unicode.h and nlohmann.
qwengine_internal_includes(ninfer_jinja)
target_link_libraries(ninfer_jinja PRIVATE qwengine_unicode qwengine::json)

add_library(qwengine_text STATIC
  jinja.cpp
  tokenizer.cpp
  chat_template.cpp
  prompt_layout.cpp
  tool_call_parser.cpp
  output_session.cpp
  prompt_lookup.cpp
  image_processor.cpp
  frontend.cpp
)
qwengine_internal_includes(qwengine_text)
target_include_directories(qwengine_text PUBLIC
  ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(qwengine_text PUBLIC qwengine_unicode ninfer_jinja qwengine::json ${CMAKE_DL_LIBS})
