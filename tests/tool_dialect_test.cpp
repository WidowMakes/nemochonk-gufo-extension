#include "src/tool_dialect.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace gufo::models::nemochonk;
namespace ext = gufo::ext;

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void TestDialectMetadata() {
  const auto dialect = MakeMistralToolDialect();
  Require(dialect.id == "nemochonk-v15", "dialect id mismatch");
  Require(!dialect.markers.empty(), "dialect markers must not be empty");
  for (const auto marker : dialect.markers) {
    Require(marker.find('<') != std::string_view::npos,
            "gufo RegisterToolDialect requires '<' inside every marker");
  }
  Require(dialect.closers.size() == 1 && dialect.closers[0] == "</call>",
          "closer mismatch");
  Require(dialect.syntax.has_value(), "tool syntax must be populated");
  Require(!dialect.syntax->open.empty() && !dialect.syntax->close.empty(),
          "constrained tool syntax requires non-empty open and close");
  Require(dialect.syntax->name_suffix == "[ARGS]", "name_suffix mismatch");
  Require(dialect.scan_tool_calls != nullptr, "scanner callback missing");
}

void TestSingleUnconstrainedCall() {
  const std::string_view text =
      "<[TOOL_CALLS]>get_weather[ARGS]{\"city\": \"Paris\", \"days\": 2}";
  std::vector<ext::ScannedToolCall> calls;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  const std::string_view markers[] = {kMistralToolMarker};
  ScanMistralToolCalls(text, markers, &calls, &spans, false);

  Require(calls.size() == 1, "expected 1 unconstrained tool call");
  Require(calls[0].complete && calls[0].valid, "call should be complete/valid");
  Require(calls[0].name == "get_weather", "tool name mismatch");
  Require(calls[0].arguments.size() == 2, "expected 2 arguments");
  Require(calls[0].arguments[0].name == "city" &&
              calls[0].arguments[0].value == "Paris" &&
              calls[0].arguments[0].is_string,
          "string argument mismatch");
  Require(calls[0].arguments[1].name == "days" &&
              calls[0].arguments[1].value == "2" &&
              !calls[0].arguments[1].is_string,
          "integer argument mismatch");
  Require(spans.size() == 1 && spans[0].first == 0 && spans[0].second == text.size(),
          "span must cover entire call");
}

void TestConstrainedAndParallelCalls() {
  const std::string_view text =
      "Checking both.\n"
      "<[TOOL_CALLS]>search[ARGS]{\"q\":\"gufo\"}</call>\n"
      "<[TOOL_CALLS]>open_url[ARGS]{\"url\":\"https://example.com\"}</call>";
  std::vector<ext::ScannedToolCall> calls;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  const std::string_view markers[] = {kMistralToolMarker};
  ScanMistralToolCalls(text, markers, &calls, &spans, false);

  Require(calls.size() == 2, "expected 2 parallel tool calls");
  Require(calls[0].name == "search" && calls[0].complete && calls[0].valid,
          "first parallel call invalid");
  Require(calls[1].name == "open_url" && calls[1].complete && calls[1].valid,
          "second parallel call invalid");
  Require(spans.size() == 2, "expected 2 spans");
  Require(text.substr(spans[0].first, spans[0].second - spans[0].first) ==
              "<[TOOL_CALLS]>search[ARGS]{\"q\":\"gufo\"}</call>",
          "first call span mismatch");
}

void TestPartialStreaming() {
  const std::string_view partial_arg =
      "<[TOOL_CALLS]>write_file[ARGS]{\"path\":\"a.txt\",\"content\":\"hello wo";
  std::vector<ext::ScannedToolCall> calls;
  const std::string_view markers[] = {kMistralToolMarker};
  ScanMistralToolCalls(partial_arg, markers, &calls, nullptr, true);

  Require(calls.size() == 1, "expected 1 partial streaming call");
  Require(!calls[0].complete, "partial call must not be complete");
  Require(calls[0].name == "write_file", "partial call name mismatch");
  Require(calls[0].arguments.size() == 1 && calls[0].arguments[0].name == "path",
          "completed argument during partial stream missing");
  Require(calls[0].unfinished.has_value(), "unfinished string arg expected");
  Require(calls[0].unfinished->name == "content" &&
              calls[0].unfinished->value == "hello wo" &&
              calls[0].unfinished->is_string,
          "unfinished argument value mismatch");

  calls.clear();
  const std::string_view partial_close = "<[TOOL_CALLS]>ping[ARGS]{}</ca";
  ScanMistralToolCalls(partial_close, markers, &calls, nullptr, true);
  Require(calls.size() == 1 && !calls[0].complete,
          "partial closer prefix must defer completion");

  calls.clear();
  const std::string_view trailing_escaped_bs =
      "<[TOOL_CALLS]>write_file[ARGS]{\"path\":\"C:\\\\";
  ScanMistralToolCalls(trailing_escaped_bs, markers, &calls, nullptr, true);
  Require(calls.size() == 1 && calls[0].unfinished.has_value() &&
              calls[0].unfinished->value == "C:\\",
          "escaped trailing backslash must be preserved while streaming");

  calls.clear();
  const std::string_view trailing_dangling_bs =
      "<[TOOL_CALLS]>write_file[ARGS]{\"path\":\"C:\\\\\\";
  ScanMistralToolCalls(trailing_dangling_bs, markers, &calls, nullptr, true);
  Require(calls.size() == 1 && calls[0].unfinished.has_value() &&
              calls[0].unfinished->value == "C:\\",
          "dangling odd trailing backslash must strip only the incomplete byte");

  calls.clear();
  const std::string_view trailing_unicode_prefix =
      "<[TOOL_CALLS]>write_file[ARGS]{\"path\":\"abc\\\\u00";
  ScanMistralToolCalls(trailing_unicode_prefix, markers, &calls, nullptr, true);
  Require(calls.size() == 1 && calls[0].unfinished.has_value() &&
              calls[0].unfinished->value == "abc\\u00",
          "escaped backslash before u00 must not be treated as \\uXXXX");

  calls.clear();
  const std::string_view incomplete_unicode =
      "<[TOOL_CALLS]>write_file[ARGS]{\"path\":\"abc\\u00";
  ScanMistralToolCalls(incomplete_unicode, markers, &calls, nullptr, true);
  Require(calls.size() == 1 && calls[0].unfinished.has_value() &&
              calls[0].unfinished->value == "abc",
          "incomplete \\uXXXX escape must wait for remaining hex digits");
}

void TestMalformedIgnored() {
  const std::string_view bad =
      "<[TOOL_CALLS]>bad\n[ARGS]{} <[TOOL_CALLS]>[ARGS]{} <[TOOL_CALLS]>fn[ARGS][1]";
  std::vector<ext::ScannedToolCall> calls;
  const std::string_view markers[] = {kMistralToolMarker};
  ScanMistralToolCalls(bad, markers, &calls, nullptr, false);
  Require(calls.empty(), "malformed tool calls must be ignored");
}

}  // namespace

int main() {
  try {
    TestDialectMetadata();
    TestSingleUnconstrainedCall();
    TestConstrainedAndParallelCalls();
    TestPartialStreaming();
    TestMalformedIgnored();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
