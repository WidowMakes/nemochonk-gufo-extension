#include "tool_dialect.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <gufo/ext/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::nemochonk {
namespace {

enum class Read { kDone, kEnd, kBad };

class JsonArgReader {
 public:
  explicit JsonArgReader(std::string_view text) : text_(text) {}

  void Space(std::size_t* at) const {
    while (*at < text_.size() &&
           std::isspace(static_cast<unsigned char>(text_[*at])) != 0) {
      ++*at;
    }
  }

  template <class Member>
  Read Members(std::size_t* at, Member&& member, std::string* open_key,
               std::string* open_value) {
    if (*at >= text_.size()) {
      return Read::kEnd;
    }
    if (text_[*at] != '{') {
      return Read::kBad;
    }
    ++*at;
    for (bool first = true;; first = false) {
      Space(at);
      if (*at >= text_.size()) {
        return Read::kEnd;
      }
      if (text_[*at] == '}') {
        ++*at;
        return Read::kDone;
      }
      if (!first) {
        if (text_[*at] != ',') {
          return Read::kBad;
        }
        ++*at;
        Space(at);
      }
      std::string key;
      if (const Read read = QuotedString(at, &key, nullptr);
          read != Read::kDone) {
        return read;
      }
      Space(at);
      if (*at >= text_.size()) {
        return Read::kEnd;
      }
      if (text_[*at] != ':') {
        return Read::kBad;
      }
      ++*at;
      json::Value value;
      std::string partial;
      const Read read = Value(at, &value, &partial);
      if (read == Read::kEnd && open_key != nullptr && !partial.empty()) {
        *open_key = key;
        *open_value = std::move(partial);
      }
      if (read != Read::kDone) {
        return read;
      }
      member(std::move(key), std::move(value));
    }
  }

 private:
  Read Value(std::size_t* at, json::Value* out, std::string* open = nullptr) {
    Space(at);
    if (*at >= text_.size()) {
      return Read::kEnd;
    }
    const char c = text_[*at];
    if (c == '{') {
      return Object(at, out);
    }
    if (c == '[') {
      return Array(at, out);
    }
    if (c == '"') {
      std::string text;
      const Read read = QuotedString(at, &text, open);
      if (read == Read::kDone) {
        *out = json::Value(std::move(text));
      }
      return read;
    }
    return Scalar(at, out);
  }

  Read Object(std::size_t* at, json::Value* out) {
    json::Value object = json::Value::object();
    const Read read = Members(
        at,
        [&](std::string key, json::Value value) {
          object[key] = std::move(value);
        },
        nullptr, nullptr);
    if (read == Read::kDone) {
      *out = std::move(object);
    }
    return read;
  }

  Read Array(std::size_t* at, json::Value* out) {
    json::Value array = json::Value::array();
    ++*at;
    for (bool first = true;; first = false) {
      Space(at);
      if (*at >= text_.size()) {
        return Read::kEnd;
      }
      if (text_[*at] == ']') {
        ++*at;
        *out = std::move(array);
        return Read::kDone;
      }
      if (!first) {
        if (text_[*at] != ',') {
          return Read::kBad;
        }
        ++*at;
      }
      json::Value value;
      if (const Read read = Value(at, &value); read != Read::kDone) {
        return read;
      }
      array.push_back(std::move(value));
    }
  }

  Read QuotedString(std::size_t* at, std::string* out, std::string* open) {
    if (*at >= text_.size()) {
      return Read::kEnd;
    }
    if (text_[*at] != '"') {
      return Read::kBad;
    }
    std::size_t i = *at + 1;
    while (i < text_.size() && text_[i] != '"') {
      i += text_[i] == '\\' ? 2 : 1;
    }
    if (i >= text_.size()) {
      if (open != nullptr) {
        auto raw = text_.substr(*at + 1);
        std::size_t safe_end = 0;
        for (std::size_t j = 0; j < raw.size();) {
          if (raw[j] != '\\') {
            ++j;
            safe_end = j;
          } else if (j + 1 >= raw.size()) {
            break;  // Trailing dangling backslash.
          } else if (raw[j + 1] == 'u') {
            if (j + 6 > raw.size()) {
              break;  // Incomplete \uXXXX escape.
            }
            j += 6;
            safe_end = j;
          } else {
            j += 2;
            safe_end = j;
          }
        }
        raw = raw.substr(0, safe_end);
        try {
          *open = json::parse("\"" + std::string(raw) + "\"").str();
        } catch (...) {
          open->clear();
        }
      }
      *at = text_.size();
      return Read::kEnd;
    }
    const std::string_view raw = text_.substr(*at, i + 1 - *at);
    try {
      *out = json::parse(raw).str();
    } catch (...) {
      return Read::kBad;
    }
    *at = i + 1;
    return Read::kDone;
  }

  Read Scalar(std::size_t* at, json::Value* out) {
    const std::size_t begin = *at;
    while (*at < text_.size() && text_[*at] != ',' && text_[*at] != '}' &&
           text_[*at] != ']' &&
           std::isspace(static_cast<unsigned char>(text_[*at])) == 0) {
      ++*at;
    }
    if (*at >= text_.size()) {
      return Read::kEnd;
    }
    const std::string_view word = text_.substr(begin, *at - begin);
    if (word.empty()) {
      return Read::kBad;
    }
    try {
      *out = json::parse(word);
    } catch (...) {
      return Read::kBad;
    }
    return (out->is_object() || out->is_array() || out->is_string())
               ? Read::kBad
               : Read::kDone;
  }

  std::string_view text_;
};

ext::ScannedToolArgument ToScannedArgument(std::string key,
                                           json::Value value) {
  if (value.is_string()) {
    return {.name = std::move(key), .value = value.str(), .is_string = true};
  }
  return {.name = std::move(key), .value = value.dump(), .is_string = false};
}

}  // namespace

ext::ToolDialect MakeMistralToolDialect() {
  ext::ToolDialect dialect;
  dialect.id = std::string(kMistralToolDialectId);
  dialect.markers = {kMistralToolMarker};
  dialect.closers = {kMistralToolCloser};
  dialect.scan_tool_calls = &ScanMistralToolCalls;
  auto& syntax = dialect.syntax.emplace();
  syntax.open = std::string(kMistralToolMarker);
  syntax.name_prefix = "";
  syntax.name_suffix = std::string(kMistralArgsMarker);
  syntax.close = std::string(kMistralToolCloser);
  syntax.name_delimiters = "<[\n\r";
  return dialect;
}

void ScanMistralToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial) {
  JsonArgReader reader(text);
  std::size_t cursor = 0;
  while (cursor < text.size()) {
    std::size_t begin = std::string_view::npos;
    std::string_view matched_marker;
    for (const auto m : markers) {
      const auto at = text.find(m, cursor);
      if (at < begin) {
        begin = at;
        matched_marker = m;
      }
    }
    if (begin == std::string_view::npos) {
      return;
    }

    std::size_t at = begin + matched_marker.size();
    ext::ScannedToolCall call;

    const std::size_t args_pos = text.find(kMistralArgsMarker, at);
    const std::size_t bad_delim = text.find_first_of("<\n\r", at);
    // Reject '[' inside the name unless it is the start of "[ARGS]".
    const std::size_t bracket = text.find('[', at);

    Read read = Read::kDone;
    if (args_pos == std::string_view::npos) {
      const bool invalid_char =
          (bad_delim != std::string_view::npos) ||
          (bracket != std::string_view::npos &&
           !kMistralArgsMarker.starts_with(text.substr(bracket)));
      read = invalid_char ? Read::kBad : Read::kEnd;
    } else if ((bad_delim != std::string_view::npos && bad_delim < args_pos) ||
               (bracket != std::string_view::npos && bracket < args_pos)) {
      read = Read::kBad;
    } else {
      call.name = std::string(text.substr(at, args_pos - at));
      if (call.name.empty()) {
        read = Read::kBad;
      } else {
        at = args_pos + kMistralArgsMarker.size();
      }
    }

    std::string open_key;
    std::string open_value;
    if (read == Read::kDone) {
      reader.Space(&at);
      read = reader.Members(
          &at,
          [&](std::string key, json::Value value) {
            call.arguments.push_back(
                ToScannedArgument(std::move(key), std::move(value)));
          },
          &open_key, &open_value);
    }

    if (read == Read::kDone) {
      std::size_t close_at = at;
      reader.Space(&close_at);
      const std::string_view tail = text.substr(close_at);
      if (tail.starts_with(kMistralToolCloser)) {
        at = close_at + kMistralToolCloser.size();
      } else if (partial && !tail.empty() &&
                 kMistralToolCloser.starts_with(tail)) {
        // Wait for the remaining bytes of "</call>" before closing the call.
        read = Read::kEnd;
      }
    }

    if (read == Read::kDone) {
      call.complete = true;
      call.valid = true;
      if (spans != nullptr) {
        spans->emplace_back(begin, at);
      }
      calls->push_back(std::move(call));
      cursor = at;
      continue;
    }

    if (read == Read::kEnd && partial) {
      if (!call.name.empty()) {
        if (!open_key.empty()) {
          call.unfinished = ext::ScannedToolArgument{
              .name = std::move(open_key),
              .value = std::move(open_value),
              .is_string = true,
          };
        }
        calls->push_back(std::move(call));
      }
      return;
    }

    cursor = begin + matched_marker.size();
  }
}

}  // namespace gufo::models::nemochonk
