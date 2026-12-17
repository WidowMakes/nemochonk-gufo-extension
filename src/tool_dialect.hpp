#pragma once

#include <gufo/ext/text.hpp>

namespace gufo::models::nemochonk {

inline constexpr std::string_view kMistralToolDialectId = "nemochonk-v15";
inline constexpr std::string_view kMistralToolMarker = "<[TOOL_CALLS]>";
inline constexpr std::string_view kMistralArgsMarker = "[ARGS]";
inline constexpr std::string_view kMistralToolCloser = "</call>";

[[nodiscard]] ext::ToolDialect MakeMistralToolDialect();

void ScanMistralToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial);

}  // namespace gufo::models::nemochonk
