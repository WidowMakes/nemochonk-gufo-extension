#pragma once

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/sampling.hpp>
#include <optional>
#include <string_view>

namespace gufo::models::nemochonk {

[[nodiscard]] bool ProbeGguf(const core::GgufReader& reader);
[[nodiscard]] bool Probe(std::string_view model_root);
[[nodiscard]] std::optional<sampling::TextSamplingDefaults> SamplingDefaults();
[[nodiscard]] std::optional<sampling::TextSamplingDefaults> SamplingDefaults(
    const core::GgufReader& reader);

}  // namespace gufo::models::nemochonk
