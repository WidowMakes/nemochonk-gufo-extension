#pragma once

#include <gufo/ext/gguf_reader.hpp>
#include <string_view>

namespace gufo::models::nemochonk {

[[nodiscard]] bool ProbeGguf(const core::GgufReader& reader);
[[nodiscard]] bool Probe(std::string_view model_root);

}  // namespace gufo::models::nemochonk
