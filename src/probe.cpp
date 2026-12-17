#include "probe.hpp"

#include <filesystem>
#include <string>
#include <system_error>

namespace gufo::models::nemochonk {

bool ProbeGguf(const core::GgufReader& reader) {
  const auto arch = reader.GetMetadataString("general.architecture");
  return arch && *arch == "nemochonk";
}

bool Probe(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    std::error_code ec;
    if (path.extension() != ".gguf" ||
        !std::filesystem::is_regular_file(path, ec)) {
      return false;
    }
    std::string error;
    const auto reader = core::GgufReader::OpenFile(
        path, &error, {.allow_unsized_tensors = true});
    return reader != nullptr && ProbeGguf(*reader);
  } catch (...) {
    return false;
  }
}

std::optional<sampling::TextSamplingDefaults> SamplingDefaults() {
  return std::nullopt;
}

std::optional<sampling::TextSamplingDefaults> SamplingDefaults(
    const core::GgufReader&) {
  return SamplingDefaults();
}

}  // namespace gufo::models::nemochonk
