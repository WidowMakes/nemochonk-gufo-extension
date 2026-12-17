#include "src/probe.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::vector<std::uint8_t> BuildGguf(const std::string& architecture) {
  std::vector<std::uint8_t> bytes;
  const auto pod = [&]<class T>(T value) {
    const auto offset = bytes.size();
    bytes.resize(offset + sizeof(value));
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
  };
  const auto text = [&](const std::string& value) {
    pod(std::uint64_t{value.size()});
    bytes.insert(bytes.end(), value.begin(), value.end());
  };
  // GGUF v3 header: magic "GGUF", version 3, tensor_count=0, kv_count=1.
  pod(std::uint32_t{0x46554747});
  pod(std::uint32_t{3});
  pod(std::uint64_t{0});
  pod(std::uint64_t{1});
  text("general.architecture");
  pod(std::uint32_t{8});
  text(architecture);
  bytes.resize((bytes.size() + 31) / 32 * 32 + 64);
  return bytes;
}

bool ProbeArch(const std::string& architecture) {
  const auto bytes = BuildGguf(architecture);
  std::string error;
  const auto reader =
      gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &error);
  Require(reader != nullptr, error.c_str());
  return gufo::models::nemochonk::ProbeGguf(*reader);
}

}  // namespace

int main() {
  try {
    Require(ProbeArch("nemochonk"), "nemochonk architecture must be claimed");
    Require(!ProbeArch("llama"), "llama architecture must not be claimed");
    Require(!ProbeArch("mistral"), "legacy mistral architecture must not be claimed");
    Require(!gufo::models::nemochonk::Probe("/nonexistent/model.gguf"),
            "missing file must return false");
    Require(!gufo::models::nemochonk::Probe("/tmp/not_a_gguf.bin"),
            "non-gguf extension must return false");
    Require(!gufo::models::nemochonk::SamplingDefaults().has_value(),
            "sampling defaults stay empty when unset");

    if (const char* path = std::getenv("GUFO_NEMOCHONK_GGUF")) {
      Require(gufo::models::nemochonk::Probe(path),
              "real NemoChonk GGUF must be claimed");
    }
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
