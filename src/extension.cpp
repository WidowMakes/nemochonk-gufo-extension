#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#include "tool_dialect.hpp"

void nemochonk_register(gufo::ext::Registry& registry) {
  gufo::ext::RegisterToolDialect(
      gufo::models::nemochonk::MakeMistralToolDialect());
#if !defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = "nemochonk",
      .probe = &gufo::models::nemochonk::Probe,
      .probe_gguf = &gufo::models::nemochonk::ProbeGguf,
      .sampling_defaults = &gufo::models::nemochonk::SamplingDefaults,
  });
#else
  (void)registry;
#endif
}
