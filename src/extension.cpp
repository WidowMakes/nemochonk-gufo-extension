#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"

void nemochonk_register(gufo::ext::Registry& registry) {
#if !defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = "nemochonk",
      .probe = &gufo::models::nemochonk::Probe,
      .probe_gguf = &gufo::models::nemochonk::ProbeGguf,
  });
#else
  (void)registry;
#endif
}
