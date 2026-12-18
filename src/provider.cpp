#include <gufo/ext/generated/nemochonk_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#include "runner.hpp"

void nemochonk_provider_register(gufo::ext::Registry& registry) {
  namespace nc = gufo::models::nemochonk;
  registry.AddProvider(
      gufo::ext::generated::extension_nemochonk::kProvider_nemochonk);
  registry.AddTextProvider({
      .id = "nemochonk",
      .probe = &nc::Probe,
      .probe_gguf = &nc::ProbeGguf,
      .create = &nc::CreateRunner,
      .sampling_defaults = &nc::SamplingDefaults,
      .accepts_unsized_tensors = true,
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 3,
                                .min_draft_tokens = 1,
                                .draft_policy = {},
                                .draft_policies = {}}},
  });
}
