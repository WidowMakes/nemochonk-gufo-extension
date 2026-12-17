# NemoChonk Gufo Extension

Gufo text-generation extension (`nemochonk`) for NemoChonk / Mistral 5 GGUF models on AMD Strix Halo (`gfx1151`, HIP/ROCm).

## Pinned Upstream Dependency

This extension builds against `eauchs/llama.cpp` branch `mistral5` (PR `ggml-org/llama.cpp#35025`):

- Repository: `https://github.com/eauchs/llama.cpp.git`
- Branch: `mistral5`
- Pinned commit: `ea376968dc58bfe2b75dfb53be22d14506896392`

If `third_party/llama.cpp` is not populated yet:

```sh
git submodule update --init --recursive
```

## Build & Install (inside `ghcr.io/gufo-org/toolboxes/gufo-runtime:edge`)

```sh
podman run --rm --userns=keep-id:uid=1000,gid=1000 \
  -e CMAKE_BUILD_PARALLEL_LEVEL=16 \
  -v /home/andy/source/nemochonk-gufo-extension:/ext-src:ro \
  -v /home/andy/source/gufo-extensions:/home/gufo/.local/share/gufo/extensions \
  ghcr.io/gufo-org/toolboxes/gufo-runtime:edge \
  gufo extension install /ext-src --yes
```

## Features & Options

- Provider ID: `nemochonk` (`gguf:nemochonk`)
- Native `draft-mtp` speculative decoding via `--speculative mtp` (uses embedded `blk.40` NextN layer, `n_max = 3`)
- Mistral tokenizer v15 chat templating and `[THINK]` / `[/THINK]` reasoning delimiter splitting
- Provider options: `--prefill-ubatch`, `--reasoning-effort` (`low`, `high`, `max`), `--kv-type` (`f16`, `q8_0`)
