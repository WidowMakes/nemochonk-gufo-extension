# NemoChonk Gufo Extension

Gufo text-generation extension (`nemochonk`) for NemoChonk / Mistral 5 GGUF models on Linux AMD Strix Halo (`gfx1151`, HIP/ROCm).

## Maintainers & Support

- **Maintainers**: `gufo-nemochonk` contributors (GitHub handle TBD prior to public registry submission)
- **Supported platforms**: `linux` (`x86_64`, AMD ROCm/HIP `gfx1151`)
- **Supported Gufo revisions**: Built against `gufo` extension API `>= 0.3.74` (`ghcr.io/gufo-org/toolboxes/gufo-runtime:edge`, `gufo version development (7e35ffe)`). Note: SDK `GufoExtension.cmake` enforces same `MAJOR.MINOR` API compatibility at install/build time.

## Source & Weight Licenses

- **Extension source license**: `MIT` (see [LICENSE](LICENSE)).
- **Vendored dependency**: `eauchs/llama.cpp` branch `mistral5` (`ggml-org/llama.cpp#35025`), pinned at commit `ea376968dc58bfe2b75dfb53be22d14506896392`, licensed under `MIT` (see [third_party/llama.cpp/LICENSE](third_party/llama.cpp/LICENSE)). Both license files are installed by [extension.cmake](extension.cmake).
- **Model weight license**: **Mistral 5 Ecosystem Open-Weight License** (`Nu0p/NemoChonk-Nano-95B-A7B-Preview-GGUF` `LICENSE.md`). This is **not** an OSI-approved license (declared as `LicenseRef-Mistral-5-Ecosystem-Open-Weight-License` in `extension.json`'s `models[]` entry; the upstream `gufo-extension` registry `license` field documents the extension source license `MIT`). Model weights are **not** bundled with this extension.

## Model Weights & Provenance

Pinned in [extension.json](extension.json) and [models.lock.json](models.lock.json) from Hugging Face repo `Nu0p/NemoChonk-Nano-95B-A7B-Preview-GGUF` at revision `0d525ba91cf51a674ae7ee58d756006839d42fbb` (63.27 GB total):

| Component | Role | Option | Install | File |
| --- | --- | --- | --- | --- |
| Weights + MTP | `weights` | `--model` | `required` | `NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf` |
| Vision projector | `mmproj` | `--mmproj` | `default` | `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` |

Obtain weights from Hugging Face (or via `gufo model` once installed) subject to the Mistral 5 Ecosystem Open-Weight License.

## Build & Install

If `third_party/llama.cpp` is not populated yet:

```sh
git submodule update --init --recursive
```

Build and install into Gufo using `ghcr.io/gufo-org/toolboxes/gufo-runtime:edge`:

```sh
podman run --rm --userns=keep-id:uid=1000,gid=1000 \
  -v /path/to/nemochonk-gufo-extension:/ext-src:ro \
  -v /path/to/gufo-extensions:/home/gufo/.local/share/gufo/extensions \
  ghcr.io/gufo-org/toolboxes/gufo-runtime:edge \
  gufo extension install /ext-src --yes
```

## Capabilities, Drivers & Options

- **Provider ID**: `nemochonk` (`keys`: `["gguf:nemochonk"]`, capability: `text_generation`)
- **CLI drivers**: Uses Gufo's shared `TextProvider::create` runner (`prompt_driver`, `chat_driver`, and `bench_driver` stay `nullptr`), routing `gufo serve llm`, `gufo prompt`, `gufo chat`, and `gufo bench` through `NemochonkRunner`.
- **Reasoning & Chat Template**: Mistral tokenizer v15 chat templating with `[THINK]` / `[/THINK]` reasoning split into `delta.reasoning_content`.
- **Speculative Decoding**: Native `--speculative mtp` (uses embedded `blk.40` NextN layer, `n_max = 3`).
- **Options**: `--prefill-ubatch`, `--reasoning-effort` (`low`, `high`, `max`), `--kv-type` (`f16`, `q8_0`).
- **Tool Calling, Vision & Prefix Reuse**:
  - Mistral v15 `nemochonk-v15` tool dialect (`[TOOL_CALLS]<name>[ARGS]<json>`, with `</call>` closer for grammar-constrained calls)
  - Vision via `mtmd` / `--mmproj` (`supports_vision = true`, homogeneous prefill segmentation for MTP compatibility)
  - Continuation / prefix reuse (`NemochonkAdapter` with `kPrivateState` sequence state + speculative state snapshots)

## Testing & Verified Evidence

Measured on AMD Ryzen AI MAX+ 395 / Radeon 8060S (`gfx1151`), `ghcr.io/gufo-org/toolboxes/gufo-runtime:edge` (`gufo version development (7e35ffe)`, Extension API `0.3.74`):

- **Module build & discovery**: `gufo extension install` built `gufo-ext-nemochonk.so` cleanly (`LLAMA_BUILD_MTMD ON`, `MTMD_VIDEO OFF`); `gufo diagnose --section extensions --json` loads `nemochonk` (`0.1.0`) with `"available": true`.
- **Unit tests**: `nemochonk_probe_test` (including live 55.78 GiB GGUF probe) and `nemochonk_tool_dialect_test` both compiled with `-std=c++20 -Wall -Wextra -Wpedantic` against upstream `gufo` `formats/gguf` + `formats/json` and exited 0. (Declared in `extension.json`/`extension.cmake` under `BUILD_TESTING`; standalone SDK installs force `BUILD_TESTING=OFF`, so full CTest runs require a `gufo` checkout.)
- **CLI drivers** (`--speculative mtp`):
  - `gufo prompt` (text, `-n 48 -t 0`): answered `Paris.` cleanly.
  - `gufo prompt` (`--mmproj` + 64x64 red/blue PNG, `-n 64 -t 0`): identified top half red and bottom half blue.
  - `gufo chat` (piped turn + EOF): answered `4` cleanly.
  - `gufo bench` (`-p 128 -n 64 --speculative mtp`): `pp128 = 157.05` tok/s, `tg64 = 36.1438` tok/s.
- **HTTP server** (`gufo serve ... --mmproj ... --speculative mtp --sessions 1 --context 16384 --reasoning-effort low`):
  - `GET /v1/models`: `"input_modalities": ["text", "image"]`.
  - Streaming chat + MTP: `21.09` tok/s (`draft_n_accepted: 71/168`), `[THINK]` split cleanly to `delta.reasoning_content`.
  - Vision completion (`--mmproj` + MTP): `"Red on top and blue on the bottom."`, `119.31` prompt tok/s, `25.00` gen tok/s, `draft_n_accepted: 45/78`.
  - Tool calling (`nemochonk-v15`): streaming `tool_choice: "required"` emitted 7 `delta.tool_calls` chunks (`finish_reason: "tool_calls"`); `tool_choice: "auto"` returned `get_weather({"city":"Paris","unit":"celsius"})`; `[TOOL_RESULTS]` continuation replied `"The current weather in Paris is **18°C and sunny**."`.
  - Prefix cache reuse: turn 1 prefilled `prompt_n: 402` (`cache_n: 0`); turn 2 hit RAM cache with `cache_n: 402`, `prompt_n: 16`, `cache_restore_ms: 0.08`, `reuse: "ram"`.
  - Cancellation & recovery: mid-stream abort after 5 chunks followed by clean completion recovery.

## Known Limitations

- **Registry packaging requirement**: `gufo extension install <name>` and `tools/registry.py verify` fetch with `git clone` / `git checkout --detach` without `--recurse-submodules`, so `third_party/llama.cpp` must be vendored directly as regular tracked files (not only as an uninitialized git submodule) before publishing for registry installs.
- **Platforms**: Linux `gfx1151` (ROCm/HIP) only; Windows is unsupported and untested.
- **Release history**: `0.1.0` (pre-registry development on `feat/nemochonk-upstream-ready`).
