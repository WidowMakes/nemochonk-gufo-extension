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
- **Tool Calling, Vision & Prefix Reuse** (implemented on `feat/nemochonk-upstream-ready`, pending build verification):
  - Mistral v15 `nemochonk-v15` tool dialect (`[TOOL_CALLS]<name>[ARGS]<json>`)
  - Vision via `mtmd` / `--mmproj` (`supports_vision = true`)
  - Continuation / prefix reuse (`NemochonkAdapter` with `kPrivateState` sequence state snapshots)

## Testing & Verification Status

Unit tests (`tests/probe_test.cpp`, `tests/tool_dialect_test.cpp`) are declared in `extension.json` and `extension.cmake` under `BUILD_TESTING` (note: standalone SDK installs force `BUILD_TESTING=OFF`; unit test binaries build when pointed at a Gufo checkout with `-DGUFO_EXTENSION_DIRS=<dir> -DBUILD_TESTING=ON`).

### Verified Evidence (Pre-Refactor Build on Strix Halo / `gufo-nemochonk-8082`)

Running `gufo serve --host 0.0.0.0 --port 8082 llm --model /models/nemochonk-nano-95b/NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf --speculative mtp --served-model-name "NemoChonk Nano 95B A7B" --sessions 1 --context 16384 --reasoning-effort low`:

- `/v1/models` returns `"NemoChonk Nano 95B A7B"` (`context_length: 16384`).
- Streaming `POST /v1/chat/completions` (`max_tokens: 32`, `temperature: 0`) emits coherent `delta.reasoning_content` SSE chunks: `prompt_n: 21` (`126.90` prompt tok/s), `predicted_n: 32` (`24.76` gen tok/s), `draft_rounds: 12`, `draft_n: 36`, `draft_n_accepted: 19`.

## Known Limitations

- **Pending rebuild & verification**: On branch `feat/nemochonk-upstream-ready`, Mistral v15 tool calling (`nemochonk-v15`), `--mmproj` vision (`mtmd`), prefix reuse (`NemochonkAdapter`), CLI `gufo prompt`/`chat`/`bench` runs, and unit tests have **not** yet been compiled or verified against live weights because rebuilding via `gufo extension install` is pending approval.
- **Platforms**: Linux `gfx1151` (ROCm/HIP) only; Windows is unsupported and untested.
- **Release history**: `0.1.0` (pre-registry development on `feat/nemochonk-upstream-ready`).
