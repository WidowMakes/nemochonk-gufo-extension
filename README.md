# NemoChonk Gufo Extension

Gufo text-generation extension (`nemochonk`) for NemoChonk / Mistral 5 GGUF models on Linux AMD Strix Halo (`gfx1151`, HIP/ROCm).

## Maintainers & Support

- **Maintainers**: `@widowmakes` (https://github.com/WidowMakes/nemochonk-gufo-extension)
- **Supported platforms**: `linux` (`x86_64`, AMD ROCm/HIP `gfx1151`; Windows is unsupported and untested)
- **Supported Gufo revisions**: Extension API `>= 0.3.74` (compiled and loaded on `ghcr.io/gufo-org/toolboxes/gufo-runtime:0.43.0`, `gufo 0.43.0`, API `0.3.111`; prior `0.1.1` live runtime verification on `ghcr.io/gufo-org/toolboxes/gufo-runtime:edge`, `7e35ffe`, API `0.3.74`). Note: Gufo's SDK enforces matching `MAJOR.MINOR` API compatibility at install/build time.

## Source, Third-Party & Weight Licenses

- **Extension source license**: `MIT` (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
- **Vendored dependency (`third_party/llama.cpp/`)**: Trimmed inline checkout of `eauchs/llama.cpp` branch `mistral5` @ [`c6d7b7c1`](https://github.com/eauchs/llama.cpp/commit/c6d7b7c1bd1352b054218084e1d097fd0950590a) (merged `ggml-org/llama.cpp#35028` @ `80ca635e` plus PR `#35025` GDP recurrent state replay for speculative MTP), excluding networking/subprocess/test-media code (`cpp-httplib`, `sheredom/subprocess.h`, `download.cpp`, `hf-cache.cpp`, `subproc.cpp`, `mtmd` test blobs), build-time `git` calls, and the `ggml_print_backtrace` `gdb` fork, plus restoring `nextn_flags(ml)` combined trunk+MTP GGUF loading and graph guards in [nemochonk.cpp](third_party/llama.cpp/src/models/nemochonk.cpp) (upstream `c6d7b7c1` split-draft assumptions otherwise reject 1075-tensor combined GGUFs).
- **Installed third-party license notices** (installed by [extension.cmake](extension.cmake) and declared in [extension.json](extension.json) `licenses[]`):

| Component | License | Notice File |
| --- | --- | --- |
| `nemochonk-gufo-extension` | `MIT` | [LICENSE](LICENSE), [NOTICE](NOTICE) |
| `llama.cpp` (`mistral5` @ `c6d7b7c1`) | `MIT` | [third_party/llama.cpp/LICENSE](third_party/llama.cpp/LICENSE) |
| `xxHash` | `BSD-2-Clause` | [third_party/llama.cpp/vendor/hash/xxhash/LICENSE](third_party/llama.cpp/vendor/hash/xxhash/LICENSE) |
| `rotate-bits` | `MIT` | [third_party/llama.cpp/vendor/hash/rotate-bits/LICENSE.md](third_party/llama.cpp/vendor/hash/rotate-bits/LICENSE.md) |
| `sha1` | `Public Domain` | [third_party/llama.cpp/vendor/hash/sha1/LICENSE](third_party/llama.cpp/vendor/hash/sha1/LICENSE) |
| `sha256` | `Public Domain` | [third_party/llama.cpp/vendor/hash/sha256/LICENSE](third_party/llama.cpp/vendor/hash/sha256/LICENSE) |
| `Wuffs` | `Apache-2.0 OR MIT` | [third_party/llama.cpp/vendor/wuffs/LICENSE](third_party/llama.cpp/vendor/wuffs/LICENSE) |
| `nlohmann/json` `v3.12.0` | `MIT` | [third_party/llama.cpp/vendor/nlohmann/LICENSE](third_party/llama.cpp/vendor/nlohmann/LICENSE) |
| `miniaudio` `v0.11.26` | `Unlicense OR MIT-0` | [third_party/llama.cpp/vendor/miniaudio/LICENSE](third_party/llama.cpp/vendor/miniaudio/LICENSE) |

- **Model weight license**: **Mistral 5 Ecosystem Open-Weight License** (`Nu0p/NemoChonk-Nano-95B-A7B-Preview-GGUF` `LICENSE.md`). This is **not** an OSI-approved license (declared as `LicenseRef-Mistral-5-Ecosystem-Open-Weight-License` in `extension.json`'s `models[]` entry; the upstream `gufo-extension` registry `license` field documents the extension source license `MIT`). Model weights are **not** bundled with this extension.

## Model Weights & Provenance

Pinned in [extension.json](extension.json) and [models.lock.json](models.lock.json) from Hugging Face repo `Nu0p/NemoChonk-Nano-95B-A7B-Preview-GGUF` at revision `0d525ba91cf51a674ae7ee58d756006839d42fbb` (63.27 GB total):

| Component | Role | Option | Install | File |
| --- | --- | --- | --- | --- |
| Weights + MTP | `weights` | `--model` | `required` | `NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf` |
| Vision projector | `mmproj` | `--mmproj` | `default` | `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` |

Obtain weights from Hugging Face (or via `gufo model` once installed) subject to the Mistral 5 Ecosystem Open-Weight License.

## Build & Install

The trimmed `eauchs/llama.cpp` dependency (`mistral5` @ `c6d7b7c1bd1352b054218084e1d097fd0950590a`, containing `LICENSE`, `cmake/`, `common/`, `ggml/`, `include/`, `src/`, `tools/mtmd/`, `vendor/`) is vendored inline under `third_party/llama.cpp/`, so non-recursive Git clones build cleanly with no submodule fetch.

Build and install into Gufo using `ghcr.io/gufo-org/toolboxes/gufo-runtime:0.43.0`:

```sh
podman run --rm --userns=keep-id:uid=1000,gid=1000 \
  -v /path/to/nemochonk-gufo-extension:/ext-src:ro \
  -v /path/to/gufo-extensions:/home/gufo/.local/share/gufo/extensions \
  ghcr.io/gufo-org/toolboxes/gufo-runtime:0.43.0 \
  gufo extension install /ext-src --yes
```

## Capabilities, Drivers & Options

- **Provider ID**: `nemochonk` (`keys`: `["gguf:nemochonk"]`, capability: `text_generation`)
- **CLI drivers**: Uses Gufo's shared `TextProvider::create` runner (`prompt_driver`, `chat_driver`, and `bench_driver` stay `nullptr`), routing `gufo serve llm`, `gufo prompt`, `gufo chat`, and `gufo bench` through `NemochonkRunner`.
- **Reasoning & Chat Template**: Mistral tokenizer v15 chat templating with `[THINK]` / `[/THINK]` reasoning split into `delta.reasoning_content`.
- **Speculative Decoding**: Native `--speculative mtp` (uses embedded `blk.40` NextN layer, `n_max = 3`) or `--speculative off`.
- **Options**: `--prefill-ubatch`, `--reasoning-effort` (`low`, `high`, `max`), `--kv-type` (`f16`, `q8_0`).
- **Tool Calling, Vision & Prefix Reuse**:
  - Mistral v15 `nemochonk-v15` tool dialect (`[TOOL_CALLS]<name>[ARGS]<json>`, with `</call>` closer for grammar-constrained calls and `forced_tool_name` support)
  - Vision via `mtmd` / `--mmproj` (`supports_vision = true`, homogeneous prefill segmentation for MTP compatibility, lazy chunk encoding on uncached `Prefill` spans so cached follow-up turns skip the Pixtral encoder)
  - Continuation / prefix reuse (`NemochonkAdapter` with `kPrivateState` sequence + speculative state snapshots and dynamic `ResourceLedger` sizing)

## Testing & Verified Evidence

### `0.3.0` (`gufo-runtime:0.43.0`, API `0.3.111`, AMD Ryzen AI MAX+ 395 / Radeon 8060S `gfx1151`)

- **Prefill & decode verification (`gufo bench` post-fix)**:
  - Original `MXFP4-MTP.gguf` (`--speculative mtp`): `pp512 = 1073.53` (`tg128 = 39.10`), `pp2048 = 1353.14` (`tg128 = 36.85`), `pp4096 = 1321.55` (`tg128 = 37.80`), `pp8192 = 1284.37` (`tg128 = 34.47`) tok/s (`3.1–3.9x` over `0.2.0` `347.65` tok/s).
  - Original `MXFP4-MTP.gguf` (`--speculative none`): `pp512 = 1031.24` (`tg64 = 19.29`), `pp2048 = 1293.77` (`tg64 = 19.00`) tok/s.
  - Optional `Q8_0`-dense GGUF (`--speculative mtp`): `pp512 = 1046.88` (`tg128 = 69.25`), `pp2048 = 1226.67` (`tg128 = 65.95`) tok/s; (`--speculative none`): `pp512 = 1012.55` (`tg64 = 31.26`), `pp2048 = 1180.92` (`tg64 = 30.63`) tok/s.
- **Correctness & parity**:
  - Greedy coherence (`--speculative mtp` and `--speculative none`, `temperature = 0`): identical exact output on both original `MXFP4-MTP` and `Q8_0`-dense (`"What is 17 * 23, and what is the capital of France? Answer concisely."` -> `"17 × 23 = **391**. The capital of France is **Paris**."`), plus 3-prompt HTTP streaming check on `Q8_0`-dense (reasoning split + MTP acceptance verified).
  - Greedy parity (`--raw -t 0 -n 32`, `"<s>The capital of France is"`): exact match between `--speculative none` and `--speculative mtp` (`" Paris. It is the largest city in France and one of the most visited cities in the world..."`).
  - `--validate-prefill 32`: passed on original `MXFP4-MTP` (`-p 2048`) and `Q8_0`-dense (`-p 512`).

### `0.2.0` (`gufo-runtime:0.43.0`, API `0.3.111`, AMD Ryzen AI MAX+ 395 / Radeon 8060S `gfx1151`)

- **Clean remote install & discovery**: `gufo extension install https://github.com/WidowMakes/nemochonk-gufo-extension.git@69246dd75326057801b3c796a863cd7d9b1dad33 --yes` built `gufo-ext-nemochonk.so` cleanly (`0` warnings in `src/*`); `gufo diagnose --section extensions --json` loads `nemochonk (0.2.0)` with `"available": true`.
- **Live HTTP verification (`gufo serve ... --mmproj ... --speculative mtp --sessions 2 --context 16384 --reasoning-effort low`)**:
  - `GET /v1/models`: `id: "NemoChonk Nano 95B A7B"`, `context_length: 16384`, `"input_modalities": ["text", "image"]`.
  - Streaming + reasoning + MTP: `finish_reason: "stop"`, `23.78` tok/s decode (`draft_n_accepted: 111/207`), `[THINK]` split to `delta.reasoning_content`, `ResourceLedger` `private_state` accounting active (`309,412,044` bytes tracked).
  - Tool calling (`nemochonk-v15`): `tool_choice` forced `get_weather` emitted `finish_reason: "tool_calls"` with `{"city":"Paris","unit":"celsius"}`; `tool_choice: "auto"` + `[TOOL_RESULTS]` continuation returned `"The current temperature in Paris is **18°C**."`.
  - Lazy vision encoding (`--mmproj` + MTP): turn 1 (`39` prompt tokens, `72.16` pp / `30.03` tg, `46/60` draft accepted) answered `"The top half is **red**, and the bottom half is **blue**."`; turn 2 hit prefix cache (`cache_n: 39`, `27` new prompt tokens at `144.03` pp) and replied `"Red"`.
  - Concurrent `--sessions 2` + `max_tokens=16` truncation + reuse: concurrent sessions A & B returned `ALPHA_OK` (`cache_n: 245`, `20.01` tok/s, `20/51` draft accepted) and `BETA_OK` (`cache_n: 205`, `21.81` tok/s, `24/51` draft accepted) with zero slot wipe or `mtp_pending` leakage.
- **MTP-on vs MTP-off baseline (`gufo bench -p 512 -n 128 -r 2` on `0.43.0`)**:
  - `--speculative mtp`: `pp512 = 347.648` tok/s, `tg128 = 36.4177` tok/s (`2.00x` decode speedup)
  - `--speculative none`: `pp512 = 339.064` tok/s, `tg128 = 18.1783` tok/s
- **Greedy parity vs standalone `llama-completion` (`c6d7b7c1`, `-t 0 -n 16 -c 16384`)**: Exact match on `6`-token BOS-matched prompt `"<s>The capital of France is"` (`--raw --speculative none`): `" Paris. It is the largest city in France and one of the most visited cities"`. (Note: `NemochonkRunner::Tokenize` sets `add_special = false` because Mistral Jinja chat templates include `<s>`, so `--raw` requires explicit `<s>` to match `llama-completion`'s automatic BOS.)
- **Prior unit tests (compiled on `8357adb`, unchanged across `src/` and `tests/` in `69246dd`+)**: `nemochonk_probe_test`, `nemochonk_tool_dialect_test`, and `nemochonk_snapshot_pool_test` (`PASS`).
- **Registry metadata check**: `models.lock.json --check` exited `0`; `tools/registry.py check`, `index`, `registry_test.py`, and `verify nemochonk` pass.

### Prior `0.1.1` Runtime Verification (`gufo-runtime:edge`, `7e35ffe`, API `0.3.74`)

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
  - Prefix cache reuse & cancellation recovery: multi-turn cache hit (`cache_n: 402` -> `4096` tokens restored in `0.08–0.10 ms`, `reuse: "ram"`), mid-stream SSE abort recovery.

## Performance

Measured on AMD Ryzen AI MAX+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, ~55 TFLOPS BF16/FP16 WMMA peak, ~200+ GB/s unified memory bandwidth, 125 GiB unified RAM), `NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf` (BF16 dense, `55.78 GiB`) vs optional `Q8_0`-dense GGUF (`51.38 GiB`) on `gufo-runtime:0.43.0` (API `0.3.111`):

| Version & Model | Workload | Prompt (`pp`) | Decode (`tg`) | Speedup vs `0.2.0` |
| --- | --- | ---: | ---: | --- |
| `0.2.0` BF16-dense (baseline) | `gufo bench -p 512 -n 128 -r 2 --speculative none` | 339.06 tok/s | 18.18 tok/s | `1.00x` |
| `0.2.0` BF16-dense (baseline) | `gufo bench -p 512 -n 128 -r 2 --speculative mtp` | 347.65 tok/s | 36.42 tok/s | `1.00x` (`2.00x` MTP) |
| **`0.3.0` BF16-dense (default)** | `gufo bench -p 512 -n 64 -r 2 --speculative none` | **1,031.24 tok/s** | 19.29 tok/s | **`3.04x` pp** |
| **`0.3.0` BF16-dense (default)** | `gufo bench -p 2048 -n 64 -r 2 --speculative none` | **1,293.77 tok/s** | 19.00 tok/s | **`3.82x` pp** |
| **`0.3.0` BF16-dense (default)** | `gufo bench -p 512 -n 128 -r 2 --speculative mtp` | **1,073.53 tok/s** | **39.10 tok/s** | **`3.09x` pp** |
| **`0.3.0` BF16-dense (default)** | `gufo bench -p 2048 -n 128 -r 2 --speculative mtp` | **1,353.14 tok/s** | **36.85 tok/s** | **`3.89x` pp** |
| **`0.3.0` BF16-dense (default)** | `gufo bench -p 4096 -n 128 -r 2 --speculative mtp` | **1,321.55 tok/s** | **37.80 tok/s** | **`3.80x` pp** |
| **`0.3.0` BF16-dense (default)** | `gufo bench -p 8192 -n 128 -r 2 --speculative mtp` | **1,284.37 tok/s** | **34.47 tok/s** | **`3.69x` pp** |
| **`0.3.0` `Q8_0`-dense** | `gufo bench -p 512 -n 64 -r 2 --speculative none` | 1,012.55 tok/s | **31.26 tok/s** | `2.99x` pp / **`1.62x` tg** |
| **`0.3.0` `Q8_0`-dense** | `gufo bench -p 2048 -n 64 -r 2 --speculative none` | 1,180.92 tok/s | **30.63 tok/s** | **`1.61x` tg** |
| **`0.3.0` `Q8_0`-dense** | `gufo bench -p 512 -n 128 -r 2 --speculative mtp` | 1,046.88 tok/s | **69.25 tok/s** | `3.01x` pp / **`1.77x` tg** |
| **`0.3.0` `Q8_0`-dense** | `gufo bench -p 2048 -n 128 -r 2 --speculative mtp` | 1,226.67 tok/s | **65.95 tok/s** | **`1.79x` tg** |

### Roofline Analysis (`gfx1151`, 6.7B active / token)

- **Prefill (compute-bound)**: With ~6.7B active parameters (`~13.4 GFLOP/token` across trunk + GDN + MoE + indexer), Radeon 8060S (`gfx1151`) has a ~55 TFLOPS theoretical BF16/FP16 WMMA peak and reaches ~`18–20` TFLOPS sustained compute-bound utilization after accounting for non-GEMM recurrent/sparse overhead (`1,284–1,353 tok/s` at `2k–8k` context). Key bottlenecks removed in `0.3.0`: `H=24` chunked GDN WMMA prefill (`gfx1151` previously fell back to serial `gdn_path::ar`), autotuned hipBLASLt + RDNA3.5 BF16 WMMA dense GEMMs, `N_HEAD=4` F16 WMMA lightning indexer, tiny-matmul F32 HC kernel, fused MMID `softcap+relu_sqr` with direct `block_q8_1_mmq` writeback across MoE `up->down`, coalesced HC-read + RMSNorm + BF16 `convert_scratch`, split `ssm_conv_state`, and RDNA3.5 sparse FlashAttention.
- **Decode (memory-bandwidth-bound)**: Reading active weights dominates single-token latency on ~200+ GB/s unified memory. In `MXFP4-MTP.gguf`, 405 dense BF16 tensors account for ~9.37 GiB per pass vs MXFP4 experts (~1.2 GiB active), capping `--speculative none` decode at `~19 tok/s`. Quantizing those dense tensors to `Q8_0` cuts dense weight traffic nearly in half (`55.78 GiB -> 51.38 GiB`), lifting `--speculative none` decode by **+62%** (`19.29 -> 31.26 tok/s`) and `--speculative mtp` decode to **65.95–69.25 tok/s** (`42.4–55.4 tok/s` in interactive HTTP completions).

### Optional `Q8_0`-Dense Quantization Recipe (Decode Lever)

The default pinned GGUF in [extension.json](extension.json) and [models.lock.json](models.lock.json) remains the unmodified upstream `MXFP4-MTP.gguf` (BF16 dense). For faster decode on `gfx1151`, you can quantize the dense BF16 tensors (and `output.weight` / `token_embd.weight`) to `Q8_0` using `llama_model_quantize()` from the vendored `llama.cpp` build while leaving MXFP4 experts and the `blk.40` MTP layer intact, with explicit `F32` tensor-type overrides so small hyper-connection mix matrices and indexer projections are not downcast:

```cpp
llama_model_quantize_params params = llama_model_quantize_default_params();
params.nthread                = 32;
params.ftype                  = LLAMA_FTYPE_MOSTLY_MXFP4_MOE;
params.output_tensor_type     = GGML_TYPE_Q8_0;
params.token_embedding_type   = GGML_TYPE_Q8_0;
params.quantize_output_tensor = true;
std::vector<llama_model_tensor_override> tt = {
    { "\\.hc_.*_mix\\.weight", GGML_TYPE_F32 },
    { "\\.indexer\\.proj\\.weight", GGML_TYPE_F32 },
    { nullptr, GGML_TYPE_COUNT },
};
params.tt_overrides = tt.data();
llama_model_quantize(in_gguf, out_gguf, &params);
```

This produces a single-file ~`51.38 GiB` combined GGUF (`4.4806 BPW`) served directly by the unmodified `nemochonk` extension with `--speculative mtp`.

### Prior `0.1.1` / `0.2.0` HTTP Summary (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf`)

| Workload (HTTP greedy `t=0`, MTP on, `0.1.1` / `:edge`) | Prompt tokens | Restored (`cache_n`) | Prefill (`pp`) | Decode (`tg`) | MTP accepted | Wall / TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Short prompt (`max_tokens=128`) | 37 | 0 | 166.44 tok/s | 20.17 tok/s | 69/176 (39.2%) | 6.64 s / 413 ms |
| ~4k prompt (`max_tokens=128`) | 3,966 | 0 | 339.16 tok/s | 24.06 tok/s | 79/142 (55.6%) | 17.12 s / 11.91 s |
| ~12k prompt (`max_tokens=128`, EOG at 77) | 12,031 | 0 | 329.12 tok/s | 26.71 tok/s | 52/78 (66.7%) | 39.89 s / 37.12 s |
| ~12k follow-up (`cache_n=4096`, `max_tokens=64`) | 7,968 new | 4,096 (0.10 ms) | 332.07 tok/s | 24.98 tok/s | 40/69 (58.0%) | 27.09 s / 24.64 s |
| Vision 64x64 PNG (`--mmproj`, EOG at 54) | 46 | 0 | 121.51 tok/s | 27.77 tok/s | 37/54 (68.5%) | 2.37 s / 530 ms |

- Standalone CLI `gufo bench -p 128 -n 64 --speculative mtp` (`0.1.1` / `:edge`): `pp128 = 157.05` tok/s, `tg64 = 36.14` tok/s.
- Resident memory footprint:
  - `--context 16384` (1 session, `--mmproj`): ~`64.25 GiB` (`68,983,554,048` / `134,302,384,128` bytes GTT), ~`81 GiB / 125 GiB` host RAM used.
  - `--context 524288` (512k context, `--mmproj`): ~`85.71 GiB` (`92,024,201,216` bytes GTT) including a ~`20.24 GiB` llama.cpp compute buffer reserve.

## Known Limitations

- **Platforms**: Linux `x86_64` AMD `gfx1151` (ROCm/HIP) only; Windows is unsupported and untested.
- **Default & maximum context**: Default context is `32768` tokens (overridable via `--context`). On a `125 GiB` unified RAM host (`~121 GiB` GPU-addressable GTT), **`524288` (512k) is the practical context ceiling** because llama.cpp reserves `~20.24 GiB` of compute scratch at `512k` alongside weights (`55.78 GiB`), `mmproj` (`3.14 GiB`), and KV/recurrent state (`~85.71 GiB` total GTT); **`1048576` (1M) would require `~108 GiB` GTT** and overflows once compute buffers and OS headroom are added.
- **Reasoning toggle**: NemoChonk / Mistral 5 does not support a `--think off` mode; minimum reasoning effort is `low` (mapped from `reasoning.enabled = false`).

## Release History

- `0.3.0`: Prefill speed release (**`3.1–3.9x` faster prefill** on `gfx1151`: `pp2048 = 1,353.14 tok/s`, `pp8192 = 1,284.37 tok/s`, `tg128 = 34.47–39.10 tok/s` with MTP): enabled `H=24` chunked GDN WMMA prefill (`gfx1151`) with `rs_replay` and inactive-slice/PAD(q) skips, added autotuned hipBLASLt + RDNA3.5 BF16 WMMA dense prefill GEMMs, `N_HEAD=4` F16 WMMA lightning indexer, tiny-matmul F32 HC kernel, fused MMID `softcap+relu_sqr` with direct `block_q8_1_mmq` writeback across MoE `up->down`, coalesced HC-read + RMSNorm + BF16 `convert_scratch` (using `__syncthreads()` barrier for HIP wave32 correctness), split `ssm_conv_state`, float4 `PAD`, and RDNA3.5 sparse FlashAttention; documented `Q8_0`-dense decode quantization recipe (`tg128 = 65.95–69.25 tok/s` MTP / `31.26 tok/s` non-speculative).
- `0.2.0`: Remediated Neon review blockers (`CaptureOwner` pool cleanup & direct `ResourceLedger` byte accounting, `mtp_pending` snapshot/prefill isolation, `n_draft==0` fallback token emission, `--sessions > 1` slot stashing & resource claim sizing, checked `llama_memory_seq_rm` / logits rollback), deferred vision encoding (`mtmd_encode_chunk`) to uncached `Prefill` spans, raised default context to `32768`, fixed streaming `\\` / `forced_tool_name` / tool argument JSON-escaping, removed `~Engine()` `llama_backend_free()` and `-Wmissing-field-initializers` warnings, re-vendored & trimmed `eauchs/llama.cpp@c6d7b7c1` (`80ca635e` + `#35025`) with restored combined trunk+MTP GGUF loading (`nextn_flags`), disabled `git`/`gdb` invocations, added full third-party license notices + `nemochonk_snapshot_pool_test`, and verified against `gufo-runtime:0.43.0` (`--sessions 2`, MTP-on/off bench, 16-token greedy parity).
- `0.1.1`: Added HTTP short/long/vision/cache performance measurements on Strix Halo (`gfx1151`).
- `0.1.0`: Initial release (NemoChonk Nano 95B-A7B MXFP4-MTP, BF16 Pixtral vision, Mistral v15 tools, prefix cache reuse).
