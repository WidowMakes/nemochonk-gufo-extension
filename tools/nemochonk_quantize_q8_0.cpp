#include "llama.h"
#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void PrintUsage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s <input-mxfp4-mtp.gguf> <output-mxfp4-q8_0-mtp.gguf> "
        "[--threads N] [--dry-run]\n"
        "\n"
        "Quantize NemoChonk dense BF16 tensors (plus token_embd/output) to Q8_0\n"
        "while preserving native MXFP4 routed experts, MTP layer (blk.40),\n"
        "and F32 hyper-connection mix / indexer projection weights.\n",
        prog);
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        PrintUsage(argv[0]);
        return 2;
    }

    const char * fname_in  = argv[1];
    const char * fname_out = argv[2];
    bool dry_run = false;
    int nthread = 32;

    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dry-run") == 0) {
            dry_run = true;
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            nthread = std::atoi(argv[++i]);
            if (nthread <= 0) {
                std::fprintf(stderr, "error: --threads must be positive\n");
                return 2;
            }
        } else {
            PrintUsage(argv[0]);
            return 2;
        }
    }

    llama_backend_init();

    llama_model_quantize_params params = llama_model_quantize_default_params();
    params.nthread                = nthread;
    params.ftype                  = LLAMA_FTYPE_MOSTLY_MXFP4_MOE;
    params.output_tensor_type     = GGML_TYPE_Q8_0;
    params.token_embedding_type   = GGML_TYPE_Q8_0;
    params.allow_requantize       = false;
    params.quantize_output_tensor = true;
    params.only_copy              = false;
    params.pure                   = false;
    params.keep_split             = false;
    params.dry_run                = dry_run;

    // Preserve small 3x3 hyper-connection mix matrices and indexer projection weights at F32.
    std::vector<llama_model_tensor_override> tt = {
        { "\\.hc_.*_mix\\.weight", GGML_TYPE_F32 },
        { "\\.indexer\\.proj\\.weight", GGML_TYPE_F32 },
        { nullptr, GGML_TYPE_COUNT },
    };
    params.tt_overrides = tt.data();

    const std::uint32_t rc = llama_model_quantize(fname_in, fname_out, &params);
    llama_backend_free();
    if (rc != 0) {
        std::fprintf(stderr, "error: llama_model_quantize failed with rc=%u\n", rc);
        return 1;
    }
    return 0;
}
