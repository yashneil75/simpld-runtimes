# Simpld runtime

Runs mixture-of-experts models larger than your RAM or VRAM by streaming their experts from SSD, with a browser chat and an OpenAI-compatible API.

This is a fork of [InferSSD](https://github.com/wici-ai/inferssd) by WiCi AI, which builds on [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp). It adds faster kernels for low-bit GGUF files, a prebuilt Linux package, and automatic builds. It is not published or endorsed by WiCi AI.

## Download

Each push to `main` that builds and passes its checks becomes a [release](https://github.com/yashneil75/simpld-runtimes/releases).

| Machine | Package |
|---|---|
| Mac with Apple silicon, macOS 15 or newer | `macos-arm64.tar.gz` |
| Windows x64 with an AMD, Intel or other GPU, or no GPU | `windows-x64-vulkan.zip` |
| Windows x64 with an NVIDIA GPU | `windows-x64-cuda.zip` |
| Linux x64 with an AMD, Intel or other GPU, or no GPU | `linux-x64-vulkan.tar.gz` |
| Linux x64 with an NVIDIA GPU | `linux-x64-cuda.tar.gz` |

The x64 packages need a CPU with AVX2, and the Linux ones glibc 2.39 (Ubuntu 24.04) or newer. The packages are not code-signed.

Unpack one and start a model:

```sh
bin/inferssd serve -m /path/to/model.gguf   # web UI and API at http://127.0.0.1:8080
bin/inferssd cli -m /path/to/model.gguf     # chat in the terminal
```

The first run measures the machine and picks its settings from that; there is nothing to tune by hand.

## What is faster

Tokens per second against the InferSSD revision this fork starts from (`27a3cceb`), on a laptop with an Intel Core Ultra 9 285H, its Arc 140T integrated GPU (Vulkan) and 32 GB of memory:

| Model | | InferSSD | This fork | |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B, 2.6 bits per weight | decode, speculative | 14.3 | 21.1 | +48% |
| | decode, not speculative | 11.0 | 14.8 | +35% |
| | prefill | 65 | 173 | 2.7x |
| NemoChonk-Nano-95B-A7B, IQ3_XXS | decode | 5.1 | 6.0 | +17% |
| | prefill | 31 | 50 | 1.6x |

Each is the median of three runs on a prompt of about 550 tokens, the builds taking turns. Runs vary by 5 to 10%, and a laptop's speed also drifts with its temperature. With speculative decoding the two builds accept different drafts, which is part of that row's difference. The first prompt after installing a new version is slower while the driver compiles the shaders.

On prompts of about 4,000 tokens, one run each against this fork's first release (261225.849), prefill went from 93 to 182 for Qwen4 and from 58 to 92 for NemoChonk.

Prompt layers now multiply 8-bit activations, as InferSSD already did for formats like `Q4_K`, so generated text can differ from the earlier release. On 24 passages, next-token probabilities moved about as much as they do between two floating-point builds (mean KL divergence 0.028 and 0.025).

The changes are not tied to one machine or model:

- **Vulkan, any GPU:** new matrix-vector shaders for the `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S` and `IQ4_XS` formats. They read each input block once for all the rows of a step, and take several input columns together, which speculative decoding uses.
- **Vulkan, GPUs with integer dot product and no matrix cores in use:** prompt batches in the `IQ2`, `IQ3` and `IQ4` formats are multiplied as packed bytes instead of being expanded to floats first.
- **Vulkan, any GPU:** in mixture-of-experts layers, one pass sorts the tokens by expert, so each workgroup starts on its own rows instead of searching the whole batch for them.
- **Vulkan, any GPU:** decode matrix-vector shaders for the `IQ`, `Q4_K`, `Q5_K` and `Q8_0` formats read weights in whole words, recurrent state is updated in place, and BF16 copies stay on the GPU instead of splitting the graph.
- **Vulkan, any GPU:** the recurrent-state kernel (gated delta net) works on four columns at a time, so they share its reads of each token. On the laptop above, Qwen4 prefill gained about 7%.
- **Vulkan, Qwen4 with speculative decoding:** each slot keeps one recurrent state and a short log of the draft's tokens, instead of a copy of the state for every token. A rejected draft is undone by skipping log entries. With 4 slots and drafts of 3 tokens, the state takes 307 MiB instead of 1010, and with the kernel above a draft round takes about 4% less time.
- **Vulkan, integrated GPUs:** weights the CPU never reads are kept in memory the GPU reads without snooping the CPU caches.
- **CPUs with WAITPKG (Intel, Alder Lake and later):** threads waiting for the next piece of work sleep lightly instead of spinning.
- **CPU, any backend:** when a prompt sends several tokens to one expert, up to four are computed per pass over its weights. The results are bit for bit those of the one-row code.
- **x86 CPUs with AVX2:** a new `IQ3_S` kernel, used when experts run on the CPU. It has two ways to look values up, and each core keeps the one it times as faster. The results are bit for bit the same.

### Options to try on other hardware

Two options were not faster on the laptop above, but may be on a machine with a faster GPU or more memory:

- **Drafting for NemoChonk.** Put the model's MTP head (`mtp-*.gguf` or `*-MTP-*.gguf`) beside the model, and the first launch measures whether drafting pays and uses it only if so. To use it whatever that says, name it: `--draft-model head.gguf`. The server still stops drafting while it measures that plain decoding is faster. On the laptop, drafting one token at a time was about 4% slower than plain decoding, because two tokens in a row need mostly different experts.
- **Cached experts on an integrated Vulkan GPU.** `--set vram.map_cache=1` lets the GPU compute the experts already in memory, where that measures faster; `=2` always does. On the laptop NemoChonk went from about 6.6 to 5.7 tokens per second with `2`. Discrete GPUs do not need it: they already keep and compute cached experts in their own memory.

CUDA and Metal have their own GPU kernels, which are InferSSD's and unchanged here; they gain only the CPU part. Those packages are compiled and start-tested by the build, but have not been benchmarked on that hardware.

## Build from source

```sh
cmake --preset linux-vulkan    # or linux-cuda, macos-metal, windows-vulkan, windows-cuda
cmake --build build-linux-vulkan --target inferssd-server inferssd-cpuprobe inferssd-ssdprobe
```

The packages come from [`scripts/release`](scripts/release), run by [one workflow](.github/workflows/build.yml). [`docs`](docs/README.md) is InferSSD's documentation and describes its own releases and installers.

## License

[Apache-2.0](LICENSE), as InferSSD. Bundled llama.cpp, ggml and other components keep their own licenses; see [NOTICE](NOTICE). Model weights are under their publishers' licenses.
