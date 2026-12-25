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
| Qwen4-35B-A3B, 2.6 bits per weight | decode, speculative | 13.7 | 17.1 | +25% |
| | decode, 4,191-token prompt, not speculative | 10.9 | 13.5 | +24% |
| NemoChonk-Nano-95B-A7B, IQ3_XXS | decode | 5.4 | 5.7 | +5% |

Unless noted, each is the mean of four runs on a prompt of about 550 tokens, the two builds alternating; the long-prompt row is one run each. Runs vary by 5 to 10%, so read the NemoChonk decode figure as a small gain at most: on its 4,155-token prompt decode did not change (4.5 and 4.3). A laptop's speed also drifts with its temperature.

Reading the prompt was reworked after those runs. This is the first release of this fork (261225.849), whose Qwen4 prefill matched InferSSD's and whose NemoChonk prefill was about 15% ahead of it, against the current code:

| Prefill | Prompt tokens | 261225.849 | Now | |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | 556 | 75 | 190 | 2.5x |
| | 4,191 | 93 | 182 | 2.0x |
| NemoChonk-Nano-95B-A7B | 537 | 45 | 63 | 1.4x |
| | 4,155 | 58 | 92 | 1.6x |

The 4,000-token rows are one run each. The first prompt after installing a new version is slower while the driver compiles the shaders. That rework did not change decode, which came next, measured against the commit before it (`c38be95d`):

| Decode | c38be95d | Now | |
|---|---:|---:|---:|
| Qwen4-35B-A3B | 16.0 | 17.7 | +10% |
| Qwen4-35B-A3B, speculative | 22.3 | 24.5 | +10% |
| NemoChonk-Nano-95B-A7B | 6.6 | 7.6 | +14% |

Each is the mean of three runs on the 550-token prompt, the builds alternating. The laptop ran faster that day than for the first table, so compare within a table only. Qwen4's non-speculative output is token for token the same.

Prompt layers now multiply 8-bit activations, as InferSSD already did for formats like `Q4_K`, so generated text can differ from the earlier release. On 24 passages, next-token probabilities moved about as much as they do between two floating-point builds (mean KL divergence 0.028 and 0.025).

The changes are not tied to one machine or model:

- **Vulkan, any GPU:** new matrix-vector shaders for the `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S` and `IQ4_XS` formats. They read each input block once for all the rows of a step, and take several input columns together, which speculative decoding uses.
- **Vulkan, GPUs with integer dot product and no matrix cores in use:** prompt batches in the `IQ2`, `IQ3` and `IQ4` formats are multiplied as packed bytes instead of being expanded to floats first.
- **Vulkan, any GPU:** in mixture-of-experts layers, one pass sorts the tokens by expert, so each workgroup starts on its own rows instead of searching the whole batch for them.
- **Vulkan, any GPU:** decode matrix-vector shaders for the `IQ`, `Q4_K`, `Q5_K` and `Q8_0` formats read weights in whole words, recurrent state is updated in place, and BF16 copies stay on the GPU instead of splitting the graph.
- **Vulkan, integrated GPUs:** weights the CPU never reads are kept in memory the GPU reads without snooping the CPU caches.
- **CPUs with WAITPKG (Intel, Alder Lake and later):** threads waiting for the next piece of work sleep lightly instead of spinning.
- **CPU, any backend:** when a prompt sends several tokens to one expert, up to four are computed per pass over its weights. The results are bit for bit those of the one-row code.

CUDA and Metal have their own GPU kernels, which are InferSSD's and unchanged here; they gain only the CPU part. Those packages are compiled and start-tested by the build, but have not been benchmarked on that hardware.

## Build from source

```sh
cmake --preset linux-vulkan    # or linux-cuda, macos-metal, windows-vulkan, windows-cuda
cmake --build build-linux-vulkan --target inferssd-server inferssd-cpuprobe inferssd-ssdprobe
```

The packages come from [`scripts/release`](scripts/release), run by [one workflow](.github/workflows/build.yml). [`docs`](docs/README.md) is InferSSD's documentation and describes its own releases and installers.

## License

[Apache-2.0](LICENSE), as InferSSD. Bundled llama.cpp, ggml and other components keep their own licenses; see [NOTICE](NOTICE). Model weights are under their publishers' licenses.
