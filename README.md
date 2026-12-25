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

<!-- results -->

The changes are not tied to one machine or model:

- **Vulkan, any GPU:** new matrix-vector shaders for the `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S` and `IQ4_XS` formats. They read each input block once for all the rows of a step, and take several input columns together, which speculative decoding uses.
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
