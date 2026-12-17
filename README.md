# Simpld runtimes

Patched [llama.cpp](https://github.com/ggml-org/llama.cpp) builds for the Simpld desktop app.

Simpld's [Simpld Small model (Loyal 6GB)](https://huggingface.co/LoyalAI/loyal-6gb) stores its
ternary weights in a rotated basis and needs a llama.cpp build with the `explicit-post` Hadamard
sign mode and the TQ1_0 CUDA kernels. Upstream still rejects that sign mode, so the app fetches
its `llama-server` from this repository's releases instead of ggml-org's.

Each release tag matches the upstream llama.cpp tag it is built from (`b13084`), and each asset
keeps upstream's name:

| Target | Assets |
| --- | --- |
| Windows CUDA 12.4 | `llama-b13084-bin-win-cuda-12.4-x64.zip`, `cudart-llama-b13084-bin-win-cuda-12.4-x64.zip` |
| Windows Vulkan | `llama-b13084-bin-win-vulkan-x64.zip` |
| macOS arm64 | `llama-b13084-bin-macos-arm64.tar.gz` |
| Linux Vulkan | `llama-b13084-bin-ubuntu-vulkan-x64.tar.gz` |
| Linux CUDA 12.8 | `llama-b13084-bin-ubuntu-cuda-12.8-x64.tar.gz`, `cudart-llama-b13084-bin-ubuntu-cuda-12.8-x64.tar.gz` |

## Layout

- `patch/loyal-6gb.patch` — upstream's patch from the Loyal 6GB repository, verbatim.
- `.github/workflows/build.yml` — checks out `ggml-org/llama.cpp` at `b13084`, applies every
  patch in `patch/`, builds `llama-server`, and publishes the archives to the `b13084` release.
- `.github/workflows/inferssd.yml` — builds the Linux x64 (Vulkan) engine at
  `wici-ai/inferssd` tag `261215.665` and publishes it to the `inferssd-261215.665` release.
  Simpld also bundles that engine (for Simpld Large); Windows and macOS engines come from
  `wici-ai/inferssd`'s own release.

To move to a newer llama.cpp: change `LLAMA_TAG` / `ref:` / the asset names in the workflow, and
the `release` constant in Simpld's `scripts/bundle-runtime.mjs`. To move to a newer inferSSD:
change `INFERSSD_TAG` in the inferssd workflow, and `inferssdRelease` in `bundle-runtime.mjs`.
