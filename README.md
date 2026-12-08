# ComfyUI-GGUF
GGUF Quantization support for native ComfyUI models

---

## Intel XPU optimization

This fork integrates Intel XPU GGUF dequantization through
[Comfy Kitchen XPU](https://github.com/xiangyuT/comfy-kitchen-xpu). The custom
node owns GGUF tensor loading and logical shapes; Comfy Kitchen owns backend
selection, native-kernel dispatch, failure quarantine, and portable eager
fallback. The node no longer imports Omni XPU Kernel directly.

On XPU the plugin also ships its own SYCL dequantization kernel, which runs
ahead of the Kitchen route for the formats it covers - see
[Native SYCL dequant kernel](#native-sycl-dequant-kernel). Set
`COMFYUI_GGUF_XPU_SYCL=0` to route everything through Kitchen instead.

> **Acknowledgement**: This project is based on
> [city96/ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF). We thank City96
> and upstream contributors for the GGUF loader and reference dequantization
> implementation.

The integrated environment is delivered through
[Intel LLM-Scaler](https://github.com/intel/llm-scaler). LLM-Scaler pins
compatible Comfy Kitchen and Omni XPU Kernel revisions in its Omni image.

### Supported Quantization Formats

| Format | SYCL XPU | Comfy Kitchen XPU/eager | Legacy Triton | Plugin PyTorch |
|--------|:--------:|:-----------------------:|:-------------:|:--------------:|
| Q4_0 | Yes | Yes | Yes | Yes |
| Q4_1 | Yes | Yes | Yes | Yes |
| Q5_0 | Yes | No | No | Yes |
| Q5_1 | Yes | No | No | Yes |
| Q8_0 | Yes | Yes | Yes | Yes |
| Q2_K | Yes | No | No | Yes |
| Q3_K | Yes | No | No | Yes |
| Q4_K | Yes | Yes | No | Yes |
| Q5_K | Yes | No | No | Yes |
| Q6_K | Yes | Yes | No | Yes |
| IQ1_S | Yes | No | No | Yes |
| IQ2_XXS | Yes | No | No | Yes |
| IQ2_XS | Yes | No | No | Yes |
| IQ2_S | Yes | No | No | Yes |
| IQ3_XXS | Yes | No | No | Yes |
| IQ3_S | Yes | No | No | Yes |
| IQ4_NL | Yes | No | No | Yes |
| IQ4_XS | Yes | No | No | Yes |
| BF16 | Yes | No | No | Yes |
| Other upstream formats | No | No | No | Yes |

On Intel XPU the routes are tried in this order: the plugin's SYCL kernel, then
Comfy Kitchen, then Triton, then the PyTorch fallback. So the five formats
Kitchen can take reach it only when `COMFYUI_GGUF_XPU_SYCL=0`, or when the
request is not something the SYCL route handles: a tensor not on XPU, an output
dtype other than bf16/fp16/fp32, or a format outside the list above.

### XPU dependencies

```bash
# Install the custom-node dependencies.
python -m pip install -r requirements.txt

# Install compatible Comfy Kitchen and Omni XPU Kernel builds supplied by the
# target LLM-Scaler Omni image or by the corresponding source checkouts.
```

The node still loads without Comfy Kitchen and preserves its PyTorch/Triton
fallbacks. The optimized XPU route requires a Comfy Kitchen build that exposes
`dequantize_gguf`.

### Backend selection

The default is `auto`: on XPU a format is offered to the SYCL kernel first and
then to Comfy Kitchen, while other devices preserve the existing plugin paths.
`COMFYUI_GGUF_BACKEND` chooses among the Kitchen and Triton routes; it does not
disable the SYCL kernel, which has its own switch.

```bash
# Managed XPU selection (default)
export COMFYUI_GGUF_BACKEND=auto

# Let Kitchen choose, or force a Kitchen backend
export COMFYUI_GGUF_BACKEND=kitchen
export COMFYUI_GGUF_BACKEND=xpu
export COMFYUI_GGUF_BACKEND=eager

# Keep the existing plugin Triton route
export COMFYUI_GGUF_BACKEND=triton

# Log configured routing
export COMFYUI_GGUF_DEBUG=1
```

`esimd` and `pytorch` are retained as compatibility aliases for `xpu` and
`eager`. Startup logs describe configured routing. For routes that actually
completed, inspect Kitchen diagnostics:

```python
from comfy_kitchen import get_gguf_route_diagnostics

print(get_gguf_route_diagnostics())
```

### Native SYCL dequant kernel

`COMFYUI_GGUF_XPU_SYCL` (default `1`) selects the plugin's own SYCL
dequantization kernel, `xpu_dequant/gguf_dequant_xpu_*.pyd`, ahead of every
other route. It covers far more formats than the Kitchen route does:

```
Q2_K Q3_K Q4_0 Q4_1 Q4_K Q5_0 Q5_1 Q5_K Q6_K Q8_0
IQ1_S IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_NL IQ4_XS BF16
```

Output dtypes are bf16, fp16 and fp32. Exactly one build is loaded per process,
chosen by the active device's IP version rather than its product name:

| Build | IP version | Targets | First call |
|-------|-----------|---------|------------|
| `gguf_dequant_xpu_dg2.pyd` | 12.55 | Xe-HPG / Arc A-series (A770, A750, A580, A380, A310) | ~9 ms |
| `gguf_dequant_xpu_bmg.pyd` | 20.1 | Xe2 / Battlemage (B580, B570, B770, ...) | ~9 ms |
| `gguf_dequant_xpu_spir64.pyd` | any | any Intel GPU | ~2.7 s, then ~9 ms once cached |

Matching on IP version rather than on the marketing name is what lets one binary
cover a whole family: every Battlemage part shares 20.1, so `bmg` alone is
enough. `ocloc ids dg2` and `ocloc ids bmg` report these numbers, and
`torch.xpu.get_device_properties(torch.xpu.current_device()).version` returns the
same string. The active device is the one queried, not device 0, so a machine
with integrated graphics at index 0 still selects the build for the GPU doing the
work.

All three builds ship prebuilt, so a clone works without oneAPI. They bind to the
torch ABI they were compiled against, though that ABI has proven wider than the
version number suggests - a kernel built against 2.15.0 loads and runs correctly
on 2.13.0. Rebuild when the log shows a load failure:

```bat
cd custom_nodes\ComfyUI-GGUF\xpu_dequant
build_xpu_dequant.bat
```

Set `TORCH_PATH` first if the script cannot find torch on its own. Builds are
reproducible: unchanged sources produce byte-identical `.pyd` files, so a
committed binary only changes when the code does.

Rebuilding all three takes a few minutes. A single target can be built by editing
the script, or by invoking the compiler directly with the same flags and
`-Xs "-device dg2"` / `-Xs "-device bmg"` for the AOT variants.

A build that does not load - stale after a torch change, corrupt, or absent -
falls back to SPIR-V and then to the PyTorch path, so a mismatch costs startup
time and never correctness. A build for the wrong GPU architecture behaves
differently: it loads and registers, then compiles its embedded SPIR-V on the
first call, which also costs startup time and nothing else.

To make both traceable, each kernel records the toolchain it was built with and
the startup log prints it next to the running torch:

```
loaded native SYCL GGUF dequant (gguf_dequant_xpu_dg2.pyd,
  built for torch 2.15.0 msvc=1944 stl_debug=0; running torch 2.15.0+xpu)
```

If the two torch versions differ, rebuild. `built=` only appears in a build made
with `COMFYUI_GGUF_BUILD_STAMP` defined; ordinary rebuilds leave it out so that
two builds of unchanged sources are byte-identical and a shipped `.pyd` diff
only ever shows real changes.

A build that fails to load is reported before the fallback succeeds, with the
running torch appended to the reason:

```
ComfyUI-GGUF: fell back after gguf_dequant_xpu_dg2.pyd: Could not load this
  library: ... (running torch 2.16.0+xpu)
ComfyUI-GGUF: loaded native SYCL GGUF dequant (gguf_dequant_xpu_spir64.pyd, ...)
```

That ~2.7 s is a one-off startup cost per process, not per step, so it does not
affect steady-state throughput. The kernels themselves are equally fast once
compiled - on an A770, Q8_0 over a 5376x28672 tensor takes 2.61 ms through the
SYCL kernel against 8.66 ms through the PyTorch fallback, and the AOT and SPIR-V
builds produce bit-identical output.

The compile is paid again on every ComfyUI restart unless the SYCL persistent
cache is enabled:

```bash
# Linux / macOS
export SYCL_CACHE_PERSISTENT=1
export SYCL_CACHE_DIR="$HOME/.cache/sycl"

# Windows
set SYCL_CACHE_PERSISTENT=1
set SYCL_CACHE_DIR=G:\sycl_cache
```

With the cache enabled the second process reports ~9 ms instead of ~2.7 s, which
makes the JIT build match the AOT build. Without it the runtime compiles on
every start and writes nothing to disk.

These variables must be set **before ComfyUI starts**. The SYCL runtime reads
them once, when it creates the XPU context during `import torch`, so setting
them from inside a custom node has no effect. Put them in the launcher script or
the environment, not in Python.

Devices that load a matching AOT build already start in ~9 ms and need neither
cache.

### Tests

The dequantization tests need only torch and an Intel GPU:

```bash
python -m pytest -q tests/test_gguf_quants.py
```

They check the SYCL kernels against `gguf.quants.dequantize` bit for bit, and
guard the fallback that keeps a stale or missing kernel from failing silently.

The Kitchen integration test additionally needs a Comfy Kitchen checkout:

```bash
PYTHONPATH=/path/to/comfy-kitchen-xpu \
  python -m pytest -q tests/test_kitchen_gguf.py
```

`COMFYUI_GGUF_DEBUG=1` logs which route each format took.

---

## Original Documentation

This is currently very much WIP. These custom nodes provide support for model files stored in the GGUF format popularized by [llama.cpp](https://github.com/ggerganov/llama.cpp).

While quantization wasn't feasible for regular UNET models (conv2d), transformer/DiT models such as flux seem less affected by quantization. This allows running it in much lower bits per weight variable bitrate quants on low-end GPUs. For further VRAM savings, a node to load a quantized version of the T5 text encoder is also included.

![Comfy_Flux1_dev_Q4_0_GGUF_1024](https://github.com/user-attachments/assets/70d16d97-c522-4ef4-9435-633f128644c8)

Note: The "Force/Set CLIP Device" is **NOT** part of this node pack. Do not install it if you only have one GPU. Do not set it to cuda:0 then complain about OOM errors if you do not undestand what it is for. There is not need to copy the workflow above, just use your own workflow and replace the stock "Load Diffusion Model" with the "Unet Loader (GGUF)" node.

## Installation

> [!IMPORTANT]  
> Make sure your ComfyUI is on a recent-enough version to support custom ops when loading the UNET-only.

To install the custom node normally, git clone this repository into your custom nodes folder (`ComfyUI/custom_nodes`) and install the only dependency for inference (`pip install --upgrade gguf`)

```
git clone https://github.com/city96/ComfyUI-GGUF
```

To install the custom node on a standalone ComfyUI release, open a CMD inside the "ComfyUI_windows_portable" folder (where your `run_nvidia_gpu.bat` file is) and use the following commands:

```
git clone https://github.com/city96/ComfyUI-GGUF ComfyUI/custom_nodes/ComfyUI-GGUF
.\python_embeded\python.exe -s -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-GGUF\requirements.txt
```

On MacOS sequoia, torch 2.4.1 seems to be required, as 2.6.X nightly versions cause a "M1 buffer is not large enough" error. See [this issue](https://github.com/city96/ComfyUI-GGUF/issues/107) for more information/workarounds.

## Usage

Simply use the GGUF Unet loader found under the `bootleg` category. Place the .gguf model files in your `ComfyUI/models/unet` folder.

LoRA loading is experimental but it should work with just the built-in LoRA loader node(s).

Pre-quantized models:

- [flux1-dev GGUF](https://huggingface.co/city96/FLUX.1-dev-gguf)
- [flux1-schnell GGUF](https://huggingface.co/city96/FLUX.1-schnell-gguf)
- [stable-diffusion-3.5-large GGUF](https://huggingface.co/city96/stable-diffusion-3.5-large-gguf)
- [stable-diffusion-3.5-large-turbo GGUF](https://huggingface.co/city96/stable-diffusion-3.5-large-turbo-gguf)

Initial support for quantizing T5 has also been added recently, these can be used using the various `*CLIPLoader (gguf)` nodes which can be used inplace of the regular ones. For the CLIP model, use whatever model you were using before for CLIP. The loader can handle both types of files - `gguf` and regular `safetensors`/`bin`.

- [t5_v1.1-xxl GGUF](https://huggingface.co/city96/t5-v1_1-xxl-encoder-gguf)

See the instructions in the [tools](https://github.com/city96/ComfyUI-GGUF/tree/main/tools) folder for how to create your own quants.
