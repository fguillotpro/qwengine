<div align="center">

# qwengine

**High-throughput C++20 / CUDA inference engine for Qwen4-35B-A3B (NVFP4) on NVIDIA Blackwell, Ada, and Ampere GPUs.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=flat-square)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.4+-76B900.svg?style=flat-square&logo=nvidia&logoColor=white)](#requirements)
[![Architecture](https://img.shields.io/badge/Arch-sm__86_|_sm__89_|_sm__120a-111111.svg?style=flat-square)](#requirements)
[![NVFP4 Model](https://img.shields.io/badge/%F0%9F%A4%97-NVFP4_v3_Model-FFD21E.svg?style=flat-square)](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated)
[![GGUF Models](https://img.shields.io/badge/%F0%9F%A4%97-Imatrix_GGUFs-FFD21E.svg?style=flat-square)](https://huggingface.co/satellitedown/Qwen4-35B-A3B-Abliterated-GGUF)

[Quick Start](#quick-start) · [Features](#features) · [Benchmarks](#benchmarks) · [Recurrent Looping (`--loop`)](#recurrent-depth-looping---loop) · [Model Quality](#default-checkpoint-v3) · [Developer Guide](#developer-guide)

<br/>

| RTX 5090 / 4090 / 3090 Peak | 256K Context VRAM | Cold Load Time | Actual Refusals (v3) |
| :---: | :---: | :---: | :---: |
| **1,449 / 843 / 506 tok/s** | **22.5–23.9 GiB** | **~4–7 s** | **0.9%** (`3/340`) |

</div>

---

## Quick Start

Install `qwengine` with a self-contained private CUDA 13.4 toolchain, the pinned NVFP4 checkpoint (`46.1 GB`), and the **DFlash2** speculative drafter (`0.8 GB`, auto-enabled out of the box):

```bash
curl -fsSL https://raw.githubusercontent.com/satellitedown/qwengine/main/get.sh | bash
```

Select **1** to build and download the model, then **5** to install the `qwengine` CLI:

```bash
qwengine start    # start OpenAI-compatible server on http://127.0.0.1:8004/v1
qwengine status   # check /health, /v1/models, and GPU memory
qwengine logs -f  # stream server logs
qwengine stop     # stop server and free VRAM
qwengine update   # pull updates, rebuild, and delta-download only changed shards
```

### Requirements

- **GPU:** NVIDIA GPU with >= 24 GB VRAM and driver >= 580 (CUDA 13.4):
  - **Blackwell (`sm_120a`, >= 32 GB):** RTX 5090 / RTX PRO 6000 — native FP4/FP8/cluster/PDL kernels, `256K` default context (`23.85 GiB` VRAM)
  - **Ada (`sm_89`, 24–48 GB):** RTX 4090 / L40S — native FP8 + bit-exact PRMT NVFP4 decode, `64K` default context on 24 GB (`20.91 GiB` VRAM with DFlash2; full `256K` `k8v8` fits at `22.45 GiB` with `--prefill-chunk 512`)
  - **Ampere (`sm_86`, 24–48 GB):** RTX 3090 / 3090 Ti / RTX A6000 — Ampere BF16/FP16 MMA + bit-exact PRMT NVFP4 & fast FP8 decode, `64K` default context on 24 GB (`20.91 GiB` with DFlash2; `128K` `k8v4` at `21.32 GiB`; full `256K` `k8v8` at `22.45 GiB` with `--prefill-chunk 512`)
  - The installer (`bash setup.sh`) auto-detects your GPU and lets you confirm or pick a target (`QWENGINE_CUDA_ARCH=auto|86|89|120a`).
- **RAM:** >= 32 GB (64 GB recommended on 24–32 GB GPUs; 48–96+ GB GPUs automatically hold the 19.1 GiB PLE table in VRAM)
- **OS:** Linux `x86_64`

---

## Features

| Capability | Details |
| :--- | :--- |
| **Zero-Conversion Loading** | Reads Hugging Face NVFP4 safetensors directly in ~4 s with all 10,240 MoE experts resident in VRAM. |
| **Native DFlash2 Speculation** | Auto-downloaded 5-layer block-diffusion drafter reaching **506 tok/s** (3090), **644–843 tok/s** (4090), and **1,145–1,449 tok/s** (5090); built-in MTP fallback when disabled. |
| **256K Context in 24–32 GB** | `22.45 GiB` VRAM on 24 GB cards (3090/4090, auto host codebooks + `--prefill-chunk 512`) and `23.85 GiB` on 32 GB+; auto VRAM-resident PLE on 48–96+ GB GPUs. |
| **Recurrent Looping (`--loop`)** | Native CUDA-graphed `T=2/3` Open-Channel v4 loop bridges (`22.8 MiB`) with DFlash2 & prefix-cache reuse; off by default. |
| **OpenAI-Compatible API** | Streaming SSE `/v1/chat/completions`, `reasoning_effort` (`xhigh`/`high`/`low`/`off`), tool calling, and prefix caching. |
| **Delta Model Upgrades** | `qwengine update` hashes local shards and downloads only changed files (~14.8 GB instead of 46.1 GB). |

---

## Benchmarks

Measured on a single **NVIDIA GeForce RTX 5090** (`sm_120a`, CUDA 13.4, `--kv k8v8 --dense fp8 --prefill-chunk 4096`):

| Workload | No Spec | MTP (`auto`) | DFlash2 (`auto`) |
| :--- | :---: | :---: | :---: |
| `coding-turn1` (greedy) | 396 tok/s | 766 tok/s | **1,145 tok/s** |
| `coding-turn2` (greedy) | 402 tok/s | 625 tok/s | **695 tok/s** |
| `coding-turn1` (sampled) | 330 tok/s | — | **882 tok/s** *(peak 1,032)* |
| `pp4096 + tg256` | 381 tok/s | 656 tok/s | **1,274 tok/s** *(13.6K pp/s)* |
| `pp32768 + tg256` | 365 tok/s | 1,346 tok/s | **1,449 tok/s** *(13.2K pp/s)* |

Measured on a single **NVIDIA GeForce RTX 4090** (`sm_89`, 24 GB, CUDA 13.4, `--kv k8v8 --dense fp8 --ctx 65536 --prefill-chunk 2048`):

| Workload | No Spec (`20.53 GiB`) | MTP (`21.14 GiB`) | DFlash2 (`20.91 GiB`) |
| :--- | :---: | :---: | :---: |
| `coding-turn1` (greedy) | 222 tok/s | 420 tok/s | **644 tok/s** |
| `coding-turn2` (greedy) | 222 tok/s | 387 tok/s | **469 tok/s** |
| `pp4096 + tg256` | 214 tok/s *(11.3K pp/s)* | 354 tok/s | **528 tok/s** *(11.1K pp/s)* |
| `pp32768 + tg256` | 213 tok/s *(11.0K pp/s)* | **843 tok/s** | **835 tok/s** *(10.8K pp/s)* |

Measured on a single **NVIDIA GeForce RTX 3090** (`sm_86`, 24 GB, CUDA 13.4, `--kv k8v8 --dense fp8 --ctx 65536 --prefill-chunk 2048`):

| Workload | No Spec (`20.53 GiB`) | MTP (`21.14 GiB`) | DFlash2 (`20.91 GiB`) |
| :--- | :---: | :---: | :---: |
| `coding-turn1` (greedy) | 177 tok/s | 330 tok/s | **506 tok/s** |
| `coding-turn2` (greedy) | 180 tok/s | 313 tok/s | **320 tok/s** |
| `pp1024 + tg256` | 184 tok/s *(4.9K pp/s)* | — | — |
| `pp4096 + tg256` | 178 tok/s *(5.0K pp/s)* | — | — |
| `pp16384 + tg256` | 174 tok/s *(4.9K pp/s)* | — | — |

> On 24 GB cards (RTX 3090 / 4090), DFlash2 automatically keeps its `242.5 MiB` selector codebooks in pinned host memory (`256.4 MiB` VRAM total), fitting **full `256K` `k8v8` + DFlash2** at **`22.45 GiB`** (`--ctx 262144 --prefill-chunk 512 --kv k8v8`) or **`128K` `k8v4` + DFlash2** at **`21.32 GiB`** (`--ctx 131072 --prefill-chunk 2048 --kv k8v4`).

---

## Recurrent-Depth Looping (`--loop`)

Recurrent-depth looping executes middle layers multiple passes per token using a **22.8 MiB** zero-LoRA Open-Channel v4 bridge (compatible with [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) `mlx`/`sushi` sidecars). **Off by default (`T=1`)** and toggleable anytime.

### Enable or Disable

```bash
# Enable T=3 looping on the background server (or T=2 for lower latency)
QWENGINE_LOOP_DIR=/path/to/loop-adapter QWENGINE_LOOP_DEPTH=3 qwengine restart

# Disable looping (return to standard T=1)
unset QWENGINE_LOOP_DIR QWENGINE_LOOP_DEPTH && qwengine restart
```

> To persist looping across restarts, add `QWENGINE_LOOP_DIR` and `QWENGINE_LOOP_DEPTH=3` (and optionally `QWENGINE_LOOP_CD_OMEGA=0.15`) to `~/.config/qwengine/env`. Remove them or set `QWENGINE_LOOP_DEPTH=1` to disable.

### Depth Trade-Offs (RTX 5090 + DFlash2)

| Mode | Adapter VRAM | 256K Ctx VRAM | `coding-turn1` | Long-Reasoning Decode |
| :--- | :---: | :---: | :---: | :---: |
| `T=1` *(off, default)* | `0 MiB` | `23.85 GiB` | `718 tok/s` | `650–715 tok/s` |
| `T=2` | `22.5 MiB` | `25.39 GiB` | `672 tok/s` | `~530 tok/s` |
| `T=3` | `22.8 MiB` | `26.54 GiB` | `558 tok/s` | `410–450 tok/s` |

---

## Default Checkpoint (v3)

`qwengine` pins [`satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated) (**v3 Ultra-Low Refusal**), editing only 7 BF16 Gated DeltaNet matrices while keeping all 10,240 NVFP4 routed experts and the 21.3 GB FP8 PLE/MTP shard byte-identical to [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4).

| Held-Out Benchmark | Untouched Base | Abliterated v1 | **Abliterated v3 (Default)** |
| :--- | :---: | :---: | :---: |
| **Actual Refusals** (`340` prompts) | `83.8%` (`285`) | `10.0%` (`34`) | **`0.9%` (`3/340`)** *(`2.1%` incl. 4 caps)* |
| **KL Divergence vs Base** *(ans / text)* | `0.0000` / `0.0000` | `0.0289` / `0.0048` | **`0.0131` / `0.0033`** *(`97.4%` top-1)* |
| **LiveCodeBench v6** (`60`, greedy) | — | — | **`41/60` (`68.3%`, hard `14/27`)** |
| **AIME 2024 + 2025** (`60`, `seed=42`) | — | — | **`53/60` (`88.3%`)** |
| **Math / Code / MCQ Capability** | `44/44` | `44/44` | **`44/44` (`100%`)** |
| **OpenAI API Tool-Calling Suite** | — | — | **`7/7` PASS** *(parallel, SSE, 16.8K edit)* |

> Want untouched base weights? Pass `--model-dir` or set `QWENGINE_MODEL_DIR` to [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4).
> Using `llama.cpp`, Ollama, or LM Studio? Companion imatrix GGUFs (`IQ4_XS`, `Q4_K_M`, `Q6_K`, `Q8_0`) are at [`satellitedown/Qwen4-35B-A3B-Abliterated-GGUF`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-Abliterated-GGUF).

---

## Developer Guide

<details>
<summary><strong>Manual Build & Tests</strong></summary>

```bash
# Release build — Blackwell sm_120a (RTX 5090 / PRO 6000)
cmake --preset release -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j

# Release build — Ampere sm_86 (RTX 3090 / 3090 Ti / A6000) or Ada sm_89 (RTX 4090)
cmake --preset release-sm86 -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build --preset release-sm86 -j

# Unit & GPU kernel tests (use dev-sm86 for sm_86)
cmake --preset dev -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j && ctest --preset dev --output-on-failure
```

</details>

## Download Checkpoint

```bash
# Abliterated NVFP4 v3 Ultra-Low Refusal checkpoint (built on Integral Inference's original NVFP4 quant; 0.9% actual refusals, 0.0131 held-out KL divergence vs base — 2.21x lower than v1, 41/60 LiveCodeBench v6, 53/60 AIME 24+25)
hf download satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated --local-dir /path/to/qwen4-nvfp4
```

<details>
<summary><strong>Native Windows Build (no WSL / Docker)</strong></summary>

Requires an RTX 3090 / 4090 / 50-series GPU (`sm_86`, `sm_89`, or `sm_120a`) with a current driver, Python 3.10+, and **Visual Studio 2022 Build Tools** (*Desktop development with C++*). The CUDA 13.4 toolkit comes from NVIDIA's pip wheels pinned in `runtime-manifest.json` into a private `.toolchain\` folder; nothing is installed system-wide.

```bat
:: one time: private CUDA toolkit + CMake/Ninja + cuBLAS import libraries
powershell -ExecutionPolicy Bypass -File scripts\windows\setup-toolchain.ps1

:: build (auto-detects GPU arch via nvidia-smi, or pass e.g. 86 / 89 / 120a)
scripts\windows\build.bat

:: serve (download the checkpoint with scripts\download_model.py or huggingface-cli first)
build\apps\qwengine-serve.exe --model-dir C:\models\Qwen4-35B-A3B-NVFP4-Abliterated ^
  --dflash-dir C:\models\Qwen4-35B-A3B-NVFP4-Abliterated\dflash2 --ctx 262144 --port 8004
```

File I/O uses Win32 (`ReadFile` positional reads, `CreateFileMapping` for the PLE table, `VirtualAlloc` for host regions) behind `src/core/sysio.h`; Linux behaviour is unchanged.

</details>

<details>
<summary><strong>Direct CLI, Server, Loop & Benchmark Flags</strong></summary>

```bash
# CLI generation (add --loop <dir> --loop-depth 3 to enable looping; --no-thinking to disable thinking)
./build/apps/qwengine \
  --model-dir /path/to/qwen4-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --reasoning-effort low --max-new 512 --stats \
  --prompt "Explain how Gated DeltaNet differs from softmax attention."

# HTTP server: OpenAI (GET /health, GET /v1/models, POST /v1/chat/completions) and
# Anthropic Messages (POST /v1/messages, POST /v1/messages/count_tokens; usable as
# ANTHROPIC_BASE_URL for Claude Code and other Anthropic-protocol clients)
./build/apps/qwengine-serve \
  --model-dir /path/to/qwen4-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --host 127.0.0.1 --port 8004 --ctx 262144

# Benchmarks
./build/apps/qwengine-bench \
  --model-dir /path/to/qwen4-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --coding-chat -r 3 --spec auto
```

</details>

---

## Credits & License

- **Base Model:** [Qwen](https://huggingface.co/Qwen) (`Qwen/Qwen4-35B-A3B`)
- **NVFP4 Quantization:** [Integral Inference](https://huggingface.co/Integral-Inference) (`Integral-Inference/Qwen4-35B-A3B-NVFP4`)
- **Loop Bridge Format & Phase-A Adapter:** Jason Titus ([`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), MIT License)

Released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attributions.
