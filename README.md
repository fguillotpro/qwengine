<div align="center">

# qwengine

**High-throughput C++20 / CUDA inference engine for Qwen4-35B-A3B (NVFP4) on NVIDIA Blackwell.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=flat-square)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.4+-76B900.svg?style=flat-square&logo=nvidia&logoColor=white)](#requirements)
[![Architecture](https://img.shields.io/badge/Arch-Blackwell_sm__120a-111111.svg?style=flat-square)](#requirements)
[![NVFP4 Model](https://img.shields.io/badge/%F0%9F%A4%97-NVFP4_v3_Model-FFD21E.svg?style=flat-square)](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated)
[![GGUF Models](https://img.shields.io/badge/%F0%9F%A4%97-Imatrix_GGUFs-FFD21E.svg?style=flat-square)](https://huggingface.co/satellitedown/Qwen4-35B-A3B-Abliterated-GGUF)

[Quick Start](#quick-start) · [Features](#features) · [Benchmarks](#benchmarks) · [Recurrent Looping (`--loop`)](#recurrent-depth-looping---loop) · [Model Quality](#default-checkpoint-v3) · [Developer Guide](#developer-guide)

<br/>

| Peak Decode (RTX 5090) | 256K Context VRAM | Cold Load Time | Actual Refusals (v3) |
| :---: | :---: | :---: | :---: |
| **1,449 tok/s** | **23.85 GiB** | **~4.1 s** | **0.9%** (`3/340`) |

</div>

---

## Quick Start

Install `qwengine` with a self-contained private CUDA 13.4 toolchain and the pinned NVFP4 checkpoint (`46.1 GB`):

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

- **GPU:** NVIDIA Blackwell (`sm_120a`, >= 32 GB VRAM — e.g. RTX 5090 or RTX PRO 6000), driver >= 580
- **RAM:** >= 32 GB (64 GB recommended on 32 GB GPUs; 48–96+ GB GPUs automatically hold the 19.1 GiB PLE table in VRAM)
- **OS:** Linux `x86_64`

---

## Features

| Capability | Details |
| :--- | :--- |
| **Zero-Conversion Loading** | Reads Hugging Face NVFP4 safetensors directly in ~4 s with all 10,240 MoE experts resident in VRAM. |
| **Native DFlash2 Speculation** | 5-layer block-diffusion drafter (`--dflash-dir`) reaching **1,145–1,449 tok/s**; built-in MTP fallback when omitted. |
| **256K Context in 32 GB** | `23.85 GiB` VRAM at 256K ctx with DFlash2; auto VRAM-resident PLE on 48–96+ GB GPUs, parallel `mmap` + pre-warming on 32 GB. |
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
# Release build
cmake --preset release -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j

# Unit & GPU kernel tests
cmake --preset dev -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j && ctest --preset dev --output-on-failure
```

</details>

<details>
<summary><strong>Native Windows Build (no WSL / Docker)</strong></summary>

Requires an RTX 50-series / Blackwell GPU with a current driver, Python 3.10+ and **Visual Studio 2022 Build Tools** (*Desktop development with C++*). The CUDA 13.4 toolkit comes from NVIDIA's pip wheels pinned in `runtime-manifest.json` into a private `.toolchain\` folder; nothing is installed system-wide.

```bat
:: one time: private CUDA toolkit + CMake/Ninja + cuBLAS import libraries
powershell -ExecutionPolicy Bypass -File scripts\windows\setup-toolchain.ps1

:: build (repeat after every git pull)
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
