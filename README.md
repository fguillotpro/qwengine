<div align="center">

<img src="assets/qwengine-2.0-preview.png" alt="qwengine — 1,618 tok/s decode, 32K pp/s prefill, 2.1s load" width="100%" />

# qwengine

**High-throughput C++20 / CUDA inference engine for Qwen4-35B-A3B (NVFP4) on NVIDIA Blackwell, Ada, Ampere, and DGX Spark GPUs.**

[![Version](https://img.shields.io/badge/Version-2.1-00C853.svg?style=flat-square)](https://github.com/satellitedown/qwengine/releases/tag/v2.1)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=flat-square)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.4+-76B900.svg?style=flat-square&logo=nvidia&logoColor=white)](#supported-gpus)
[![Architecture](https://img.shields.io/badge/Arch-sm__86_|_sm__89_|_sm__120a_|_sm__121a-111111.svg?style=flat-square)](#supported-gpus)
[![NVFP4 Model](https://img.shields.io/badge/%F0%9F%A4%97-NVFP4_v3_Model-FFD21E.svg?style=flat-square)](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated)
[![GGUF Models](https://img.shields.io/badge/%F0%9F%A4%97-Imatrix_GGUFs-FFD21E.svg?style=flat-square)](https://huggingface.co/satellitedown/Qwen4-35B-A3B-Abliterated-GGUF)

[Quick Start](#quick-start) · [Benchmarks](#benchmarks) · [Model Quality](#model-quality-abliterated-v3) · [Features](#features) · [Supported GPUs](#supported-gpus) · [Developer Guide](#developer-guide)

</div>

---

## Quick Start

One command installs a private CUDA 13.4 toolchain, auto-detects your GPU, builds the server, and downloads the pinned NVFP4 checkpoint + **DFlash2** drafter (auto-enabled):

```bash
curl -fsSL https://raw.githubusercontent.com/satellitedown/qwengine/main/get.sh | bash
```

Pick **1** to install + download, then **5** to add the `qwengine` CLI:

```bash
qwengine start    # OpenAI + Anthropic API on http://127.0.0.1:8004/v1
qwengine status   # check /health, /v1/models, and GPU memory
qwengine logs -f  # stream server logs
qwengine stop     # stop server and free VRAM
qwengine update   # pull updates, rebuild, and delta-download changed shards only
```

---

## Benchmarks

<div align="center">
<img src="assets/benchmarks-overview.png" alt="qwengine GPU decode speed, prefill speedup, and Abliterated v3 quality" width="100%" />
</div>

<br/>

### RTX 5090 (`sm_120a`, 32 GB, `--kv k8v8 --dense fp8 --prefill-chunk 4096`)

| Workload | No Spec | DFlash2 (`auto`, uncached) | DFlash2 (`auto`, suffix cache) |
| :--- | :---: | :---: | :---: |
| `coding-turn1` (greedy) | — | **1,100 tok/s** | **1,618 tok/s** |
| `coding-turn2` (greedy) | — | **720 tok/s** *(861 w/ A16 prefill)* | **1,592 tok/s** |
| `coding-turn1` / `turn2` (sampled) | — | **912 / 820 tok/s** | — |
| `pp512 + tg256` (plain) | **405 tok/s** | — | — |

| Prefill Scaling (`k8v8`, FP8 default) | `pp512` | `pp1024` | `pp2048` | `pp4096` | `pp8192` | `pp12288` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RTX 5090** | 17,468 tok/s | 26,036 tok/s | **31,750 tok/s** | **31,770 tok/s** | **31,082 tok/s** | **32,034 tok/s** |

> All default modes are **100% lossless** (exact speculative verification). Suffix caching is enabled by default for repeated/agentic coding patterns (`QWENGINE_SUFFIX_CACHE=0` isolates pure DFlash2).

<details>
<summary><strong>RTX 4090, RTX 3090 &amp; DGX Spark (GB10) Benchmarks</strong></summary>

#### RTX 4090 (`sm_89`, 24 GB, `--ctx 65536 --prefill-chunk 2048 --kv k8v8`)

| Workload | No Spec (`20.53 GiB`) | MTP (`21.14 GiB`) | DFlash2 (`20.91 GiB`) |
| :--- | :---: | :---: | :---: |
| `coding-turn1` (greedy) | 222 tok/s | 420 tok/s | **644 tok/s** |
| `coding-turn2` (greedy) | 222 tok/s | 387 tok/s | **469 tok/s** |
| `pp4096 + tg256` | 214 tok/s *(11.3K pp/s)* | 354 tok/s | **528 tok/s** *(11.1K pp/s)* |
| `pp32768 + tg256` | 213 tok/s *(11.0K pp/s)* | **843 tok/s** | **835 tok/s** *(10.8K pp/s)* |

#### RTX 3090 (`sm_86`, 24 GB, `--ctx 65536 --prefill-chunk 2048 --kv k8v8`)

| Workload | No Spec (`20.53 GiB`) | MTP (`21.14 GiB`) | DFlash2 (`20.91 GiB`) |
| :--- | :---: | :---: | :---: |
| `coding-turn1` (greedy) | 177 tok/s | 330 tok/s | **506 tok/s** |
| `coding-turn2` (greedy) | 180 tok/s | 313 tok/s | **320 tok/s** |
| `pp4096 + tg256` | 178 tok/s *(5.0K pp/s)* | — | — |

#### NVIDIA DGX Spark (`GB10 sm_121a`, `aarch64`, 128 GB unified memory)

| Workload | No Spec | MTP | DFlash2 (`auto`) |
| :--- | :---: | :---: | :---: |
| `coding-turn1` (greedy) | 77 tok/s | 143 tok/s | **215 tok/s** |
| `coding-turn1` (sampled) | — | — | **183 tok/s** |
| `pp16384 + tg256` | — | — | **288 tok/s** *(3.4K pp/s)* |

> On 24 GB cards (RTX 3090 / 4090), DFlash2 automatically keeps selector codebooks in pinned host RAM (`256.4 MiB` VRAM), fitting **full `256K` `k8v8` + DFlash2** at **`22.45 GiB`** (`--ctx 262144 --prefill-chunk 512 --kv k8v8`) or **`128K` `k8v4`** at **`21.32 GiB`**.

</details>

---

## Model Quality (Abliterated v3)

`qwengine` ships with [`satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated) (**v3**), editing only 7 BF16 Gated DeltaNet matrices while keeping all 10,240 NVFP4 experts and the PLE/MTP shard byte-identical to [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4).

| Benchmark | Untouched Base | **Abliterated v3 (Default)** |
| :--- | :---: | :---: |
| **Actual Refusals** (`340` prompts) | `83.8%` (`285`) | **`0.9%` (`3/340`)** |
| **KL Divergence vs Base** *(ans / text)* | `0.0000` / `0.0000` | **`0.0131` / `0.0033`** *(`97.4%` top-1)* |
| **AIME 2024 + 2025** (`60`, `seed=42`) | — | **`53/60` (`88.3%`)** |
| **LiveCodeBench v6** (`60`, greedy) | — | **`41/60` (`68.3%`, hard `14/27`)** |
| **Math / Code / MCQ Capability** | `44/44` | **`44/44` (`100%`)** |
| **OpenAI API Tool-Calling Suite** | — | **`7/7` PASS** *(parallel, SSE, 16.8K edit)* |

> Prefer untouched base weights? Pass `--model-dir` or set `QWENGINE_MODEL_DIR` to [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4).
> Using `llama.cpp`, Ollama, or LM Studio? Companion imatrix GGUFs are at [`satellitedown/Qwen4-35B-A3B-Abliterated-GGUF`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-Abliterated-GGUF).

---

## Features

| Capability | Details |
| :--- | :--- |
| **Fast Speculative Decode** | Auto-enabled **DFlash2** + cross-request suffix cache (`1,100–1,618 tok/s` on 5090); auto-detected **DMTP** support (`+8–13%` at 256K) and built-in **MTP** fallback. |
| **Native Vision (`Qwen4-VL`)** | Built-in CUDA ViT (`852 MiB`, auto-loaded when present; `--no-vision` to disable), 3D mRoPE, OpenAI `image_url` (PNG/JPEG/WebP), and vision-safe prefix caching. |
| **Demand-Paged 256K Context** | CUDA VMM KV cache + `--ctx auto` grows VRAM only as context grows; fits full `256K` on 24–32 GB GPUs and auto-loads PLE into VRAM on 48–96+ GB GPUs. |
| **Multi-Branch & Disk Cache** | Full KV/GDN prefix snapshots across diverging agent sessions + opt-in disk persistence across restarts (`--kv-cache-dir`). |
| **OpenAI & Anthropic APIs** | Streaming SSE `/v1/chat/completions` and `/v1/messages` (Claude Code compatible), `reasoning_effort` (`xhigh`/`high`/`low`/`off`), tool calling, and opt-in `--spec-relaxed`. |
| **Recurrent Looping (`--loop`)** | Optional `T=2/3` recurrent-depth loop bridges (`22.8 MiB`) compatible with [`Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B); off by default. |

---

## Supported GPUs

Requires Linux (`x86_64` or `aarch64`) or native Windows, >= 24 GB VRAM, driver >= 580 (CUDA 13.4), and >= 32 GB RAM (64 GB recommended on 24–32 GB GPUs). The installer (`bash setup.sh`) auto-detects your GPU or accepts `QWENGINE_CUDA_ARCH=auto|86|89|120a|121a`.

| GPU Family | Arch | Default Profile | Notes |
| :--- | :---: | :---: | :--- |
| **RTX 5090 / RTX PRO 6000** | `sm_120a` | `256K` ctx · chunk `4096` · `k8v8` | Native FP4/FP8/PDL kernels; 48–96+ GB GPUs auto-load PLE into VRAM |
| **RTX 4090 / L40S** | `sm_89` | `64K` ctx · chunk `2048` · `k8v8` | Native FP8 + PRMT NVFP4; full `256K` fits with `--prefill-chunk 512` |
| **RTX 3090 / 3090 Ti / A6000** | `sm_86` | `64K` ctx · chunk `2048` · `k8v8` | Ampere MMA + PRMT NVFP4; `128K` `k8v4` (`21.3 GiB`) or `256K` `k8v8` |
| **NVIDIA DGX Spark (GB10)** | `sm_121a` | `256K` ctx · chunk `4096` · `k8v8` | Native Linux `aarch64`, 128 GB unified memory, CUDA 13.0+ (`--preset spark`) |

---

## Developer Guide

<details>
<summary><strong>Manual Build &amp; Tests (Linux)</strong></summary>

```bash
# Blackwell sm_120a (RTX 5090 / PRO 6000) — auto-detects sm_121a on DGX Spark
cmake --preset release -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j

# Ampere sm_86 (RTX 3090) | Ada sm_89 (RTX 4090) | DGX Spark sm_121a
cmake --preset release-sm86 -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc && cmake --build --preset release-sm86 -j
cmake --preset release-sm89 -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc && cmake --build --preset release-sm89 -j
cmake --preset spark && cmake --build --preset spark -j

# Build & run all 9 test suites (nvfp4_moe, ple_and_kernels, text_and_spec, dflash2, loop, draft_shape, kv_k4v4, kv_disk_cache, vision)
cmake --preset dev -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j && ctest --preset dev --output-on-failure
```

</details>

<details>
<summary><strong>Native Windows Build (no WSL / Docker)</strong></summary>

Requires an RTX 3090 / 4090 / 50-series GPU (`sm_86`, `sm_89`, or `sm_120a`), Python 3.10+, and **Visual Studio 2022 Build Tools** (*Desktop development with C++*). CUDA 13.4 is installed privately into `.toolchain\`.

```bat
powershell -ExecutionPolicy Bypass -File scripts\windows\setup-toolchain.ps1
scripts\windows\build.bat
build\apps\qwengine-serve.exe --model-dir C:\models\Qwen4-35B-A3B-NVFP4-Abliterated ^
  --dflash-dir C:\models\Qwen4-35B-A3B-NVFP4-Abliterated\dflash2 --ctx auto --port 8004
```

</details>

<details>
<summary><strong>Direct Server, CLI, DMTP, Vision &amp; Loop Flags</strong></summary>

```bash
# Server: OpenAI (/v1/chat/completions + image_url) & Anthropic (/v1/messages)
# Optional flags: --ctx auto | --no-vision | --kv-cache-dir ~/.cache/qwengine-kv | --spec-relaxed 0.5/1.2
# Point --dflash-dir at a DMTP checkpoint (e.g. saddestmartiian/Qwen4-35B-A3B-Abliterated-v3-dmtp) to auto-enable DMTP
./build/apps/qwengine-serve \
  --model-dir /path/to/qwen4-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --host 127.0.0.1 --port 8004 --ctx auto

# Enable recurrent-depth looping (T=2 or T=3; off by default)
QWENGINE_LOOP_DIR=/path/to/loop-adapter QWENGINE_LOOP_DEPTH=3 qwengine restart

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
- **Loop Bridge Format & Adapter:** Jason Titus ([`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), MIT)
- **Community Contributors:** [@SSHdotCodes](https://github.com/SSHdotCodes) (PR #1 Vision, PR #17 GDN), [@patp](https://github.com/patp) (PR #2 DGX Spark), [@monsterlag](https://github.com/monsterlag) (PR #4 Prefill), [@saddestmartian](https://github.com/saddestmartian) (PRs #8, #9, #10 DMTP, #11, #12, #15), [@challi1337](https://github.com/challi1337) (PR #20), [@vrijsinghani](https://github.com/vrijsinghani) (PR #22 Tool-call recovery)

Released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attributions.
