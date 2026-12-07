<p align="center">
  <img src="graphics/moecher_header_banner.jpg" alt="MinnieTheMoEcher — Bare-Metal Agentic AI Runtime" width="100%" style="border-radius: 12px;">
</p>

# MinnieTheMoECher
### The Bare-Metal, Self-Contained Agentic AI Runtime for NVIDIA GPUs & Apple Silicon

<p align="center">
  <a href="LICENSE.txt"><img src="https://img.shields.io/badge/license-AGPL--3.0-blue.svg" alt="License"></a>
  <img src="https://img.shields.io/github/stars/tinobruno/MinnieTheMoEcher?style=flat&color=gold" alt="Stars">
  <img src="https://img.shields.io/github/issues/tinobruno/MinnieTheMoEcher" alt="Issues">
  <img src="https://img.shields.io/github/last-commit/tinobruno/MinnieTheMoEcher" alt="Last commit">
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey" alt="Platforms">
  <img src="https://img.shields.io/badge/backend-CUDA%20%7C%20Metal-orange" alt="Backend">
</p>

Most local AI tools stop at token generation. **MinnieTheMoEcher (`moecher`) is a complete, self-contained AI operating runtime** engineered from the ground up in bare-metal C++, CUDA, and Apple Metal. 

Compile once, launch a single zero-dependency binary, and unlock the entire spectrum of modern AI directly on your own silicon—with zero cloud lock-in, zero Python environment fragility, and zero runtime bloat.

**This is not another llama.cpp fork.** Local AI tooling today splits into two camps that never talk to each other: **inference engines** (llama.cpp, Ollama, vLLM) and **agent harnesses** (OpenClaw-class frameworks, coding agents). `moecher` is both — a bare-metal engine *and* a full agentic harness in one binary. In fact, the runtime you are talking to while reading this README, and the interactive 3D workbench rendered beside it, are the same `moecher` process doing both jobs at once.

- **One Binary, Two Categories**: replaces your inference server *and* your agent harness — no Python stack, no plugin ecosystems, no glue processes.
- **Self-Aware Runtime**: the engine, the agent loop, the Web UI, and the interactive **3D/HTML workbench** (yes, there is a playable built-in game) are all one compiled executable.

- **Autonomous Coding & Live Workbench**: Full-repository reasoning, multi-file refactoring, and an integrated HTML/JS/CSS **Canvas Workbench** for instant interactive execution.
- **Security-First Local Agency**: Native file-system engineering, sandboxed shell execution, live web research, and **Model Context Protocol (MCP)** tool orchestration—strictly disabled by default and explicitly capability-gated at startup.
- **Omnimodal Creative Studio**: A unified local pipeline for long-form **content authoring**, **image generation & editing**, **neural audio & voice synthesis**, **video production**, and **interactive 3D model creation**.
- **From White Paper to Silicon**: `moecher` follows a relentless engineering roadmap aimed at building the most complete local AI runtime in existence. It serves as the primary testbed where original research architectures described in our white papers are continuously brought to life—including **[Zero Decode Bypass (ZDB)](Articles/ARTICLE_FOLLOWUP_ZERO_DECODE_BYPASS.md)** *(System 1 non-autoregressive inference)*, **AI Metacognition & Hybrid System 1/2 Arbitration**, **FrankensTin Vision Delegation**, and **Asynchronous Double-Buffered MoE DMA**.

---

## 🎯 Not Just Another Inference Engine

`moecher` is not a thin wrapper around llama.cpp — it is a **full agentic runtime** with a native HTML5 workbench, MCP tool-call execution, multi-agent orchestration, and a live 3D visualizer. The engine ships as a single executable (`moecher.exe` / `moecher`), but the runtime surface goes far beyond token generation:

| Capability | What it means |
|---|---|
| **🌐 HTML5 Workbench** | A browser-rendered UI with live CUDA/Metal metrics, 3D scene preview, and real-time telemetry |
| **🤖 MCP Server** | Exposes tool-calling to any MCP-compatible client (Cursor, VS Code, custom agents) out of the box |
| **🎮 Agentic Harness** | Multi-agent orchestration with system-1/2 arbitration, vision delegation, and asynchronous MoE DMA — agents that *think*, not just respond |
| **📊 Benchmark Matrix** | Live performance numbers across NVIDIA, Apple Silicon, AMD, and Intel — expandable community benchmark requests welcome |
| **🔬 Research Testbed** | Implements original architectures (Zero Decode Bypass, FrankensTin Vision Delegation) described in published white papers |

This makes `moecher` a competitor to inference engines **and** agent harnesses simultaneously. If you're evaluating both categories, this is one repo that covers both.

---

## 📖 Table of Contents

- [Quick Start](#quick-start-in-3-steps-windows-linux--macos)
- [Architecture & Engine Overview](#architecture--engine-overview)
- [Supported Models & Profiles](#supported-models--profiles)
- [Performance & Benchmarks](#performance--benchmarks)
- [Setup Guide](#setup-guide)
- [Running the Server](#running-the-server)
- [User Interfaces — Web UI, CLI, OpenAI API & ZDB](#user-interfaces)
- [Changelog](#changelog)

---

## Quick Start in 3 Steps (Windows, Linux & macOS)

<!-- TODO: add a 30-60s demo GIF of the Web UI / HTML workbench (graphics/moecher_webui_demo.gif) and embed it right above this section — demos are the single biggest README conversion lever -->

`moecher` compiles into a single self-contained executable (`moecher.exe` / `moecher`) with the full Web UI embedded directly inside the binary. On first launch, if no local models are present in `./models/`, `moecher` opens an **Interactive First-Run Model Downloader** to fetch pre-quantized weights directly from Hugging Face.

### 🪟 Windows (NVIDIA CUDA)
Run in **PowerShell**:
```powershell
git clone https://github.com/tinobruno/MinnieTheMoEcher.git
cd MinnieTheMoEcher
.\install.ps1
```
Launch the runtime (select or download a model interactively, then open `http://localhost:8001`):
```powershell
.\moecher.exe
```

### 🐧 Linux (NVIDIA CUDA)
Run in your terminal:
```bash
git clone https://github.com/tinobruno/MinnieTheMoEcher.git
cd MinnieTheMoEcher
chmod +x install.sh && ./install.sh
```
Launch the runtime and open `http://localhost:8001`:
```bash
./moecher
```

### 🍏 macOS (Apple Silicon Metal)
On macOS 15.0+ (Apple M-series Unified Memory), `install.sh` automatically detects `Darwin` and builds the native Apple Metal + Hardware MPP backend:
```bash
git clone https://github.com/tinobruno/MinnieTheMoEcher.git
cd MinnieTheMoEcher
chmod +x install.sh && ./install.sh
```
Launch the runtime and open `http://localhost:8001`:
```bash
./moecher
```

> [!TIP]
> **Enabling Local Agentic Capabilities**: By default, `moecher` starts in a read-safe conversational and creative mode. To grant the runtime local agentic permissions (workspace file read/write/edit, headless web browsing, or host shell execution), pass the explicit capability flags at startup:
> `moecher --agentic-mode --tools --allow-file-write --allow-host-exec --headless-browsing`

---

### 🌟 Community & Support

<p align="center">
  <a href="https://star-history.com/#tinobruno/MinnieTheMoEcher&Date">
    <img src="https://api.star-history.com/svg?repos=tinobruno/MinnieTheMoEcher&type=date&legend=top-left" alt="Star History Chart" width="80%">
  </a>
</p>

**If `moecher` saved you time — or you just enjoyed the benchmarks — consider starring the repo.** Stars are how other developers discover projects like this, and every single star directly feeds [GitHub Trending](https://github.com/trending), which is where new contributors and benchmark requests find us. ⭐

- 🐛 **Bug reports & hardware benchmark requests are always welcome** — open an [issue](https://github.com/tinobruno/MinnieTheMoEcher/issues) with your GPU/CPU model and `moecher` logs; we happily expand the hardware support matrix together.
- 💡 **Feature ideas & research proposals** (ZDB variants, new quantization schemes, vision delegates) — open an issue and describe the problem you're trying to solve locally.
- 🤝 **Contributions**: the codebase is deliberately split into decoupled translation units and `.inl` model passes so multiple developers can work in parallel — see [RULES.md](RULES.md) and [DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md).

---

### 📦 Creating the Standalone Windows GUI Installer (`Moecher-Setup.exe`)

To package `moecher.exe`, its embedded Web UI, desktop/Start-Menu launchers, and the interactive Hugging Face model selector into a redistributable Windows setup wizard (`dist\Moecher-Setup.exe`):

1. Ensure `moecher.exe` is compiled (`.\install.ps1` or `.\build_fast.bat`) and [Inno Setup 6](https://jrsoftware.org/isdl.php) (`ISCC.exe`) is installed.
2. Run the installer builder script from **PowerShell**:
   ```powershell
   .\installer\build_installer.ps1
   ```
3. Alternatively, to build a self-extracting 7-Zip standalone installer without Inno Setup:
   ```powershell
   .\installer\build_7z_installer.ps1
   ```
The resulting `dist\Moecher-Setup.exe` (~15–40 MB) includes a custom **Hardware & Memory Configuration** wizard page (VRAM & DRAM L2 cache limits) and 1-click component checkboxes to download *Qwen 3.8 27B Vision*, *NVIDIA Nemotron 3.5 Lightning/Bolt*, or *DeepSeek V4/V4.1 Flash* during installation.

---

## Architecture & Engine Overview

Bare-metal C++/CUDA and Apple Metal inference engine for **NVIDIA Nemotron 3.5 Bolt & Lightning**, **Qwen 3.8 27B**, and **DeepSeek V4-Flash** (284B total / 13B active) featuring ultra-fast **Multi-Token Prediction (MTP) Speculative Decoding** reaching **~98 tok/s** on NVIDIA GPUs, **143.3 - 172.0 tok/s prefill** on Apple Silicon (M6), and **asynchronous double-buffered MoE DMA** achieving **13.5 tok/s decode** on sub-$500 consumer GPUs.

**Key features**:
- **NVIDIA Nemotron 3.5 Bolt & Lightning Support**: Native bare-metal execution of hybrid Mamba-2 SSM + GQA Attention + LatentMoE (496 routed experts/layer, top-9 routing) running 100% in-memory across VRAM L1 + Pinned Host DRAM L2 on consumer hardware (RTX 5060 Ti 16GB). Outperforms `llama.cpp`'s MoE cache by **3.86x** (13.51 tok/s vs 3.50 tok/s) with 0% CPU core burn.
- **Native Apple Silicon Metal Backend & Hardware MPP Tiled Prefill Engine**: High-performance bare-metal Apple Metal implementation utilizing Apple's native `<metal_tensor>` and `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` (`mpp::tensor_ops::matmul2d`). Features on-the-fly threadgroup SRAM tile dequantization (`threadgroup bfloat s_w[64][32]`), eliminating 48 GB of intermediate DRAM dequantization traffic and delivering **143.3 to 172.0 tok/s prefill** (2.67x faster than Apple MLX) and **11.27 to 11.38 tok/s decode** with 95.1% memory bus saturation (146.0 GB/s) on Apple M6. See [README.METAL.md](docs/README.METAL.md) and [WHITEPAPER.md](whitepaper/WHITEPAPER.md).
- **Ultra-Fast MTP Speculative Decoding Engine (~98 tok/s)**: Native target-model Multi-Token Prediction (MTP) self-drafting with a compact 40,000-token draft vocabulary and BF16 projection head, yielding 62–74% token acceptance with only ~1.18 ms draft latency on RTX PRO 6000 Blackwell.
- **Batched Shared-Memory DeltaNet Recurrence**: Fused `deltanet_ssm_batch_kernel` keeping head recurrence in 32 KB on-chip shared memory across verification steps, completely eliminating intermediate VRAM roundtrips and 360 redundant D2D memory copies.
- **Prompt-Lookup Speculative Decoding (PLD)**: Zero-overhead candidate proposal via n-gram prompt matching for recurring code, templates, and patterns.
- **Native 2-bit Vector Quantization (IQ2_XXS + Q2_K)**: All 11,008 MoE experts fit 100% in VRAM on a 96 GB GPU ($72.56\text{ GiB}$) with zero SSD reads during generation for DeepSeek V4-Flash.
- **Full-Context Compressed Attention Cache (CSA & HCA)**: Dual-tier compressed KV memory spanning the entire 32K context window without token truncation or reasoning amnesia.
- **Fast BF16/FP16 Dense Prefill & MLA Attention**: High-throughput prompt processing and grouped low-rank MLA projection.
- **O_DIRECT SSD Offloading + Pinned DRAM L2 Cache**: Seamless fallback to stream experts from NVMe / DRAM on consumer GPUs (e.g. RTX 3090 24GB).
- **Cross-Architecture Multi-Model Support**: Safe runtime architectural gating seamlessly running Mamba-2 SSM + LatentMoE (Nemotron), DeltaNet Transformer (Qwen 3.8), and Sparse MoE + MLA (DeepSeek V4 Flash) on the same unified bare-metal engine.
- **FrankensTin Vision & Sub-Model Visual Delegation**: High-speed, lightweight vision delegation architecture running native Qwen2.5-VL ViT (32 blocks, 4 full-attention + 28 window-attention blocks) and INT4 delegate decoder in **~3.3 GB VRAM**. Plug-and-play compatible with **any** quantized DeepSeek V4-Flash or Nemotron model, providing 100% accurate OCR and multimodal visual perception with zero fine-tuning of base weights.
- **Zero Decode Bypass (ZDB) System 1 Non-Autoregressive Engine**: Sub-100ms structured decision making, routing, and classification bypassing 100% of memory-bandwidth-bound decode loops (`completion_tokens = 0`). Delivers **6.5x to 20.3x speedups** over standard autoregressive decoding. See [BENCHMARK_ZERO_DECODE_BYPASS.md](benchmarks/BENCHMARK_ZERO_DECODE_BYPASS.md) and [ARTICLE_FOLLOWUP_ZERO_DECODE_BYPASS.md](Articles/ARTICLE_FOLLOWUP_ZERO_DECODE_BYPASS.md).
- **Static-Linked Modular Architecture & Zero-Dependency Philosophy (Rule #1)**: The end user simply runs a single executable (`moecher.exe` / `moecher`) and selects or downloads a model—no manual installations, no runtime dependencies, and no system bloatware. Any optional auxiliary tools or bridges are automatically provisioned and sandboxed inside the local workspace by `moecher` itself. Clean, decoupled translation units and `.inl` model passes allow multiple developers and AI agents to work in parallel without git merge conflicts, dynamic loading penalties, or IPC overhead. See [RULES.md](RULES.md) and [DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md).
- **Modern Web UI & Interactive Chat Client**: Full-featured Gemini-styled web interface with live HTML sandbox workbench, real-time reasoning traces, stop generation, ZDB quick toggle, and live TTFT/throughput telemetry.

---

## Prerequisites

- macOS 15.0+ on Apple Silicon (Apple M-series / Apple M6, 16 GB+ Unified Memory, Apple Clang / Command Line Tools, CMake 3.22+)
- Linux (Ubuntu 22.04 / 24.04) or Windows 10/11 x64
- NVIDIA GPU with CUDA Compute 8.0+ (RTX 3090, 4090, RTX 5060 Ti, RTX 6000 Ada, RTX PRO 6000 Blackwell)
- CUDA Toolkit 12.0+ (CUDA 13.x fully supported)
- CMake 3.22+ and MSVC 2019/2022 (Windows) or GCC/Clang (Linux)
- Python 3.10+ (for tools, tokenizers, client, and quantization)

---

## Supported Models & Profiles

`MinnieTheMoEcher` supports dense linear-attention, state-space models (SSM), and massive mixture-of-experts architectures:

| Model Architecture | Quantization / Weight Format | VRAM Footprint | Host RAM (L2) | Target Throughput | Primary Features |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA Nemotron 3.5 Bolt (74B)** | LatentMoE (24GB / 16GB profile) | **6.40 GB** | **13.50 GB (Pinned)** | **13.51 tok/s decode (21.54 tok/s prefill)** | Hybrid Mamba-2 SSM + GQA Attention, 496 routed experts/layer (top-9), async double-buffered DMA prefetch, 0% CPU load |
| **NVIDIA Nemotron 3.5 Lightning (14.8B)** | NVFP4 / Scalar FP8 + Squared ReLU | **~9.50 GB** | **~4.00 GB** | **~38.0 tok/s decode** | Hybrid Mamba-2 SSM + GQA Attention, top-6 routed MoE (23 layers), cuBLASLt batched prefill, FrankensTin Vision |
| **Qwen 3.8 27B (Apple Silicon)** | Native Packed INT3/INT4 (`attention_dense_layers.bin`) | **13.00 GB** | **Unified Memory** | **11.38 tok/s (143 - 172 tok/s prefill)** | Native Metal, Hardware MPP Tiled SRAM Dequantization, Zero-Copy UMA, DeltaNet Linear Attention |
| **Qwen 3.8 27B (NVIDIA)** | Native Packed INT4 (`attention_dense_layers_q4.bin`) | **~17.8 GiB** | N/A | **~98 tok/s decode** | DeltaNet Linear Attention, Fused Shared-Memory SSM Recurrence, MTP 40k Draft Vocab, PLD |
| **FrankensTin Vision V4** | Mixed NVFP4 (Hot) + IQ2_XXS (Cold) + Vision Delegate | **~85.2 GiB** | N/A | **~54 tok/s decode** | Multimodal sight via [`TinoBruno/frankenstin-vision-delegate`](https://huggingface.co/TinoBruno/frankenstin-vision-delegate) (~3.3 GB), 100% VRAM resident 11,008 MoE experts, Q4 MLA |
| **DeepSeek V4-Flash (Resident)** | Calibrated `IQ2_XXS` + `Q2_K` (`moe_experts_iq2.bin`) | **~72.6 GiB** | N/A | **~54 tok/s decode** | 100% resident 11,008 MoE experts, Full-Context CSA/HCA Cache, MLA |
| **DeepSeek V4-Flash (Consumer)** | Calibrated `IQ2_XXS` + `Q2_K` | **~20.0 GiB** | **24.0 GB (Pinned)** | **~18 - 25 tok/s** | O_DIRECT NVMe streaming + Pinned DRAM L2 Cache for 24GB GPUs (RTX 3090/4090) |
| **DeepSeek V4-Flash (FP4 Streaming)** | Base FP4 (`moe_experts.bin`) | **~80.0 GiB** | **67.0 GB** | Dynamic Streaming | Dynamic NVMe streaming + O_DIRECT asynchronous block prefetching |

---

## Cross-Platform Architecture & OS Support Matrix

`MinnieTheMoEcher` is engineered with a static-linked modular architecture where model compute logic (`src/models/*.inl`) is decoupled from the underlying hardware execution backend:

```mermaid
flowchart TD
    API["🌐 Web UI & OpenAI-Compatible API (/v1/chat/completions)"]
    --> Router["⚡ Runtime Dispatcher & Zero Decode Bypass (ZDB)"]
    --> Arch["🧠 Static-Linked Modular Architecture (src/models/*.inl)"]

    subgraph Models ["Supported Model Family"]
        direction TB
        M_Bolt["• Nemotron 3.5 Bolt: Mamba-2 SSM + GQA + LatentMoE (496 routed experts)"]
        --> M_Light["• Nemotron 3.5 Lightning: Mamba-2 SSM + GQA + Top-6 MoE (23 layers)"]
        --> M_Qwen["• Qwen 3.8 27B: DeltaNet Linear Attention + Native MTP 40k Draft Head"]
        --> M_DS["• DeepSeek V4-Flash: Multi-Head Latent Attention + 11,008 MoE Experts"]
        --> M_Vis["• FrankensTin Vision: Qwen2.5-VL ViT Delegate (~3.3GB) + 70B+ Base LLM"]
    end

    Arch --> Models
    Models --> Mem["💾 Hierarchical Memory & Execution Engine (L1 VRAM / L2 Host DRAM / L3 NVMe)"]

    subgraph Backends ["Hardware Execution Backends & OS Constraints"]
        direction TB
        Linux["🐧 Linux (Ubuntu / RHEL)<br>CUDA 12/13 • Unlimited Pinned RAM (mlock) • Native O_DIRECT NVMe"]
        --> Win["🪟 Windows 10/11 x64<br>CUDA 12/13 • VirtualAlloc Pinned L2 • Async Double-Buffered DMA (Avoids WDDM Paging)"]
        --> Mac["🍏 Apple Silicon (macOS 15+)<br>Apple Metal 3.1+ • Hardware MPP Tiled Engine • Zero-Copy UMA Shared Memory"]
    end

    Mem --> Backends
```

### OS Comparison: Features, Memory Architecture & Hardware Constraints

| Dimension | Linux (Ubuntu / RHEL) | Windows 10/11 x64 | Apple Silicon (macOS 15+) |
| :--- | :--- | :--- | :--- |
| **Primary Backend** | **CUDA 12.x / 13.x** (NVCC, cuBLASLt, PTX) | **CUDA 12.x / 13.x** (MSVC 2019/2022/2026, NVCC) | **Apple Metal 3.1+** (`<metal_tensor>`, MetalPerformancePrimitives) |
| **Target Hardware** | NVIDIA Ampere, Ada Lovelace, Blackwell (`sm_80`..`sm_120`) | NVIDIA Ampere, Ada Lovelace, Blackwell (`sm_80`..`sm_120`) | Apple M-Series (M1 through M6, Pro/Max/Ultra) |
| **L1 GPU Tier** | Dedicated GPU VRAM | Dedicated GPU VRAM | Unified Memory Pool (shared CPU/GPU) |
| **L2 Host DRAM Tier** | Non-pageable pinned memory via `mlock()` / `cudaHostAlloc()` | Non-pageable pinned DRAM via `VirtualAlloc(MEM_COMMIT)` + `cudaHostRegister()` | Native Zero-Copy UMA (`MTLResourceStorageModeShared`) — No PCIe bus |
| **Max Pinnable Host RAM** | **Unlimited (~90-95% of Physical RAM)**. No arbitrary driver caps. | **WDDM 3.x Driver Limitation**: Windows Display Driver Model typically restricts non-pageable memory available to GPU processes to **~50% of system RAM**. | **OS Process Budget**: macOS allows up to **~75-80% of Unified Memory** per single process before paging to APFS swap. |
| **OS Driver Gotchas** | None. Standard Linux kernel virtual memory subsystem. | **WDDM Shared Memory Paging Thrash**: When VRAM or GPU allocations exceed physical capacity, WDDM silently virtualizes allocations over PCIe, dropping GPU compute to < 1 tok/s at 20W. *Minnie circumvents this via strict L1 budgeting and asynchronous double-buffered DMA streams.* | None. Unified memory eliminates PCIe bandwidth bottlenecks entirely, though peak bandwidth is limited by chip tier (150 GB/s base up to 800+ GB/s Ultra). |
| **L3 NVMe Storage Tier** | **`O_DIRECT` direct-to-memory block access**, bypassing Linux page cache. | Win32 **`FILE_FLAG_NO_BUFFERING`** + Overlapped I/O for direct disk reads. | Direct APFS block read via **`fcntl(F_NOCACHE)`**; unified memory allows direct DMA mapping. |
| **SSM / Mamba-2 Support** | Native Warp-Shuffled Recurrence & Conv1D CUDA Kernels | Native Warp-Shuffled Recurrence & Conv1D CUDA Kernels | Metal Compute SIMD-shuffled threadgroup kernels |
| **MTP Speculative Decoding** | Full Support (~98 tok/s with batched DeltaNet) | Full Support (~98 tok/s with batched DeltaNet) | Autoregressive MPP Tiled (143-172 tok/s prefill, 11.4 tok/s decode) |
| **Supported Model Families** | Nemotron Bolt, Nemotron Lightning, Qwen 3.8, DeepSeek V4, FrankensTin | Nemotron Bolt, Nemotron Lightning, Qwen 3.8, DeepSeek V4, FrankensTin | Qwen 3.8 27B INT3/INT4 (Hardware MPP Tiled), DeepSeek V4-Flash MLA (in progress) |

---

## Performance & Benchmarks

### Apple Silicon (Apple Mac mini, Apple M6, 24 GB Unified Memory, macOS 15+)

Comprehensive GuideLLM v0.3.1 benchmark suite (see [BENCHMARKS.md](benchmarks/BENCHMARKS.md) and [WHITEPAPER.md](whitepaper/WHITEPAPER.md)):

#### GuideLLM Suite A (prompt_tokens=64, output_tokens=128, samples=4)

| Engine | Model & Quantization | Size on Disk | TTFT (mean) | Prefill Speed | Decode Speed | ITL (mean) | Bus Efficiency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MinnieTheMoEcher (MPP Tiled)** | qwen3.8-27B-Vision-13G (INT3/INT4) | **13.00 GB** | **552.2 ms** | **143.3 tok/s** | **11.27 tok/s** | **89.2 ms** | **95.1% (146.0 GB/s)** |
| **llama.cpp (llama-bench)** | Qwen3.8-27B-UD-IQ4_XS (IQ4_XS) | 13.27 GB | 514.8 ms | 143.5 tok/s | 10.26 tok/s | 97.4 ms | 88.7% (136.2 GB/s) |
| **llama.cpp (llama-server)** | Qwen3.8-27B-UD-IQ4_XS (IQ4_XS) | 13.27 GB | 682.4 ms | 111.2 tok/s | 10.14 tok/s | 98.6 ms | 87.6% (134.6 GB/s) |
| **Apple MLX (mlx_lm.server)** | Qwen3.8-27B-4bit (4-bit safetensors) | 14.95 GB | 1,431.9 ms | 53.6 tok/s | 9.81 tok/s | 103.1 ms | 94.7% (145.4 GB/s) |

#### Prefill Scaling Across Prompt Lengths

| Prompt Tokens | Moecher MPP TTFT | Moecher MPP Prefill Speed | llama.cpp Prefill | Apple MLX Prefill | Speedup vs. MLX | Speedup vs. llama.cpp |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **86 tokens (Suite A)** | **552.2 ms** | **143.3 tok/s** | 111.2 - 143.5 tok/s | 53.6 tok/s | **+167.3% (2.67x)** | **Parity** |
| **278 tokens (Medium)** | **1,584.5 ms** | **172.0 tok/s** | 143.5 tok/s | 81.4 tok/s | **+111.3% (2.11x)** | **+19.9% faster** |
| **534 tokens (Long)** | **3,091.1 ms** | **170.7 tok/s** | 143.5 tok/s | 87.8 tok/s | **+94.4% (1.94x)** | **+18.9% faster** |

---

Measured on **NVIDIA RTX PRO 6000 (Blackwell 96GB VRAM, Compute 12.0)**:

### Qwen 3.8 27B INT4 (Speculative Decoding Progression)

| Generation Strategy | Acceptance Rate | Draft Latency | Verify Latency (M=2 / M=3) | Decode Throughput | Speedup vs Baseline |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Autoregressive Baseline** (No spec decode) | N/A | 0 ms | 18.2 ms (M=1) | **55.0 tok/s** | Baseline |
| **Legacy 2B Neural Drafter** | 22.1% | ~8.0 ms | 39.1 ms | **42.0 tok/s** | -24% (Degraded) |
| **MTP + 40k Draft Vocab** (Phase 3) | 62.0% | 1.25 ms | 20.6 ms / 25.8 ms | **78.68 tok/s** | +43% |
| **MTP + Batched Shared-Memory DeltaNet (`moecher v2.07`)** | **72.1%** | **1.18 ms** | **18.2 ms / 22.0 ms** | **97.94 tok/s** | **+78% vs AR (+133% vs 2B)** |

### DeepSeek V4-Flash (11,008 MoE Experts)

| Metric | Baseline Engine | Current Version (`moecher v2.07`) | Improvement |
| :--- | :--- | :--- | :--- |
| **Decode Throughput** | 35.2 tok/s | **53.98 tok/s** | **+53.4% faster** |
| **Time To First Token (TTFT)** | ~1.4 s | **694 – 817 ms** | **~2x faster** |
| **MoE VRAM Cache Coverage** | Partial NVMe offload | **100% in VRAM (11,008 experts)** | **Zero disk I/O stalls** |
| **MoE SwiGLU Kernel Launches** | 12 launches / layer | **1 fused launch / layer** | **12x launch reduction** |
| **Router Latency** | Host D2H sync | **Single GPU Block Reduction** | **Zero CPU-GPU sync stalls** |
| **Context Retention** | 32-token truncation | **Full 32K token reasoning cache** | **Zero reasoning context amnesia** |

---

### NVIDIA Nemotron 3.5 Bolt (74B / 9B Active) — Consumer RTX 5060 Ti 16GB Showdown

Benchmark conducted on **NVIDIA GeForce RTX 5060 Ti 16GB (Blackwell `sm_120a`) + 32GB DDR5 RAM** using the official 24GB NVIDIA Nemotron 3.5 Bolt model (`NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB`, 496 routed experts/layer across 40 layers = 19,840 experts). Prompt: *"Explain the difference between SSD and RAM in simple terms."*

| Engine & Mode | Prefill Speed | Decode Speed | Hardware Load | Bottleneck / Architecture Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **MinnieTheMoEcher** | **21.54 tok/s** | **13.51 tok/s** | **0% CPU (100% GPU)** | **Asynchronous double-buffered DMA** prefetching Layer $N+1$ over PCIe while Layer $N$ computes Mamba-2 SSM & Attention on Tensor Cores. |
| **llama.cpp (MoE SLRU Cache `--moe-cache-mib 6000`)** | **1.70 tok/s** | **3.50 tok/s** | CPU Stalled on Sync | Synchronous wait-on-miss flaw (`cudaStreamWaitEvent`). 6GB cache holds only ~22% of experts; 78% miss rate causes 48 sequential PCIe stalls per token. |
| **llama.cpp (Partial CPU Offload `-ngl 48`)** | **5.60 tok/s** | **6.90 tok/s** | 100% CPU Core Burn | 40 layers computed on CPU via AVX-512/AVX2 on DDR5 RAM. |
| **llama.cpp (Full Offload `-ngl 88`)** | Stalled | **< 1.00 tok/s** | 9% GPU Util (20W) | WDDM 3.x shared memory driver paging thrash over PCIe bus. |

> 📊 **Interactive Analysis & Publication Assets**:  
> - 📄 **[LinkedIn Article Hub](Articles/linkedin_article.html)**: Publication draft with 1-click Unicode-bold formatted copy button and live feed preview.  
> - 🎬 **[Kai-Style 1080p Video Player](presentations/kai_style_video.html)**: Interactive video viewer analyzing the 23:17 cache miss bottleneck.  
> - 🎥 **[Download 1080p MP4 Video](presentations/kai_style_moe_benchmark.mp4)**: Full video presentation with Microsoft Azure Neural Voice narration (`en-US-ChristopherNeural`).

---

## Understanding Generation Speed & Context-Length Scaling

Depending on the prompt context and active features, you may observe generation throughput between **~68 tok/s** and **~112 tok/s**. Understanding generation performance across context regimes:

### 1. Raw Engine Speed vs. Agentic Tool Context
* **Short Prompts / Chat Mode (No Tools, 20–50 prompt tokens)**: **98 – 112 tok/s**
  * Speculative verification cycle time: **~18–20 ms / cycle**.
  * With 70–75% MTP candidate acceptance, sustained throughput reaches **~100–112 tok/s**.
* **Agentic Web UI Mode with Tools Enabled (`tools: "default"`, 3,145+ tokens)**: **68 – 74 tok/s** *(previously ~44 tok/s before v2.08)*
  * Speculative verification cycle time: **~25–27 ms / cycle** (down from 42.1 ms, a **35% reduction** in verify latency).
  * **Architectural Details & Optimization**: Qwen 3.8 27B is a hybrid architecture containing **48 Linear Attention (DeltaNet) layers** and **16 Full Grouped Query Attention (GQA) layers**.
    * DeltaNet layers evaluate in $O(1)$ constant time regardless of context length using fast on-chip shared-memory recurrence (`deltanet_ssm_batch_kernel`).
    * The 16 full GQA layers must compute attention over the entire sequence history for all speculative candidate tokens ($M$ candidates $\times$ 16 layers).
    * When the Web UI has **Agentic & Tools** enabled, full JSON schemas for 13 built-in/MCP tools are injected into the system prompt (**3,145 tokens**).
    * In **v2.08**, we fused candidate verification into a unified batched kernel (`qwen_gqa_decode_gated_fp8_batch_cuda`) and introduced **Shared-Memory Cooperative V Tiling** with 128-bit `uint4` vector loads (`alignas(16) uint8_t s_v_tile[32768]`). This eliminated global memory latency stalls in the inner accumulation loop and cut GQA attention time from 22.2 ms down to 8.4 ms.

### 2. Short-Response Startup & Early EOS Penalty
* When prompting short queries (e.g. `"hello"` which generates ~34 tokens total):
  * Speculative decoding begins with $K=1$ before ramping up.
  * Hitting the `<|im_end|>` (EOS) token rejects the draft candidate on the final cycle.
  * For a 34-token burst, initial ramp-up and final teardown account for ~15% of the total wall-clock time. Sustained long-form generation (300+ tokens) achieves significantly higher effective throughput.

### 3. How to Maximize Generation Speed
* **To run at full 100+ tok/s**: In the Web UI, open the **Agentic & Tools** settings tab and toggle off Web/Local tools (or send `"tools": []` via API). The prompt length drops from 3,156 tokens down to ~20 tokens, immediately unlocking full **100–112 tok/s** speed.
* **Prefill Speed**: While decoding scales with active KV cache size, prefix evaluation is instantaneous (**0 ms prefill latency**) because the 3,145-token tooling prefix is pre-warmed and stored in a **Pinned System KV Cache snapshot** at startup (prefilled at **~181 tok/s**).

> 📖 **Engineering & Research Journal**: For deep technical breakdowns, mathematical analyses, and root-cause post-mortems of every bug and optimization, see [DEVELOPMENT_JOURNAL.md](docs/notes/DEVELOPMENT_JOURNAL.md).

---

## Setup Guide

### Option A: 1-Command Pre-Quantized Model Download (Recommended)

When you launch `./moecher` (`.\moecher.exe`) for the first time with no local models, it automatically opens an interactive menu to download pre-quantized models from Hugging Face into `./models/`. You can also download any model package directly via [`scripts/download_model.py`](scripts/download_model.py):

```bash
# Qwen 3.8 27B Vision (13GB/16GB GPU & Apple Silicon Mode):
python scripts/download_model.py --model qwen_13g

# NVIDIA Nemotron 3.5 Lightning (30B-A3B NVFP4 + FrankensTin Vision):
python scripts/download_model.py --model nemotron

# NVIDIA Nemotron 3.5 Bolt (74B-A9B NVFP4 16GB/24GB Hybrid):
python scripts/download_model.py --model nemotron_bolt

# Qwen 3.8 27B INT4 with MTP Speculative Decoding:
python scripts/download_model.py --model qwen

# DeepSeek V4 Flash IQ2 (Standard) or Q4 (8GB GPU Mode):
python scripts/download_model.py --model deepseek
python scripts/download_model.py --model deepseek_q4
```

---

### Option B: Custom Safetensors Conversion & Quantization Pipeline (Advanced)

### Step 1: Download DeepSeek-V4-Flash

Download the model checkpoint from HuggingFace:

```bash
pip install huggingface_hub
huggingface-cli download deepseek-ai/DeepSeek-V4-Flash-0731
```

### Step 2: Build Base Manifest and Binary Weights

Extract attention layers, norms, embeddings, and base FP4 experts from safetensors:

```bash
python3 scripts/build_manifest.py \
    --model-dir ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Flash-0731 \
    --output-dir .
```

This creates:
- `moecher_manifest.json` (~280 KB)
- `attention_dense_layers.bin` (~8 GB resident weights)
- `moe_experts.bin` (~147 GB base FP4 expert weights)

---

### Step 3: Quantize Experts to IQ2_XXS + Q2_K (Recommended)

Run our native GPU-accelerated quantizer to convert base FP4 weights into calibrated `IQ2_XXS` + `Q2_K`:

```bash
# With imatrix calibration (recommended):
# 1. Generate imatrix interactively or via CLI:
python3 scripts/build_imatrix.py --prefix deepseek_v4_flash

# 2. Quantize experts with the generated imatrix:
python3 scripts/quantize_experts_iq2.py \
    --batch-size 32 \
    --imatrix imatrix/deepseek_v4_flash_imatrix.dat \
    --output-bin moe_experts_iq2.bin \
    --output-manifest moecher_manifest_iq2.json

# Or unweighted:
python3 scripts/quantize_experts_iq2.py --batch-size 32
```

---

### Step 4: Build the Engine

```bash
mkdir -p build && cd build
cmake .. && make -j$(nproc)
cd ..
```

> **GPU Architecture:** Default targets `sm_89;sm_90`. For other GPUs, configure `CMAKE_CUDA_ARCHITECTURES` in `CMakeLists.txt`.

---

## Running the Server

### Server CLI Options
```bash
./build/moecher [OPTIONS]

Options:
  --manifest PATH      Path to model manifest JSON (required)
  --port PORT          HTTP server port (default: 8001)
  --host HOST          Server bind address (default: 0.0.0.0)
  --max-vram GB        VRAM budget cap in GB (e.g. 85 for 96GB GPU, 20 for 24GB GPU)
  --dram-cache-gb GB   Pinned DRAM L2 expert cache budget in GB (default: 0)
  --quiet              Suppress per-step debug logs
  --help               Display help message
```

### Execution Examples

#### 1. NVIDIA Nemotron 3.5 Bolt (74B Total / 9B Active) — 16GB / 24GB Consumer GPUs
```bash
# Automated download & zero-copy preparation (Windows):
scripts\launchers\download_nemotron_bolt_24gb.bat

# One-click launch (Windows):
scripts\launchers\start_nemotron_bolt_24gb.bat

# Or run directly via CLI (Windows / Linux):
./build/moecher --manifest models/nemotron_3.5_bolt_24gb/moecher_manifest.json --port 8001
# On Windows:
.\moecher.exe --manifest models/nemotron_3.5_bolt_24gb/moecher_manifest.json --port 8001
```
*Note: Configures 6.4 GB VRAM L1 (dense attention + Mamba-2 SSM + KV cache) and 13.5 GB non-pageable Pinned Host DRAM L2 for the 19,840 MoE experts. Double-buffered asynchronous DMA prefetching streams Layer N+1 across PCIe concurrently while Layer N executes on Tensor Cores, delivering **13.51 tok/s decode** with 0% CPU core load on an RTX 5060 Ti 16GB.*

#### 2. NVIDIA Nemotron 3.5 Lightning (14.8B Total / 3.8B Active)
```bash
# One-click launch (Windows):
scripts\launchers\start_nemotron.bat

# Or via CLI (Windows / Linux):
./build/moecher --manifest models/nemotron_3.5_lightning/moecher_manifest.json --port 8001
# On Windows:
.\moecher.exe --manifest models/nemotron_3.5_lightning/moecher_manifest.json --port 8001
```
*Note: Boots the 23-layer hybrid Mamba-2 SSM + GQA attention + top-6 routed MoE engine with cuBLASLt batched prefill. Compatible with the FrankensTin multimodal vision delegation pipeline.*

#### 3. Qwen 3.8 27B INT4 with Native MTP Speculative Decoding (~98 tok/s)
```bash
./build/moecher --manifest moecher_manifest.json --port 8001
# Or on Windows:
.\moecher.exe --manifest moecher_manifest.json --port 8001
```
*Note: Ensure `attention_dense_layers_q4.bin`, `draft_vocab_ids.bin`, and `draft_lm_head_int8_bf16.bin` (from [TinoBruno/moecher-qwen-3.8-27b-q4](https://huggingface.co/TinoBruno/moecher-qwen-3.8-27b-q4)) reside in the working directory. Speculative drafting and batched DeltaNet verification initialize automatically.*

#### 4. Qwen 3.8 27B on Apple Silicon (Native Metal & Hardware MPP Tiled Engine)
```bash
# On macOS (Apple M-Series / M6):
./build/moecher --manifest moecher_manifest.json --port 8001
```
*Note: Automatically engages the native Apple Metal backend utilizing `<metal_tensor>` and `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d`). Features on-the-fly threadgroup SRAM tile dequantization, yielding **143.3 to 172.0 tok/s prefill** and **11.38 tok/s decode** with 95.1% memory bus saturation (146.0 GB/s) on Apple M6. See [README.METAL.md](docs/README.METAL.md).*

#### 5. FrankensTin Vision V4 (DeepSeek-V4 Flash MoE + Qwen2.5-VL Vision Delegate)
```bash
./build/moecher --manifest models/frankenstin/moecher_manifest.json --port 8001
```
*Note: Boots the 100% VRAM resident DeepSeek MoE engine along with the lightweight [FrankensTin Vision Delegate](https://huggingface.co/TinoBruno/frankenstin-vision-delegate) (`models/frankenstin/vision/`, ~3.3 GB). Enables multimodal visual perception and localized OCR via the standard `/v1/chat/completions` API endpoint.*

#### 6. DeepSeek V4-Flash: Calibrated IQ2_XXS (All Experts Resident in 96GB VRAM)
```bash
./build/moecher --manifest moecher_manifest_iq2.json --max-vram 85 --quiet
```

#### 7. DeepSeek V4-Flash: Consumer GPUs with NVMe + DRAM Offloading (e.g. RTX 3090 / 4090 24GB)
```bash
./build/moecher --manifest moecher_manifest_iq2.json --max-vram 20 --dram-cache-gb 24 --port 8001
```

#### 8. DeepSeek V4-Flash: Base FP4 (Dynamic NVMe Streaming)
```bash
./build/moecher --manifest moecher_manifest.json --max-vram 80 --port 8001
```

---

## User Interfaces

### 1. Web UI (Gemini-Themed Modern Chat & Live HTML Workbench)

Moecher comes with a built-in modern web interface with rich reasoning telemetry and a dedicated HTML testing workbench:
- Navigate to `http://localhost:8001` in your browser once `moecher` is running (all [`web/`](web/index.html) assets are compiled directly into the `moecher` binary).
- **Features**:
  - **Resizable HTML Preview & Test Panel**:
    - **Live Sandboxed Execution**: Run interactive HTML, CSS, JavaScript, WebGL, Canvas, and SVG applications generated by Moecher in a safe sandbox.
    - **One-Click "Preview in Panel" Actions**: Every generated code block (and detected raw HTML documents) features an instant "Preview in Panel" trigger.
    - **Interactive Code Editor Tab**: Built-in editor with line numbers, code size indicator, Tab-indentation support, and live **Run Code** and **Format** actions.
    - **Integrated Console Inspector Tab**: Live interception of child `console.log`, `console.warn`, `console.error`, and uncaught JavaScript exceptions with level filters and error counter badges.
    - **Device Viewport Emulation**: Quick toggle between **Desktop (100%)**, **Tablet (768px)**, and **Mobile (375px)** device mockups.
    - **Testing Utilities**: Canvas background theme switcher (Dark / Light / Checkerboard for transparency/contrast testing), pop-out to new window via Blob URL, and one-click `.html` export/download.
    - **Draggable Split Resizer**: Custom panel sizing with memory persistence and fullscreen toggle.
  - **Live Stop Generation**: Abort in-flight reasoning and decoding instantly.
  - **Collapsible Reasoning**: Real-time thinking traces with token duration metrics.
  - **Performance Dashboard**: Real-time TTFT, prefill speed (t/s), decode speed (t/s), and turn counters.
  - **Tunable Generation Settings**: System prompt, temperature slider, max tokens, thinking token budget, and reasoning effort presets (`none`, `low`, `medium`, `high`, `xhigh`, `max`).
  - **Markdown & Code Rendering**: Syntax highlighted code blocks with one-click clipboard copying and live preview actions.

### 2. Interactive CLI Client (`chat.py`)

Connect to the server via terminal:

```bash
# Standard interactive chat:
python3 scripts/chat.py

# Display reasoning trace in terminal:
python3 scripts/chat.py --show-reasoning --temperature 0.6

# Custom budget and parameters:
python3 scripts/chat.py --url http://localhost:8001 --max-tokens 2048 --temperature 0.6 --thinking-budget 8192
```

### 3. OpenAI-Compatible API

```bash
curl -s http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4-flash",
    "messages": [
      {"role": "system", "content": "You are DeepSeek V4 Flash running locally."},
      {"role": "user", "content": "Write a self-contained HTML file with Three.js rendering a rotating cube."}
    ],
    "temperature": 0.6,
    "max_tokens": 4096,
    "thinking": {
      "type": "enabled",
      "budget_tokens": 4096
    }
  }' | jq .
```

### 4. Zero Decode Bypass (ZDB) — Sub-100ms System 1 Non-Autoregressive Decisions

Zero Decode Bypass taps logits directly at the prefill boundary (step 0), skipping 100% of memory-bandwidth-bound decode sweeps. Ideal for structured classifications, agentic tool routing, policy guardrails, and deterministic underwriting.

#### Dedicated `/v1/decide` Endpoint:
```bash
curl -s http://localhost:8001/v1/decide \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Evaluate applicant: Credit Score 790, Income $145,000, DTI 18%, Late Payments 0.\nDecision:",
    "choices": ["APPROVED", "REJECTED"],
    "format": "json"
  }' | jq .
```
```json
{
  "decision": "APPROVED",
  "confidence": 0.958,
  "probabilities": { "APPROVED": 0.958, "REJECTED": 0.042 },
  "zero_decode_bypass": true,
  "decode_passes": 0,
  "timing": { "prefill_ms": 91.6, "total_ms": 91.8 }
}
```

#### OpenAI-Compatible API (`/v1/chat/completions`):
```bash
curl -s http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [
      {"role": "user", "content": "Classify sentiment: This engine is blazing fast!\nSentiment:"}
    ],
    "zero_decode_bypass": true,
    "choices": ["POSITIVE", "NEGATIVE", "NEUTRAL"]
  }' | jq .
```

#### Python SDK:
```python
from examples.zero_decode_bypass.moecher_zdb_client import MoecherClient

client = MoecherClient("http://127.0.0.1:8001")

# Instant Classification (0 Decode Passes)
res = client.classify("The package arrived damaged.", ["POSITIVE", "NEGATIVE", "NEUTRAL"])
print(f"Sentiment: {res.decision} ({res.confidence*100:.1f}%) in {res.total_ms:.1f}ms")

# Instant Agent Tool Router
tools = {
    "web_search": "Search live internet for news/quotes",
    "read_file": "Read filesystem files/logs",
    "none": "Answer with internal knowledge"
}
router = client.route_tool("What is NVDA price today?", tools)
print(f"Route to: {router.decision} in {router.total_ms:.1f}ms")
```

#### Empirical Benchmark Results (RTX 5060 Ti / Qwen 27B INT3):
| Scenario | Choices | ZDB Latency (0 Decodes) | Standard Decode Latency | Speedup Factor | Selected Winner |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Loan Risk Underwriting** | 2 | **293.7 ms** | 3,165.1 ms | **10.78x** | `APPROVED` (95.8%) |
| **Customer Sentiment Analysis** | 3 | **281.6 ms** | 1,854.2 ms | **6.59x** | `POSITIVE` (90.8%) |
| **Agent Tool Router** | 4 | **275.8 ms** | 5,592.6 ms | **20.28x** | `web_search` (79.8%) |
| **Security Risk Audit** | 4 | **287.7 ms** | 1,870.4 ms | **6.50x** | `HIGH` (88.4%) |

*With prefix caching active, hardware engine latency drops to **91.82 ms** (91.6 ms prefill + 0.22 ms slicing).*  
*Detailed analysis: [BENCHMARK_ZERO_DECODE_BYPASS.md](benchmarks/BENCHMARK_ZERO_DECODE_BYPASS.md) and [ARTICLE_FOLLOWUP_ZERO_DECODE_BYPASS.md](Articles/ARTICLE_FOLLOWUP_ZERO_DECODE_BYPASS.md).*

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│  HTTP Server (cpp-httplib, port 8001)                                   │
│  OpenAI-compatible /v1/chat/completions & Web UI (with HTML Workbench)  │
├─────────────────────────────────────────────────────────────────────────┤
│  Tokenizer (BPE from tokenizer.json / vocab mapping)                    │
├─────────────────────────────────────────────────────────────────────────┤
│  Multi-Architecture Execution Engine                                    │
│                                                                         │
│  [Qwen 3.8 27B DeltaNet + MTP Engine]                                   │
│  ├─ Native MTP Self-Drafting (1-layer transformer, ~1.18 ms draft)      │
│  ├─ 40,000-Token Compact Draft Vocab & BF16 Projection Head             │
│  ├─ Prompt-Lookup Speculative Decoding (PLD n-gram proposal)            │
│  ├─ Batched Shared-Memory DeltaNet Recurrence (32 KB on-chip SSM state) │
│  ├─ Batched 1D Causal Conv & Batched Centered RMSNorm                   │
│  └─ Batched CUDA Graph Verification (M=2..8 steps, 62-74% acceptance)   │
│                                                                         │
│  [DeepSeek V4-Flash MoE Engine]                                         │
│  ├─ 43x Transformer Layers with Hyper-Connections (Pre/Post Weighted)   │
│  ├─ Grouped Low-Rank MLA Attention & Full-Context Compressed Cache     │
│  ├─ Fused IQ2_XXS SwiGLU (w1 Gate & w3 Up, in-register)                 │
│  ├─ Q2_K GEMV (w2 Down, 16x16 Nested Sub-Block Quant)                   │
│  ├─ GPU Top-6 Routing Reduction (Zero D2H stalls)                       │
│  └─ Asynchronous Multi-Stream Pipeline (Q/KV & MoE overlap)             │
│                                                                         │
│  [FrankensTin Vision Delegate Engine]                                   │
│  ├─ Modular Sub-Model Delegation (~3.3 GB VRAM footprint)               │
│  ├─ Qwen2.5-VL 32-Block ViT (28 Window-Attention + 4 Full-Attention)    │
│  ├─ Native 2D Spatial RoPE (`mrope`) & Window Spatial Permutations      │
│  └─ Non-Redundant Multi-Turn Perception Injection into LLM Context      │
├─────────────────────────────────────────────────────────────────────────┤
│  Memory & Cache Hierarchy                                               │
│  ├─ Full-Context Compressed KV Cache (up to 32K context)                │
│  ├─ L1 VRAM Cache (100% resident for IQ2 in 96GB, INT4 for Qwen)        │
│  ├─ L2 Pinned DRAM Cache (configurable --dram-cache-gb)                 │
│  └─ Async O_DIRECT NVMe Prefetch Pipeline                               │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Changelog

### v2.10 — FrankensTin Vision Delegate & Qwen2.5-VL Window Attention Engine
- **FrankensTin Vision & Sub-Model Visual Delegation**: Decoupled visual perception architecture enabling multimodal chat and high-resolution OCR on any DeepSeek V4-Flash model (or any MoE) with only ~3.3 GB VRAM overhead.
- **Native Qwen2.5-VL ViT Window Attention (`src/cuda/vision_kernels.cu`, `src/vision_tower.hpp`)**: Full native implementation of 28 windowed attention blocks ($6 \times 6$ grid of $4 \times 4$ windows, $64 \times 64$ attention) and 4 full-attention blocks `[7, 15, 23, 31]` ($2304 \times 2304$ global attention) with 2D spatial RoPE (`mrope`). Reached **1.000000** cosine similarity to PyTorch reference.
- **Non-Redundant Multi-Turn Visual Memory (`src/server_single.cpp`)**: Intelligently strips historical base64 images on multi-turn conversations and references KV cache perception traces, eliminating redundant perception cycles and slashing follow-up turn latencies from 5.0s to 0.5s.
- **Hugging Face Model Publication**: Packaged and published the official vision delegate to [`TinoBruno/frankenstin-vision-delegate`](https://huggingface.co/TinoBruno/frankenstin-vision-delegate).

### v2.10 — Native Apple Silicon (Metal) Backend & Hardware MPP Tiled Prefill Engine
- **Hardware MetalPerformancePrimitives (MPP) Tiled GEMM (`gemm_int4_mpp_kernel`, `gemm_int3_mpp_kernel`)**: Implemented on-the-fly threadgroup SRAM tile dequantization using Apple native `<metal_tensor>` and `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` (`mpp::tensor_ops::matmul2d`). Unpacks INT4 and INT3 weights directly in 4 KB on-chip threadgroup memory (`threadgroup bfloat s_w[64][32]`), eliminating 48 GB of intermediate DRAM traffic and boosting prefill throughput from 84.3 tok/s to **143.3 - 172.0 tok/s** (2.67x faster than Apple MLX).
- **Time to First Token (TTFT) Halved**: Standardized GuideLLM Suite A TTFT dropped from 1,020.2 ms down to **552.2 ms**, beating `llama-server` (682.4 ms) and Apple MLX (1,431.9 ms).
- **95.1% Memory Bus Saturation on Single-Token Decode**: Achieved **146.0 GB/s sustained memory bandwidth** out of the 153.6 GB/s physical ceiling on 128-bit LPDDR5X-9600 Apple M6, delivering **11.27 - 11.38 tok/s decode speed** (outperforming llama.cpp at 10.14 tok/s and MLX at 9.81 tok/s).
- **SIMD-Reduced DeltaNet A/B Projections (`deltanet_in_proj_ab_batch_kernel`)**: Vectorized projection head evaluation using SIMD horizontal reduction (`simd_sum`), reducing projection time from 1.75 ms to 0.178 ms per layer (9.8x speedup) and shaving 75 ms per prefill pass across all 48 DeltaNet layers.
- **Fused SwiGLU Metal Pipeline**: Point-wise vectorization of SiLU activation and multiplication with memory barrier synchronization, eliminating redundant DRAM activation passes.
- **Zero-Copy Unified Memory Architecture**: Replaced PCIe staging buffers and mirror allocations with `MTLResourceStorageModeShared`, allowing zero-copy sharing between host runtime and GPU compute pipelines.
- **Documentation & Whitepaper**: Published comprehensive technical specification in [WHITEPAPER.md](whitepaper/WHITEPAPER.md), Apple Silicon user manual in [README.METAL.md](docs/README.METAL.md), and full benchmark matrix in [BENCHMARKS.md](benchmarks/BENCHMARKS.md).

### v2.09 — Ampere-Gated Architecture, 4-Slot Speculative Rollback & Sliced KV Snapshotting
- **Dynamic Hardware Capability Gating (`GpuCapabilities`)**: Added runtime GPU capability detection and gating ensuring 100% stability on Ampere architectures (RTX 3080/3090, CC 8.0/8.6). Bypasses unsupported hardware FP8 Tensor Core / FP4 paths and provides clean fallback paths.
- **Active Prefix Snapshot Slicing (Saves ~970 MB VRAM)**: Sliced `snap_k_cache_gqa` and `snap_v_cache_gqa` allocations to the exact active prefix token count ($N_{\text{kv}} \times d_{\text{head}} \times \text{tokens}$), dropping snapshot footprint from 1,073 MB down to 103 MB and preventing PCIe paging/OOM on 16GB cards (RTX 4060 Ti / 5060 Ti).
- **4-Slot Intermediate DeltaNet Rollback ($M=5, K=4$)**: Expanded `deltanet_ssm_batch_kernel` and `deltanet_conv_batch_kernel` to record 4 intermediate recurrence rollback checkpoints (slots 0..3). Unlocks adaptive $K=4$ ($M=5$) speculative drafting during structured tool calls and high-streak sequences.
- **Bypass LM Head in Prefill Micro-Chunks**: Parameterized `forward_token_batch_qwen_device_body` with `compute_logits = false`, skipping redundant 248k vocabulary INT4 GEMMs on intermediate prefill chunks and eliminating hundreds of megabytes of discarded memory traffic.

### v2.08 — GQA Attention Vectorization & Batched Verification (~72 tok/s Tooling Context)
- **Shared-Memory Cooperative V-Cache Tiling (`s_v_tile`)**: Refactored the GQA attention accumulation loop in `qwen_gqa_compute_attn_fp8_batch_kernel` using 128-bit (`uint4`) cooperative vector loads into `__shared__ alignas(16) uint8_t s_v_tile[32768]`, eliminating sequential global memory latency stalls in the inner accumulation loop.
- **Batched Multi-Candidate GQA Execution**: Fused candidate KV writes and query attention verification across all $M$ speculative candidates into 2D launch grids `dim3(heads, M)`, cutting kernel launches from 96 down to 32 per verify cycle.
- **+63% Speedup on 3,145-Token Tool Prompts**: Sliced speculative verification cycle latency from **42.14 ms / cycle down to 26.88 ms / cycle** (-36%), boosting sustained decoding speed on tool prompts from **~44 tok/s to 68–74 tok/s** on NVIDIA RTX PRO 6000 Blackwell.
- **Accelerated Startup Prefill**: Pre-warming the 3,145-token tooling KV prefix snapshot improved from 26.28s (119.7 tok/s) to **17.38s (180.97 tok/s)** (+51.2% faster prefill).

### v2.07 — Qwen 3.8 27B MTP Speculative Decoding Engine (~98 tok/s Milestone)
- **Ultra-Fast MTP Self-Drafting Speculative Engine**: Integrated the target model's native Multi-Token Prediction (MTP) layer for self-speculation, achieving **97.94 tok/s** on RTX PRO 6000 Blackwell (+78% over autoregressive baseline, +133% over legacy neural drafter).
- **Compact 40,000-Token Draft Vocabulary & Projection Head**: Built top BPE merge vocabulary (`draft_vocab_ids.bin`) with a 390.6 MB BF16 projection head (`draft_lm_head_int8_bf16.bin`), dropping draft latency from 8.0 ms to **1.18 ms** per cycle (6.5x memory traffic reduction).
- **Batched Shared-Memory DeltaNet Recurrence (`deltanet_ssm_batch_kernel`)**: Fused multi-token SSM state evolution into 32 KB on-chip shared memory across all $M$ verification steps, eliminating 360 D2D memcpys and 188 MB of intermediate VRAM roundtrips per forward pass.
- **Post-Norm Hidden State Propagation**: Resolved stale hidden state feedback across batched verification cycles, boosting MTP token acceptance rate from 2.6% to **62.0% – 73.6%**.
- **Batched Causal 1D Convolution & Normalization**: Implemented `deltanet_conv_batch_kernel`, `rms_norm_one_centered_cuda_batched`, and `vector_add_bf16_cuda` for single-dispatch batched verification.
- **Prompt-Lookup Speculative Decoding (PLD)**: Integrated zero-overhead n-gram pattern matching from recent prompt and generation history for rapid candidate drafting on repetitive syntax and code patterns.
- **Cross-Architecture Runtime Isolation**: Added architectural guards (`ModelArch::QWEN` vs `ModelArch::DEEPSEEK`) ensuring DeepSeek V4 Flash MoE stability and preventing invalid batched graph dispatch on non-Qwen checkpoints.
- **Distribution & HuggingFace Automation**: Packaged and published model artifacts to [`TinoBruno/moecher-qwen-3.8-27b-q4`](https://huggingface.co/TinoBruno/moecher-qwen-3.8-27b-q4) with automated download script integration (`download_model.ps1`).

### v2.06 — Live HTML Test & Preview Panel for Web UI
- **Resizable HTML Preview & Testing Workbench**: Added a high-performance 3-pane layout with a draggable resizer handle, sandbox iframe runner, built-in code editor, and live console inspector.
- **Universal Preview Actions & Smart Detection**: Every code block and HTML response generated by Moecher can be tested and interacted with in 1 click.
- **Device Emulation & Testing Utilities**: Desktop (100%), Tablet (768px), and Mobile (375px) responsive frames, background themes, Blob pop-outs, and one-click file download.

### v2.05 — Full-Context Compressed Cache & Attention Precision
- **Full-Context Compressed KV Cache**: Fixed 32-entry capacity capping bug in compressor cache, scaling storage across the full 32K token sequence context (`max_seq_len / ratio`). Eliminates reasoning context amnesia during long deliberation and code drafting.
- **Attention Softmax Scale Correction**: Removed double-scaling bug on attention dot products, aligning attention scaling strictly with $1 / \sqrt{d_{\text{head}}}$ matching CUDA reference kernels.
- **RoPE YaRN Unified Interpolation**: Refactored pair-coordinate RoPE YaRN ramp computation in `activations.cu` with unit magnitude scaling ($mscale = 1.0$), eliminating $(1.277)^2$ over-scaling.
- **Thinking & Deliberation Pipeline**: Implemented graceful `<think>` to `</think>` state transitions and handled early EOS gracefully during deliberation.
- **$O(V)$ Full-Vocabulary Min-P Sampler**: Streamlined vocabulary sampling with an efficient zero-sorting Min-P pass.
- **Multi-Turn Chat Formatting**: Added `<｜end▁of▁sentence｜>` delimiters between multi-turn assistant messages.

### v2.04 — Web UI & Interactive Controls
- **Gemini-Themed Web UI**: Added full web chat interface with real-time streaming, collapsible thinking traces, and latency/speed telemetry.
- **Live Stop Generation**: Added stream abort support via `AbortController`.
- **Reasoning Effort & Thinking Budget**: Added interactive controls for reasoning presets and token budgeting.

### v2.03 — 54 tok/s High-Performance Milestone
- **~54 tok/s Decode Throughput**: Boosted generation throughput from $35.2\text{ tok/s}$ baseline to **$53.98\text{ tok/s}$** on NVIDIA RTX PRO 6000 (Blackwell 96GB).
- **Asynchronous Multi-Stream Concurrency Engine**: Implemented non-blocking concurrency between Q and KV projections, and between Routed and Shared experts.
- **Vectorized 128-Bit Hyper-Connection (HC) Kernels**: 128-bit memory operations (`uint4` / `float4`) for hyper-connection pre/post kernels.
- **Fused SwiGLU MoE Execution**: Fused `w1` (gate) and `w3` (up) GEMV into a single CUDA kernel.
- **GPU-Accelerated Top-6 Routing**: Replaced CPU `std::partial_sort` with a GPU block reduction kernel.
- **100% VRAM Resident IQ2_XXS + Q2_K Experts**: Enabled all 11,008 MoE experts ($72.56\text{ GiB}$) to reside fully in 96GB VRAM.

---

## License

GNU Affero General Public License v3.0 (AGPL-3.0). See [LICENSE.txt](LICENSE.txt) for the full license text.
