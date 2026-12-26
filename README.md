<p align="center">
  <img src="graphics/moecher_header_banner.jpg" alt="MinnieTheMoEcher — Bare-Metal Agentic AI Runtime" width="100%">
</p>

<h1 align="center">MinnieTheMoEcher</h1>

<p align="center">
  <b>Stop Renting AI by the Token. Run a Complete Agentic AI Studio, Live Browser, Coding &amp; 3D Workbench Locally — in One Zero-Dependency C++ Binary.</b>
</p>

<p align="center">
  <a href="https://ai-gpl.org"><img src="graphics/badge_strip.svg" alt="License: AI-GPL v1.0 | Platform: Win · macOS · Linux | Hardware: CUDA · ROCm · Metal · CPU | Tokens: $0.00 forever | Deps: 0 (Pure C++17)" width="860"></a>
</p>

| 🖥️ Desktop App (Zero Setup) | ⚙️ Build from Source | 🤗 1-Click Model Hub | 📊 Consumer GPU Speed |
| :---: | :---: | :---: | :---: |
| [**⬇️ Download Win · Mac · Linux**](https://github.com/tinobruno/MinnieTheMoEcher/releases) | [**⚡ Checkout & Build (3 Cmds)**](#-quick-start-in-60-seconds) | [**📦 Ready Hugging Face Packs**](https://huggingface.co/TinoBruno) | [**🚀 80.1 tok/s on 16 GB GPU**](#-verified-consumer-hardware-benchmarks) |

---

**MinnieTheMoEcher is not "another local LLM runner" — and it goes where ChatGPT, Claude, Claude Code, and Codex cannot.**

Cloud AI platforms rent you intelligence by the token, meter your usage, block when your 5-hour quota runs out, and cannot touch your logged-in apps or private files safely on your own terms. Meanwhile, local AI has been stuck in half-solutions: bare inference engines (`llama.cpp`, `Ollama`, `LM Studio`) that only emit text tokens, or fragile Python/Node glue stacks (`OpenClaw`, `Hermes`) full of dependency bloat that still require a separate LLM server.

**MinnieTheMoEcher delivers the unexpected future of personal AI today — everything in one self-contained C++ executable (`0` Python, `0` Node.js, `0` Docker, `$0` in tokens):**

- **🖥️ Not a developer? Download & launch [`Minnie`](https://github.com/tinobruno/MinnieTheMoEcher/releases):** A native desktop studio (`Minnie.exe` on Windows, `Minnie.app` on macOS, `minnie` via `.deb`/APT on Linux) with a 1-click Model Hub, live HTML5/WebGL2 & 3D Studio, visual multi-agent builder, authenticated live browser, 2-way WhatsApp/Telegram phone control — and *(coming soon)* a native GPU **Creative Studio** for images, video, speech, and sound effects.
- **⚙️ Developer or systems builder? `git clone` & compile in 3 commands:** A from-scratch C++17 bare-metal engine (**`Moecher`**) driving **NVIDIA CUDA**, **AMD Radeon (ROCm/HIP)**, **Apple Silicon Metal (`M1–M6`)**, and **Pure-CPU (`AVX2`/`AVX-512` + Intel iGPU OpenCL)** — with a drop-in OpenAI `/v1` API, native MCP Host, `0 MiB`-extra-VRAM GPU time-slicing, sub-100ms `/v1/decide` reflexes, and multi-PC LAN GPU pooling.

All running fast on **consumer hardware you already own**: a **16 GB (or 8–12 GB) GPU**, an **Apple Silicon Mac**, or **even a pure CPU laptop**.

<p align="center">
  <img src="graphics/minnie_fullstack_overview.svg" alt="One Self-Contained C++ Binary — Full AI Studio, Autonomous Agents & Bare-Metal Engine" width="100%">
</p>

---

## 🌍 Beyond Cloud Subscriptions & Beyond Local LLM Wrappers

| What You Want to Do | Cloud AI (`ChatGPT` / `Claude` / `Claude Code` / `Codex`) | Local LLM Engines (`Ollama` / `llama.cpp` / `LM Studio`) | Python Agent Stacks (`OpenClaw` / `Hermes`) | **MinnieTheMoEcher (`Minnie` + `Moecher`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Token Cost & Rate Limits** | $20–$200/mo + API bills + quota lockouts | $0 | $0 (if local) or heavy API burn | **$0.00 forever — run 24/7 background agents with zero anxiety** |
| **Install & Runtime Stack** | Browser / Node CLI tied to vendor cloud | Engine only (no agent harness or browser) | Python venv + Node + Playwright + external LLM server | **1 native C++ binary** (engine + agent studio + UI + browser driver) |
| **Runs on Consumer Hardware** | Datacenter only | Swaps or crawls on large MoEs | Depends on external engine | **8–16 GB GPUs (NVIDIA/AMD), Apple Silicon, or Pure-CPU + iGPU** |
| **Autonomous Coding & Live Studio** | Terminal-only (`Claude Code`) or cloud-only Canvas | Plain chat / raw API | Terminal scripts | **Multi-file repo coding + Live HTML5, WebGL2 & Interactive 3D Studio** |
| **Authenticated Web Apps** | Blocked by your logins, SSO & 2FA | None | Fragile Playwright scripts | **Built-in C++ `🌐 Browser` Tab with 1-Click Live Takeover** (sign into Teams, WhatsApp, Reddit, LinkedIn once; encrypted locally) |
| **Parallel Work on One GPU** | Separate cloud sessions | `N×` VRAM per slot or `HTTP 429` busy errors | Queues/stalls on single GPU | **`0 MiB` Extra-VRAM Time-Slicing** (Main Chat + Side Question + 2 live Agents at once) |
| **Visual Agents, Memory & Phone** | Locked inside vendor cloud | Stateless text endpoint | Separate bot + vector DB setup | **Visual DAG Agent Builder, 1-Click Chat → Distilled Agent, Cron, Global Memory & 2-Way WhatsApp/Telegram** |
| **Scale Across Your Own PCs** | Impossible | Manual CLI RPC (inference only) | Single machine | **Zero-Config LAN Swarm & Multi-PC Pipeline Parallelism** (pool VRAM across machines from the UI) |
| **Image, Video & Audio Creation** | Separate paid credits (Sora / Midjourney / ElevenLabs) | None (text only) | External ComfyUI + heavy PyTorch stack | **Built-in C++ `🎨 Creative Studio` *(Coming Soon)* — Native GPU Image, Inpaint, Video (`T2V`/`I2V`), Speech (`TTS`) & SFX on 8–16 GB GPUs** |

---

## ⚡ Verified Consumer-Hardware Benchmarks

You don't need a $30,000 datacenter GPU to run frontier Mixture-of-Experts and hybrid SSM models at instant interactive speed.

<p align="center">
  <img src="graphics/benchmark_minnie_vs_polystrata_qwen4.svg" alt="Official Qwen4-35B-A3B on 16GB Consumer GPU: MinnieTheMoEcher vs Competitors" width="100%">
</p>

| Model & Real Consumer Hardware | MinnieTheMoEcher | Typical Alternatives | Experience |
| :--- | :--- | :--- | :--- |
| **Official `Qwen4-35B-A3B`** *(RTX 5060 Ti 16 GB)* | **`80.12 tok/s`** decode · **`1,085.5 tok/s`** prefill | `PolyStrata`: ~50.0 tok/s · `llama.cpp`: ~28.0 tok/s | Instant coding, 3D WebGL & multi-agent tool use on a mainstream 16 GB card · [Benchmark](Articles/ARTICLE_MINNIE_VS_POLYSTRATA_QWEN4_35B.md) |
| **Official `Qwen4-35B-A3B`** *(Mac mini Apple M6 · 24 GB)* | **`44.79 tok/s`** decode · **`563.0 tok/s`** prefill | Standard Metal AR: ~27 tok/s | Silent desktop Mac running full 35B MoE + Multimodal Vision · [Metal Guide](docs/README.METAL.md) |
| **`Qwen 3.8 Flash-Next` (`125B+` MoE)** *(16 GB GPU + 32 GB RAM)* | **`20.74 tok/s`** decode · **`27.31 tok/s`** prefill | `Strata`: 3.45 tok/s (**6.0× faster**) | 125B-class frontier MoE running smoothly on a 16 GB consumer PC · [Benchmark](Articles/ARTICLE_MINNIE_VS_STRATA_QWEN38_FLASH_NEXT.md) |
| **`NVIDIA Nemotron 3.5 Bolt` (`74B-A9B`)** *(16 GB GPU + 32 GB RAM)* | **`13.51 tok/s`** decode *(0% CPU core burn)* | `llama.cpp`: 3.50 tok/s (**3.86× faster**) | 74B hybrid Mamba-2 + MoE leaving CPU cores 100% free for your apps |
| **`DeepSeek-V4.1-Flash` (`552B` MoE)** *(16 GB+ PC or Multi-PC LAN)* | **Consumer 16 GB Hybrid** *(up to `14.5 tok/s` on 96 GB)* | Won't load on consumer runtimes | Half-trillion-parameter reasoning model on standalone or pooled LAN GPUs · [Benchmark](Articles/ARTICLE_MINNIE_VS_DWARFSTAR_DEEPSEEK_V41.md) |
| **`Zero Decode Bypass (ZDB)` (`/v1/decide`)** *(RTX 5060 Ti 16 GB)* | **`91.8 ms`** total latency *(`0` generated tokens)* | Autoregressive JSON: 1,850–5,590 ms (**up to 20× faster**) | Sub-100ms classification, routing & guardrails with calibrated probabilities · [Whitepaper](Articles/ARTICLE_FOLLOWUP_ZERO_DECODE_BYPASS.md) |

---

## 🚀 Quick Start in 60 Seconds

On first launch, if `./models/` is empty, **`Minnie`** (and `moecher --download`) opens a **1-Click Model Hub** to download ready-to-run models straight from Hugging Face.

### Option 1 — Download the App (No Compiler Needed)
- **🪟 Windows 10/11 (`NVIDIA`, `AMD Radeon`, or `CPU`)**: Download **`Moecher-Setup.exe`** (or portable `Minnie.exe`) from [**GitHub Releases**](https://github.com/tinobruno/MinnieTheMoEcher/releases) and launch **`Minnie`**.
- **🍏 macOS 15+ (`Apple Silicon M1–M6`)**: Download **`Minnie.dmg`** from [**GitHub Releases**](https://github.com/tinobruno/MinnieTheMoEcher/releases), drag **`Minnie.app`** to Applications, and launch.
- **🐧 Ubuntu / Debian Linux (`.deb` / `APT`)**: Install the `.deb` package from [**GitHub Releases**](https://github.com/tinobruno/MinnieTheMoEcher/releases) (or `sudo apt-get install minnie`) and launch **`minnie`** or `moecher`.

### Option 2 — Developers: Checkout & Build in 3 Commands

#### 🪟 Windows (Visual Studio + CUDA, AMD HIP, or Pure-CPU)
```powershell
git clone https://github.com/tinobruno/MinnieTheMoEcher.git
cd MinnieTheMoEcher
.\install.ps1
.\Minnie.exe
```

#### 🐧 Linux (NVIDIA CUDA, AMD ROCm, or Pure-CPU `AVX2`/`AVX-512` + Intel iGPU)
```bash
git clone https://github.com/tinobruno/MinnieTheMoEcher.git
cd MinnieTheMoEcher
chmod +x install.sh && ./install.sh
./moecher
```

#### 🍏 macOS 15.0+ (Apple Silicon Metal)
```bash
git clone https://github.com/tinobruno/MinnieTheMoEcher.git
cd MinnieTheMoEcher
chmod +x install.sh && ./install.sh
./moecher
```

> [!TIP]
> **Safe by Default, Full Agency When You Enable It**: Out of the box, `moecher` binds strictly to `127.0.0.1` in read-safe mode. Flip agentic capabilities on from **`Settings → Agentic & Tools`** in the UI, or pass explicit CLI flags:
> ```bash
> moecher --agentic-mode --tools --allow-file-write --allow-host-exec --headless-browsing
> ```

---

## 🧩 Everything You Can Do Inside One Binary

<p align="center">
  <img src="graphics/minnie_studio_showcase.webp" alt="MinnieTheMoEcher Studio Showcase — Live Preview Auto-Fix, IDE Code Editor, Console Analyzer, 3D Studio, 0-MiB GPU Time-Slicing, LAN Swarm & Coming Soon Creative Studio" width="100%">
</p>

<details>
<summary><b>🔍 Click to view all 10 high-resolution Studio screenshots individually</b></summary>
<br>

**1. Live Preview + Automatic Runtime Analysis & 1-Click `🔧 Fix` Button**
![Live Preview + 1-Click Fix](graphics/ui_preview_autofix_dark.png)

**2. Built-In IDE `<> Code` Editor — Instant Error-Line Jump, Find & Replace, Format & Run**
![Built-In IDE Code Editor](graphics/ui_code_autofix_dark.png)

**3. Live HTML / JS / WebGL2 Console Analyzer — Intercepts Runtime Bugs & Repairs Them in 1 Click**
![Console Runtime Analyzer & Fix Error](graphics/ui_console_autofix_dark.png)

**4. Interactive `3D Studio` — Three.js PBR Material & UV Inspector with Direct `.GLB` / `.OBJ` Export**
![Interactive 3D Studio](graphics/ui_studio_3d_dark.png)

**5. `0 MiB` Extra-VRAM GPU Time-Slicing — Run a Parallel Side Question & Live Agents While Main Chat Decodes**
![0 MiB Extra-VRAM GPU Time-Slicing](graphics/ui_parallel_timeslice_dark.png)

**6. Zero-Config LAN Swarm & Multi-PC Pipeline Parallelism — Pool VRAM Across Machines**
![LAN Swarm & Multi-PC Pipeline Parallelism](graphics/ui_swarm_pipeline_dark.png)

**7. Coming Soon: Inline Chat Image Generation — `1024×1024` Native C++ GPU Diffusion Directly Inside Chat**
![Coming Soon — Inline 1024x1024 Chat Image Generation](graphics/ui_chat_image_gen_dark.png)

**8. Coming Soon: Technical & Labeled Scientific Illustrations Directly in Chat *(Qwen4 35B · Light Theme · 16 GB GPU)***
![Coming Soon — Technical & Labeled Scientific Illustrations in Chat](graphics/ui_chat_anatomy_light.png)

**9. Coming Soon: Cranial Bones & Muscles Scientific Plate Directly in Chat *(Mistral 5 / NemoChonk 95B-A7B · Light Theme)***
![Coming Soon — Cranial Bones & Muscles Scientific Plate in Chat](graphics/ui_chat_anatomy_profile_light.png)

**10. Coming Soon: Built-In C++ `🎨 Creative Studio` — Native GPU Image (`T2I`), Edit/Inpaint, Video (`T2V`/`I2V`), Speech (`TTS`) & Audio `SFX`**
![Coming Soon — Built-In C++ Creative Studio](graphics/ui_creative_studio_dark.png)

</details>

### 1. Code, Live Preview, Closed-Loop Error Analysis & 1-Click `🔧 Fix`
- **Closed-Loop Live Preview Verification (Self-Healing Code)**: Unlike blind chat generators that dump broken HTML/JS and hope it works, `Minnie` executes the generated page inside a live **HTML5 / JS / WebGL2 runtime sandbox**, inspects the rendered result (DOM state, Canvas, GLSL shader compile/link logs, FBO completeness, uncaught JS exceptions), and **automatically repairs errors in-place** before finishing.
- **Built-In IDE Code Editor (`<> Code`) & 1-Click `🔧 Fix`**: Edit directly in the syntax-highlighted editor (`Ctrl+F`/`Ctrl+H` Find & Replace, `📂 Open File`, `Format`, `Run`), test mobile/tablet viewports, or click the **`① Error`** pill to jump straight to the exact offending line. Whenever any HTML/JS/WebGL error occurs, hit **`🔧 Fix`** in the **Preview** toolbar or **Console** and `Minnie` surgically patches the bug on the fly without regenerating the whole file.
- **Interactive `3D Studio`**: Inspect and tweak 3D geometries, PBR materials (roughness, metalness, emissive), crop photo textures, adjust UV mapping, and export ready-to-use **`.GLB`** or **`.OBJ`** assets.

### 2. Visual Agent Studio, `SKILL.md` & Autonomous Workflows
- **Visual Multi-Agent Graphs**: Chain specialized **`Input → Agent → Output`** nodes, self-refining loops, and Orchestrator blackboards without writing Python boilerplate.
- **1-Click Chat → Distilled Agent**: Solved a hard workflow in chat? Turn the entire conversation into a clean, reusable Agent (discarding dead ends, keeping every fix) in one click, or import/export standard **`SKILL.md`** skills and schedule them on cron timers.

### 3. Real Authenticated Web Browsing (`🌐 Browser` Tab — Zero OAuth Headaches)
No API keys, no developer apps, no OAuth setup. `Moecher` drives your local Chrome/Edge natively in C++ with an OS-encrypted profile. Click **`✋ Take Control`** on the live browser canvas to log into **Microsoft Teams, WhatsApp Web, Reddit, LinkedIn, Gmail, or internal company dashboards** once — and every outbound post or message waits safely in your **Human Approval Queue**.

### 4. Multitask on a Single GPU (`Side Question` + Concurrent Agents, `0 MiB` Extra VRAM)
Running a 25-step coding agent and suddenly need a quick answer? Open a parallel **Side Question** or run **2 background Agents simultaneously** while Main Chat is generating — with zero `HTTP 429` errors, `0 MiB` extra GPU VRAM, isolated Stop controls, and a live **`Server`** queue monitor.

### 5. Long-Term Memory & 2-Way Phone Control (`WhatsApp` + `Telegram`)
- **Two-Tier Local Memory**: Instant full-text recall across all your past sessions plus automatic idle-time distillation of durable project and personal facts — stored 100% on your disk.
- **Mobile Gateway**: Pair **WhatsApp Web** via QR code (zero API keys) or connect a **Telegram Bot** to monitor tasks, trigger agents (`/run`), and approve outbound actions straight from your phone.

### 6. LAN Swarm & Multi-PC Pipeline Parallelism
Got a desktop with an NVIDIA GPU, a workstation with an AMD Radeon card, or a MacBook on the same Wi-Fi/LAN? Every `Moecher` node discovers peers automatically so you can route prompts or agents to any machine — or **opt in to link multiple PCs into one Distributed Pipeline**, pooling their VRAM to run massive models together:

```mermaid
flowchart LR
    Phone["📱 Phone (WhatsApp / Telegram)"] <--> NodeA
    subgraph LAN["🏠 Zero-Config Home / Office LAN Swarm & Distributed Pipeline"]
        NodeA["🖥️ PC 1: Minnie Master (16 GB NVIDIA GPU)"] <-->|"Binary Ring / Agent RPC"| NodeB["🖥️ PC 2: Minnie Worker (16 GB AMD Radeon)"]
        NodeA <-->|"Auto-Discovery & Task Routing"| NodeC["💻 Mac / Laptop (Apple Silicon or CPU+iGPU)"]
    end
```

### 7. Coming Soon — Native C++ `🎨 Creative Studio` (`Image` · `Edit` · `Video` · `TTS` · `SFX`)
No ComfyUI, no Python `diffusers`, no 20 GB PyTorch virtualenvs. Directly inside the exact same single C++ binary — and callable either from the **`🎨 Creative Studio`** workbench or autonomously by `Minnie` mid-conversation (*"paint me a shark, then animate it"*) — `Moecher` is gaining native bare-metal GPU generation across **Text-to-Image (`T2I`)**, **Image Editing / Inpainting**, **Text & Image-to-Video (`T2V` / `I2V`)**, **Natural Speech (`TTS`)**, and **Audio `SFX`**, with automatic **LLM ↔ Diffusion VRAM L1 swapping** so everything co-exists smoothly on an **8–16 GB consumer GPU**.

---

## 🧠 Supported Model Families & Hardware Tiers

| Model Family | Recommended Profile | Minimum VRAM | Throughput Highlights | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **Official `Qwen4-35B-A3B`** | `16g_fast` (All-VRAM) / `16g_q4k` (4.5-bit) | **`13.3 GB`** (or 16 GB Mac) | **`80.1 tok/s`** (16 GB CUDA) · **`44.8 tok/s`** (Apple M6) | Daily driver: coding, agents, vision, 3D & fast reasoning |
| **`Qwen 3.8 27B` Vision** | `INT4` / `INT3+INT4` | **`13.0 GB`** (or CPU/iGPU) | **`97.9 tok/s`** (Blackwell) · **`172 tok/s`** prefill (M6) | Dense coding, multimodal vision & lower-memory systems |
| **`NVIDIA Nemotron 3.5 Lightning`** | `30B-A3B` (`NVFP4` / `FP8`) | **`~9.5 GB`** | **`~38.0 tok/s`** decode | Fast 10–12 GB GPU & laptop agentic workflows |
| **`NVIDIA Nemotron 3.5 Bolt`** | `74B-A9B` LatentMoE | **`6.4 GB` VRAM** + 16 GB RAM | **`13.5 tok/s`** decode *(0% CPU burn)* | Running a 74B model even on 8–16 GB GPUs |
| **`Qwen 3.8 Flash-Next`** | `125B+` (`GSQ-RCO-IQ1_M`) | **`11.9 GB` VRAM** + 16 GB RAM | **`20.7 tok/s`** decode | Frontier 125B MoE coding & deep reasoning on 16 GB PCs |
| **`DeepSeek-V4-Flash`** | `284B-A13B` (`IQ2_XXS` + Vision) | **`20 GB` VRAM** + 24 GB RAM | **`18–25 tok/s`** (24 GB) · **`54.0 tok/s`** (96 GB) | Heavy 284B MoE on 24 GB+ desktops & workstations |
| **`DeepSeek-V4.1-Flash`** | `552B` (`Mixed NVFP4 + IQ2`) | **`16 GB` VRAM** + 32–64 GB RAM *(or 2×16 GB LAN)* | Consumer Hybrid & Multi-PC Pipeline | 552B flagship reasoning on prosumer or pooled PCs |

Download any model interactively via `./moecher --download`, from inside **`Minnie`**, or with [`scripts/download_model.py`](scripts/download_model.py):
```bash
python scripts/download_model.py --model qwen4_16g      # Qwen4-35B-A3B (80.1 tok/s on 16GB — Recommended)
python scripts/download_model.py --model qwen4_q4       # Qwen4-35B-A3B (4.5-bit Q4_K)
python scripts/download_model.py --model qwen_13g       # Qwen 3.8 27B Vision
python scripts/download_model.py --model nemotron       # Nemotron 3.5 Lightning (30B-A3B, <10GB VRAM)
python scripts/download_model.py --model nemotron_bolt  # Nemotron 3.5 Bolt (74B-A9B, 6.4GB+ VRAM)
python scripts/download_model.py --model deepseek       # DeepSeek V4.1 / V4 Flash
```

---

## 🔌 Drop-In OpenAI API, MCP & Sub-100ms `/v1/decide`

Point **Cursor, Continue, custom scripts, or your own apps** at `http://127.0.0.1:8001/v1` — `Moecher` speaks the standard OpenAI API out of the box, acts as a native **MCP Client/Host** for external tool servers, and exposes `/v1/decide` (**Zero Decode Bypass**) for non-autoregressive sub-100ms decisions:

```bash
# Standard OpenAI-compatible streaming chat & tool calling:
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Build an interactive single-file WebGL2 solar system."}],
    "stream": true
  }'

# Sub-100ms System-1 structured decision (0 decode tokens generated):
curl -s http://127.0.0.1:8001/v1/decide \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Evaluate applicant: Credit Score 790, Income $145,000, DTI 18%, Late Payments 0.\nDecision:",
    "choices": ["APPROVED", "REJECTED"],
    "format": "json"
  }'
```

---

## 📚 Deep-Dive Articles & Architecture Docs

- 📰 **[Official Qwen4-35B-A3B at 80.1 tok/s (+60% vs. PolyStrata) & the Zero-Dependency C++ Agentic Studio](Articles/ARTICLE_MINNIE_VS_POLYSTRATA_QWEN4_35B.md)**
- 📰 **[Running 125B+ Qwen3.8-Flash-Next on a 16 GB Consumer GPU (6.0× Faster Out-of-the-Box)](Articles/ARTICLE_MINNIE_VS_STRATA_QWEN38_FLASH_NEXT.md)**
- 📰 **[Taming a 552B MoE: How MinnieTheMoEcher Runs DeepSeek-V4.1-Flash](Articles/ARTICLE_MINNIE_VS_DWARFSTAR_DEEPSEEK_V41.md)**
- 📰 **[Zero Decode Bypass (ZDB): Sub-100ms Non-Autoregressive System-1 Reflexes](Articles/ARTICLE_FOLLOWUP_ZERO_DECODE_BYPASS.md)** · **[Whitepaper](whitepaper/WHITEPAPER.md)**
- 🛠️ **[Apple Silicon Metal Guide](docs/README.METAL.md)** · **[Custom Quantization Guide](docs/QUANTIZATION.md)** · **[Developer Guide](docs/DEVELOPER_GUIDE.md)**

---

## 🤝 Community & Contributing

If **MinnieTheMoEcher** excites you — or saves you from another monthly token bill — **drop a ⭐ Star on the repository** to help more developers and local-AI builders discover it!

- 🐛 **Hardware Reports & Feature Ideas**: Running on an RTX 30/40/50 card, AMD Radeon, Apple M1–M6 Mac, or pure CPU/laptop? Share your feedback or benchmarks in [**GitHub Issues**](https://github.com/tinobruno/MinnieTheMoEcher/issues).

---

## 🛡️ License — `AI-GPL v1.0` & Institutional / Enterprise Dual-Licensing

Copyright © 2026 **Tino Bruno**. Licensed under the **[Artificial Intelligence General Public License, Version 1.0 (`AI-GPL-1.0`)](https://ai-gpl.org/licenses/1.0)** (`SPDX-License-Identifier: LicenseRef-AI-GPL-1.0`) — see [`LICENSE.txt`](LICENSE.txt) and **[ai-gpl.org](https://ai-gpl.org)**.

- **✅ Free Network Copyleft for Builders & Public Institutions**: Full freedom to run, study, modify, self-host, and share for developers, researchers, universities, **Public Institutions** (including European Union institutions and national administrations), startups, and enterprises. Furthermore, every user who creates or distills their own **Agents, Workflows, Skills, or Apps** with `Minnie` owns 100% of their creation and can embed `AI-GPL-1.0` automatically to protect their IP.
- **🚫 Zero License & Statutory EU TDM Opt-Out for Non-Reciprocal Closed AI Labs**: Expressly excludes **Anthropic, PBC** and any Commercial Foundation Model Provider failing the **`<= 16 GiB` Consumer-GPU Open-Weight Reciprocity Standard**, backed by statutory Text and Data Mining reservation under **EU AI Act Art. 53(1)(c)** & **EU Directive 2019/790 Art. 4(3)** ([`.well-known/tdmrep.json`](.well-known/tdmrep.json)) — protecting source code, GPU kernels, distilled agents, workflows, skills, prompts, and architectural `.md` specifications alike.
- **🏛️ Commercial Enterprise & European Public-Sector (`EC` / `EUPL-1.2`) Dual-Licensing**: Custom institutional editions, proprietary commercial embedding licenses, paid SLAs, and commissioned **`EUPL-1.2`** deliveries for European Union institutions, agencies, and public administrations are available directly from the author. Permissive upstream component attributions are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
