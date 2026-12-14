# MinnieTheMoEcher — Engineering Roadmap & TODO

This roadmap tracks active architecture, quantization-quality, hardware-optimization, and agentic-platform milestones across **NVIDIA CUDA (Blackwell / Ada / Ampere)**, **AMD ROCm/HIP**, and **Apple Silicon Metal (M1–M6)**.

> [!IMPORTANT]
> **Core Quality Principle ("Never Ship Fast-but-Stupid"):**
> Raw `tok/s` from aggressive ultra-low-bit quantization is meaningless if reasoning, coding precision, or structured tool-calling degrades. Because we already observe noticeable accuracy trade-offs in `Qwen4-35B-A3B 16g_fast` (`3.43 bpw`), **no `~2.1-bit` Compact pack for 8 GB / 12 GB GPUs will be released until our teacher-forced KL / perplexity / task-accuracy harness is in place and passes strict quality gates.**

---

## Completed Milestone — `v2.10` Apple Silicon Metal Parity & Qwen4 Optimization (`2026-12-13`)

- [x] **Merge `master` & `origin/develop` (`v2.10`) onto `porting/metal`** with full macOS arm64 Web UI, embedded assets, and Metal shader pipeline (`scripts/embed_web.py`).
- [x] **Native Apple Silicon Metal support for 4 new frontier MoE/Hybrid model families** (16/16 `./build/test_metal` suites passing):
  - [x] **Qwen4 Family (`Qwen4-35B-A3B`)**: 4-stream Hyper-Connections, Layer-1 `10.73 GiB` zero-VRAM MMap PLE N-gram memory, 30 Gated DeltaNet (GDN) linear-recurrence layers, 10 Sparse Attention (QSA) layers (`4×` block-pooled indexer + 3D M-RoPE + 27-block ViT vision tower), 3-Tier 256-expert (`top-8`) MoE (`100%` All-VRAM Zero-Sync on 24 GB UMA), and native 1-layer NextN MTP speculative decoding (`blk.40`).
  - [x] **Qwen4-Exp (`Qwen3.8-Flash-Next`) & `DFlash2`**: Gated Residual (GR) streams, GDN linear recurrence with rollback slots, and `DFlash2` parallel multi-token block speculative drafter on Metal.
  - [x] **NVIDIA Nemotron-3.5 / Bolt (`Nemotron-H`)**: Hybrid Mamba-2 SSM recurrence + rollback slots, NoPE FP8 GQA attention, and binned `NVFP4` & `IQ2_XXS` ReLU² MoE kernels on Metal.
  - [x] **DeepSeek-V4.1-Flash**: Sinkhorn Hyper-Connections, Engram memory, Dual-Cache Online-Softmax Multi-Head Latent Attention (MLA) + Top-K block indexer, FP8 `E8M0` `matmul2d`, and Mixed Hot (`MXFP4`) / Cold (`IQ2_XXS` + `Q2_K`) MoE on Metal.
- [x] **Lossless Fast MTP Draft Head & Multi-Slot Recurrent Snapshots (Apple M6)**:
  - [x] On-GPU `Q8_0 -> Q4_0` (`272.8 MiB`, `99.96%` cosine similarity, full `248,320` vocab) & `Q8_0 -> Q2_K` (`159.1 MiB`) draft-head transcoding allocated strictly from post-expert spare UMA (`0.00%` quality loss — verified against exact `540 MB` `Q8_0` target LM head).
  - [x] Cut MTP draft latency by `1.50×` (`4.59 ms -> 3.06 ms/cycle`), pushing lossless `3.43`-bit decode on Apple M6 to **`40.15–44.79 tok/s`** (`37.6–39.7 tok/s` at `4K` context).
  - [x] Register-direct `m=1` Trunk recurrent snapshots (`63.1 MiB`) + compact `128`-thread `m4` MoE verification tiles for zero-re-advance `--mtp-k 2` rollback.
- [x] **Large-Chunk Hardware `matmul2d` Prefill & GQA-8 QSA FlashAttention (Apple M6)**:
  - [x] `MAX_PREFILL_CHUNK = 1024`, workspace-amortized `Q8_0 -> BF16` + barrier-free `64×64` `bfloat × bfloat -> float` `matmul2d` dense projections.
  - [x] Grouped on-GPU sorted `bfloat × bfloat -> float` `matmul2d` routed MoE prefill (`M >= 64`) with fused SRAM dequantization & SwiGLU.
  - [x] Column-parallel `512`-threadgroup zero-barrier GDN recurrence (`M >= 16`) and `8 KB`-SRAM GQA-8 KV-sharing QSA FlashAttention + `M`-batched sparse indexer.
  - [x] Boosted `1K–4K` prefill by **`2.2–2.4×`** (`232–253 tok/s` -> **`514–563 tok/s`**, cutting `4K` TTFT from `17.4 s` to `7.8 s`).

---

## Priority 1 — Quantization Accuracy Audit & `16g_fast v2` (Mandatory Gate!)

> **Why this comes first:** We are not satisfied enough with the current `Qwen4-35B-A3B 16g_fast` (`3.43 bpw`, `IQ3_XXS` gate/up + `IQ2_XS` down) accuracy on hard reasoning/coding tasks. Before going lower in bits for 8 GB or 12 GB GPUs, we must measure, diagnose, and raise our quantization fidelity floor.

- [ ] **Build Automated Teacher-Forced Quality & KL Harness (`tools/eval_quant_quality.py`)**
  - [ ] Evaluate any quantized pack against `BF16` / `Q8_0` / `16g_q4k` teacher-forced logits over `>= 5,000` tokens spanning Python/C++/Rust code, math proofs, `<think>` chains, and JSON tool calls.
  - [ ] Report **Mean KL-divergence**, **p99 KL-divergence**, **Top-1 / Top-5 logit agreement**, **Perplexity**, and deterministic **MinnieBench coding/reasoning pass rates**.
- [ ] **Diagnose & Fix `16g_fast` (`3.43 bpw`) Accuracy Bottlenecks**
  - [ ] Measure per-tensor sensitivity: verify how much KL error comes from `ffn_down_exps` (`IQ2_XS`, `2.31 bpw`) vs `ffn_gate_exps`/`ffn_up_exps` (`IQ3_XXS`, `3.06 bpw`) and from boundary layers (`blk.0..3`, `blk.36..39`).
  - [ ] Upgrade `imatrix` calibration dataset quality and token count in `scripts/quantize_qwen4.py` (balanced code + reasoning + tool-use + multilingual activations, outlier clipping analysis).
  - [ ] Prototype **Frequency-Guided Mixed Precision** using `expert_freq.bin`: allocate higher bit-widths (`IQ3_S` / `Q4_K` / `IQ4_XS`) to the hottest ~15–20% routed experts and sensitive `ffn_down_exps` layers while compressing rarely activated tail experts.
  - [ ] Evaluate **Hadamard / Incoherence Rotation** and **Hessian-aware (GPTQ / LDLQ / Trellis VQ) block compensation** so 2–3 bit expert grids stop losing outlier channel information.
- [ ] **Ship `16g_fast v2` (`<= 10.05 GiB` `experts.bin`)**
  - [ ] Must still fit 100% in L1 VRAM on 16 GB discrete GPUs and 24 GB Apple Silicon, with a verified reduction in Mean/p99 KL-divergence vs `16g_fast v1`.

---

## Priority 2 — `12 GB` / `8 GB` Compact Expert Profile (`12g_compact`, `~2.15–2.45 bpw`) — *Gated on Priority 1*

### Why a Compact Profile Matters for Hardware
- On `Qwen4-35B-A3B`, non-expert VRAM (`3.19 GiB` dense `Q8_0`/`BF16` trunk + MTP + `~0.7 GiB` KV/GDN/workspace; embeddings & `10.73 GiB` PLE already use `0 MiB` VRAM) leaves **`~7.0–7.7 GiB` of L1 Expert VRAM budget on a 12 GB GPU** (RTX 4070 / 4070 Super / 5070 / 3060 12 GB):
  - `16g_fast` (`10.04 GiB` experts) fits only **~68–75%** in L1 VRAM on 12 GB, spilling ~2.5–3.1 GiB to Host RAM over PCIe.
  - A **`~7.7–7.8 GiB` (`~2.15–2.25 bpw`) `12g_compact` expert pack** keeps `100%` of the `Q8_0`/`BF16` dense trunk + shared experts + `Q8_0` LM head untouched while bringing **12 GB GPUs to ~91–100% L1 VRAM residency** (`~96%+` runtime hit rate via `expert_freq.bin` ranking, cutting PCIe misses `4–5×`), and gives **Apple Silicon 24 GB** a `~1.29×` expert-bandwidth decode boost (`~50+ tok/s` with MTP).
  - On **8 GB GPUs**, it increases L1 + Pinned-RAM hot-expert coverage and cuts Tier-2.5/SSD pressure.

### Strict Go / No-Go Checklist
- [ ] **Define hard accuracy acceptance thresholds** from Priority 1 (maximum permissible Mean KL & Perplexity delta vs `16g_q4k`, plus 0 regressions on multi-step coding, instruction following, and tool-call JSON validity).
- [ ] **Explore accuracy-preserving `~2.15–2.45 bpw` expert quantization schemes** (never naive uniform `Q2_K` across all experts):
  - [ ] Keep `resident.bin` (`Q8_0` dense attention/GDN, `BF16` Hyper-Connections/routers, `Q8_0` shared experts, `Q8_0` LM head) **100% uncompromised**.
  - [ ] Benchmark `IQ2_XXS` / `IQ2_XS` / Trellis-VQ with `imatrix` v2 + hot-expert `IQ3_XXS` protection (`expert_freq.bin` Pareto bit budget targeting `7.6–7.8 GiB` total `experts.bin`).
- [ ] **Benchmark on 12 GB & 8 GB Discrete GPUs + 16 GB / 24 GB Apple Silicon**:
  - [ ] Verify L1 VRAM residency %, PCIe bandwidth, `tok/s`, and full quality suite.
  - [ ] **Abort or raise bit-budget (e.g. `2.5–2.7 bpw` hybrid tier)** if `~2.15 bpw` fails the reasoning/coding quality gate.

---

## Priority 3 — Apple Silicon Metal Next-Wave Performance & Ecosystem

- [ ] **Push `1K–32K` Metal Prefill from `~560 tok/s` toward `950–1,100+ tok/s` (Without Lowering Precision)**
  - [ ] Implement multi-query (`4 tokens × 8 GQA heads = 32×32`) `matmul2d` FlashAttention-2 for dense QSA prefill prefixes (`pos < 2048`) to cut KV cache SRAM/DRAM reads another `4×` (`32×` total vs per-head decode).
  - [ ] Evaluate `MAX_PREFILL_CHUNK = 2048` on `>= 24 GB` Apple Silicon Macs.
  - [ ] Overlap `stage_ple_rows_qwen4_family` CPU page-gather / `MADV_WILLNEED` asynchronously with chunk `c - 1` GPU execution so cold `ple_ngram.bin` pages never stall `1K–4K` TTFT.
- [ ] **Cross-Model Apple Silicon Metal Benchmarks & Tuning**
  - [ ] Benchmark & profile `Qwen3.8-Flash-Next` (`DFlash2` block speculative decoding) on Apple M6.
  - [ ] Benchmark & profile `Nemotron-3.5 / Bolt` (`Mamba-2` + `NVFP4`/`IQ2_XXS` ReLU² MoE) on Apple M6.
  - [ ] Benchmark & profile `DeepSeek-V4.1-Flash` (Dual-Cache MLA + Engram + Mixed `MXFP4`/`IQ2_XXS` MoE) on Apple M6.
- [ ] **Merge `porting/metal` back into `develop` / `master`** after cross-platform CI verification on CUDA (`sm_86`, `sm_89`, `sm_120`), AMD ROCm, and macOS Metal.

---

## Priority 4 — Full Agentic AI Platform: Composable Agent Nodes, Orchestrators, Scheduler & Public Agent Hub *(Implemented `2026-12-14`)*

> **Goal:** Evolve `MinnieTheMoEcher` from a single-session coding/chat assistant into a complete local runtime for building, scheduling, and sharing full **Agentic Applications**.

### 4.1 Agent Node & Self-Iterating Loop Definition (`Input → Agent → Output`)
- [x] **First-Class `Agent` Node Specification (`.moecher-agent.json`)**
  - [x] Define every **Agent** as a modular execution node with explicit **`Input`** and **`Output`** contracts (text, structured JSON schema, workspace file/artifact references, and state bindings), paired with its system/task prompt, operational mode, allowed toolset, and model sampling profile.
- [x] **Self-Iterating Agents (`Output → Own Input` Feedback Loops)**
  - [x] Support recurrent self-connections where an Agent feeds its own output (alongside tool/preview/test feedback) back as the input to its next cycle, enabling autonomous iterative refinement, continuous monitoring, and self-correcting loops.
  - [x] Enforce explicit loop-termination predicates (goal-satisfaction check, orchestrator approval, convergence threshold, max-iteration cap, and wall-clock/token budgets) so self-iterating loops never spin unboundedly.

### 4.2 Multi-Agent Graphs, Orchestrator Agents & Agentic Applications
- [x] **Inter-Agent Wiring & Composable Workflows (`.moecher-app.json`)**
  - [x] Connect Agents to other Agents in directed pipelines and cyclic graphs (chaining, conditional branching, fan-out / fan-in) to compose end-to-end **Agentic Applications**, with a visual node-graph builder & inspector in the Web UI.
- [x] **Orchestrator Agents & Shared Global State**
  - [x] Support **Orchestrator Agents** that decompose high-level objectives, dynamically dispatch sub-tasks and context payloads from one worker Agent to another, evaluate intermediate outputs, and steer retries or escalation paths.
  - [x] Provide a persistent, transactional **Global Application State** (structured JSON blackboard + shared workspace artifacts and execution ledger) readable and mutable by authorized Orchestrators and Agent nodes across steps and runs.
- [x] **Local GPU Multi-Agent Execution Engine**
  - [x] Deterministic runtime dispatcher that multiplexes multiple Agent nodes over the local inference engine (reusing pinned system/prefix KV snapshots on agent switches) with live per-node telemetry, state-diff inspection, and stop/session-inspect controls.

### 4.3 Saved-Chat → `Agent` Distillation & Public Agent Repository
- [x] **Multi-Turn Trajectory Compaction ("Convert Chat to Agent")**
  - [x] One-click action on any saved chat session that distills the entire multi-turn interaction — compacting the initial prompt together with every user correction, visual/logic refinement, bug fix, and verified constraint while discarding dead-end detours — into a clean, reusable **Agent** definition and master prompt (editable before saving).
- [x] **Agent Packaging, Title, Thumbnail & Gallery**
  - [x] Configure each Agent (or multi-agent Application) with a custom **Title**, **Thumbnail** (uploaded image or one-click snapshot from the Live Preview / 3D Studio canvas), description/tags, `Input`/`Output` ports, and tool/sampling presets.
  - [x] Card-based **Agent Gallery** in the Web UI to launch an Agent in one click, adapt/remix its distilled prompt, wire it as a node inside an **Agentic Application**, or attach it to the **Scheduler**.
- [x] **Public Agent Repository (Publish, Discover & Adapt)**
  - [x] Publish Agents and multi-agent Applications to — and browse, search, download, and adapt them from — a shared public community repository (GitHub / Hugging Face / registry index).
  - [x] Enforce automatic pre-publish **secret, PII, and local-path scrubbing** and safe-by-default sandbox permissions when importing community Agents (requiring explicit user opt-in before granting host shell or external path access).

### 4.4 Agent & Agentic Application Scheduler
- [x] **One-Shot (*Una Tantum*) & Recurring Schedule Engine**
  - [x] Schedule any prompt, standalone/self-iterating **Agent**, or full multi-agent **Agentic Application** to run at specific dates/times (*una tantum*) or on recurring intervals / cron expressions, persisted across server restarts.
  - [x] Safe GPU execution arbitration: queue scheduled runs cleanly behind active interactive streams without KV-cache contention, with configurable missed-run catch-up, timeout, and iteration caps.
- [x] **Web UI Scheduler Console & Run History**
  - [x] Dedicated panel to create, edit, pause/resume, delete, and *"Run Now"*-test scheduled Agents/Applications, bind initial `Input` / `Global State` parameters, and inspect past execution traces and produced outputs.

### 4.5 Node Result Inspection, UI Preview & Non-Blocking OAuth Publishing Queue
- [x] **Per-Node Output Inspection & Rich UI Preview Integration**
  - [x] Display each selected Agent / Graph Node's latest received `Input`, full `Final Output`, duration, and status directly inside the Node Detail Inspector and Agent cards.
  - [x] One-click **`Open in Preview ↗`** action rendering HTML/WebGL outputs live or formatting Markdown/JSON deliverables into an interactive document view with per-draft copy controls inside Minnie's **Live Preview** tab.
- [x] **Declarative `oauth_capabilities` Agent Property & `queue_oauth_action` Built-In Tool**
  - [x] Configure Agents with declarative OAuth publishing capabilities (`reddit`, `github`, `x`, `linkedin`, `discord`, `slack`, `custom_oauth2`) without embedding credentials or tokens in shareable `.moecher-agent.json` manifests.
  - [x] Built-in `queue_oauth_action` tool allowing Agents to enqueue outbound posts, comments, or issues non-blockingly so multi-agent workflows and scheduled batch runs never stall waiting for interactive logins.
- [x] **Human-in-the-Loop Outbound Approval Queue, DPAPI Token Vault & PKCE OAuth2 Commit**
  - [x] Dedicated **Approval Queue** inbox in Agent Studio to review, edit inline, reject, manually copy-and-open, or batch-commit queued actions with configurable rate-limit pacing.
  - [x] Just-in-time OAuth2 Authorization Code + `S256` PKCE loopback flow (`/api/oauth/callback`) with local OS-encrypted token storage (Windows DPAPI `CryptProtectData`) and automatic `refresh_token` renewal.

---

## Priority 5 — Interactive Live Agent Browser, Distilled Two-Tier Memory, Unified Agent/`SKILL.md` Runtime & Mobile Gateway *(Implemented `2026-12-14`)*

> **Goal:** Surpass cloud/Python agent harnesses (such as Hermes Agent) inside Minnie's single zero-dependency C++ binary — giving users human-friendly browser-session authentication (zero OAuth developer setup), live remote browser takeover, two-tier memory distilled from saved chats, unified Agent/`SKILL.md` invocation, and two-way mobile control via WhatsApp & Telegram.

### 5.1 Interactive Live Agent Browser (`🌐 Browser` Tab + Remote Canvas Takeover + Zero-OAuth Login)
- [x] **Native C++ Chrome DevTools Protocol (CDP) Browser Engine & Persistent Encrypted Profile**
  - [x] Drive pre-installed Microsoft Edge / Chrome over loopback WebSocket CDP (`127.0.0.1`) with zero Node.js/Playwright dependencies, backed by an isolated persistent profile (`%LOCALAPPDATA%\MinnieTheMoEcher\agent_browser_profile`, cookies OS-encrypted via Windows DPAPI).
  - [x] Upgrade `fetch_url` headless DOM fallback (`src/tool_exec.hpp`) to automatically trigger rendered browser extraction not only on empty responses, but also on HTTP `403`/`429` blocks and empty JS-shell SPAs.
- [x] **Live Remote Browser Canvas & 1-Click Human Takeover (`✋ Take Control`)**
  - [x] Dedicated **`🌐 Browser`** tab in Minnie's right-hand workbench streaming live browser frames (`Page.captureScreenshot`) into an interactive `<canvas>` accessible both locally and remotely over Web UI.
  - [x] Forward mouse clicks, scroll wheel, and keyboard input (`Input.dispatchMouseEvent` / `Input.dispatchKeyEvent`) during **Take Control** mode so users can sign into **Microsoft Teams**, **WhatsApp Web** (QR scan), **Reddit**, **LinkedIn**, **X**, or corporate SSO once and stay signed in across Agent & Scheduler runs.
  - [x] Automatic login / 2FA / verification handoff: whenever a site presents a login screen, 2FA prompt, or verification gate, Minnie pauses and hands control to the user in **`🌐 Browser`** (never attempting to bypass gates).
- [x] **Unified `browser_action` Tool & Approval-Gated Outbound Submit**
  - [x] Built-in `browser_action` tool (`navigate`, `snapshot`, `click`, `type`, `scroll`, `wait`, `request_user_takeover`) returning compact numbered interactive DOM/Accessibility element refs (`[1]`, `[2]`...).
  - [x] **Outbound Submit Safety Gate:** Clicking final `Send` / `Post` / `Publish` buttons on external social/chat apps routes drafts through the **Approval Queue** (`provider: "browser_session"`) unless targeting an explicitly pre-approved self-notification recipient.

### 5.2 Two-Tier Memory Built on Saved Chats (Episodic Recall + Distilled Global Memory)
- [x] **Tier 1 — Episodic Saved-Chat Search (`search_past_chats` Tool)**
  - [x] Fast in-memory `mtime`-invalidated BM25 full-text index across `sessions/*.json`, allowing Minnie and Agents to search and quote past conversations, code fixes, and technical decisions on demand.
- [x] **Tier 2 — Distilled Global Memory (`memory/global_memory.json` + Idle-GPU Distiller + UI Inspector)**
  - [x] Incremental **Global Memory Distiller** that consolidates newly created/updated saved chats (on demand or automatically while the GPU is idle) into durable, deduplicated facts across *User Profile & Hardware*, *Active Projects*, *Preferences*, and *Lessons/Corrections* — each linked back to its source chat session.
  - [x] Dedicated **Memory** panel in Agent Studio to inspect, search, toggle, pin, edit, add, or delete distilled facts, plus compact system-context injection across Chat and Agent runs.

### 5.3 Unified Agent Auto-Discovery in Chat, Isolated Subagent Delegation & `SKILL.md` Compatibility
- [x] **Progressive-Disclosure Saved-Agent Catalog & `invoke_agent` Tool**
  - [x] Expose a compact 1-line `title + description` catalog of saved **My Agents** in Agentic Mode so Minnie can either consult a saved Agent's distilled `master_prompt` recipe on demand (`mode: "consult_recipe"`) or delegate heavy multi-step research/work into an isolated child context window (`mode: "execute_subagent"`) without bloating the main 32K KV cache.
- [x] **Open `SKILL.md` (`agentskills.io`) 1-Click Import & Export**
  - [x] Import any `SKILL.md` file (YAML frontmatter + Markdown instructions) directly as a Minnie Agent, and export any scrubbed Minnie Agent as a portable `SKILL.md` file compatible with Claude Code, Codex, Gemini CLI, and Cursor — unifying Agents and Skills under a single primitive.

### 5.4 Mobile Notifications & Two-Way Messaging Gateway (WhatsApp Web + Telegram)
- [x] **WhatsApp Web Persistent Browser Bridge & Native C++ Telegram Bot Gateway**
  - [x] Zero-API-key **WhatsApp Web** pairing inside Minnie's persistent **`🌐 Browser`** profile (QR-code link once -> send alerts/digests to allowlisted Self-Chat or contact), paired with a native C++ **Telegram Bot** HTTPS gateway (DPAPI-encrypted token + strict `chat_id` allowlist).
- [x] **Built-In `send_notification` Tool, Event Alerts & Two-Way Mobile Remote Control**
  - [x] Push mobile notifications on scheduled job completion, Approval Queue drafts, or Browser Takeover requests, plus `send_notification` tool for scheduled mobile digests.
  - [x] Allowlisted inbound mobile commands (`/status`, `/agents`, `/run <agent>: <input>`, `/queue`, `/approve <n>`, `/reject <n>`, and direct GPU chat) to monitor and control Minnie remotely from your phone.




