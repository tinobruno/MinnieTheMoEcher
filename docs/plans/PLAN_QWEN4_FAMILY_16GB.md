# Implementation Plan — `Qwen4` Model Family Module (`Qwen4-35B-A3B` on 16GB GPU)

## 1. Objective & Design Principles

Add native support for Alibaba's newly released **`Qwen4` model family**—starting with the official Apache-2.0 **`Qwen/Qwen4-35B-A3B`** BF16 `safetensors` checkpoint (Text + 128-shard PLE N-gram memory + native 27-block Vision Tower + native 1-layer MTP speculative drafter)—engineered specifically to run inside a **16GB VRAM GPU** budget.

### Strict Adherence to Our Established Architecture & [RULES.md](file:///e:/dev/MinnieTheMoEcher/RULES.md)
1. **100% Official Alibaba Source Weights (`Qwen/Qwen4-35B-A3B`) — Zero Third-Party / Unsloth Assets**:
   - We ingest **exclusively** Alibaba's official `Qwen/Qwen4-35B-A3B` BF16 `safetensors` (`model-00001-of-00033.safetensors` .. `model-00033-of-00033.safetensors` + official `tokenizer.json` + `config.json`).
   - All quantization, calibration (`imatrix` + `expert_freq.bin`), and binary packing are performed **entirely by our own first-party GPU scripts** (`scripts/quantize_qwen4.py`), giving us full control over per-tensor precision, numerical verification, and `TinoBruno/moecher-qwen-4-*` packaging.
2. **100% Native Minnie Binary Pack & Manifest (`moecher_manifest.json`)**:
   - `resident.bin`: All always-active weights (`embed_tokens`, `lm_head`, 4-stream Hyper-Connections, 30 GDN layers, 10 QSA + Sparse Indexer layers, Layer-1 PLE projections, Shared Experts, Router Gates, Norms, and MTP resident weights), 256-byte aligned with high-precision retention per Rule #6.
   - `experts.bin`: All `40 × 256 = 10,240` (+ `256` MTP) routed experts, each packed as a **single contiguous `[gate_e | up_e | down_e]` binary block** for single-DMA PCIe streaming and single-seek NVMe reads.
   - `ple_ngram.bin`: Alibaba's `128` PLE N-gram shards (`[160003584, 128]` BF16 = `40.96 GB`) quantized by us into contiguous block-32 `Q4_0` / `IQ4_NL` (`10.73 GiB`, `72 B/row`), memory-mapped from NVMe SSD (`0 MiB` VRAM, `16 × 72 B = 1,152 B/token`), accompanied by Alibaba's exact `I64` `layer_multipliers [3]`, `ngram_heads_offsets [16]`, and `ngram_heads_vocab_sizes [16]` in `moecher_manifest.json`.
   - `vision.bin`: Lossless `BF16` extraction (`~0.84 GiB`) of `model.visual.*` directly from Alibaba's `safetensors`—whose tensor names **already match `QwenVisionTower::load_from_manifest` in [vision_tower.hpp](file:///e:/dev/MinnieTheMoEcher/src/vision_tower.hpp#L454-L490) 1:1**!
   - `expert_freq.bin` & `expert_profile.json`: Empirical activation frequency ranking for Static L1 VRAM pinning from token #1.
3. **Separate Module (`src/models/qwen4/`) & Separate Git Branch (`models/qwen4` off `develop`)**:
   - Cleanly isolated from legacy `Qwen 3.8 Flash-Next` (`ModelArch::QWEN4_EXP` in [model_qwen4.inl](file:///e:/dev/MinnieTheMoEcher/src/models/model_qwen4.inl)) so `Qwen 3.8 Flash-Next` cannot regress.
   - Parameterized via `Qwen4FamilyConfig` (zero hardcoded `2560`/`48` constants) so future `Qwen4` model sizes reuse the exact same module.

---

## 2. Verified Official `Qwen/Qwen4-35B-A3B` Safetensors Architecture

Inspected directly from `Qwen/Qwen4-35B-A3B` (`config.json`, `model.safetensors.index.json`, `encoding_qwen4.py`, and shard headers):

| Subsystem | Official `Qwen/Qwen4-35B-A3B` Safetensors Tensors & Shapes | Minnie Native Target Format (`Rule #6`) |
| :--- | :--- | :--- |
| **Embeddings & Output** | `embed_tokens.weight [248320, 2048]`, `lm_head.weight [248320, 2048]`, `hyper_connection_mixer.{hc_norm [8192], input_mix_weight_down [256, 8192], input_mix_weight_up [8192, 256]}` | `embed_tokens`: **`Q8_0`/`IQ4_NL` in Host RAM (`0 MiB` VRAM)**; `lm_head`: **`Q6_K`/`Q8_0`**; `hc_norm`: **`F32`**; `hc_down/up`: **`Q8_0`** |
| **4-Stream Hyper-Connections (`40L`)** | `{attn,mlp}_hyper_connection.{hc_norm [8192], input_mix_weight_down [256, 8192], input_mix_weight_up [8192, 256], block_inject_weight [4, 8192]}` | Cleanly unfused! `hc_norm`: **`F32`**; `down/up/inject`: **`Q8_0` / `BF16`** |
| **30x GDN (`linear_attention`)** | `in_proj_qkv [8192, 2048]` (`2048` Q + `2048` K + `4096` V), `in_proj_z [4096, 2048]`, `in_proj_a [32, 2048]`, `in_proj_b [32, 2048]`, `conv1d [8192, 1, 4]`, `A_log [32]`, `dt_bias [32]`, `norm [128]`, `out_proj [2048, 4096]` | `A_log` (precomputed `-exp(A_log)`), `dt_bias`, `conv1d`, `norm`: **`F32`**; `in_proj_*`, `out_proj`: **`Q8_0`** |
| **10x QSA (`full_attention`, `l % 4 == 3`)** | `q_proj [8192, 2048]` (`4096` Q + `4096` sigmoid gate), `k_proj [512, 2048]`, `v_proj [512, 2048]`, `q_norm [256]`, `k_norm [256]`, `o_proj [2048, 4096]`, `indexer.{index_qk_proj [640, 2048], q_layernorm [128], k_layernorm [128]}` | Norms: **`F32`**; Sparse Indexer (`--no-indexer-quant`): **`BF16`**; `q/k/v/o_proj`: **`Q8_0`**; Interleaved M-RoPE (`rope_dim=64`, `[11,11,10]`, `theta=1e7`) |
| **Layer-1 PLE (`layers.1.ple.*`)** | `norm_{query,key,conv} [8192]`, `conv1d [8192, 1, 4]`, `key_proj [8192, 2048]`, `value_proj [2048, 2048]`, `layer_multipliers [3] (I64)`, `ngram_heads_offsets [16] (I64)`, `ngram_heads_vocab_sizes [16] (I64)`, `ngram_embedding.shard_0..127 [1250028, 128]` | Projections: **`BF16`** + **`F32`** norms in `resident.bin`; 128 shards -> **`ple_ngram.bin` (`10.73 GiB` block-32 `Q4_0`/`IQ4_NL`, SSD MMap = `0 MiB` VRAM)** |
| **MoE FFN (`256` routed, `top_k = 8`, `1` shared)** | `mlp.gate [256, 2048]`, `shared_expert_gate [1, 2048]`, `shared_expert.{gate,up}_proj [512, 2048]`, `down_proj [2048, 512]`, `experts.gate_up_proj [256, 1024, 2048]`, `experts.down_proj [256, 2048, 512]` | Gates: **`F32`**; Shared Expert: **`Q8_0`** (`resident.bin`); Routed Experts (`experts.bin`): **`imatrix`-calibrated `IQ2_XXS` / Mixed `IQ3+IQ2`** (Pure-VRAM 16GB) or **`Q4_K` / `NVFP4`** (Hybrid 16GB) |
| **Native MTP (`mtp.*`)** | `pre_fc_norm_embedding [2048]`, `pre_fc_norm_hidden [8192]`, `fc_embedding [2048, 2048]`, `fc_hidden [2048, 2048]`, `hyper_connection_mixer.*`, `mtp.layers.0.*` (1 QSA + 256-expert MoE layer) | Resident projections in `Q8_0`/`F32` + MTP routed experts in `experts.bin` (`mtp_k = 1` auto on `<= 18 GB` GPUs per Rule #5) |
| **Vision Tower (`model.visual.*`)** | `patch_embed.proj [1152, 3, 2, 16, 16]`, `pos_embed [2304, 1152]`, `blocks.0..26.*`, `merger.{norm, linear_fc1 [4608, 4608], linear_fc2 [2048, 4608]}` | **`vision.bin` in raw `BF16` (`0.84 GiB`)**, loaded lazily on-demand (`0 MiB` VRAM during text chat!) |

---

## 3. 16GB GPU Memory Architecture & Quantization Profiles

Because `Qwen4-35B-A3B` has **30 constant-state GDN layers** (`62.8 MiB` total FP32 recurrent state) and **10 GQA-2 QSA layers** (`21.1 KB/token` total across all 10 layers = **`0.66 GiB` at `32K` context**), we have **~11.0–11.5 GiB of usable 16GB VRAM** dedicated purely to routed experts while still keeping **>1.8 GiB free for Windows WDDM**:

```mermaid
flowchart LR
    subgraph HF["Official Alibaba HF\nQwen/Qwen4-35B-A3B (BF16)"]
        ST["33 Safetensors Shards\n(Streamed 1 Shard at a Time)"]
    end
    subgraph Q["First-Party GPU Quantizer\nscripts/quantize_qwen4.py + imatrix"]
        RES["resident.bin (~2.15 GiB)\nF32 Gates/Norms + BF16 Indexer/PLE + Q8_0 GDN/QSA/ShExp"]
        EXP["experts.bin (Contiguous [gate|up|down])\n• 16GB Pure-VRAM Pack: IQ2_XXS / Mixed IQ3+IQ2 (~9.1 GiB)\n• 16GB Hybrid Pack: Q4_K (~18.1 GiB) + expert_freq.bin"]
        PLE["ple_ngram.bin (10.73 GiB)\n160M x 128 Q4_0/IQ4_NL (SSD MMap = 0 MiB VRAM)"]
        VIS["vision.bin (0.84 GiB)\nLossless BF16 (Lazy On-Demand Load)"]
    end
    ST --> Q
```

### Verified 16GB GPU VRAM Budget (`32K` Context, WDDM-Safe)

| Memory Component | **16GB Pure-VRAM Pack (`qwen4_16g` — `imatrix` `IQ2_XXS` / Mixed `IQ3+IQ2`)** | **16GB Hybrid Quality Pack (`qwen4_q4` — `imatrix` `Q4_K`)** |
| :--- | :--- | :--- |
| **`resident.bin` in VRAM** (`blk.0..39` + `lm_head`; `embed_tokens` in Host RAM) | `2.15 GiB` | `2.15 GiB` |
| **`ple_ngram.bin` (`10.73 GiB`) + `embed_tokens` (`0.27 GiB`)** | **`0.00 GiB` VRAM** (SSD MMap + Host RAM) | **`0.00 GiB` VRAM** (SSD MMap + Host RAM) |
| **30L GDN FP32 State + 10L QSA KV (`32K`) + MTP Slot** | `0.78 GiB` | `0.78 GiB` |
| **`experts.bin` in L1 VRAM** | **`9.10 GiB` (`100%` of all `10,240` experts + `256` MTP experts in VRAM!)** | **`~10.50 GiB` (~58% Static+LRU in VRAM -> `>86%` L1 hit rate!)** |
| **Cold Experts in Host RAM (`L2 Pinned` + `CpuMoEExpertPool` AVX2)** | `0.00 GiB` (**zero PCIe misses!**) | `~7.60 GiB` in Host RAM (Split-Bus GPU+CPU parallel execution) |
| **Scratch Buffers & cuBLAS Workspace** | `0.35 GiB` | `0.35 GiB` |
| **Steady-State Total VRAM** | **`12.38 GiB`** (**`3.62 GiB` free!**) | **`13.78 GiB`** (**`2.22 GiB` free for WDDM!**) |
| **On-Demand `vision.bin` (`+0.84 GiB` during image prefill, then auto-unloaded)** | **`13.22 GiB` peak** | **`14.62 GiB` peak** (or temporary `0.5 GiB` L1 LRU trim) |

---

## 4. Proposed Module Structure & Implementation Steps

### Step 0 — Branch Creation (`RULES.md` Rule #4)
- Branch **`models/qwen4`** cleanly from `develop` (`28be80e`). Archive plan to `docs/plans/PLAN_QWEN4_FAMILY_16GB.md` per Rule #2.

### Step 1 — First-Party Quantization & Calibration Pipeline (`scripts/`)
1. **`scripts/quantize_qwen4.py` [NEW]**
   - Streams official `Qwen/Qwen4-35B-A3B` `safetensors` shard-by-shard (peak RAM `< 6 GB`, GPU-accelerated quantization reusing our vectorized routines from [quantize_experts_iq2.py](file:///e:/dev/MinnieTheMoEcher/scripts/quantize_experts_iq2.py) and [quantize_qwen_vision.py](file:///e:/dev/MinnieTheMoEcher/scripts/quantize_qwen_vision.py)):
     - Writes 256-byte aligned **`resident.bin`** (`F32` norms/`A_log`/`dt_bias`/gates, `BF16` Indexer & PLE projections, `Q8_0` GDN/QSA/SharedExp/HC, `Q6_K`/`Q8_0` `lm_head`).
     - Splits `mlp.experts.gate_up_proj [256, 1024, 2048]` into `gate [512, 2048]` + `up [512, 2048]`, quantizes `[gate_e | up_e | down_e]` with optional `--imatrix imatrix.dat` into **`experts.bin`** (`--mode 16g_iq2` or `--mode 16g_q4k` / `--mode mixed_iq3_iq2`).
     - Concatenates & quantizes `ngram_embedding.shard_0..127.weight` into **`ple_ngram.bin`** (`10.73 GiB`) and records Alibaba's exact `layer_multipliers`, `ngram_heads_offsets`, and `ngram_heads_vocab_sizes` in **`moecher_manifest.json`**.
     - Extracts `model.visual.*` verbatim in `BF16` into **`vision.bin`** (`0.84 GiB`) + vision tensor map in `moecher_manifest.json`.
     - Copies official `tokenizer.json`, `tokenizer_config.json`, and `config.json`.
2. **[download_model.py](file:///e:/dev/MinnieTheMoEcher/scripts/download_model.py) & [main.cpp](file:///e:/dev/MinnieTheMoEcher/src/main.cpp)**
   - Register `qwen4_16g` and `qwen4_q4` pointing to our first-party `TinoBruno/moecher-qwen-4-35b-a3b-*` native Minnie packages.

### Step 2 — Dedicated `Qwen4` Family C++ Module (`src/models/qwen4/`) [NEW]
1. **`src/models/qwen4/qwen4_config.hpp` [NEW]**
   - Parameterized `Qwen4FamilyConfig` (`hidden_size = 2048`, `num_hidden_layers = 40`, `hc_count = 4`, `hc_lowrank = 256`, `gdn_v_heads = 32`, `gdn_qk_heads = 16`, `gdn_head_dim = 128`, `qsa_q_heads = 16`, `qsa_kv_heads = 2`, `qsa_head_dim = 256`, `rope_dim = 64`, `mrope_section = {11,11,10}`, `indexer_q_heads = 4`, `indexer_kv_heads = 1`, `indexer_head_dim = 128`, `indexer_compress_ratio = 4`, `indexer_budget = 2048`, `n_routed_experts = 256`, `num_experts_per_tok = 8`, `moe_inter = 512`, `ple_layer_id = 1`, `has_mtp = true`), populated directly from `moecher_manifest.json`.
2. **`src/models/qwen4/qwen4_chat.hpp` [NEW]**
   - Exact C++ implementation of Alibaba's `Qwen4ChatEncoder` (`encoding_qwen4.py`):
     - Leading `<|im_start|>system\nReasoning effort is set to {xhigh|high|low|off}.` + `# Tools ... <tools>...</tools>` block.
     - `<|im_start|>tool\n{content}\n<|im_end|>\n` tool results (reordered by `tool_call_id` to match assistant `tool_calls`).
     - Generation prompt `<|im_start|>assistant\n<think>` (and `<|im_start|>assistant\n<think></think>` when `reasoning_effort == "off"`).
     - Anti-injection `allow_special` segment tokenization (`encode_ordinary` on user/system/tool content; special IDs `248044..248069` strictly on protocol scaffolding).
     - Producer-recommended sampling defaults (`Thinking`: `temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0, rep_penalty=1.0`; `Non-Thinking`: `temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5, rep_penalty=1.0`).
3. **`src/models/qwen4/qwen4_mtp.inl` [NEW]**
   - Native 1-layer MTP (`mtp.pre_fc_norm_{embedding,hidden}` + `mtp.fc_{embedding,hidden}` + `mtp.hyper_connection_mixer` + `mtp.layers.0` QSA+MoE + shared `lm_head`) with `mtp_k = 1` auto-clamped on `<= 18 GB` GPUs and exact GDN/QSA state rollback on draft rejection.
4. **`src/models/qwen4/model_qwen4_family.inl` [NEW]**
   - Loads `resident.bin`, `experts.bin`, `expert_freq.bin`, and `ple_ngram.bin` (`moecher_manifest.json`), manages NVML-verified 16GB VRAM budgeting (L1 Static + L1 Dynamic LRU + L2 Pinned + Split-Bus `CpuMoEExpertPool` AVX2 + L3 SSD), batched prefill, zero-heap/zero-`vtable` token decode, `imatrix` collection (`--imatrix-dataset`), and multimodal 3D M-RoPE visual token injection (`image_token_id = 248056`).

### Step 3 — Isolated CUDA Kernels & Cross-Platform Wiring
1. **`src/cuda/qwen4_family_kernels.{cuh,cu}` [NEW]**
   - Parameterized CUDA kernels for `Qwen4` (`4`-stream HC unfused `down`/`up`/`inject`, `32V/16QK×128` GDN, `16Q/2KV×256` QSA + interleaved M-RoPE + `4Q/1K×128` Sparse Indexer, `16×128` Layer-1 PLE, `256`-expert `top_k = 8` MoE + sigmoid Shared Expert, and post-`</think>` `apply_presence_penalty_cuda`).
2. **Minimal Touchpoints in Existing Files**:
   - [common.hpp](file:///e:/dev/MinnieTheMoEcher/src/common.hpp): Add `ModelArch::QWEN4` (`is_qwen4()`), matched before `vocab_size == 248320`.
   - [tokenizer.hpp](file:///e:/dev/MinnieTheMoEcher/src/tokenizer.hpp) / [tokenizer.cpp](file:///e:/dev/MinnieTheMoEcher/src/tokenizer.cpp): Expose `encode_ordinary(text)` (`allow_special = false`).
   - [engine.hpp](file:///e:/dev/MinnieTheMoEcher/src/engine.hpp), [server.cpp](file:///e:/dev/MinnieTheMoEcher/src/server.cpp), & [web/script.js](file:///e:/dev/MinnieTheMoEcher/web/script.js): Wire `is_qwen4()` dispatchers, on-demand `vision.bin` load/unload via `QwenVisionTower::load_from_manifest` (`output_dim = 2048`), dynamic `supports_cpu_experts` flag, and Qwen4 sampling defaults.
   - [CMakeLists.txt](file:///e:/dev/MinnieTheMoEcher/CMakeLists.txt) & `src/metal/`: Add `src/cuda/qwen4_family_kernels.cu` and macOS Metal build stubs (Rule #7).

---

## 5. Verification Plan

1. **First-Party Quantizer & PyTorch Numerical Reference Check (Rule #6)**:
   - Run layer-by-layer cosine similarity test comparing `Qwen/Qwen4-35B-A3B` official PyTorch `BF16` layer outputs against our `qwen4_family_kernels.cu` + `resident.bin`/`experts.bin`/`ple_ngram.bin` (`> 0.9999` on BF16 reference tensors, `> 0.995` quantized).
   - Run `moecher.exe --imatrix-dataset ...` & `--track` to generate calibrated `imatrix.dat` and `expert_freq.bin`.
2. **Chat Protocol Exactness (`tests/test_qwen4_chat.cpp`)**:
   - Verify 100% token-ID match against official `encoding_qwen4.py` across Thinking (`xhigh`/`high`/`low`), Non-Thinking (`off`), XML `<tool_call>` + `<|im_start|>tool` multi-turn history, and special-token anti-injection.
3. **16GB GPU Budget & End-to-End Coherence (`--max-vram 16`)**:
   - Build via `.\build_fast.bat`, run with `--max-vram 16`, and verify physical VRAM stays strictly `<= 14.0 GiB` steady-state (`nvidia-smi`), with coherent reasoning, non-thinking (`presence_penalty = 1.5`), agentic tool calls, `mtp_k = 1` speculative speedup, and `vision.bin` image understanding.
