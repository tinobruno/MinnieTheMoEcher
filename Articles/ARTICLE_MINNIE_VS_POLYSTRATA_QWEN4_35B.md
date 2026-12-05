<p align="center">
  <img src="../graphics/moecher_header_banner.jpg" alt="MinnieTheMoEcher — Bare-Metal Agentic AI Runtime" width="100%" style="border-radius: 12px;">
</p>

<p align="center">
  <a href="https://htmlpreview.github.io/?https://github.com/tinobruno/MinnieTheMoEcher/blob/models/qwen4/Articles/ARTICLE_MINNIE_VS_POLYSTRATA_QWEN4_35B.html"><img src="https://img.shields.io/badge/%F0%9F%8C%90_Read_Interactive_Web_Edition-HTML_Article-0284c7?style=for-the-badge" alt="Read Interactive Web Edition"></a>
  <a href="https://huggingface.co/TinoBruno/moecher-qwen4-35b-a3b-16g"><img src="https://img.shields.io/badge/%F0%9F%A4%97_HF_16G_All--VRAM-80.1_tok%2Fs-10b981?style=for-the-badge" alt="Download 16G All-VRAM Model on Hugging Face"></a>
  <a href="https://huggingface.co/TinoBruno/moecher-qwen4-35b-a3b-q4k"><img src="https://img.shields.io/badge/%F0%9F%A4%97_HF_Q4__K_Hybrid_%2F_24G-58.8_tok%2Fs-f59e0b?style=for-the-badge" alt="Download Q4_K Model on Hugging Face"></a>
  <a href="https://github.com/tinobruno/MinnieTheMoEcher"><img src="https://img.shields.io/badge/%E2%9A%A1_MinnieTheMoEcher-GitHub_Repo-a855f7?style=for-the-badge" alt="MinnieTheMoEcher Repository"></a>
</p>

# Beating PolyStrata by 60%: Official Qwen4-35B-A3B at 80.1 tok/s Decode & 1,085 tok/s Prefill on a 16 GB Consumer GPU

**By Tino Bruno** — *AI Architect & High-Performance Compute Engineer • Author of [MinnieTheMoEcher](https://github.com/tinobruno/MinnieTheMoEcher)*  
*Target Hardware: NVIDIA GeForce RTX 5060 Ti (16 GB GDDR7, Blackwell `sm_120a`) + 32 GB DDR5 RAM • Windows 11*

---

> [!IMPORTANT]
> **Executive Summary:** With the release of Alibaba's official **[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (`105.84 GiB` BF16 `safetensors` — combining Gated DeltaNet, Query-Sparse Attention, 4-stream Hyper-Connections, a `21.5 GiB` Per-Layer N-Gram Embedding table, native 3D M-RoPE Vision, and a native 1-layer **NextN Multi-Token Prediction** drafter), we built a dedicated bare-metal `qwen4` engine and **100% first-party GPU `imatrix` quantization pipeline** inside **MinnieTheMoEcher (`moecher.exe`)**—zero Unsloth or third-party GGUF dependencies.
>
> On a mainstream **NVIDIA RTX 5060 Ti 16 GB + 32 GB DDR5 Windows 11 PC**, our two newly published Hugging Face packages set a new consumer hardware record:
> * **[`TinoBruno/moecher-qwen4-35b-a3b-16g`](https://huggingface.co/TinoBruno/moecher-qwen4-35b-a3b-16g) (`16g_fast` — 100% All-VRAM `imatrix` `IQ3_XXS`/`IQ2_XS`):** **`80.12 tok/s` decode** and **`1,085.49 tok/s` prefill** (`90.3%` NextN MTP acceptance) — **+60.2% faster decode and +11.1% faster prefill than PolyStrata (`50.0 tok/s` / `976.7 tok/s`)**, and **3.86× faster decode / 39.7× faster prefill** than our prior `Qwen 3.8 Flash-Next` (`20.74 tok/s` / `27.31 tok/s`)!
> * **[`TinoBruno/moecher-qwen4-35b-a3b-q4k`](https://huggingface.co/TinoBruno/moecher-qwen4-35b-a3b-q4k) (`16g_q4k` — 4.5-bit `Q4_K` 16 GB Hybrid / 24 GB+ All-VRAM):** **`58.84 tok/s` decode** (`92.0%` NextN MTP acceptance) and **`745.95 tok/s` prefill** on 16 GB GPUs—**beating PolyStrata by +17.7% even while running near-lossless 4.5-bit `Q4_K` weights**, and automatically unlocking **100% Zero-Sync All-VRAM** execution on `>= 24 GB` GPUs (RTX 3090 / 4090 / 5090).

<p align="center">
  <img src="../graphics/benchmark_minnie_vs_polystrata_qwen4.svg" alt="Official Qwen4-35B-A3B Benchmark: MinnieTheMoEcher vs. PolyStrata, llama.cpp, vLLM/SGLang, and Qwen 3.8 Flash-Next on RTX 5060 Ti 16GB" width="100%">
</p>

---

## 1. The Head-to-Head Windows 11 Benchmark Scorecard

All measurements were conducted on the same consumer workstation (**NVIDIA GeForce RTX 5060 Ti 16 GB GDDR7, Blackwell `sm_120a`, + 32 GB DDR5 RAM on Windows 11**), measuring both long-context prompt prefill (`~1,589` tokens) and deterministic multi-step reasoning/code decode (`temp = 0.0` greedy):

| Rank | Engine & Model Package | Decode Speed | Prefill Speed (`~1.6K` tok) | Speculative NextN MTP | Expert & PLE Memory Architecture | Weight Provenance |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **🥇 1** | **MinnieTheMoEcher [`16g_fast`](https://huggingface.co/TinoBruno/moecher-qwen4-35b-a3b-16g)** | **`80.12 tok/s`** | **`1,085.49 tok/s`** | **Yes (`90.3%` accept)** | **100% (`10,496/10,496`) L1 VRAM** • `0 MiB` VRAM PLE (Standby Cache) | **1st-Party** from `Qwen/Qwen4-35B-A3B` BF16 |
| **🥈 2** | **MinnieTheMoEcher [`16g_q4k`](https://huggingface.co/TinoBruno/moecher-qwen4-35b-a3b-q4k)** | **`58.84 tok/s`** | **`745.95 tok/s`** | **Yes (`92.0%` accept)** | **54.4% Hot L1 + LRU + Pinned RAM + AVX2** *(100% VRAM on 24 GB+)* | **1st-Party** from `Qwen/Qwen4-35B-A3B` BF16 |
| **🥉 3** | **PolyStrata `v0.1.33` (`strata-poly`)** | `50.00 tok/s` | `976.70 tok/s` | Yes (`.strata` MTP) | Tiered `.strata` VRAM/RAM pack | Pre-converted `.strata` pack |
| **4** | **`llama.cpp` (`b8672+`, `-ot` MoE Offload)** | `~28.0 tok/s` | `~380.0 tok/s` | **No** (`M=1` only) | Partial MoE offload; monolithic GGUF PLE competes for RAM/VRAM | 3rd-Party GGUF |
| **5** | *Prior Gen:* **Minnie (`Qwen 3.8 Flash-Next`)** | `20.74 tok/s` | `27.31 tok/s` | **No** (Model lacks MTP) | `23.42 GiB` Hybrid Experts + `26.82 GiB` GGUF Shard 2 PLE | 3rd-Party `ISTA-DASLab` GGUF |
| **6** | **`vLLM` / `SGLang` (Windows WSL2 Offload)** | `~9.0 tok/s` | Swap / PCIe Bound | Partial / Disabled | `105.8 GiB` BF16 or FP8 exceeds 16 GB VRAM + WSL2 50% RAM cap | Server-class Linux frameworks |

---

## 2. What Changed From `Qwen 3.8 Flash-Next` to Official `Qwen4-35B-A3B`?

A few days ago, we benchmarked **`Qwen 3.8 Flash-Next`** (`qwen4exp`) on this exact same RTX 5060 Ti 16 GB PC at **`20.74 tok/s` decode** and **`27.31 tok/s` prefill**. Today, official **`Qwen4-35B-A3B`** (`qwen4`) hits **`80.12 tok/s` decode (`3.86×` faster)** and **`1,085.49 tok/s` prefill (`39.7×` faster)**—while delivering visibly stronger reasoning, coding, and native multimodal vision.

Why is the leap so dramatic? Because `Qwen 3.8 Flash-Next` and official `Qwen4-35B-A3B` differ fundamentally across **six architectural and systems dimensions**:

| Architectural Dimension | `Qwen 3.8 Flash-Next` (`qwen4exp`) | Official Alibaba `Qwen4-35B-A3B` (`qwen4`) | Impact on 16 GB Consumer GPUs |
| :--- | :--- | :--- | :--- |
| **1. Weight Provenance & Format** | 3rd-party community `GSQ-RCO-IQ1_M` GGUF (`54.40 GiB` total across 2 shards) | **Official `Qwen/Qwen4-35B-A3B` (`105.84 GiB` BF16 `safetensors`)**, quantized **100% first-party** by Minnie's GPU `imatrix` pipeline | Full control over per-layer bit allocation (`IQ3_XXS`/`IQ2_XS` or `Q4_K`), zero `1.5-bit` `IQ1_M` degradation, zero external GGUF quirks |
| **2. Hybrid Trunk Geometry** | `48` layers (`36` GDN + `12` Attention), `hidden = 2560`, `4`-stream HC (`D_hc = 10,240`), `256` experts (`top_k = 10`) | **`40` trunk layers (`30` GDN + `10` QSA, `3:1` ratio)**, `hidden = 2048`, `4`-stream Gated Residual HC (`lowrank = 256, D_hc = 8,192`), `256` experts (`top_k = 8` + sigmoid shared expert) | `20%` fewer active routed expert evaluations per layer (`8` vs. `10`) across `40` tighter, higher-precision layers |
| **3. Native Speculative Drafter** | **None** (`M = 1` strictly autoregressive) | **Built-in `blk.40` NextN Multi-Token Prediction (MTP)** (`QSA + 256-expert MoE + Fusion Proj`) | **`90.3% – 92.0%` draft acceptance** — verifies `M = 2` tokens in a single trunk pass, nearly doubling effective decode speed! |
| **4. Per-Layer N-Gram Embedding (PLE)** | `320M`-row single-order GGUF shard (`26.82 GiB`) | **Layer-2 16-Head 2-Gram & 3-Gram PLE** (`160M` rows, `_shift_right_ignore_eos` boundary-safe hashing + dilated causal `conv1d`, **`10.73 GiB` `IQ4_NL`**) | **`2.5×` smaller footprint (`10.73 GiB`)**, mapped at **`0 MiB` GPU VRAM** and pre-warmed into Windows' OS Standby Cache (`0 B` private RAM commit!) |
| **5. Attention & Long-Context Indexer** | Early sparse attention (`256K` ctx) | **Query-Sparse Attention (QSA)** (`16` Q / `2` KV, `head_dim = 256`, rotary `64`) + **4× Block-Compressed Top-K Indexer** (`budget = 2,048` up to `1M` ctx) + **3D Interleaved M-RoPE (`[11, 11, 10]`)** | Sub-quadratic long-context prefill & decode with unified 3D text + spatial image positional encoding (`mrope_delta`) |
| **6. Multimodal Vision** | External `mmproj` GGUF (`865.5 MB`) | **Native 27-Block BF16 Vision Tower (`vision.bin`, `851.8 MiB`)** (`patch_size = 16`, `2×2` spatial merger -> `2048`) | Lazy-loaded into VRAM *only* during image prefill and immediately freed (`0 MiB` VRAM overhead during text decode!) |

### Why We Refused Third-Party Quantizations (No Unsloth, No External GGUFs)
For `Qwen4-35B-A3B`, we established a strict engineering rule: **ingest Alibaba's official BF16 `safetensors` directly (`Qwen/Qwen4-35B-A3B`) and own 100% of the quantization and binary layout** ([`scripts/quantize_qwen4.py`](../scripts/quantize_qwen4.py)).

Generic GGUF files force all tensors—dense trunk norms, 4-stream Hyper-Connection dynamic gates, `10,496` routed experts, and `21.5 GiB` of N-gram embeddings—into a monolithic container designed for generic graph executors. By packing directly into **Minnie Native Format v2** (`moecher_manifest.json` + `resident.bin` + `experts.bin` + `ple_ngram.bin` + `vision.bin`), Minnie maps each subsystem directly to the exact hardware memory tier it belongs to:
1. **`resident.bin` (`3.20 GiB`):** Keeps sensitive GDN state recurrence weights (`A_log`, `dt_bias`, `conv1d`), 4-stream Hyper-Connection projections (`F32`/`BF16`), QSA/Shared-Expert projections (`Q8_0`), and the `248,320`-vocab `lm_head` (`Q8_0`) permanently resident in GDDR7 VRAM with near-BF16 accuracy.
2. **`ple_ngram.bin` (`10.73 GiB`):** Isolates all `160M` rows of 2-gram and 3-gram embeddings (`IQ4_NL`) onto NVMe/OS Standby Cache so **zero bytes of GPU VRAM or CUDA pinned memory are ever wasted on sparse token-lookup tables**.
3. **`vision.bin` (`851.8 MiB`):** Isolates the 27-block BF16 Vision Transformer so text-only workloads pay **`0 B`** of VRAM for multimodal capability, while image prompts hot-stream the ViT in `< 250 ms`.

---

## 3. Two First-Party Hugging Face Packages: Which One Should You Run?

Because `resident.bin` (`3.20 GiB`), `ple_ngram.bin` (`10.73 GiB`), and `vision.bin` (`851.8 MiB`) are shared identically, we engineered and published **two complementary expert packages** on Hugging Face tailored to different precision/VRAM targets:

```mermaid
flowchart TD
    subgraph HF["🤗 Official First-Party Hugging Face Packages (From Qwen/Qwen4-35B-A3B BF16)"]
        SHARED["Shared Core Tiers<br/>resident.bin (3.20 GiB Q8_0/BF16/F32)<br/>ple_ngram.bin (10.73 GiB IQ4_NL • 0 MiB VRAM)<br/>vision.bin (851.8 MiB BF16 Lazy-Loaded ViT)"]
        FAST_EXP["Package 1: moecher-qwen4-35b-a3b-16g<br/>experts.bin (10.04 GiB imatrix IQ3_XXS + IQ2_XS)"]
        Q4K_EXP["Package 2: moecher-qwen4-35b-a3b-q4k<br/>experts.bin (17.30 GiB 4.5-bit Q4_K)"]
    end

    subgraph GPU16["⚡ 16 GB Consumer GPU Execution (e.g., RTX 5060 Ti 16GB + 32GB DDR5)"]
        MODE_FAST["16g_fast: 100% Zero-Sync All-VRAM<br/>All 10,496 Experts in GDDR7 VRAM<br/>🚀 80.12 tok/s Decode • 1,085.5 tok/s Prefill"]
        MODE_HYB["16g_q4k: 3-Tier Hybrid Engine<br/>5,711 Hot L1 VRAM + 320 LRU + 4,785 Pinned RAM + AVX2<br/>🎯 58.84 tok/s Decode • 746.0 tok/s Prefill (92.0% MTP)"]
    end

    subgraph GPU24["🔥 24 GB+ Enthusiast GPU Execution (RTX 3090 / 4090 / 5090)"]
        MODE_24["16g_q4k: Automatic 100% Zero-Sync All-VRAM<br/>All 10,496 Q4_K Experts in VRAM + 0 MiB VRAM PLE!"]
    end

    SHARED --> MODE_FAST
    FAST_EXP -->|"13.24 GiB Total VRAM"| MODE_FAST
    SHARED --> MODE_HYB
    Q4K_EXP -->|"On 16 GB GPU"| MODE_HYB
    Q4K_EXP -->|"On >= 24 GB GPU (20.5 GiB VRAM)"| MODE_24
```

### Package 1: [`TinoBruno/moecher-qwen4-35b-a3b-16g`](https://huggingface.co/TinoBruno/moecher-qwen4-35b-a3b-16g) (`16g_fast` — Maximum Speed on 16 GB GPUs)
* **Expert Quantization (`10.04 GiB`):** Calibrated directly on activation covariance (`--imatrix-dataset`) using a 2-pass exact least-squares scale solver:
  * **Layers `0..23` + `blk.40` (NextN MTP Drafter):** **`IQ3_XXS` (`3.0625 bpw`)** — protects early-to-mid feature extraction and preserves **`90.3%` NextN MTP speculative acceptance**!
  * **Layers `24..39`:** **`IQ2_XS` (`2.3125 bpw`)** — compresses deep semantic refinement experts just enough so `resident.bin` (`3.20 GiB`) + `experts.bin` (`10.04 GiB`) + KV/GDN state fit **100.0% (`10,496 / 10,496` experts) inside 16 GB VRAM**!
* **Performance on RTX 5060 Ti 16 GB:** **`80.12 tok/s` decode** (`2.12 ms` NextN draft + `21.49 ms` `M=2` trunk verify) and **`1,085.49 tok/s` prefill** (`1,589` prompt tokens in `1.464 s`), with **zero PCIe expert transfers and zero CPU load during decode**.

### Package 2: [`TinoBruno/moecher-qwen4-35b-a3b-q4k`](https://huggingface.co/TinoBruno/moecher-qwen4-35b-a3b-q4k) (`16g_q4k` — Near-Lossless 4.5-Bit Fidelity for 16 GB Hybrid & 24 GB+ All-VRAM)
* **Expert Quantization (`17.30 GiB`):** Uniform **`Q4_K` (`4.5 bpw`)** across all `10,496` experts (`0.994+` logit cosine similarity against Alibaba's BF16 reference).
* **On 16 GB GPUs (RTX 5060 Ti / 4060 Ti 16 GB):** Automatically activates Minnie's **3-Tier Hybrid Engine** (`5,711` empirically hottest experts in Static L1 VRAM + `320` Dynamic LRU slots + `4,785` warm experts in `cudaMallocHost` Pinned RAM + Lock-Free AVX2 tail assist), reaching **`58.84 tok/s` decode (`92.0%` NextN MTP acceptance)** and **`745.95 tok/s` prefill**—**still +17.7% faster than PolyStrata (`50.0 tok/s`) while using higher-precision 4.5-bit weights!**
* **On `>= 24 GB` GPUs (RTX 3090 / 4090 / 5090):** Automatically detects sufficient VRAM (`3.20 + 17.30 = 20.50 GiB`, since `ple_ngram.bin` uses `0 MiB` VRAM!) and switches straight into **100% Zero-Sync All-VRAM mode**.

---

## 4. Bare-Metal Engineering Deep Dive: How We Beat PolyStrata by +60.2%

Matching—and ultimately crushing—PolyStrata's `50.0 tok/s` decode and `976.7 tok/s` prefill on identical Windows 11 hardware required hunting down every microsecond across CUDA SASS register allocation, PCIe synchronization, speculative graph pruning, and Windows virtual memory management ([`src/cuda/qwen4_family_kernels.cu`](../src/cuda/qwen4_family_kernels.cu), [`src/models/qwen4/model_qwen4_family.inl`](../src/models/qwen4/model_qwen4_family.inl), [`src/models/qwen4/qwen4_mtp.inl`](../src/models/qwen4/qwen4_mtp.inl)):

### 1. Zero-Sync GPU-Only MoE Dispatch (`all_experts_vram_`)
In standard hybrid engines, every MoE layer copies Top-K router indices back to the CPU (`cudaEventSynchronize`) to check cache residency across `41` layers (`40` trunk + `1` MTP). Even a `15 µs` WDDM round-trip × `41` layers adds `> 600 µs` of pure CPU-GPU bubble per step—and stalls CUDA launch pipelining.

When `all_experts_vram_` is active (`16g_fast` on 16 GB GPUs, or `16g_q4k` on 24 GB+ GPUs), Minnie bypasses **all** host copies, `cudaEventRecord` calls, and CPU scheduling loops:
* For `M = 1..8` (autoregressive + NextN MTP verify), `qf4_moe_build_tiles_all_vram_kernel` groups shared experts across tokens directly on-GPU via a shared-memory bucket-linked list (`MAX_TM = 8`), dispatching one cooperative `dp4a` matrix-tile grid with **zero host synchronization across all 41 layers**.

### 2. Eliminating Hidden SASS Local-DRAM Stack Spills (`STACK: 0` Across Every Kernel)
Inspecting our compiled Blackwell `sm_120a` binary with `cuobjdump -res-usage` exposed a silent killer that `nvcc` never warns about by default:
* Our multi-token MoE kernels (`qf4_moe_tiles_gate_up_kernel` and `qf4_moe_tiles_down_atomic_kernel`) were reporting **`192 bytes` and `160 bytes` of local-memory `STACK` spill per thread**! Because the token count `n_tok` inside a tile was a runtime integer (`1..8`), `nvcc` could not keep `float acc[c]` in registers and spilled every inner-loop accumulation to global GDDR7 DRAM—cutting bandwidth by **3.2×**.
* By loading the 72-byte `Qf4MoETileTask` descriptor once into `__shared__ Qf4MoETileTask s_tk` and templating the kernels on compile-time `<int QUANT_TYPE, int MAX_TM>` (`MAX_TM = 2` for NextN `M=2` verify, `MAX_TM = 8` for batched prefill) with full `#pragma unroll`, **`cuobjdump -res-usage` confirmed `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` across every single kernel in `qwen4_family_kernels.cu.obj`**!

### 3. Tensor Core `cublasGemmEx` (`M = 512`) Prefill + Vectorized `uint4` QSA Flash-Decoding
* **1,085.5 tok/s Prefill:** During prompt ingestion (`M = 512` chunk size), Minnie dequantizes `Q8_0` trunk projections on-the-fly into reusable scratch VRAM (`qf4_dequant_q8_0_to_bf16`) and dispatches native **Blackwell BF16 Tensor Core `cublasGemmEx`** across QSA, GDN, and Shared-Expert MLPs—while keeping the `4×` Compressed Sparse Indexer (`budget = 2,048`) 100% vectorized via `uint4` (`128-bit` = 8 BF16 elements per global transaction).
* **Zero-Overhead Windows Standby Page Cache for the `10.73 GiB` PLE Table:** On Windows 11, first-touch `MapViewOfFile` reads across a `10.73 GiB` N-gram file normally trigger **25,000+ synchronous 4 KB NVMe page faults** during prompt prefill (`~1,200 ms` stall!). At model load, Minnie invokes the Windows kernel's **`PrefetchVirtualMemory()`** API across `ple_ngram.bin` in `256 MiB` sequential DMA sweeps—populating idle DDR5 RAM inside the **OS Standby Cache** (`0 bytes` of private process commit charge, instantly reclaimable by Windows if other apps need RAM) and eliminating page faults completely!

### 4. NextN MTP Dead-MoE Pruning (`skip_ffn`) & 2-Stage Vocab Argmax
In `Qwen4-35B-A3B`, the NextN MTP module (`blk.40`) feeds its post-attention hidden state directly into `lm_head` (`248,320` vocabulary) to draft token $t+1$. Notice a subtle mathematical property: **for intermediate prompt tokens `[0 .. N-2]` during prefill—and for token `0` of an accepted `M=2` verification pair when token `1` is also accepted—`blk.40`'s 256-expert MoE FFN output is never consumed by `lm_head`!**
* Adding `skip_ffn = true` to [`qwen4_mtp.inl`](../src/models/qwen4/qwen4_mtp.inl) updates `blk.40`'s QSA KV cache in `< 90 µs` while **completely skipping `mtp.layers.0.mlp` (all 8 routed experts + shared expert)** whenever `blk.40` logits aren't needed—cutting MTP drafting overhead to just **`2.12 ms`** (`90.3%–92.0%` acceptance)!

---

## 5. Run Both Models Today in 1 Command

Both first-party `Qwen4-35B-A3B` packages are live on Hugging Face and wired directly into `MinnieTheMoEcher`'s unified downloader:

```powershell
# Option A — Maximum Speed on 16 GB GPUs (80.12 tok/s decode, 1,085.5 tok/s prefill, 100% All-VRAM):
python scripts/download_model.py --model qwen4_16g
.\moecher.exe -m models/qwen4_35b_a3b_16g/moecher_manifest.json --port 8001

# Option B — Near-Lossless 4.5-Bit Q4_K (58.84 tok/s on 16 GB Hybrid / 100% All-VRAM on >= 24 GB GPUs):
python scripts/download_model.py --model qwen4_q4
.\moecher.exe -m models/qwen4_35b_a3b_q4k/moecher_manifest.json --port 8001

# Option C — Quantize 100% Yourself Directly from Official Alibaba Qwen/Qwen4-35B-A3B Safetensors:
python scripts/quantize_qwen4.py --hf-repo Qwen/Qwen4-35B-A3B --output-dir models/qwen4_custom --mode 16g_fast
```
