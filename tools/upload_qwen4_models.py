#!/usr/bin/env python3
"""
upload_qwen4_models.py — Publish MinnieTheMoEcher Qwen4-35B-A3B Native Packages to Hugging Face.

Uploads both first-party packages quantized directly from Alibaba's official `Qwen/Qwen4-35B-A3B` BF16 safetensors:
  1. `TinoBruno/moecher-qwen4-35b-a3b-16g` (`16g_fast`: imatrix-calibrated IQ3_XXS / IQ2_XS — 100% Zero-Sync All-VRAM on 16GB GPUs, 80.12 tok/s decode, 1,085.49 tok/s prefill)
  2. `TinoBruno/moecher-qwen4-35b-a3b-q4k` (`16g_q4k`: 4.5-bit Q4_K — 3-Tier Hybrid on 16GB GPUs @ 58.84 tok/s decode / 100% All-VRAM on >=24GB GPUs)

Usage:
    python tools/upload_qwen4_models.py [--variant all|16g|q4k] [--model-dir models/qwen4_35b_a3b]
"""

import argparse
import json
import os
import socket
import sys
import tempfile
import time
from pathlib import Path
from huggingface_hub import HfApi

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

CARD_16G = """---
language:
- en
- zh
- multilingual
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
tags:
- moe
- qwen4
- deltanet
- qsa
- mrope
- ple
- nextn
- mtp
- moecher
- agentic
- vision
- tool-calling
model_name: Qwen4-35B-A3B-16G-Fast-Moecher
pipeline_tag: image-text-to-text
---

# Qwen4 35B-A3B (16G_FAST — imatrix IQ3_XXS / IQ2_XS All-VRAM) — MinnieTheMoEcher Package

This repository contains the **100% All-VRAM 16GB consumer GPU edition (`16g_fast`)** of Alibaba's official **[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)** natively quantized, calibrated, and packed for the **[MinnieTheMoEcher](https://github.com/tinobruno/MinnieTheMoEcher)** bare-metal C++/CUDA runtime.

Built **100% first-party directly from Alibaba's official BF16 `safetensors`** (zero third-party GGUF dependencies), using empirical activation Importance Matrix (`imatrix`) calibration and empirical router frequency profiling on Blackwell `sm_120a`.

## Live RTX 5060 Ti 16GB Benchmark (Windows 11 + 32GB DDR5)

| Engine / Package | Decode (`tok/s`) | Prefill (`tok/s`, ~1.6K prompt) | NextN MTP Accept | Expert Residency |
| :--- | ---: | ---: | ---: | :--- |
| **MinnieTheMoEcher `16g_fast` (This Repo)** | **80.12 tok/s** | **1,085.49 tok/s** | **90.3%** (`mtp_k=1`) | **100.0% (`10,496 / 10,496`) Zero-Sync L1 VRAM** |
| **MinnieTheMoEcher [`16g_q4k`](https://huggingface.co/TinoBruno/moecher-qwen4-35b-a3b-q4k)** | **58.84 tok/s** | **745.95 tok/s** | **92.0%** (`mtp_k=1`) | 54.4% L1 VRAM + Pinned RAM + Lock-Free AVX2 |
| PolyStrata (`strata-poly` v0.1.33) | ~50.0 tok/s | ~976.7 tok/s | Yes | Tiered `.strata` pack |
| `llama.cpp` (`b8672+` `-ot` offload) | ~20–32 tok/s | ~220–450 tok/s | No | Partial MoE offload (PLE competes for RAM/VRAM) |

## Architectural Highlights (`qwen4` Family)
* **40-Layer Hybrid Backbone + 1-Layer Native NextN MTP Drafter (`blk.40`):**
  * **30 Gated DeltaNet (GDN) Linear-Attention Layers:** Consecutive V-head `repeat_interleave` state-space recurrence (`16` K-heads, `32` V-heads, `head_dim = 128`).
  * **10 Trunk + 1 MTP Query-Sparse Full-Attention (QSA) Layers:** `16` Q-heads / `2` KV-heads (`head_dim = 256`) with **3D Interleaved M-RoPE (`[11, 11, 10]`)** and a **4× Compressed Top-K Sparse Block Indexer** (`budget = 2,048` tokens across `262K–1M` context).
  * **4-Stream Gated Residual Hyper-Connections (`hc_count = 4, lowrank = 256`):** Preserves multi-stream representational capacity across all 41 layers.
  * **Zero-VRAM Layer-2 Per-Layer N-Gram Embedding (`ple_ngram.bin`, `10.73 GiB`):** 16-head 2/3-gram `IQ4_NL` table (`160M` rows) memory-mapped directly from NVMe SSD / OS Standby Cache via Windows `PrefetchVirtualMemory` (**`0 MiB` GPU VRAM**).
  * **Native 27-Block Vision Tower (`vision.bin`, `851.8 MiB` BF16):** On-demand lazy load/unload into VRAM during multimodal image prefill (`0 MiB` VRAM during text decode).
* **First-Party `imatrix` Mixed `IQ3_XXS` / `IQ2_XS` Expert Pack (`experts.bin`, `10.04 GiB`):**
  * Layers `0..23` + `blk.40` (NextN MTP): `IQ3_XXS` (`3.0625 bpw`, 2-pass exact-scale `imatrix` $L_2$ projection).
  * Layers `24..39`: `IQ2_XS` (`2.3125 bpw`, 2-pass exact-scale `imatrix` $L_2$ projection).
  * Dense trunk, QSA/GDN projections, shared experts & `lm_head` (`resident.bin`, `3.20 GiB`): High-precision `Q8_0` / `BF16` / `F32`.

## File Inventory
| File | Size | Description |
| :--- | :--- | :--- |
| `moecher_manifest.json` | ~238 KB | Native Minnie v2 manifest (dense offsets, per-layer expert layout, ViT & PLE metadata) |
| `resident.bin` | 3.20 GiB | `Q8_0`/`BF16`/`F32` trunk projections, 4-stream Hyper-Connections, shared experts, NextN MTP fusion & `lm_head` |
| `experts.bin` | 10.04 GiB | `10,496` routed experts (`41 × 256`) in `imatrix`-calibrated `IQ3_XXS` + `IQ2_XS` (100% L1 VRAM on 16GB GPUs) |
| `ple_ngram.bin` | 10.73 GiB | 16-head 2/3-gram Per-Layer Embedding table (`IQ4_NL`, SSD MMap / OS Standby Cache, `0 MiB` VRAM) |
| `vision.bin` | 851.8 MiB | Native 27-block BF16 Vision Transformer & spatial merger (lazy-loaded on image input) |
| `expert_freq.bin` | 41 KB | Empirical router activation profile across all 41 layers |
| `tokenizer.json` | 12.7 MiB | Official Qwen4 BPE tokenizer (`248,320` vocab, `<|thought|>` reasoning & `<|tool_call|>` support) |

## Quick Start with MinnieTheMoEcher

```bash
# 1. Download automatically via MinnieTheMoEcher:
python scripts/download_model.py --model qwen4_16g

# 2. Launch interactive server / Web UI (80+ tok/s decode, 1,085+ tok/s prefill on 16GB RTX 5060 Ti):
./moecher -m models/qwen4_35b_a3b_16g/moecher_manifest.json --port 8001
```
"""

CARD_Q4K = """---
language:
- en
- zh
- multilingual
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
tags:
- moe
- qwen4
- deltanet
- qsa
- mrope
- ple
- nextn
- mtp
- moecher
- agentic
- vision
- tool-calling
model_name: Qwen4-35B-A3B-Q4K-Moecher
pipeline_tag: image-text-to-text
---

# Qwen4 35B-A3B (Q4_K — 16GB 3-Tier Hybrid / 24GB+ All-VRAM) — MinnieTheMoEcher Package

This repository contains the **high-precision 4.5-bit `Q4_K` edition (`16g_q4k`)** of Alibaba's official **[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)** natively quantized, calibrated, and packed for the **[MinnieTheMoEcher](https://github.com/tinobruno/MinnieTheMoEcher)** bare-metal C++/CUDA runtime.

Engineered for **near-lossless 4.5-bit expert fidelity** (`0.994+` logit cosine similarity vs. BF16):
* **On 16GB Consumer GPUs (e.g., RTX 5060 Ti 16GB + 32GB DDR5):** Runs at **58.84 tok/s decode** (92.0% NextN MTP acceptance) and **745.95 tok/s prefill** via MinnieTheMoEcher's **3-Tier Static Hot L1 VRAM + Dynamic LRU + Pinned Host RAM + Lock-Free AVX2 CPU** engine—outperforming PolyStrata's ~50 tok/s even while running 4.5-bit `Q4_K` weights!
* **On >=24GB GPUs (e.g., RTX 3090 / 4090 / 5090):** Automatically loads **100% (`10,496 / 10,496`) of `Q4_K` experts into Zero-Sync L1 VRAM** while keeping the `10.73 GiB` PLE N-gram table at `0 MiB` VRAM via SSD MMap / OS Standby Cache.

*(Looking for maximum speed on a 16GB GPU? See the companion 100% All-VRAM `imatrix` package: **[`TinoBruno/moecher-qwen4-35b-a3b-16g`](https://huggingface.co/TinoBruno/moecher-qwen4-35b-a3b-16g)** running at **80.12 tok/s decode & 1,085.49 tok/s prefill**!)*

## Live RTX 5060 Ti 16GB Benchmark (Windows 11 + 32GB DDR5)

| Engine / Package | Decode (`tok/s`) | Prefill (`tok/s`, ~1.6K prompt) | NextN MTP Accept | Expert Residency |
| :--- | ---: | ---: | ---: | :--- |
| **MinnieTheMoEcher [`16g_fast`](https://huggingface.co/TinoBruno/moecher-qwen4-35b-a3b-16g)** | **80.12 tok/s** | **1,085.49 tok/s** | **90.3%** (`mtp_k=1`) | 100.0% (`10,496 / 10,496`) Zero-Sync L1 VRAM |
| **MinnieTheMoEcher `16g_q4k` (This Repo)** | **58.84 tok/s** | **745.95 tok/s** | **92.0%** (`mtp_k=1`) | **54.4% L1 VRAM + Pinned RAM + Lock-Free AVX2** (100% VRAM on >=24GB GPUs) |
| PolyStrata (`strata-poly` v0.1.33) | ~50.0 tok/s | ~976.7 tok/s | Yes | Tiered `.strata` pack |
| `llama.cpp` (`b8672+` `-ot` offload) | ~20–32 tok/s | ~220–450 tok/s | No | Partial MoE offload (PLE competes for RAM/VRAM) |

## File Inventory
| File | Size | Description |
| :--- | :--- | :--- |
| `moecher_manifest.json` | ~238 KB | Native Minnie v2 manifest (dense offsets, per-layer `Q4_K` expert layout, ViT & PLE metadata) |
| `resident.bin` | 3.20 GiB | `Q8_0`/`BF16`/`F32` trunk projections, 4-stream Hyper-Connections, shared experts, NextN MTP fusion & `lm_head` |
| `experts.bin` | 17.30 GiB | `10,496` routed experts (`41 × 256`) in `Q4_K` (`4.5 bpw`) |
| `ple_ngram.bin` | 10.73 GiB | 16-head 2/3-gram Per-Layer Embedding table (`IQ4_NL`, SSD MMap / OS Standby Cache, `0 MiB` VRAM) |
| `vision.bin` | 851.8 MiB | Native 27-block BF16 Vision Transformer & spatial merger (lazy-loaded on image input) |
| `expert_freq.bin` | 41 KB | Empirical router activation profile across all 41 layers |
| `tokenizer.json` | 12.7 MiB | Official Qwen4 BPE tokenizer (`248,320` vocab, `<|thought|>` reasoning & `<|tool_call|>` support) |

## Quick Start with MinnieTheMoEcher

```bash
# 1. Download automatically via MinnieTheMoEcher:
python scripts/download_model.py --model qwen4_q4

# 2. Launch interactive server / Web UI:
./moecher -m models/qwen4_35b_a3b_q4k/moecher_manifest.json --port 8001
```
"""

COMMON_SMALL_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "chat_template.jinja",
    "expert_freq.bin",
]

COMMON_LARGE_FILES = [
    "vision.bin",
    "resident.bin",
    "ple_ngram.bin",
]


def fmt_size(num_bytes: int) -> str:
    if num_bytes >= 1024 ** 3:
        return f"{num_bytes / (1024 ** 3):.2f} GiB"
    if num_bytes >= 1024 ** 2:
        return f"{num_bytes / (1024 ** 2):.2f} MiB"
    return f"{num_bytes / 1024:.1f} KiB"


def wait_for_hf_connectivity(host: str = "huggingface.co", port: int = 443):
    logged = False
    while True:
        try:
            socket.getaddrinfo(host, port)
            if logged:
                print("     [NET] Connectivity to huggingface.co restored! Resuming...", flush=True)
            return
        except Exception:
            if not logged:
                print("     [NET] Waiting for DNS/network connectivity to huggingface.co ...", flush=True)
                logged = True
            time.sleep(5)


def upload_with_retry(api: HfApi, repo_id: str, local_path: Path, path_in_repo: str, max_retries: int = 50):
    sz = local_path.stat().st_size
    label = fmt_size(sz)
    print(f"  -> Uploading {path_in_repo} ({label}) to {repo_id} ...", flush=True)
    for attempt in range(1, max_retries + 1):
        wait_for_hf_connectivity()
        try:
            t0 = time.time()
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload {path_in_repo} ({label})",
            )
            dt = max(time.time() - t0, 1e-3)
            mbps = (sz / (1024 ** 2)) / dt
            print(f"     [OK] {path_in_repo} uploaded in {dt:.1f}s ({mbps:.1f} MiB/s)", flush=True)
            return
        except Exception as exc:
            print(f"     [WARN] Attempt {attempt}/{max_retries} failed for {path_in_repo}: {exc}", flush=True)
            if attempt == max_retries:
                raise
            try:
                from huggingface_hub.utils import reset_sessions
                reset_sessions()
            except Exception:
                pass
            wait_s = min(30, 5 * attempt)
            time.sleep(wait_s)


def publish_variant(
    api: HfApi,
    repo_id: str,
    model_dir: Path,
    manifest_src_name: str,
    experts_src_name: str,
    readme_text: str,
    private: bool = False,
):
    print("\n" + "=" * 76, flush=True)
    print(f"  PUBLISHING REPOSITORY: https://huggingface.co/{repo_id}", flush=True)
    print("=" * 76, flush=True)

    wait_for_hf_connectivity()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=private)
    try:
        existing = set(api.list_repo_files(repo_id=repo_id, repo_type="model"))
    except Exception:
        existing = set()

    with tempfile.TemporaryDirectory(prefix="moecher_hf_qwen4_") as tmp:
        tmp_dir = Path(tmp)

        # 1. Sanitize & normalize manifest (`expert_bin -> experts.bin`, clean `source_checkpoint`)
        manifest_src = model_dir / manifest_src_name
        manifest_obj = json.loads(manifest_src.read_text(encoding="utf-8"))
        manifest_obj["expert_bin"] = "experts.bin"
        manifest_obj["source_checkpoint"] = "Qwen/Qwen4-35B-A3B"
        staged_manifest = tmp_dir / "moecher_manifest.json"
        staged_manifest.write_text(json.dumps(manifest_obj, indent=2) + "\n", encoding="utf-8")

        # 2. Generate README.md
        staged_readme = tmp_dir / "README.md"
        staged_readme.write_text(readme_text.strip() + "\n", encoding="utf-8")

        if "README.md" not in existing:
            upload_with_retry(api, repo_id, staged_readme, "README.md")
        else:
            print(f"  [SKIP] README.md already present in {repo_id}", flush=True)

        if "moecher_manifest.json" not in existing:
            upload_with_retry(api, repo_id, staged_manifest, "moecher_manifest.json")
        else:
            print(f"  [SKIP] moecher_manifest.json already present in {repo_id}", flush=True)

        # 3. Upload metadata / tokenizer / empirical expert frequencies
        for fname in COMMON_SMALL_FILES:
            fpath = model_dir / fname
            if not fpath.exists():
                continue
            if fname in existing:
                print(f"  [SKIP] {fname} already present in {repo_id}", flush=True)
                continue
            upload_with_retry(api, repo_id, fpath, fname)

        # 4. Upload shared binary packs (`vision.bin`, `resident.bin`, `ple_ngram.bin`)
        for fname in COMMON_LARGE_FILES:
            fpath = model_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Missing required binary: {fpath}")
            if fname in existing:
                print(f"  [SKIP] {fname} already present in {repo_id}", flush=True)
                continue
            upload_with_retry(api, repo_id, fpath, fname)

        # 5. Upload variant-specific `experts.bin`
        exp_path = model_dir / experts_src_name
        if not exp_path.exists():
            raise FileNotFoundError(f"Missing required expert pack: {exp_path}")
        if "experts.bin" in existing:
            print(f"  [SKIP] experts.bin already present in {repo_id}", flush=True)
        else:
            upload_with_retry(api, repo_id, exp_path, "experts.bin")

    print(f"\n[DONE] Published https://huggingface.co/{repo_id} successfully!", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Upload Qwen4-35B-A3B packages to Hugging Face")
    parser.add_argument("--variant", choices=["all", "16g", "q4k"], default="all")
    parser.add_argument("--model-dir", type=str, default="models/qwen4_35b_a3b")
    parser.add_argument("--repo-16g", type=str, default="TinoBruno/moecher-qwen4-35b-a3b-16g")
    parser.add_argument("--repo-q4k", type=str, default="TinoBruno/moecher-qwen4-35b-a3b-q4k")
    parser.add_argument("--token", type=str, default=None)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    token = args.token or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    wait_for_hf_connectivity()
    who = api.whoami()
    print(f"[AUTH] Logged in to Hugging Face as: {who.get('name')}", flush=True)

    model_dir = Path(args.model_dir).resolve()
    if not model_dir.exists():
        print(f"[ERROR] Model directory does not exist: {model_dir}", flush=True)
        sys.exit(1)

    t0 = time.time()
    if args.variant in ("all", "16g"):
        publish_variant(
            api=api,
            repo_id=args.repo_16g,
            model_dir=model_dir,
            manifest_src_name="moecher_manifest_fast.json",
            experts_src_name="experts_fast.bin",
            readme_text=CARD_16G,
            private=args.private,
        )

    if args.variant in ("all", "q4k"):
        publish_variant(
            api=api,
            repo_id=args.repo_q4k,
            model_dir=model_dir,
            manifest_src_name="moecher_manifest.json",
            experts_src_name="experts.bin",
            readme_text=CARD_Q4K,
            private=args.private,
        )

    mins = (time.time() - t0) / 60.0
    print("\n" + "=" * 76, flush=True)
    print(f"  ALL REQUESTED QWEN4-35B-A3B PACKAGES PUBLISHED IN {mins:.2f} MINUTES!", flush=True)
    print("=" * 76, flush=True)


if __name__ == "__main__":
    main()
