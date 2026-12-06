#!/usr/bin/env python3
"""
quantize_qwen4.py — First-Party GPU Quantizer & Native Pack Builder for Qwen4 Family
====================================================================================
Ingests Alibaba's official `Qwen/Qwen4-35B-A3B` (or any Qwen4 family) BF16 `safetensors`
checkpoint directly — with ZERO Unsloth or third-party GGUF dependencies — and builds
MinnieTheMoEcher's native binary pack:
  - `moecher_manifest.json` (`"architecture": "qwen4"`)
  - `resident.bin`    (F32 pre-baked `(1 + w)` norms & `-exp(A_log)` SSM decays, BF16 HC/Indexer/Router, Q8_0 GDN/QSA/SharedExp/LM-Head)
  - `experts.bin`     (Contiguous `[gate_e | up_e | down_e]` per-expert single-DMA blocks in IQ2_XXS, Q4_K, Q8_0, or BF16)
  - `ple_ngram.bin`   (Concatenated PLE 2/3-gram table in IQ4_NL, Q8_0, or BF16 for zero-VRAM SSD MMap)
  - `vision.bin`      (Lossless BF16 27-block ViT weights for on-demand lazy loading via `QwenVisionTower`)
  - `expert_freq.bin` (Initial router norm heuristic or `--imatrix` activation counts for Tier-1A L1 VRAM ranking)

Usage:
  # 16GB All-VRAM IQ2_XXS pack from local official safetensors folder:
  python scripts/quantize_qwen4.py --input-dir ./Qwen4-35B-A3B --output-dir ./models/qwen4_35b_16g --mode 16g_iq2

  # 16GB Hybrid VRAM+RAM (or 24GB All-VRAM) Q4_K pack directly from official Alibaba HF repo:
  python scripts/quantize_qwen4.py --hf-repo Qwen/Qwen4-35B-A3B --output-dir ./models/qwen4_35b_q4k --mode 16g_q4k
"""

import os
import re
import sys
import json
import math
import shutil
import struct
import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import numpy as np
import torch
from safetensors import safe_open

# GGML / Minnie Quantization Type IDs (must match `qwen4_family_kernels.cu`)
GGML_TYPE_F32     = 0
GGML_TYPE_F16     = 1
GGML_TYPE_Q4_0    = 2
GGML_TYPE_Q8_0    = 8
GGML_TYPE_Q4_K    = 12
GGML_TYPE_Q6_K    = 14
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ2_XS  = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ4_NL  = 20
GGML_TYPE_BF16    = 30


def _load_ggml_common_table(table_name: str, expected_len: int) -> List[int]:
    hdr_path = Path(__file__).resolve().parent.parent / "src" / "cuda" / "ggml-common.h"
    text = hdr_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(
        rf"GGML_TABLE_BEGIN\([^,]+,\s*{re.escape(table_name)}\s*,\s*{expected_len}\)(.*?)GGML_TABLE_END\(\)",
        text,
        flags=re.DOTALL,
    )
    if not m:
        raise RuntimeError(f"Could not find {table_name}[{expected_len}] in {hdr_path}")
    vals = [int(tok, 16) for tok in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]
    if len(vals) != expected_len:
        raise RuntimeError(f"Table {table_name} length mismatch: got {len(vals)}, expected {expected_len}")
    return vals

# Official IQ4_NL non-linear 4-bit codebook (`qf4_iq4nl_lut` in `qwen4_family_kernels.cu`)
IQ4_NL_LEVELS = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

# Official IQ2_XXS 8-weight lattice & even-parity sign tables (`iq2xxs_grid` in `qwen4_family_kernels.cu`)
KSIGNS_IQ2XS = [
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
]

IQ2XXS_GRID_RAW = [
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
]


class GPUQuantizer:
    def __init__(self, device: str = "cuda"):
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        grid_mat = [[(val >> (8 * i)) & 0xFF for i in range(8)] for val in IQ2XXS_GRID_RAW]
        self.iq2_grid = torch.tensor(grid_mat, dtype=torch.float32, device=self.device)
        self.iq2_norms_sq = torch.sum(self.iq2_grid ** 2, dim=-1)

        iq2xs_raw = _load_ggml_common_table("iq2xs_grid", 512)
        iq2xs_mat = [[(val >> (8 * i)) & 0xFF for i in range(8)] for val in iq2xs_raw]
        self.iq2xs_grid = torch.tensor(iq2xs_mat, dtype=torch.float32, device=self.device)  # [512, 8]
        self.iq2xs_grid_sq = self.iq2xs_grid ** 2
        self.iq2xs_norms_sq = torch.sum(self.iq2xs_grid_sq, dim=-1)

        iq3xxs_raw = _load_ggml_common_table("iq3xxs_grid", 256)
        iq3xxs_mat = [[(val >> (8 * i)) & 0xFF for i in range(4)] for val in iq3xxs_raw]
        self.iq3xxs_grid = torch.tensor(iq3xxs_mat, dtype=torch.float32, device=self.device)  # [256, 4]
        self.iq3xxs_grid_sq = self.iq3xxs_grid ** 2
        self.iq3xxs_norms_sq = torch.sum(self.iq3xxs_grid_sq, dim=-1)

        sign_mat = [[(-1.0 if (val & (1 << i)) else 1.0) for i in range(8)] for val in KSIGNS_IQ2XS]
        self.iq2_signs = torch.tensor(sign_mat, dtype=torch.float32, device=self.device)
        self.iq4nl_levels = torch.tensor(IQ4_NL_LEVELS, dtype=torch.float32, device=self.device)

    def _expand_col_weights(self, col_weights: Optional[torch.Tensor], rows: int, cols: int) -> Optional[torch.Tensor]:
        if col_weights is None:
            return None
        cw_raw = col_weights.to(dtype=torch.float32, device=self.device).contiguous()
        if cw_raw.numel() == cols:
            cw_raw = cw_raw / cw_raw.mean().clamp(min=1e-8)
            return cw_raw.clamp(min=1e-4).view(1, cols).expand(rows, cols)
        if cw_raw.numel() % cols == 0:
            n_e = cw_raw.numel() // cols
            if rows % n_e == 0:
                cw_e = cw_raw.view(n_e, cols)
                e_mean = cw_e.mean(dim=-1, keepdim=True)
                cw_e = torch.where(e_mean > 1e-12, cw_e / e_mean.clamp(min=1e-12), torch.ones_like(cw_e)).clamp(min=1e-4)
                return cw_e.unsqueeze(1).expand(n_e, rows // n_e, cols).reshape(rows, cols)
        return None

    def to_f32_bytes(self, t: torch.Tensor) -> bytes:
        return t.detach().to(dtype=torch.float32, device="cpu").contiguous().numpy().tobytes()

    def to_bf16_bytes(self, t: torch.Tensor) -> bytes:
        u16 = t.detach().to(dtype=torch.bfloat16, device="cpu").contiguous().view(torch.uint16).numpy()
        return u16.tobytes()

    def quantize_q8_0(self, t: torch.Tensor) -> bytes:
        w = t.detach().to(dtype=torch.float32, device=self.device).contiguous()
        assert w.numel() % 32 == 0, f"Q8_0 requires numel divisible by 32, got {w.shape}"
        n_blocks = w.numel() // 32
        wb = w.view(n_blocks, 32)
        amax = wb.abs().max(dim=-1)[0]
        d_half = (amax / 127.0).to(torch.float16)
        d = d_half.to(torch.float32).unsqueeze(-1)
        qs = torch.where(d > 0, torch.round(wb / d), torch.zeros_like(wb)).clamp(-127, 127).to(torch.int8)
        rec = np.empty(n_blocks, dtype=[("d", np.uint16), ("qs", np.int8, 32)])
        rec["d"] = d_half.cpu().view(torch.uint16).numpy()
        rec["qs"] = qs.cpu().numpy()
        return rec.tobytes()

    def quantize_iq4_nl(self, t: torch.Tensor) -> bytes:
        w = t.detach().to(dtype=torch.float32, device=self.device).contiguous()
        assert w.numel() % 32 == 0, f"IQ4_NL requires numel divisible by 32, got {w.shape}"
        n_blocks = w.numel() // 32
        wb = w.view(n_blocks, 32)
        # Scale d so max(|min|/-127, max/113) fits codebook range [-127, 113]
        d_neg = (-wb.min(dim=-1)[0]).clamp(min=0.0) / 127.0
        d_pos = wb.max(dim=-1)[0].clamp(min=0.0) / 113.0
        d_half = torch.maximum(d_neg, d_pos).to(torch.float16)
        d = d_half.to(torch.float32)

        chunk = 262144
        qs_list = []
        for c in range(0, n_blocks, chunk):
            wc = wb[c : c + chunk]
            dc = d[c : c + chunk].unsqueeze(-1)
            scaled = torch.where(dc > 0, wc / dc, torch.zeros_like(wc))
            dist = (scaled.unsqueeze(-1) - self.iq4nl_levels.view(1, 1, 16)).abs()
            idx = torch.argmin(dist, dim=-1).to(torch.uint8)  # [mc, 32]
            packed = (idx[:, :16] & 0x0F) | ((idx[:, 16:] & 0x0F) << 4)  # [mc, 16]
            qs_list.append(packed.cpu().numpy())

        qs_np = np.concatenate(qs_list, axis=0)
        rec = np.empty(n_blocks, dtype=[("d", np.uint16), ("qs", np.uint8, 16)])
        rec["d"] = d_half.cpu().view(torch.uint16).numpy()
        rec["qs"] = qs_np
        return rec.tobytes()

    def quantize_q4_k(self, t: torch.Tensor) -> bytes:
        w = t.detach().to(dtype=torch.float32, device=self.device).contiguous()
        rows, cols = w.shape
        assert cols % 256 == 0, f"Q4_K requires cols divisible by 256, got {w.shape}"
        n_blocks = (rows * cols) // 256
        wb = w.view(n_blocks, 8, 32)

        w_min = wb.min(dim=-1)[0]  # [n_blocks, 8]
        w_max = wb.max(dim=-1)[0]  # [n_blocks, 8]
        mins = (-w_min).clamp(min=0.0)
        scales = ((w_max + mins) / 15.0).clamp(min=0.0)

        max_scale = scales.max(dim=-1)[0]
        max_min = mins.max(dim=-1)[0]
        d_half = (max_scale / 63.0).to(torch.float16)
        dmin_half = (max_min / 63.0).to(torch.float16)
        d = d_half.to(torch.float32).unsqueeze(-1)
        dmin = dmin_half.to(torch.float32).unsqueeze(-1)

        sc_q = torch.where(d > 0, torch.round(scales / d), torch.zeros_like(scales)).clamp(0, 63).to(torch.uint8)
        m_q = torch.where(dmin > 0, torch.round(mins / dmin), torch.zeros_like(mins)).clamp(0, 63).to(torch.uint8)

        eff_sc = (d * sc_q.to(torch.float32)).unsqueeze(-1)
        eff_m = (dmin * m_q.to(torch.float32)).unsqueeze(-1)
        q = torch.where(eff_sc > 0, torch.round((wb + eff_m) / eff_sc), torch.zeros_like(wb)).clamp(0, 15).to(torch.uint8)

        # Pack 8 sub-blocks -> 4 pairs of 64 weights (`qs[128]`: low nibble = even sub-block, high nibble = odd sub-block)
        q_pairs = q.view(n_blocks, 4, 2, 32)
        qs = (q_pairs[:, :, 0, :] & 0x0F) | ((q_pairs[:, :, 1, :] & 0x0F) << 4)
        qs_np = qs.reshape(n_blocks, 128).cpu().numpy()

        # Pack 12-byte GGML K-scales (`sc_q[0..7]` and `m_q[0..7]`, 6 bits each)
        sc_np = sc_q.cpu().numpy()
        m_np = m_q.cpu().numpy()
        kscales = np.zeros((n_blocks, 12), dtype=np.uint8)
        for j in range(4):
            kscales[:, j]     = (sc_np[:, j] & 0x3F) | ((sc_np[:, j + 4] >> 4) << 6)
            kscales[:, j + 4] = (m_np[:, j]  & 0x3F) | ((m_np[:, j + 4]  >> 4) << 6)
            kscales[:, j + 8] = (sc_np[:, j + 4] & 0x0F) | ((m_np[:, j + 4] & 0x0F) << 4)

        rec = np.empty(n_blocks, dtype=[("d", np.uint16), ("dmin", np.uint16), ("scales", np.uint8, 12), ("qs", np.uint8, 128)])
        rec["d"] = d_half.cpu().view(torch.uint16).numpy()
        rec["dmin"] = dmin_half.cpu().view(torch.uint16).numpy()
        rec["scales"] = kscales
        rec["qs"] = qs_np
        return rec.tobytes()

    def quantize_iq2_xxs(self, t: torch.Tensor, col_weights: Optional[torch.Tensor] = None) -> bytes:
        w_f32 = t.detach().to(dtype=torch.float32, device=self.device).contiguous()
        rows, cols = w_f32.shape
        assert cols % 256 == 0, f"IQ2_XXS requires cols divisible by 256, got {w_f32.shape}"
        n_blocks = (rows * cols) // 256
        w = w_f32.view(n_blocks, 8, 4, 8)

        s_neg = (w < 0).to(torch.int32)
        parity = s_neg.sum(dim=-1) % 2
        min_idx = torch.argmin(torch.abs(w), dim=-1, keepdim=True)
        s_corr = s_neg.clone()
        odd_mask = (parity == 1).unsqueeze(-1)
        s_corr.scatter_(-1, min_idx, torch.where(odd_mask, 1 - s_corr.gather(-1, min_idx), s_corr.gather(-1, min_idx)))

        s_idx = (
            s_corr[..., 0] | (s_corr[..., 1] << 1) | (s_corr[..., 2] << 2) | (s_corr[..., 3] << 3) |
            (s_corr[..., 4] << 4) | (s_corr[..., 5] << 5) | (s_corr[..., 6] << 6)
        )
        actual_signs = self.iq2_signs[s_idx]
        w_unsigned = torch.clamp(w * actual_signs, min=0.0)

        if col_weights is not None:
            cw_full = self._expand_col_weights(col_weights, rows, cols)
            cw = cw_full.reshape(n_blocks, 8, 4, 8) if cw_full is not None else None
        else:
            cw = None
        if cw is not None:
            sqrt_cw = torch.sqrt(cw)
            w_flat = (w_unsigned * sqrt_cw).view(-1, 8)
        else:
            w_flat = w_unsigned.view(-1, 8)

        best_g_chunks = []
        for c in range(0, w_flat.shape[0], 524288):
            wc = w_flat[c : c + 524288]
            dots = torch.matmul(wc, self.iq2_grid.t())
            dots.pow_(2).div_(self.iq2_norms_sq.unsqueeze(0))
            best_g_chunks.append(torch.argmax(dots, dim=-1))
        best_g = torch.cat(best_g_chunks, dim=0).view(n_blocks, 8, 4)
        best_grids = self.iq2_grid[best_g]

        if cw is not None:
            dot_sub = torch.sum(w_unsigned * best_grids * cw, dim=(-1, -2))
            nsq_sub = torch.sum((best_grids ** 2) * cw, dim=(-1, -2)).clamp(min=1e-8)
        else:
            dot_sub = torch.sum(w_unsigned * best_grids, dim=(-1, -2))
            nsq_sub = torch.sum(best_grids ** 2, dim=(-1, -2)).clamp(min=1e-8)

        db_opt = (dot_sub / nsq_sub).clamp(min=0.0)
        d_max = db_opt.max(dim=-1)[0]
        d_half = torch.where(d_max > 0, (d_max / 3.875).clamp(min=1e-8), torch.zeros_like(d_max)).to(torch.float16)
        d = d_half.to(torch.float32).unsqueeze(-1)
        delta = torch.where(d > 0, torch.round((db_opt / (0.25 * d)) - 0.5), torch.zeros_like(db_opt)).clamp(0, 15).to(torch.int32)

        aux0 = (best_g[..., 0] & 0xFF) | ((best_g[..., 1] & 0xFF) << 8) | ((best_g[..., 2] & 0xFF) << 16) | ((best_g[..., 3] & 0xFF) << 24)
        aux1 = (s_idx[..., 0] & 0x7F) | ((s_idx[..., 1] & 0x7F) << 7) | ((s_idx[..., 2] & 0x7F) << 14) | ((s_idx[..., 3] & 0x7F) << 21) | ((delta & 0x0F) << 28)
        aux32 = torch.stack([aux0, aux1], dim=-1).view(n_blocks, 16).cpu().numpy().astype(np.uint32)

        rec = np.empty(n_blocks, dtype=[("d", np.uint16), ("qs", np.uint32, 16)])
        rec["d"] = d_half.cpu().view(torch.uint16).numpy()
        rec["qs"] = aux32
        return rec.tobytes()

    def quantize_iq2_xs(self, t: torch.Tensor, col_weights: Optional[torch.Tensor] = None) -> bytes:
        """2.3125 bpw (74 B / 256): 512-entry 8-weight lattice + 16-element sub-scales + 2-pass exact-scale imatrix L2."""
        w_f32 = t.detach().to(dtype=torch.float32, device=self.device).contiguous()
        rows, cols = w_f32.shape
        assert cols % 256 == 0, f"IQ2_XS requires cols divisible by 256, got {w_f32.shape}"
        n_blocks = (rows * cols) // 256
        # 16 sub-blocks of 16 weights = [n_blocks, 16, 2, 8]
        w = w_f32.view(n_blocks, 16, 2, 8)
        cw_full = self._expand_col_weights(col_weights, rows, cols)
        cw = cw_full.reshape(n_blocks, 16, 2, 8) if cw_full is not None else None

        # Even-parity sign optimization (flips least-important weight sign when odd parity)
        s_neg = (w < 0).to(torch.int32)
        parity = s_neg.sum(dim=-1) % 2
        imp_mag = torch.abs(w) * (torch.sqrt(cw) if cw is not None else 1.0)
        min_idx = torch.argmin(imp_mag, dim=-1, keepdim=True)
        s_corr = s_neg.clone()
        odd_mask = (parity == 1).unsqueeze(-1)
        s_corr.scatter_(-1, min_idx, torch.where(odd_mask, 1 - s_corr.gather(-1, min_idx), s_corr.gather(-1, min_idx)))

        s_idx = (
            s_corr[..., 0] | (s_corr[..., 1] << 1) | (s_corr[..., 2] << 2) | (s_corr[..., 3] << 3) |
            (s_corr[..., 4] << 4) | (s_corr[..., 5] << 5) | (s_corr[..., 6] << 6)
        )  # [n_blocks, 16, 2]
        actual_signs = self.iq2_signs[s_idx]
        w_unsigned = torch.clamp(w * actual_signs, min=0.0)

        def pick_grids_at_scale(scale_16: torch.Tensor) -> torch.Tensor:
            inv_s = torch.where(scale_16 > 1e-12, 1.0 / scale_16.clamp(min=1e-12), torch.zeros_like(scale_16))
            tgt = (w_unsigned * inv_s.unsqueeze(-1).unsqueeze(-1)).reshape(-1, 8)
            cw8 = cw.reshape(-1, 8) if cw is not None else None
            out_chunks = []
            step = 262144
            grid_t = self.iq2xs_grid.t()
            grid_sq_t = self.iq2xs_grid_sq.t()
            for c0 in range(0, tgt.shape[0], step):
                tc_sub = tgt[c0 : c0 + step]
                if cw8 is not None:
                    cwc = cw8[c0 : c0 + step]
                    scores = 2.0 * torch.matmul(tc_sub * cwc, grid_t) - torch.matmul(cwc, grid_sq_t)
                else:
                    scores = 2.0 * torch.matmul(tc_sub, grid_t) - self.iq2xs_norms_sq.unsqueeze(0)
                out_chunks.append(torch.argmax(scores, dim=-1))
            return torch.cat(out_chunks, dim=0).view(n_blocks, 16, 2)

        # Pass 1: initial scale from sub-block max / 43.0 (max element in iq2xs_grid is 0x2b = 43)
        init_db = w_unsigned.amax(dim=(-1, -2)) / 43.0  # [n_blocks, 16]
        best_g = pick_grids_at_scale(init_db)

        # Pass 2: compute exact quantized d_half & 4-bit ls[16], then refine lattice codewords at exact quantized scale!
        for _ in range(2):
            best_grids = self.iq2xs_grid[best_g]
            if cw is not None:
                dot_sub = torch.sum(w_unsigned * best_grids * cw, dim=(-1, -2))
                nsq_sub = torch.sum((best_grids ** 2) * cw, dim=(-1, -2)).clamp(min=1e-8)
            else:
                dot_sub = torch.sum(w_unsigned * best_grids, dim=(-1, -2))
                nsq_sub = torch.sum(best_grids ** 2, dim=(-1, -2)).clamp(min=1e-8)
            db_opt = (dot_sub / nsq_sub).clamp(min=0.0)  # [n_blocks, 16]
            d_max = db_opt.max(dim=-1)[0]
            d_half = torch.where(d_max > 0, (d_max / 3.875).clamp(min=1e-8), torch.zeros_like(d_max)).to(torch.float16)
            d = d_half.to(torch.float32).unsqueeze(-1)
            ls = torch.where(d > 0, torch.round((db_opt / (0.25 * d)) - 0.5), torch.zeros_like(db_opt)).clamp(0, 15).to(torch.int32)
            eff_db = d * 0.125 * (2.0 * ls.to(torch.float32) + 1.0)
            best_g = pick_grids_at_scale(eff_db)

        qs_u16 = ((best_g & 0x1FF) | ((s_idx & 0x7F) << 9)).reshape(n_blocks, 32).to(torch.int32)
        ls_pairs = ls.view(n_blocks, 8, 2)
        scales_u8 = ((ls_pairs[:, :, 0] & 0x0F) | ((ls_pairs[:, :, 1] & 0x0F) << 4)).to(torch.uint8)

        rec = np.empty(n_blocks, dtype=[("d", np.uint16), ("qs", np.uint16, 32), ("scales", np.uint8, 8)])
        rec["d"] = d_half.cpu().view(torch.uint16).numpy()
        rec["qs"] = qs_u16.cpu().numpy().astype(np.uint16)
        rec["scales"] = scales_u8.cpu().numpy()
        return rec.tobytes()

    def quantize_iq3_xxs(self, t: torch.Tensor, col_weights: Optional[torch.Tensor] = None) -> bytes:
        """3.0625 bpw (98 B / 256): 256-entry 4-weight lattice + 32-element sub-scales + 2-pass exact-scale imatrix L2."""
        w_f32 = t.detach().to(dtype=torch.float32, device=self.device).contiguous()
        rows, cols = w_f32.shape
        assert cols % 256 == 0, f"IQ3_XXS requires cols divisible by 256, got {w_f32.shape}"
        n_blocks = (rows * cols) // 256
        # 8 sub-blocks of 32 weights = [n_blocks, 8, 4, 8]
        w = w_f32.view(n_blocks, 8, 4, 8)
        cw_full = self._expand_col_weights(col_weights, rows, cols)
        cw = cw_full.reshape(n_blocks, 8, 4, 8) if cw_full is not None else None

        s_neg = (w < 0).to(torch.int32)
        parity = s_neg.sum(dim=-1) % 2
        imp_mag = torch.abs(w) * (torch.sqrt(cw) if cw is not None else 1.0)
        min_idx = torch.argmin(imp_mag, dim=-1, keepdim=True)
        s_corr = s_neg.clone()
        odd_mask = (parity == 1).unsqueeze(-1)
        s_corr.scatter_(-1, min_idx, torch.where(odd_mask, 1 - s_corr.gather(-1, min_idx), s_corr.gather(-1, min_idx)))

        s_idx = (
            s_corr[..., 0] | (s_corr[..., 1] << 1) | (s_corr[..., 2] << 2) | (s_corr[..., 3] << 3) |
            (s_corr[..., 4] << 4) | (s_corr[..., 5] << 5) | (s_corr[..., 6] << 6)
        )  # [n_blocks, 8, 4]
        actual_signs = self.iq2_signs[s_idx]
        w_unsigned = torch.clamp(w * actual_signs, min=0.0)  # [n_blocks, 8, 4, 8]
        w_u4 = w_unsigned.view(n_blocks, 8, 8, 4)
        cw_u4 = cw.view(n_blocks, 8, 8, 4) if cw is not None else None

        def pick_grids4_at_scale(scale_8: torch.Tensor) -> torch.Tensor:
            inv_s = torch.where(scale_8 > 1e-12, 1.0 / scale_8.clamp(min=1e-12), torch.zeros_like(scale_8))
            tgt = (w_u4 * inv_s.unsqueeze(-1).unsqueeze(-1)).reshape(-1, 4)
            cw4 = cw_u4.reshape(-1, 4) if cw_u4 is not None else None
            out_chunks = []
            step = 524288
            grid_t = self.iq3xxs_grid.t()
            grid_sq_t = self.iq3xxs_grid_sq.t()
            for c0 in range(0, tgt.shape[0], step):
                tc_sub = tgt[c0 : c0 + step]
                if cw4 is not None:
                    cwc = cw4[c0 : c0 + step]
                    scores = 2.0 * torch.matmul(tc_sub * cwc, grid_t) - torch.matmul(cwc, grid_sq_t)
                else:
                    scores = 2.0 * torch.matmul(tc_sub, grid_t) - self.iq3xxs_norms_sq.unsqueeze(0)
                out_chunks.append(torch.argmax(scores, dim=-1))
            return torch.cat(out_chunks, dim=0).view(n_blocks, 8, 8)

        # Max element in iq3xxs_grid is 0x3e = 62
        init_db = w_u4.amax(dim=(-1, -2)) / 62.0  # [n_blocks, 8]
        best_g = pick_grids4_at_scale(init_db)

        for _ in range(2):
            best_grids = self.iq3xxs_grid[best_g]  # [n_blocks, 8, 8, 4]
            if cw_u4 is not None:
                dot_sub = torch.sum(w_u4 * best_grids * cw_u4, dim=(-1, -2))
                nsq_sub = torch.sum((best_grids ** 2) * cw_u4, dim=(-1, -2)).clamp(min=1e-8)
            else:
                dot_sub = torch.sum(w_u4 * best_grids, dim=(-1, -2))
                nsq_sub = torch.sum(best_grids ** 2, dim=(-1, -2)).clamp(min=1e-8)
            db_opt = (dot_sub / nsq_sub).clamp(min=0.0)  # [n_blocks, 8]
            d_max = db_opt.max(dim=-1)[0]
            # eff_db = 0.25 * d * (2 * ls + 1) -> max at ls=15 is 7.75 * d
            d_half = torch.where(d_max > 0, (d_max / 7.75).clamp(min=1e-8), torch.zeros_like(d_max)).to(torch.float16)
            d = d_half.to(torch.float32).unsqueeze(-1)
            ls = torch.where(d > 0, torch.round((db_opt / (0.5 * d)) - 0.5), torch.zeros_like(db_opt)).clamp(0, 15).to(torch.int32)
            eff_db = 0.25 * d * (2.0 * ls.to(torch.float32) + 1.0)
            best_g = pick_grids4_at_scale(eff_db)

        qs_grid64 = best_g.reshape(n_blocks, 64).to(torch.uint8).cpu().numpy()
        aux32 = (
            (s_idx[:, :, 0] & 0x7F) |
            ((s_idx[:, :, 1] & 0x7F) << 7) |
            ((s_idx[:, :, 2] & 0x7F) << 14) |
            ((s_idx[:, :, 3] & 0x7F) << 21) |
            ((ls & 0x0F) << 28)
        ).cpu().numpy().astype(np.uint32)

        rec = np.empty(n_blocks, dtype=[("d", np.uint16), ("qs", np.uint8, 64), ("aux", np.uint32, 8)])
        rec["d"] = d_half.cpu().view(torch.uint16).numpy()
        rec["qs"] = qs_grid64
        rec["aux"] = aux32
        return rec.tobytes()

    def quantize_by_type(self, t: torch.Tensor, ggml_type: int, col_weights: Optional[torch.Tensor] = None) -> bytes:
        if ggml_type == GGML_TYPE_F32:
            return self.to_f32_bytes(t)
        if ggml_type == GGML_TYPE_BF16:
            return self.to_bf16_bytes(t)
        if ggml_type == GGML_TYPE_Q8_0:
            return self.quantize_q8_0(t)
        if ggml_type == GGML_TYPE_IQ4_NL:
            return self.quantize_iq4_nl(t)
        if ggml_type == GGML_TYPE_Q4_K:
            return self.quantize_q4_k(t)
        if ggml_type == GGML_TYPE_IQ2_XXS:
            return self.quantize_iq2_xxs(t, col_weights=col_weights)
        if ggml_type == GGML_TYPE_IQ2_XS:
            return self.quantize_iq2_xs(t, col_weights=col_weights)
        if ggml_type == GGML_TYPE_IQ3_XXS:
            return self.quantize_iq3_xxs(t, col_weights=col_weights)
        raise ValueError(f"Unsupported ggml_type={ggml_type}")


class SafetensorsShardReader:
    """Streams tensors on-demand from local safetensors files or an official Hugging Face repo."""

    def __init__(self, input_dir: Optional[Path], hf_repo: Optional[str], cache_dir: Optional[Path]):
        self.input_dir = input_dir
        self.hf_repo = hf_repo
        self.cache_dir = cache_dir
        self.weight_map: Dict[str, str] = {}
        self._open_shard_name: Optional[str] = None
        self._open_handle = None

        if self.input_dir is not None:
            idx_path = self.input_dir / "model.safetensors.index.json"
            single_path = self.input_dir / "model.safetensors"
            if idx_path.exists():
                self.weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
            elif single_path.exists():
                with safe_open(str(single_path), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        self.weight_map[k] = "model.safetensors"
            else:
                for sf in sorted(self.input_dir.glob("*.safetensors")):
                    with safe_open(str(sf), framework="pt", device="cpu") as f:
                        for k in f.keys():
                            self.weight_map[k] = sf.name
        elif self.hf_repo is not None:
            from huggingface_hub import hf_hub_download
            idx_file = hf_hub_download(repo_id=self.hf_repo, filename="model.safetensors.index.json", cache_dir=self.cache_dir)
            self.weight_map = json.loads(Path(idx_file).read_text(encoding="utf-8"))["weight_map"]
        else:
            raise ValueError("Provide either --input-dir or --hf-repo")

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def keys(self):
        return self.weight_map.keys()

    def _resolve_shard(self, shard_name: str) -> Path:
        if self.input_dir is not None:
            return self.input_dir / shard_name
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo_id=self.hf_repo, filename=shard_name, cache_dir=self.cache_dir))

    def get(self, key: str) -> torch.Tensor:
        shard_name = self.weight_map[key]
        if self._open_shard_name != shard_name:
            self._open_handle = None
            shard_path = self._resolve_shard(shard_name)
            self._open_handle = safe_open(str(shard_path), framework="pt", device="cpu")
            self._open_shard_name = shard_name
        return self._open_handle.get_tensor(key)


def load_imatrix_dat(path: Optional[str]) -> Dict[str, torch.Tensor]:
    if not path or not os.path.exists(path):
        return {}
    entries: Dict[str, torch.Tensor] = {}
    with open(path, "rb") as f:
        hdr = f.read(4)
        if len(hdr) < 4:
            return entries
        n_entries = struct.unpack("<i", hdr)[0]
        for _ in range(n_entries):
            rl = f.read(4)
            if not rl:
                break
            nlen = struct.unpack("<i", rl)[0]
            name = f.read(nlen).decode("utf-8", errors="ignore")
            _ncall, nval = struct.unpack("<ii", f.read(8))
            vals = np.frombuffer(f.read(nval * 4), dtype=np.float32).copy()
            entries[name] = torch.from_numpy(vals)
    return entries


def align64(fp) -> int:
    pos = fp.tell()
    pad = (64 - (pos % 64)) % 64
    if pad:
        fp.write(b"\x00" * pad)
    return fp.tell()


def fetch_json_or_copy(
    input_dir: Optional[Path],
    hf_repo: Optional[str],
    out_dir: Path,
    filename: str,
    required: bool = False,
    fallback_relpaths: Optional[List[str]] = None,
) -> Optional[Path]:
    dst = out_dir / Path(filename).name
    candidates = [filename] + (fallback_relpaths or [])
    if input_dir is not None:
        for rel in candidates:
            src = input_dir / rel
            if src.exists():
                if src.resolve() != dst.resolve():
                    shutil.copy2(src, dst)
                return dst
    elif hf_repo is not None:
        from huggingface_hub import hf_hub_download
        for rel in candidates:
            try:
                p = Path(hf_hub_download(repo_id=hf_repo, filename=rel))
                shutil.copy2(p, dst)
                return dst
            except Exception:
                continue
    if required and not dst.exists():
        raise FileNotFoundError(f"Required file '{filename}' not found (tried: {candidates})")
    return dst if dst.exists() else None


def main():
    ap = argparse.ArgumentParser(description="First-party Qwen4 Family GPU Quantizer for MinnieTheMoEcher")
    ap.add_argument("--input-dir", type=str, default=None, help="Local directory with official Qwen4 safetensors & config.json")
    ap.add_argument("--hf-repo", type=str, default=None, help="Official Hugging Face repo (e.g. Qwen/Qwen4-35B-A3B)")
    ap.add_argument("--cache-dir", type=str, default=None, help="Optional HF shard download cache directory")
    ap.add_argument("--output-dir", type=str, required=True, help="Output directory for native MinnieTheMoEcher pack")
    ap.add_argument("--mode", type=str, default="16g_fast",
                    choices=["16g_fast", "16g_iq2", "16g_q4k", "q8_0", "bf16_ref"],
                    help="Quantization profile: 16g_fast (16GB All-VRAM mixed IQ3_XXS/IQ2_XS), 16g_q4k (16GB Hybrid / 24GB VRAM), 16g_iq2, q8_0, bf16_ref")
    ap.add_argument("--imatrix", type=str, default=None, help="Optional imatrix.dat for importance-weighted expert quantization")
    ap.add_argument("--reuse-resident-dir", type=str, default=None,
                    help="Optional existing pack dir whose resident.bin / ple_ngram.bin / vision.bin should be shared without re-quantizing")
    ap.add_argument("--manifest-name", type=str, default=None,
                    help="Optional output manifest filename (e.g. moecher_manifest_fast.json)")
    ap.add_argument("--expert-bin-name", type=str, default=None,
                    help="Optional output expert binary filename (e.g. experts_fast.bin)")
    ap.add_argument("--device", type=str, default="cuda", help="Quantization device (cuda or cpu)")
    args = ap.parse_args()

    in_dir = Path(args.input_dir) if args.input_dir else None
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None

    # When `--hf-repo` is provided with `--cache-dir`, materialize directly into `local_dir=cache_dir`
    # via `snapshot_download` (uses Rust `hf_xet` parallel downloader with zero Windows symlink duplication!)
    if in_dir is None and args.hf_repo and cache_dir is not None:
        from huggingface_hub import snapshot_download
        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Qwen4 Quantizer] Downloading official '{args.hf_repo}' -> {cache_dir} ...", flush=True)
        snapshot_download(
            repo_id=args.hf_repo,
            local_dir=str(cache_dir),
            ignore_patterns=["*.md", "LICENSE", ".gitattributes"],
            max_workers=8,
        )
        in_dir = cache_dir

    # Copy config & tokenizer assets (official Qwen/Qwen4-35B-A3B places HF `tokenizer.json` under `tokenizer-compat/`)
    cfg_path = fetch_json_or_copy(in_dir, args.hf_repo, out_dir, "config.json", required=True)
    fetch_json_or_copy(in_dir, args.hf_repo, out_dir, "tokenizer.json", required=False, fallback_relpaths=["tokenizer-compat/tokenizer.json"])
    fetch_json_or_copy(in_dir, args.hf_repo, out_dir, "chat_template.jinja", required=False, fallback_relpaths=["tokenizer-compat/chat_template.jinja"])
    for aux in ["generation_config.json", "tokenizer_config.json", "preprocessor_config.json"]:
        fetch_json_or_copy(in_dir, args.hf_repo, out_dir, aux, required=False, fallback_relpaths=[f"tokenizer-compat/{aux}"])

    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = raw_cfg.get("text_config", raw_cfg)
    vc = raw_cfg.get("vision_config", None)

    reader = SafetensorsShardReader(in_dir, args.hf_repo, cache_dir)
    quant = GPUQuantizer(device=args.device)
    imatrix = load_imatrix_dat(args.imatrix)

    # Select GGML types for this mode
    if args.mode == "bf16_ref":
        dense_proj_type = GGML_TYPE_BF16
        embd_type       = GGML_TYPE_BF16
        lm_head_type    = GGML_TYPE_BF16
        exp_type        = GGML_TYPE_BF16
        ple_table_type  = GGML_TYPE_BF16
        exp_dtype_name  = "bf16"
    elif args.mode == "q8_0":
        dense_proj_type = GGML_TYPE_Q8_0
        embd_type       = GGML_TYPE_Q8_0
        lm_head_type    = GGML_TYPE_Q8_0
        exp_type        = GGML_TYPE_Q8_0
        ple_table_type  = GGML_TYPE_Q8_0
        exp_dtype_name  = "q8_0"
    elif args.mode == "16g_q4k":
        dense_proj_type = GGML_TYPE_Q8_0
        embd_type       = GGML_TYPE_Q8_0
        lm_head_type    = GGML_TYPE_Q8_0
        exp_type        = GGML_TYPE_Q4_K
        ple_table_type  = GGML_TYPE_IQ4_NL
        exp_dtype_name  = "q4_k"
    elif args.mode == "16g_fast":
        dense_proj_type = GGML_TYPE_Q8_0
        embd_type       = GGML_TYPE_Q8_0
        lm_head_type    = GGML_TYPE_Q8_0
        exp_type        = GGML_TYPE_IQ2_XS
        ple_table_type  = GGML_TYPE_IQ4_NL
        exp_dtype_name  = "iq3_xxs_iq2_xs"
    else:  # 16g_iq2
        dense_proj_type = GGML_TYPE_Q8_0
        embd_type       = GGML_TYPE_Q8_0
        lm_head_type    = GGML_TYPE_Q8_0
        exp_type        = GGML_TYPE_IQ2_XXS
        ple_table_type  = GGML_TYPE_IQ4_NL
        exp_dtype_name  = "iq2_xxs"

    # Supports both multimodal `model.language_model.*` and standalone text `model.*` prefixes
    lm_pfx = "model.language_model." if reader.has("model.language_model.embed_tokens.weight") else "model."

    num_layers    = int(tc["num_hidden_layers"])
    hidden_size   = int(tc["hidden_size"])
    vocab_size    = int(tc["vocab_size"])
    hc_count      = int(tc.get("hc_count", 4))
    hc_lowrank    = int(tc.get("hc_lowrank", 256))
    n_experts     = int(tc.get("num_experts", tc.get("n_routed_experts", 256)))
    top_k         = int(tc.get("num_experts_per_tok", 8))
    moe_inter     = int(tc["moe_intermediate_size"])
    shared_inter  = int(tc.get("shared_expert_intermediate_size", moe_inter))
    idx_q_heads   = int(tc.get("indexer_n_heads", 4))
    idx_head_dim  = int(tc.get("indexer_head_dim", 128))
    ple_layer_ids = tc.get("ple_layer_ids", [])
    ple_layer_idx = (int(ple_layer_ids[0]) - 1) if ple_layer_ids else -1

    layer_types = tc.get("layer_types", None)
    if layer_types is None:
        interval = int(tc.get("full_attention_interval", 4))
        layer_types = ["full_attention" if ((l + 1) % interval == 0) else "linear_attention" for l in range(num_layers)]

    has_mtp = reader.has("mtp.fc_embedding.weight") and reader.has("mtp.layers.0.mlp.gate.weight")

    print(f"[Qwen4 Quantizer] Mode={args.mode} | Layers={num_layers} (+MTP={int(has_mtp)}) | Hidden={hidden_size} | Experts={n_experts}xTop{top_k}")

    reuse_dir = Path(args.reuse_resident_dir) if args.reuse_resident_dir else None
    ple_pfx = f"{lm_pfx}layers.{ple_layer_idx}.ple." if ple_layer_idx >= 0 else ""
    has_ple = (ple_layer_idx >= 0) and reader.has(ple_pfx + "key_proj.weight")

    if reuse_dir is not None and (reuse_dir / "moecher_manifest.json").exists():
        base_manifest = json.loads((reuse_dir / "moecher_manifest.json").read_text(encoding="utf-8"))
        dense_tensors = base_manifest["dense_tensors"]
        ple_bin_name = base_manifest.get("ple_bin", None)
        vision_bin_name = base_manifest.get("vision_bin", None)
        vision_tensors = base_manifest.get("vision_tensors", {})
        base_qcfg = base_manifest.get("qwen4_config", {})
        ple_meta = {
            k: base_qcfg[k]
            for k in ("ple_ggml_type", "ple_total_rows", "ple_layer_multipliers", "ple_head_offsets", "ple_head_vocab_sizes")
            if k in base_qcfg
        }
        if reuse_dir.resolve() != out_dir.resolve():
            for shared_f in ["resident.bin", ple_bin_name, vision_bin_name]:
                if shared_f and (reuse_dir / shared_f).exists() and not (out_dir / shared_f).exists():
                    shutil.copy2(reuse_dir / shared_f, out_dir / shared_f)
        print(f"[Qwen4 Quantizer] Reusing resident.bin / ple_ngram.bin / vision.bin metadata from {reuse_dir}", flush=True)
    else:
        # =========================================================================
        # 1. Build `resident.bin`
        # =========================================================================
        dense_tensors = {}
        resident_path = out_dir / "resident.bin"

        with open(resident_path, "wb") as res_fp:
            def write_dense(dst_name: str, tensor: torch.Tensor, ggml_type: int):
                off = align64(res_fp)
                raw = quant.quantize_by_type(tensor, ggml_type)
                res_fp.write(raw)
                dense_tensors[dst_name] = {
                    "offset": off,
                    "nbytes": len(raw),
                    "ggml_type": ggml_type,
                    "shape": list(tensor.shape),
                }

            def write_rmsnorm_zero_centered(dst_name: str, src_key: str):
                # Official `Qwen4MoeTextRMSNorm`: `output * (1.0 + weight.float())` (`modeling_qwen4_moe.py:95`)
                w = reader.get(src_key).to(torch.float32) + 1.0
                write_dense(dst_name, w, GGML_TYPE_F32)

            def write_f32_direct(dst_name: str, t: torch.Tensor):
                write_dense(dst_name, t.to(torch.float32), GGML_TYPE_F32)

            # Global embedding + final HC mixer + LM head
            emb_w = reader.get(f"{lm_pfx}embed_tokens.weight")
            # Fallback if cols aren't divisible by 32 in micro test configs
            eff_embd_type = embd_type if (emb_w.shape[-1] % 32 == 0) else GGML_TYPE_BF16
            eff_dense_type = dense_proj_type if (hidden_size % 32 == 0 and shared_inter % 32 == 0) else GGML_TYPE_BF16
            eff_lm_type = lm_head_type if (hidden_size % 32 == 0) else GGML_TYPE_BF16

            write_dense("token_embd.weight", emb_w, eff_embd_type)
            write_rmsnorm_zero_centered("output_hc_norm.weight", f"{lm_pfx}hyper_connection_mixer.hc_norm.weight")
            write_dense("output_hc_down.weight", reader.get(f"{lm_pfx}hyper_connection_mixer.input_mix_weight_down.weight"), GGML_TYPE_BF16)
            write_dense("output_hc_up.weight", reader.get(f"{lm_pfx}hyper_connection_mixer.input_mix_weight_up.weight"), GGML_TYPE_BF16)

            lm_w = reader.get("lm_head.weight") if reader.has("lm_head.weight") else emb_w
            write_dense("output.weight", lm_w, eff_lm_type)

            # Helper to export dense tensors for a transformer block (Trunk `l` or MTP `num_layers`)
            def export_layer_dense(l_dst: int, src_pfx: str, is_qsa: bool):
                dpfx = f"blk.{l_dst}."
                write_rmsnorm_zero_centered(dpfx + "hc_attn_norm.weight",   src_pfx + "attn_hyper_connection.hc_norm.weight")
                write_dense(dpfx + "hc_attn_down.weight",   reader.get(src_pfx + "attn_hyper_connection.input_mix_weight_down.weight"), GGML_TYPE_BF16)
                write_dense(dpfx + "hc_attn_up.weight",     reader.get(src_pfx + "attn_hyper_connection.input_mix_weight_up.weight"),   GGML_TYPE_BF16)
                write_dense(dpfx + "hc_attn_inject.weight", reader.get(src_pfx + "attn_hyper_connection.block_inject_weight.weight"),   GGML_TYPE_BF16)

                write_rmsnorm_zero_centered(dpfx + "hc_ffn_norm.weight",    src_pfx + "mlp_hyper_connection.hc_norm.weight")
                write_dense(dpfx + "hc_ffn_down.weight",    reader.get(src_pfx + "mlp_hyper_connection.input_mix_weight_down.weight"),  GGML_TYPE_BF16)
                write_dense(dpfx + "hc_ffn_up.weight",      reader.get(src_pfx + "mlp_hyper_connection.input_mix_weight_up.weight"),    GGML_TYPE_BF16)
                write_dense(dpfx + "hc_ffn_inject.weight",  reader.get(src_pfx + "mlp_hyper_connection.block_inject_weight.weight"),    GGML_TYPE_BF16)

                if not is_qsa:
                    ap = src_pfx + "linear_attn."
                    write_dense(dpfx + "gdn_qkv.weight", reader.get(ap + "in_proj_qkv.weight"), eff_dense_type)
                    write_dense(dpfx + "gdn_z.weight",   reader.get(ap + "in_proj_z.weight"),   eff_dense_type)
                    write_dense(dpfx + "gdn_a.weight",   reader.get(ap + "in_proj_a.weight"),   GGML_TYPE_BF16)
                    write_dense(dpfx + "gdn_b.weight",   reader.get(ap + "in_proj_b.weight"),   GGML_TYPE_BF16)
                    conv_w = reader.get(ap + "linear_conv1d.weight" if reader.has(ap + "linear_conv1d.weight") else ap + "conv1d.weight")
                    write_f32_direct(dpfx + "gdn_conv1d.weight", conv_w.squeeze(1))
                    # Bake `-exp(A_log)` in F32; keep `Qwen4MoeTextRMSNormGated` 1-centered (`modeling_qwen4_moe.py:117`)!
                    ssm_a = -torch.exp(reader.get(ap + "A_log").to(torch.float32))
                    write_f32_direct(dpfx + "gdn_ssm_a", ssm_a)
                    write_f32_direct(dpfx + "gdn_dt_bias", reader.get(ap + "dt_bias"))
                    write_f32_direct(dpfx + "gdn_ssm_norm.weight", reader.get(ap + "norm.weight"))
                    write_dense(dpfx + "gdn_out.weight", reader.get(ap + "out_proj.weight"), eff_dense_type)
                else:
                    sp = src_pfx + "self_attn."
                    write_dense(dpfx + "qsa_q.weight",   reader.get(sp + "q_proj.weight"), eff_dense_type)
                    write_dense(dpfx + "qsa_k.weight",   reader.get(sp + "k_proj.weight"), eff_dense_type)
                    write_dense(dpfx + "qsa_v.weight",   reader.get(sp + "v_proj.weight"), eff_dense_type)
                    write_rmsnorm_zero_centered(dpfx + "qsa_q_norm.weight", sp + "q_norm.weight")
                    write_rmsnorm_zero_centered(dpfx + "qsa_k_norm.weight", sp + "k_norm.weight")
                    write_dense(dpfx + "qsa_out.weight", reader.get(sp + "o_proj.weight"), eff_dense_type)

                    # Split fused `indexer.index_qk_proj.weight [idx_q_dim + idx_head_dim, hidden]` -> `q [idx_q_dim, H]` + `k [idx_head_dim, H]`
                    idx_qk = reader.get(sp + "indexer.index_qk_proj.weight")
                    idx_q_dim = idx_q_heads * idx_head_dim
                    write_dense(dpfx + "qsa_idx_q.weight", idx_qk[:idx_q_dim].contiguous(), GGML_TYPE_BF16)
                    write_dense(dpfx + "qsa_idx_k.weight", idx_qk[idx_q_dim:].contiguous(), GGML_TYPE_BF16)
                    write_rmsnorm_zero_centered(dpfx + "qsa_idx_q_norm.weight", sp + "indexer.q_layernorm.weight")
                    write_rmsnorm_zero_centered(dpfx + "qsa_idx_k_norm.weight", sp + "indexer.k_layernorm.weight")

                mp = src_pfx + "mlp."
                write_dense(dpfx + "ffn_gate_inp.weight",       reader.get(mp + "gate.weight"),               GGML_TYPE_BF16)
                write_dense(dpfx + "ffn_gate_inp_shexp.weight", reader.get(mp + "shared_expert_gate.weight"), GGML_TYPE_BF16)
                write_dense(dpfx + "ffn_gate_shexp.weight",     reader.get(mp + "shared_expert.gate_proj.weight"), eff_dense_type)
                write_dense(dpfx + "ffn_up_shexp.weight",       reader.get(mp + "shared_expert.up_proj.weight"),   eff_dense_type)
                write_dense(dpfx + "ffn_down_shexp.weight",     reader.get(mp + "shared_expert.down_proj.weight"), eff_dense_type)

            for l in range(num_layers):
                is_qsa = (layer_types[l] in ("full_attention", "indexed_attention", 0))
                export_layer_dense(l, f"{lm_pfx}layers.{l}.", is_qsa)

            # Layer-1 PLE projections & norms
            if has_ple:
                write_rmsnorm_zero_centered("ple.norm_q.weight", ple_pfx + "norm_query.weight")
                write_rmsnorm_zero_centered("ple.norm_k.weight", ple_pfx + "norm_key.weight")
                write_rmsnorm_zero_centered("ple.norm_c.weight", ple_pfx + "norm_conv.weight")
                write_dense("ple.key_proj.weight", reader.get(ple_pfx + "key_proj.weight"), eff_dense_type)
                write_dense("ple.val_proj.weight", reader.get(ple_pfx + "value_proj.weight"), eff_dense_type)
                write_f32_direct("ple.conv1d.weight", reader.get(ple_pfx + "conv1d.weight").squeeze(1))

            # Native NextN MTP dense weights
            if has_mtp:
                write_rmsnorm_zero_centered("mtp.pre_fc_norm_emb.weight", "mtp.pre_fc_norm_embedding.weight")
                write_rmsnorm_zero_centered("mtp.pre_fc_norm_hid.weight", "mtp.pre_fc_norm_hidden.weight")
                write_dense("mtp.fc_emb.weight", reader.get("mtp.fc_embedding.weight"), eff_dense_type)
                write_dense("mtp.fc_hid.weight", reader.get("mtp.fc_hidden.weight"),    eff_dense_type)
                write_rmsnorm_zero_centered("mtp.hc_head_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight")
                write_dense("mtp.hc_head_down.weight", reader.get("mtp.hyper_connection_mixer.input_mix_weight_down.weight"), GGML_TYPE_BF16)
                write_dense("mtp.hc_head_up.weight",   reader.get("mtp.hyper_connection_mixer.input_mix_weight_up.weight"),   GGML_TYPE_BF16)
                export_layer_dense(num_layers, "mtp.layers.0.", True)

        print(f"[Qwen4 Quantizer] Wrote resident.bin ({resident_path.stat().st_size / (1024**2):.2f} MiB, {len(dense_tensors)} tensors)", flush=True)

        # =========================================================================
        # 2. Build `ple_ngram.bin` (SSD MMap N-Gram Table)
        # =========================================================================
        ple_meta = {}
        ple_bin_name = None
        if has_ple:
            emb_pfx = ple_pfx + "ple_embedding."
            mults = [int(x) for x in reader.get(emb_pfx + "layer_multipliers").view(-1).tolist()]
            offsets = [int(x) for x in reader.get(emb_pfx + "ngram_heads_offsets").view(-1).tolist()]
            vsizes = [int(x) for x in reader.get(emb_pfx + "ngram_heads_vocab_sizes").view(-1).tolist()]

            ple_bin_path = out_dir / "ple_ngram.bin"
            total_ple_rows = 0
            eff_ple_type = ple_table_type
            with open(ple_bin_path, "wb") as pf:
                if reader.has(emb_pfx + "ngram_embedding.shard_0.weight"):
                    s_idx = 0
                    while reader.has(f"{emb_pfx}ngram_embedding.shard_{s_idx}.weight"):
                        st_w = reader.get(f"{emb_pfx}ngram_embedding.shard_{s_idx}.weight")
                        if st_w.shape[-1] % 32 != 0:
                            eff_ple_type = GGML_TYPE_BF16
                        pf.write(quant.quantize_by_type(st_w, eff_ple_type))
                        total_ple_rows += int(st_w.shape[0])
                        s_idx += 1
                        if s_idx % 32 == 0:
                            print(f"  [PLE] Quantized {s_idx} shards ({total_ple_rows:,} rows)...", flush=True)
                elif reader.has(emb_pfx + "ngram_embedding.weight"):
                    st_w = reader.get(emb_pfx + "ngram_embedding.weight")
                    if st_w.shape[-1] % 32 != 0:
                        eff_ple_type = GGML_TYPE_BF16
                    for r0 in range(0, st_w.shape[0], 524288):
                        sub = st_w[r0 : r0 + 524288].contiguous()
                        pf.write(quant.quantize_by_type(sub, eff_ple_type))
                    total_ple_rows = int(st_w.shape[0])

            ple_bin_name = "ple_ngram.bin"
            ple_meta = {
                "ple_ggml_type": eff_ple_type,
                "ple_total_rows": total_ple_rows,
                "ple_layer_multipliers": mults,
                "ple_head_offsets": offsets,
                "ple_head_vocab_sizes": vsizes,
            }
            print(f"[Qwen4 Quantizer] Wrote ple_ngram.bin ({ple_bin_path.stat().st_size / (1024**2):.2f} MiB, {total_ple_rows} rows)", flush=True)

        # =========================================================================
        # 3. Build `vision.bin` (Lossless BF16 27-Block ViT for On-Demand Loading)
        # =========================================================================
        vision_bin_name = None
        vision_tensors = {}
        vis_keys = sorted(k for k in reader.keys() if k.startswith("model.visual."))
        if vis_keys:
            vis_path = out_dir / "vision.bin"
            with open(vis_path, "wb") as vf:
                for vk in vis_keys:
                    vt = reader.get(vk)
                    off = align64(vf)
                    raw = quant.to_bf16_bytes(vt)
                    vf.write(raw)
                    vision_tensors[vk] = {
                        "file": "vision",
                        "offset": off,
                        "nbytes": len(raw),
                        "dtype": "bf16",
                        "shape": list(vt.shape),
                    }
            vision_bin_name = "vision.bin"
            print(f"[Qwen4 Quantizer] Wrote vision.bin ({vis_path.stat().st_size / (1024**2):.2f} MiB, {len(vision_tensors)} tensors)", flush=True)

    # =========================================================================
    # 4. Build `experts*.bin` (Contiguous `[gate_e | up_e | down_e]` Blobs) & `expert_freq.bin`
    # =========================================================================
    expert_bin_filename = args.expert_bin_name or ("experts_fast.bin" if (args.mode == "16g_fast" and reuse_dir is not None) else "experts.bin")
    manifest_filename = args.manifest_name or ("moecher_manifest_fast.json" if (args.mode == "16g_fast" and reuse_dir is not None) else "moecher_manifest.json")
    experts_path = out_dir / expert_bin_filename
    expert_layers_meta: List[dict] = []
    total_moe_layers = num_layers + (1 if has_mtp else 0)
    freq_scores = np.ones((total_moe_layers, n_experts), dtype=np.float32)

    empirical_counts = {}
    if args.imatrix and os.path.exists(args.imatrix + ".counts.json"):
        empirical_counts = json.loads(Path(args.imatrix + ".counts.json").read_text(encoding="utf-8"))
        print(f"[Qwen4 Quantizer] Loaded empirical router counts from {args.imatrix}.counts.json", flush=True)

    block256_types = (GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_Q4_K)

    with open(experts_path, "wb") as ef:
        for l_idx in range(total_moe_layers):
            src_mp = f"{lm_pfx}layers.{l_idx}.mlp." if l_idx < num_layers else "mtp.layers.0.mlp."
            layer_off = align64(ef)

            # In `16g_fast`: ALL `down_proj` stay 3-bit `IQ3_XXS`, plus critical early (`0, 1`), final (`num_layers - 1`),
            # and NextN MTP (`num_layers`) layers keep full 3-bit `IQ3_XXS` `gate+up+down` (~10.04 GiB total -> 100% 16GB VRAM!).
            if args.mode == "16g_fast":
                is_crit_layer = (l_idx in (0, 1, max(0, num_layers - 1), num_layers))
                eff_gate_up_type = GGML_TYPE_IQ3_XXS if is_crit_layer else GGML_TYPE_IQ2_XS
                eff_down_type    = GGML_TYPE_IQ3_XXS
            else:
                eff_gate_up_type = exp_type
                eff_down_type    = exp_type

            if eff_gate_up_type in block256_types and (hidden_size % 256 != 0):
                eff_gate_up_type = GGML_TYPE_Q8_0 if (hidden_size % 32 == 0) else GGML_TYPE_BF16
            if eff_down_type in block256_types and (moe_inter % 256 != 0):
                eff_down_type = GGML_TYPE_Q8_0 if (moe_inter % 32 == 0) else GGML_TYPE_BF16

            router_w = reader.get(src_mp + "gate.weight").to(torch.float32)
            rnorm = torch.norm(router_w, dim=-1).cpu().numpy()
            emp_key = f"layer_{l_idx}"
            if emp_key in empirical_counts and len(empirical_counts[emp_key]) == n_experts:
                freq_scores[l_idx] = np.array(empirical_counts[emp_key], dtype=np.float32) + 1e-3 * rnorm
            else:
                freq_scores[l_idx] = rnorm

            if reader.has(src_mp + "experts.gate_up_proj"):
                gu_all   = reader.get(src_mp + "experts.gate_up_proj")  # [E, 2*I, H]
                down_all = reader.get(src_mp + "experts.down_proj")     # [E, H, I]
            else:
                gu_all = None
                down_all = None

            im_gate = imatrix.get(f"blk.{l_idx}.ffn_gate_exps.weight", None)
            im_down = imatrix.get(f"blk.{l_idx}.ffn_down_exps.weight", None)

            gate_bytes = 0
            up_bytes   = 0
            down_bytes = 0

            # Fast full-layer batched GPU quantization (supports per-expert `imatrix` `[E * cols]` in 1 GPU pass!)
            if gu_all is not None:
                ge_batch = gu_all[:, :moe_inter, :].contiguous().view(n_experts * moe_inter, hidden_size)
                ue_batch = gu_all[:, moe_inter:, :].contiguous().view(n_experts * moe_inter, hidden_size)
                de_batch = down_all.contiguous().view(n_experts * hidden_size, moe_inter)

                gb_all = memoryview(quant.quantize_by_type(ge_batch, eff_gate_up_type, col_weights=im_gate))
                ub_all = memoryview(quant.quantize_by_type(ue_batch, eff_gate_up_type, col_weights=im_gate))
                db_all = memoryview(quant.quantize_by_type(de_batch, eff_down_type,    col_weights=im_down))

                gate_bytes = len(gb_all) // n_experts
                up_bytes   = len(ub_all) // n_experts
                down_bytes = len(db_all) // n_experts

                for e in range(n_experts):
                    ef.write(gb_all[e * gate_bytes : (e + 1) * gate_bytes])
                    ef.write(ub_all[e * up_bytes   : (e + 1) * up_bytes])
                    ef.write(db_all[e * down_bytes : (e + 1) * down_bytes])
                del ge_batch, ue_batch, de_batch, gu_all, down_all
            else:
                for e in range(n_experts):
                    ge = reader.get(f"{src_mp}experts.{e}.gate_proj.weight")
                    ue = reader.get(f"{src_mp}experts.{e}.up_proj.weight")
                    de = reader.get(f"{src_mp}experts.{e}.down_proj.weight")

                    cw_g = im_gate[e * hidden_size : (e + 1) * hidden_size] if (im_gate is not None and im_gate.numel() >= (e + 1) * hidden_size) else None
                    cw_d = im_down[e * moe_inter   : (e + 1) * moe_inter]   if (im_down is not None and im_down.numel() >= (e + 1) * moe_inter)   else None

                    gb = quant.quantize_by_type(ge, eff_gate_up_type, col_weights=cw_g)
                    ub = quant.quantize_by_type(ue, eff_gate_up_type, col_weights=cw_g)
                    db = quant.quantize_by_type(de, eff_down_type,    col_weights=cw_d)
                    ef.write(gb)
                    ef.write(ub)
                    ef.write(db)
                    gate_bytes = len(gb)
                    up_bytes   = len(ub)
                    down_bytes = len(db)

            expert_layers_meta.append({
                "layer": l_idx,
                "offset": layer_off,
                "gate_type": eff_gate_up_type,
                "up_type": eff_gate_up_type,
                "down_type": eff_down_type,
                "gate_bytes": gate_bytes,
                "up_bytes": up_bytes,
                "down_bytes": down_bytes,
                "expert_blob_bytes": gate_bytes + up_bytes + down_bytes,
            })
            if (l_idx + 1) % 5 == 0 or (l_idx + 1) == total_moe_layers:
                print(f"  [Experts] Quantized layer {l_idx + 1}/{total_moe_layers} (blob={gate_bytes + up_bytes + down_bytes} B)", flush=True)

    freq_path = out_dir / "expert_freq.bin"
    freq_path.write_bytes(freq_scores.tobytes())
    print(f"[Qwen4 Quantizer] Wrote {expert_bin_filename} ({experts_path.stat().st_size / (1024**3):.2f} GiB) & expert_freq.bin", flush=True)

    # =========================================================================
    # 5. Write `moecher_manifest.json`
    # =========================================================================
    rope_params = tc.get("rope_parameters", {}) or {}
    rope_theta = float(rope_params.get("rope_theta", tc.get("rope_theta", 10000000.0)))
    partial_rotary = float(rope_params.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
    mrope_section = rope_params.get("mrope_section", [11, 11, 10])
    head_dim = int(tc.get("head_dim", 256))

    model_config = {
        "architecture": "qwen4",
        "model_id": "qwen4-35b-a3b",
        "model_name": f"Qwen4 35B-A3B ({args.mode.upper()})",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": int(tc["num_attention_heads"]),
        "num_key_value_heads": int(tc["num_key_value_heads"]),
        "head_dim": head_dim,
        "n_routed_experts": n_experts,
        "num_experts_per_tok": top_k,
        "moe_intermediate_size": moe_inter,
        "moe_shared_expert_intermediate_size": shared_inter,
        "hc_mult": hc_count,
        "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-6)),
        "rope_theta": rope_theta,
        "max_seq_len": 32768,
        "original_seq_len": int(tc.get("max_position_embeddings", 262144)),
        "bos_token_id": int(tc.get("bos_token_id", tc.get("eos_token_id", 248044))),
        "eos_token_id": int(tc.get("eos_token_id", 248044)),
        "expert_dtype": exp_dtype_name,
        "has_vision": bool(vision_bin_name is not None),
        "default_temperature": 1.0,
        "default_top_p": 0.95,
        "default_top_k": 20,
        "default_min_p": 0.0,
        "default_repetition_penalty": 1.0,
        "default_presence_penalty": 0.0,
        "default_reasoning_effort": "high",
        "default_thinking_budget": 8192,
    }

    qwen4_config = {
        "hc_count": hc_count,
        "hc_lowrank": hc_lowrank,
        "linear_num_key_heads": int(tc.get("linear_num_key_heads", 16)),
        "linear_num_value_heads": int(tc.get("linear_num_value_heads", 32)),
        "linear_key_head_dim": int(tc.get("linear_key_head_dim", 128)),
        "linear_value_head_dim": int(tc.get("linear_value_head_dim", 128)),
        "linear_conv_kernel_dim": int(tc.get("linear_conv_kernel_dim", 4)),
        "output_gate_type": tc.get("output_gate_type", "sigmoid"),
        "partial_rotary_factor": partial_rotary,
        "rope_dim": int(round(head_dim * partial_rotary)),
        "mrope_section": mrope_section,
        "indexer_n_heads": idx_q_heads,
        "indexer_kv_heads": int(tc.get("indexer_kv_heads", 1)),
        "indexer_head_dim": idx_head_dim,
        "indexer_compress_ratio": int(tc.get("indexer_compress_ratio", 4)),
        "indexer_budget": int(tc.get("indexer_budget", 2048)),
        "norm_topk_prob": bool(tc.get("norm_topk_prob", True)),
        "ple_layer_ids": ple_layer_ids,
        "ple_embed_dim": int(tc.get("ple_embed_dim", hidden_size)),
        "ple_conv_kernel_size": int(tc.get("ple_conv_kernel_size", 4)),
        "ngram_size": int(tc.get("ngram_size", 3)),
        "heads_per_ngram": int(tc.get("heads_per_ngram", 8)),
        "has_mtp_layer": bool(has_mtp),
        "mtp_num_hidden_layers": 1 if has_mtp else 0,
        "image_token_id": int(raw_cfg.get("image_token_id", 248056)),
        "vision_start_token_id": int(raw_cfg.get("vision_start_token_id", 248053)),
        "vision_end_token_id": int(raw_cfg.get("vision_end_token_id", 248054)),
        "layer_types": layer_types,
        **ple_meta,
    }

    manifest = {
        "format_version": 2,
        "model_id": "qwen4-35b-a3b",
        "model_name": model_config["model_name"],
        "quant_profile": args.mode,
        "source_checkpoint": args.hf_repo or str(in_dir),
        "model_config": model_config,
        "qwen4_config": qwen4_config,
        "tokenizer": "tokenizer.json",
        "dense_bin": "resident.bin",
        "expert_bin": expert_bin_filename,
        "expert_freq_bin": "expert_freq.bin",
        "dense_tensors": dense_tensors,
        "expert_layout": {
            "n_layers": total_moe_layers,
            "n_experts": n_experts,
            "layers": expert_layers_meta,
        },
    }
    if ple_bin_name is not None:
        manifest["ple_bin"] = ple_bin_name
    if vision_bin_name is not None:
        manifest["vision_bin"] = vision_bin_name
        manifest["vision_tensors"] = vision_tensors
        if vc is not None:
            manifest["visual_config"] = vc

    manifest_path = out_dir / manifest_filename
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Qwen4 Quantizer] Done! Native Minnie pack written to: {manifest_path}")


if __name__ == "__main__":
    main()

