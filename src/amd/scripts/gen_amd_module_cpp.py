#!/usr/bin/env python3
"""
gen_amd_module_cpp.py — Build-time generator for standalone static-linked AMD GPU modules.

Reads unmodified CUDA kernel suites (vision_kernels.cu, activations.cu + activations_tail.inl,
qwen4_kernels.cu) and emits pure C++17 host translation units (compiled by MSVC/GCC/Clang into
STATIC libraries) with embedded HIP device sources (compiled & disk-cached via AMD Comgr).
Zero files in src/cuda/ or any other existing module are modified.
"""

import argparse
import os
import re


def strip_comments_preserve_len(code: str) -> str:
    """Replace comments and string/char literals with spaces of identical length for brace/token scanning."""
    out = list(code)
    n = len(code)
    i = 0
    while i < n:
        c = code[i]
        if c == '/' and i + 1 < n and code[i + 1] == '/':
            while i < n and code[i] != '\n':
                out[i] = ' '
                i += 1
        elif c == '/' and i + 1 < n and code[i + 1] == '*':
            out[i] = ' '
            out[i + 1] = ' '
            i += 2
            while i < n:
                if code[i] == '*' and i + 1 < n and code[i + 1] == '/':
                    out[i] = ' '
                    out[i + 1] = ' '
                    i += 2
                    break
                if code[i] != '\n':
                    out[i] = ' '
                i += 1
        elif c in ('"', "'"):
            quote = c
            out[i] = ' '
            i += 1
            while i < n:
                if code[i] == '\\' and i + 1 < n:
                    if code[i] != '\n': out[i] = ' '
                    if code[i + 1] != '\n': out[i + 1] = ' '
                    i += 2
                    continue
                if code[i] == quote:
                    out[i] = ' '
                    i += 1
                    break
                if code[i] != '\n':
                    out[i] = ' '
                i += 1
        else:
            i += 1
    return ''.join(out)


def find_matching_delim(masked: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    n = len(masked)
    for i in range(open_pos, n):
        if masked[i] == open_ch:
            depth += 1
        elif masked[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    raise RuntimeError(f"Unmatched '{open_ch}' at offset {open_pos}")


CPP_TYPE_KEYWORDS = {
    'void', 'bool', 'char', 'short', 'int', 'long', 'signed', 'unsigned',
    'float', 'double', 'const', 'volatile', 'struct', 'class', 'enum',
    '__restrict__', '__restrict', 'restrict',
    'int8_t', 'int16_t', 'int32_t', 'int64_t',
    'uint8_t', 'uint16_t', 'uint32_t', 'uint64_t', 'size_t', 'ptrdiff_t', 'intptr_t', 'uintptr_t',
    'half', '__half', 'half2', '__half2', '__nv_bfloat16', '__nv_bfloat162', '__nv_fp8_e4m3',
    'float2', 'float3', 'float4', 'int2', 'int3', 'int4', 'uint2', 'uint3', 'uint4', 'uchar4', 'char4',
}


def parse_and_name_params(param_str: str):
    """
    Given raw parameter list inside `(...)` of a `__global__` function:
    Returns `(new_param_str, [param_var_names])`, assigning synthetic `_amd_unnamed_k` to any unnamed param.
    """
    masked = strip_comments_preserve_len(param_str)
    if not masked.strip() or masked.strip() == 'void':
        return param_str, []

    # Split top-level comma-separated parameters
    parts = []
    start = 0
    depth = 0
    for i, ch in enumerate(masked):
        if ch in '(<[':
            depth += 1
        elif ch in ')>]':
            depth -= 1
        elif ch == ',' and depth == 0:
            parts.append((param_str[start:i], masked[start:i]))
            start = i + 1
    parts.append((param_str[start:], masked[start:]))

    new_parts = []
    names = []
    for idx, (raw_p, m_p) in enumerate(parts):
        # Split off default value `= ...` if present at depth 0
        eq_pos = -1
        d = 0
        for i, ch in enumerate(m_p):
            if ch in '(<[': d += 1
            elif ch in ')>]': d -= 1
            elif ch == '=' and d == 0:
                eq_pos = i
                break
        decl_raw = raw_p[:eq_pos] if eq_pos >= 0 else raw_p
        decl_mask = m_p[:eq_pos] if eq_pos >= 0 else m_p
        def_suffix = raw_p[eq_pos:] if eq_pos >= 0 else ''

        # Extract trailing identifier (before optional `[N]` array suffix)
        arr_pos = decl_mask.find('[')
        head_mask = decl_mask[:arr_pos] if arr_pos >= 0 else decl_mask
        m_id = re.search(r'([A-Za-z_][A-Za-z0-9_]*)\s*$', head_mask)
        if m_id and m_id.group(1) not in CPP_TYPE_KEYWORDS:
            # Verify there is at least one type token before this identifier!
            prefix_tokens = re.findall(r'[A-Za-z_][A-Za-z0-9_]*', head_mask[:m_id.start()])
            if prefix_tokens:
                pname = m_id.group(1)
                names.append(pname)
                new_parts.append(raw_p)
                continue

        # Parameter was unnamed! Insert synthetic `_amd_p{idx}`
        pname = f"_amd_p{idx}"
        names.append(pname)
        if arr_pos >= 0:
            new_decl = decl_raw[:arr_pos] + f" {pname}" + decl_raw[arr_pos:]
        else:
            new_decl = decl_raw.rstrip() + f" {pname}"
        new_parts.append(new_decl + def_suffix)

    return ', '.join(new_parts), names


def build_global_host_stub_body(mod_enum: str, param_names):
    lines = [
        "{",
        "    moecher_amd_ensure_suite_registered();",
        "    const ::moecher_amd::LaunchConfig _amd_cfg = ::moecher_amd::tls_pop_launch_cfg();",
        "#if defined(_MSC_VER)",
        f"    static void* _amd_fn = ::moecher_amd::resolve_kernel_by_funcsig(::moecher_amd::{mod_enum}, __FUNCSIG__);",
        "#else",
        f"    static void* _amd_fn = ::moecher_amd::resolve_kernel_by_funcsig(::moecher_amd::{mod_enum}, __PRETTY_FUNCTION__);",
        "#endif",
    ]
    if param_names:
        arg_ptrs = ', '.join(f"const_cast<void*>(reinterpret_cast<const void*>(&{p}))" for p in param_names)
        lines.append(f"    void* _amd_params[] = {{ {arg_ptrs} }};")
        lines.append("    ::moecher_amd::launch_raw_kernel(_amd_fn, _amd_cfg, _amd_params);")
    else:
        lines.append("    ::moecher_amd::launch_raw_kernel(_amd_fn, _amd_cfg, nullptr);")
    lines.append("}")
    return '\n'.join(lines)


def transform_global_and_device_functions_for_host(code: str, mod_enum: str) -> str:
    """
    In the host .cpp translation unit:
    - Replace bodies `{ ... }` of `__global__` functions with a self-dispatching host stub body!
    - Replace bodies `{ ... }` of `__device__` functions with `;` (never called on CPU).
    """
    masked = strip_comments_preserve_len(code)
    qual_re = re.compile(r'\b(__global__|__device__)\b')
    edits = []
    pos = 0
    n = len(masked)

    while pos < n:
        m = qual_re.search(masked, pos)
        if not m:
            break
        qual = m.group(1)
        i = m.end()
        paren_open = -1
        is_non_func = False
        while i < n:
            ch = masked[i]
            if ch in (';', '='):
                is_non_func = True
                break
            if ch == '{':
                is_non_func = True
                break
            if ch == '(':
                prev_word_m = re.search(r'([A-Za-z0-9_]+)\s*$', masked[m.start():i])
                prev_word = prev_word_m.group(1) if prev_word_m else ''
                if prev_word in ('__launch_bounds__', '__align__', 'alignas', '__attribute__', 'decltype', 'sizeof'):
                    close_attr = find_matching_delim(masked, i, '(', ')')
                    i = close_attr + 1
                    continue
                paren_open = i
                break
            i += 1

        if is_non_func or paren_open < 0:
            pos = i + 1
            continue

        paren_close = find_matching_delim(masked, paren_open, '(', ')')
        j = paren_close + 1
        while j < n and masked[j].isspace():
            j += 1
        while True:
            kw = re.match(r'(const|noexcept)\b\s*', masked[j:])
            if kw:
                j += kw.end()
            else:
                break

        if j < n and masked[j] == '{':
            brace_close = find_matching_delim(masked, j, '{', '}')
            if qual == '__global__':
                raw_params = code[paren_open + 1:paren_close]
                new_params, pnames = parse_and_name_params(raw_params)
                stub_body = build_global_host_stub_body(mod_enum, pnames)
                rep = f"({new_params}) {stub_body}"
                edits.append((paren_open, brace_close + 1, rep))
            else:
                edits.append((j, brace_close + 1, ';'))
            pos = brace_close + 1
        else:
            pos = j + 1

    if not edits:
        return code

    parts = []
    last = 0
    for s, e, rep in edits:
        parts.append(code[last:s])
        parts.append(rep)
        last = e
    parts.append(code[last:])
    return ''.join(parts)


def rewrite_cuda_launches_for_host(code: str) -> str:
    """
    Rewrites `callee<<<cfg>>>(args...)` in host wrapper functions into:
    `(::moecher_amd::tls_push_launch_cfg(::moecher_amd::make_launch_cfg(cfg)), callee(args...))`
    Preserving 100% native C++ default arguments, template deduction, and overload resolution!
    """
    masked = strip_comments_preserve_len(code)
    out = []
    pos = 0
    n = len(code)

    while True:
        triple_lt = masked.find('<<<', pos)
        if triple_lt < 0:
            out.append(code[pos:])
            break
        triple_gt = masked.find('>>>', triple_lt + 3)
        if triple_gt < 0:
            raise RuntimeError(f"Unmatched '<<<' near offset {triple_lt}")

        end_callee = triple_lt
        k = end_callee - 1
        while k >= pos and masked[k].isspace():
            k -= 1
        if k >= pos and masked[k] == '>':
            angle = 0
            while k >= pos:
                if masked[k] == '>':
                    angle += 1
                elif masked[k] == '<':
                    angle -= 1
                    if angle == 0:
                        k -= 1
                        break
                k -= 1
            while k >= pos and masked[k].isspace():
                k -= 1
        while k >= pos and (masked[k].isalnum() or masked[k] in ('_', ':')):
            k -= 1
        start_callee = k + 1
        callee_expr = code[start_callee:triple_lt].strip()
        cfg_expr = code[triple_lt + 3:triple_gt].strip()

        p = triple_gt + 3
        while p < n and masked[p].isspace():
            p += 1
        if p >= n or masked[p] != '(':
            raise RuntimeError(f"Expected '(' after '>>>' near offset {triple_gt}")
        arg_close = find_matching_delim(masked, p, '(', ')')
        args_expr = code[p + 1:arg_close].strip()

        out.append(code[pos:start_callee])
        replacement = f"(::moecher_amd::tls_push_launch_cfg(::moecher_amd::make_launch_cfg({cfg_expr})), {callee_expr}({args_expr}))"
        out.append(replacement)
        pos = arg_close + 1

    return ''.join(out)


def prepare_hip_device_source(src: str, suite: str) -> str:
    # 1. Promote `static __global__` to external linkage so ELF .dynsym exports every kernel
    src = re.sub(r'\bstatic\s+(__global__\b)', r'\1', src)
    # 2. Qwen4: promote anonymous namespaces to named namespace so kernels have STB_GLOBAL visibility in .hsaco,
    #    and replace PTX partial barrier with clean workgroup barrier before early return.
    if suite == 'qwen4':
        src = re.sub(r'^\s*namespace\s*\{\s*$', 'namespace moecher_qwen4_dev {', src, flags=re.MULTILINE)
        src = re.sub(r'^\s*\}\s*//\s*anonymous namespace\s*$', '} using namespace moecher_qwen4_dev;', src, flags=re.MULTILINE)
        src = src.replace(
            'if (rg != 0) return;\n            asm volatile("bar.sync 1, 128;");',
            '__syncthreads();\n            if (rg != 0) return;'
        )
        src = src.replace(
            'if (rg != 0) return;\r\n            asm volatile("bar.sync 1, 128;");',
            '__syncthreads();\r\n            if (rg != 0) return;'
        )
        # Ensure RDNA 3/4 per-WGP L0/L1 caches are invalidated across WGPs on last-block atomic reductions
        src = re.sub(
            r'const int old = atomicAdd\(&g_qwen4_qsa_score_sync, 1\);\s*s_is_last = \(old == \(int\)gridDim\.x - 1\);\s*if \(s_is_last\) g_qwen4_qsa_score_sync = 0;',
            'const int old = __atomic_fetch_add(&g_qwen4_qsa_score_sync, 1, __ATOMIC_ACQ_REL);\n            s_is_last = (old == (int)gridDim.x - 1);\n            if (s_is_last) { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); __atomic_store_n(&g_qwen4_qsa_score_sync, 0, __ATOMIC_RELEASE); }',
            src
        )
        src = re.sub(
            r'const int old = atomicAdd\(&g_qwen4_router_sync, 1\);\s*s_is_last = \(old == 63\);\s*if \(old == 63\) g_qwen4_router_sync = 0;',
            'const int old = __atomic_fetch_add(&g_qwen4_router_sync, 1, __ATOMIC_ACQ_REL);\n                s_is_last = (old == 63);\n                if (old == 63) { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); __atomic_store_n(&g_qwen4_router_sync, 0, __ATOMIC_RELEASE); }',
            src
        )
    # 3. Qwen4 Family: promote inner anonymous namespace to named namespace for STB_GLOBAL visibility in .hsaco,
    #    and enable hardware RDNA/CDNA dp4a (`__builtin_amdgcn_sudot4`) in `qf4_dp4a`.
    if suite == 'qwen4_family':
        src = re.sub(r'^\s*namespace\s*\{\s*$', 'namespace moecher_qf4_dev {', src, flags=re.MULTILINE)
        src = re.sub(r'^\s*\}\s*//\s*anonymous namespace\s*$', '} using namespace moecher_qf4_dev;', src, flags=re.MULTILINE)
        src = src.replace('#if __CUDA_ARCH__ >= 610', '#if 1')
    # 4. Activations: clamp MLA dynamic shared memory to fit RDNA 64KB LDS (14336 * 4 = 57,344 B + static LDS < 65,536 B)
    if suite == 'activations':
        src = src.replace('if (max_cache_len > 20610) max_cache_len = 20610;',
                          'if (max_cache_len > 14336) max_cache_len = 14336;')
        src = src.replace('size_t smem_bytes = cache_len * sizeof(float);',
                          'if (cache_len > 14336) cache_len = 14336;\n    size_t smem_bytes = cache_len * sizeof(float);')
    return src


def to_cpp_byte_initializer(name: str, text: str) -> str:
    data = text.encode('utf-8')
    lines = [f"static const unsigned char {name}[] = {{"]
    chunk = 24
    for i in range(0, len(data), chunk):
        part = ','.join(str(b) for b in data[i:i + chunk])
        lines.append(f"  {part},")
    lines.append("  0\n};")
    lines.append(f"static constexpr size_t {name}_len = {len(data)}ULL;")
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', required=True, choices=['vision', 'activations', 'qwen4', 'qwen4_family'])
    ap.add_argument('--src-root', required=True)
    ap.add_argument('--out-cpp', required=True)
    args = ap.parse_args()

    cuda_dir = os.path.join(args.src_root, 'src', 'cuda')

    if args.suite == 'vision':
        mod_enum = 'MOD_VISION'
        mod_tag = 'amd_vision'
        main_cu_name = 'vision_kernels.cu'
        with open(os.path.join(cuda_dir, 'vision_kernels.cu'), 'r', encoding='utf-8') as f:
            raw_main = f.read()
        extra_vfiles = [
            ('vision_kernels.cuh', open(os.path.join(cuda_dir, 'vision_kernels.cuh'), 'r', encoding='utf-8').read()),
        ]
        host_src = raw_main
    elif args.suite == 'activations':
        mod_enum = 'MOD_ACTIVATIONS'
        mod_tag = 'amd_activations'
        main_cu_name = 'activations.cu'
        with open(os.path.join(cuda_dir, 'activations.cu'), 'r', encoding='utf-8') as f:
            raw_act = f.read()
        with open(os.path.join(cuda_dir, 'activations_tail.inl'), 'r', encoding='utf-8') as f:
            raw_tail = f.read()
        combined = raw_act.replace('#include "activations_tail.inl"', raw_tail)
        raw_main = combined
        extra_vfiles = [
            ('activations.cuh', open(os.path.join(cuda_dir, 'activations.cuh'), 'r', encoding='utf-8').read()),
            ('ggml-common.h', open(os.path.join(cuda_dir, 'ggml-common.h'), 'r', encoding='utf-8').read()),
        ]
        host_src = prepare_hip_device_source(combined, args.suite)
    elif args.suite == 'qwen4':
        mod_enum = 'MOD_QWEN4'
        mod_tag = 'amd_qwen4'
        main_cu_name = 'qwen4_kernels.cu'
        with open(os.path.join(cuda_dir, 'qwen4_kernels.cu'), 'r', encoding='utf-8') as f:
            raw_main = f.read()
        extra_vfiles = [
            ('qwen4_kernels.cuh', open(os.path.join(cuda_dir, 'qwen4_kernels.cuh'), 'r', encoding='utf-8').read()),
            ('ggml-common.h', open(os.path.join(cuda_dir, 'ggml-common.h'), 'r', encoding='utf-8').read()),
        ]
        host_src = raw_main
    elif args.suite == 'qwen4_family':
        mod_enum = 'MOD_QWEN4_FAMILY'
        mod_tag = 'amd_qwen4_family'
        main_cu_name = 'qwen4_family_kernels.cu'
        with open(os.path.join(cuda_dir, 'qwen4_family_kernels.cu'), 'r', encoding='utf-8') as f:
            raw_main = f.read()
        extra_vfiles = [
            ('qwen4_family_kernels.cuh', open(os.path.join(cuda_dir, 'qwen4_family_kernels.cuh'), 'r', encoding='utf-8').read()),
            ('ggml-common.h', open(os.path.join(cuda_dir, 'ggml-common.h'), 'r', encoding='utf-8').read()),
        ]
        host_src = raw_main

    hip_dev_src = prepare_hip_device_source(raw_main, args.suite)
    host_transformed = transform_global_and_device_functions_for_host(host_src, mod_enum)
    host_rewritten = rewrite_cuda_launches_for_host(host_transformed)

    out_lines = [
        "// AUTO-GENERATED BY src/amd/scripts/gen_amd_module_cpp.py — DO NOT EDIT",
        '#include "amd/amd_runtime.hpp"',
        "#include <algorithm>",
        "#include <cmath>",
        "#include <mutex>",
        "using std::min;",
        "using std::max;",
        "",
        "namespace {",
        to_cpp_byte_initializer("kEmbeddedMainHip", hip_dev_src),
    ]
    for idx, (vname, vcontent) in enumerate(extra_vfiles):
        out_lines.append(to_cpp_byte_initializer(f"kEmbeddedInc_{idx}", vcontent))

    out_lines.append("static std::once_flag g_suite_reg_once;")
    out_lines.append("static void moecher_amd_ensure_suite_registered() {")
    out_lines.append("    std::call_once(g_suite_reg_once, []() {")
    out_lines.append("        std::vector<::moecher_amd::VirtualFile> incs;")
    for idx, (vname, _) in enumerate(extra_vfiles):
        out_lines.append(
            f'        incs.push_back({{"{vname}", std::string(reinterpret_cast<const char*>(kEmbeddedInc_{idx}), kEmbeddedInc_{idx}_len)}});'
        )
    out_lines.append(
        f'        ::moecher_amd::register_module_source(::moecher_amd::{mod_enum}, "{mod_tag}", "{main_cu_name}", '
        f'std::string(reinterpret_cast<const char*>(kEmbeddedMainHip), kEmbeddedMainHip_len), incs);'
    )
    out_lines.append("    });")
    out_lines.append("}")
    if args.suite == 'activations':
        out_lines.append("struct SuiteAutoRegistrar { SuiteAutoRegistrar() { moecher_amd_ensure_suite_registered(); } } g_suite_auto_reg;")
    out_lines.append("} // namespace")
    out_lines.append("")
    out_lines.append(host_rewritten)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_cpp)), exist_ok=True)
    with open(args.out_cpp, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out_lines))


if __name__ == '__main__':
    main()
