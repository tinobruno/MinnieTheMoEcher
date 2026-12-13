import os

MIME_MAP = {
    '.html': 'text/html; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.mjs': 'application/javascript; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
    '.woff2': 'font/woff2',
    '.woff': 'font/woff',
    '.ttf': 'font/ttf',
    '.svg': 'image/svg+xml',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.webp': 'image/webp',
    '.ico': 'image/x-icon',
}


TEXT_EXTS = {'.html', '.css', '.js', '.mjs', '.json', '.svg', '.metal'}


def file_to_c_array(file_path):
    with open(file_path, 'rb') as f:
        data = f.read()
    if os.path.splitext(file_path)[1].lower() in TEXT_EXTS:
        data = data.replace(b'\r\n', b'\n')
    if not data:
        return '0', 0
    lines = []
    chunk_size = 64
    for i in range(0, len(data), chunk_size):
        chunk = data[i:i + chunk_size]
        lines.append(','.join(str(b) for b in chunk))
    return f'// {len(data)} bytes\n' + ',\n'.join(lines), len(data)


def guess_mime(path):
    ext = os.path.splitext(path)[1].lower()
    return MIME_MAP.get(ext, 'application/octet-stream')


def generate_header():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    web_dir = os.path.join(base_dir, 'web')
    vendor_dir = os.path.join(web_dir, 'vendor')
    out_path = os.path.join(base_dir, 'src', 'embedded_web.hpp')

    html_bytes, html_len = file_to_c_array(os.path.join(web_dir, 'index.html'))
    css_bytes, css_len = file_to_c_array(os.path.join(web_dir, 'style.css'))
    js_bytes, js_len = file_to_c_array(os.path.join(web_dir, 'script.js'))
    sw_bytes, sw_len = file_to_c_array(os.path.join(web_dir, 'sw.js'))

    dino_path = os.path.join(web_dir, 'dino.html')
    dino_bytes, dino_len = file_to_c_array(dino_path) if os.path.exists(dino_path) else ('0', 0)

    fav_path = os.path.join(web_dir, 'favicon.svg')
    fav_bytes, fav_len = file_to_c_array(fav_path) if os.path.exists(fav_path) else ('0', 0)

    vendor_entries = []
    vendor_total = 0
    if os.path.isdir(vendor_dir):
        rel_files = []
        for root, _, files in os.walk(vendor_dir):
            for fn in files:
                full_p = os.path.join(root, fn)
                rel_p = os.path.relpath(full_p, vendor_dir).replace('\\', '/')
                rel_files.append((rel_p, full_p))
        rel_files.sort(key=lambda x: x[0])

        for idx, (rel_p, full_p) in enumerate(rel_files):
            arr_str, byte_len = file_to_c_array(full_p)
            var_name = f'VENDOR_ASSET_{idx}_DATA'
            mime = guess_mime(rel_p)
            vendor_entries.append((idx, rel_p, mime, var_name, arr_str, byte_len))
            vendor_total += byte_len

    vendor_arrays_code = []
    vendor_table_rows = []
    for idx, rel_p, mime, var_name, arr_str, byte_len in vendor_entries:
        vendor_arrays_code.append(f'inline const unsigned char {var_name}[] = {{\n{arr_str}\n}};')
        vendor_table_rows.append(
            f'    {{"{rel_p}", "{mime}", {var_name}, {byte_len}u}},'
        )

    vendor_arrays_block = '\n\n'.join(vendor_arrays_code)
    vendor_table_block = '\n'.join(vendor_table_rows)

    header = f'''#pragma once
#include <string_view>
#include <cstddef>

namespace moecher::embedded_web {{

inline const unsigned char INDEX_HTML_DATA[] = {{
{html_bytes}
}};

inline const unsigned char STYLE_CSS_DATA[] = {{
{css_bytes}
}};

inline const unsigned char SCRIPT_JS_DATA[] = {{
{js_bytes}
}};

inline const unsigned char SW_JS_DATA[] = {{
{sw_bytes}
}};

inline const unsigned char DINO_HTML_DATA[] = {{
{dino_bytes}
}};

inline const unsigned char FAVICON_SVG_DATA[] = {{
{fav_bytes}
}};

{vendor_arrays_block}

struct EmbeddedVendorAsset {{
    std::string_view rel_path;
    const char* mime_type;
    const unsigned char* data;
    std::size_t size;
}};

inline const EmbeddedVendorAsset VENDOR_ASSETS[] = {{
{vendor_table_block}
}};

inline constexpr std::size_t VENDOR_ASSETS_COUNT = {len(vendor_entries)}u;

inline const EmbeddedVendorAsset* find_vendor_asset(std::string_view rel_path) {{
    std::size_t lo = 0, hi = VENDOR_ASSETS_COUNT;
    while (lo < hi) {{
        std::size_t mid = lo + (hi - lo) / 2;
        if (VENDOR_ASSETS[mid].rel_path < rel_path) {{
            lo = mid + 1;
        }} else if (VENDOR_ASSETS[mid].rel_path > rel_path) {{
            hi = mid;
        }} else {{
            return &VENDOR_ASSETS[mid];
        }}
    }}
    return nullptr;
}}

inline std::string_view INDEX_HTML() {{
    return std::string_view(reinterpret_cast<const char*>(INDEX_HTML_DATA), {html_len}u);
}}

inline std::string_view STYLE_CSS() {{
    return std::string_view(reinterpret_cast<const char*>(STYLE_CSS_DATA), {css_len}u);
}}

inline std::string_view SCRIPT_JS() {{
    return std::string_view(reinterpret_cast<const char*>(SCRIPT_JS_DATA), {js_len}u);
}}

inline std::string_view SW_JS() {{
    return std::string_view(reinterpret_cast<const char*>(SW_JS_DATA), {sw_len}u);
}}

inline std::string_view DINO_HTML() {{
    return std::string_view(reinterpret_cast<const char*>(DINO_HTML_DATA), {dino_len}u);
}}

inline std::string_view FAVICON_SVG() {{
    return std::string_view(reinterpret_cast<const char*>(FAVICON_SVG_DATA), {fav_len}u);
}}

}} // namespace moecher::embedded_web
'''

    with open(out_path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(header)
    print(
        f"Generated {out_path} successfully "
        f"({html_len} B HTML, {css_len} B CSS, {js_len} B JS, {sw_len} B SW, "
        f"{dino_len} B Dino, {fav_len} B Favicon, "
        f"{len(vendor_entries)} vendor files = {vendor_total} B)"
    )

    metal_dir = os.path.join(base_dir, 'src', 'metal')
    metal_files = ['kernels.metal', 'qf4_kernels.metal', 'imported_kernels.metal', 'qwen4_exp_kernels.metal']
    combined_metal = b''
    for mfn in metal_files:
        mp = os.path.join(metal_dir, mfn)
        if os.path.exists(mp):
            with open(mp, 'rb') as mf_in:
                combined_metal += mf_in.read().replace(b'\r\n', b'\n') + b'\n'
    if combined_metal:
        metal_out_path = os.path.join(base_dir, 'src', 'embedded_metal.hpp')
        lines = []
        for i in range(0, len(combined_metal), 64):
            chunk = combined_metal[i:i + 64]
            lines.append(','.join(str(b) for b in chunk))
        metal_bytes = f'// {len(combined_metal)} bytes\n' + ',\n'.join(lines)
        metal_len = len(combined_metal)
        metal_hdr = f'''#pragma once
#include <string_view>
#include <cstddef>

namespace moecher::embedded_metal {{

inline const unsigned char KERNELS_METAL_DATA[] = {{
{metal_bytes}
}};

inline std::string_view KERNELS_METAL() {{
    return std::string_view(reinterpret_cast<const char*>(KERNELS_METAL_DATA), {metal_len}u);
}}

}} // namespace moecher::embedded_metal
'''
        with open(metal_out_path, 'w', encoding='utf-8', newline='\n') as mf:
            mf.write(metal_hdr)
        print(f"Generated {metal_out_path} successfully ({metal_len} B Metal shaders)")


if __name__ == '__main__':
    generate_header()
