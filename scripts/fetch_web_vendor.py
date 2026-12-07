#!/usr/bin/env python3
"""
fetch_web_vendor.py — Downloads and normalizes all third-party frontend assets
into web/vendor/ so MinnieTheMoEcher's Studio Web UI runs 100% offline/air-gapped
with zero external CDN or Google Fonts requests.
"""

import os
import re
import ssl
import posixpath
import urllib.request

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
SSL_CTX = ssl._create_unverified_context()


def fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, context=SSL_CTX, timeout=30) as resp:
        return resp.read()


def strip_sourcemap_comment(js_bytes: bytes) -> bytes:
    text = js_bytes.decode("utf-8", errors="replace")
    text = re.sub(r"\n?//# sourceMappingURL=[^\r\n]*", "", text)
    return text.encode("utf-8")


def fetch_fonts(vendor_dir: str) -> int:
    fonts_dir = os.path.join(vendor_dir, "fonts")
    os.makedirs(fonts_dir, exist_ok=True)
    total_bytes = 0
    css_sections = [
        "/* Auto-generated offline font & icon bundle for MinnieTheMoEcher (0 external URLs) */\n"
    ]

    # 1. Material Symbols Outlined (full ~3,500+ icon glyph set, FILL 0..1, opsz 24, wght 400)
    ms_css_url = (
        "https://fonts.googleapis.com/css2?"
        "family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@24,400,0..1,0"
    )
    ms_css = fetch_bytes(ms_css_url).decode("utf-8")
    ms_woff_urls = list(dict.fromkeys(re.findall(r"https://fonts\.gstatic\.com/[^\)\s\"']+", ms_css)))
    if not ms_woff_urls:
        raise RuntimeError("Could not locate Material Symbols woff2 URL")
    ms_data = fetch_bytes(ms_woff_urls[0])
    ms_fn = "material-symbols-outlined.woff2"
    with open(os.path.join(fonts_dir, ms_fn), "wb") as f:
        f.write(ms_data)
    total_bytes += len(ms_data)
    ms_css_local = ms_css.replace(ms_woff_urls[0], f"./{ms_fn}")
    css_sections.append("/* Material Symbols Outlined */\n" + ms_css_local.strip() + "\n")
    print(f"  [FONT] {ms_fn:40s} ({len(ms_data):,d} bytes)")

    # 2. Inter + JetBrains Mono + Plus Jakarta Sans (latin + latin-ext subsets)
    text_css_url = (
        "https://fonts.googleapis.com/css2?"
        "family=Inter:wght@400;500;600;700&"
        "family=JetBrains+Mono:ital,wght@0,400;0,500;0,600;0,700;1,400&"
        "family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap"
    )
    raw_css = fetch_bytes(text_css_url).decode("utf-8")
    # Parse /* subset */ @font-face { ... } blocks
    pattern = re.compile(r"/\*\s*([a-z0-9-]+)\s*\*/\s*(@font-face\s*\{[^}]+\})", re.I)
    seen_urls = {}
    kept_blocks = []
    for subset, block in pattern.findall(raw_css):
        subset_l = subset.lower()
        if subset_l not in ("latin", "latin-ext"):
            continue
        fam_m = re.search(r"font-family:\s*['\"]([^'\"]+)['\"]", block)
        wt_m = re.search(r"font-weight:\s*([0-9]+)", block)
        st_m = re.search(r"font-style:\s*([a-z]+)", block)
        u_m = re.search(r"https://fonts\.gstatic\.com/[^\)\s\"']+", block)
        if not (fam_m and wt_m and u_m):
            continue
        fam_slug = fam_m.group(1).lower().replace(" ", "-")
        wt = wt_m.group(1)
        st = "italic" if (st_m and st_m.group(1) == "italic") else "normal"
        st_suffix = "i" if st == "italic" else ""
        wurl = u_m.group(0)
        if wurl not in seen_urls:
            fn = f"{fam_slug}-{wt}{st_suffix}-{subset_l}.woff2"
            data = fetch_bytes(wurl)
            with open(os.path.join(fonts_dir, fn), "wb") as f:
                f.write(data)
            seen_urls[wurl] = fn
            total_bytes += len(data)
            print(f"  [FONT] {fn:40s} ({len(data):,d} bytes)")
        local_block = block.replace(wurl, f"./{seen_urls[wurl]}")
        kept_blocks.append(f"/* {subset_l} */\n{local_block}")

    css_sections.append("\n".join(kept_blocks) + "\n")
    final_css = "\n".join(css_sections)
    if "http://" in final_css or "https://" in final_css:
        raise RuntimeError("External URL leaked into fonts.css!")

    css_path = os.path.join(fonts_dir, "fonts.css")
    with open(css_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(final_css)
    total_bytes += os.path.getsize(css_path)
    return total_bytes


def fetch_marked(vendor_dir: str) -> int:
    marked_dir = os.path.join(vendor_dir, "marked")
    os.makedirs(marked_dir, exist_ok=True)
    data = strip_sourcemap_comment(fetch_bytes("https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js"))
    out = os.path.join(marked_dir, "marked.min.js")
    with open(out, "wb") as f:
        f.write(data)
    print(f"  [JS]   marked/marked.min.js                     ({len(data):,d} bytes)")
    return len(data)


def fetch_three(vendor_dir: str) -> int:
    three_dir = os.path.join(vendor_dir, "three")
    os.makedirs(os.path.join(three_dir, "build"), exist_ok=True)
    total_bytes = 0

    # 1. Core UMD + Core ES Module
    umd_data = strip_sourcemap_comment(
        fetch_bytes("https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js")
    )
    with open(os.path.join(three_dir, "three.min.js"), "wb") as f:
        f.write(umd_data)
    total_bytes += len(umd_data)
    print(f"  [3D]   three/three.min.js                       ({len(umd_data):,d} bytes)")

    mod_data = strip_sourcemap_comment(
        fetch_bytes("https://cdn.jsdelivr.net/npm/three@0.128.0/build/three.module.js")
    )
    with open(os.path.join(three_dir, "build", "three.module.js"), "wb") as f:
        f.write(mod_data)
    total_bytes += len(mod_data)
    print(f"  [3D]   three/build/three.module.js              ({len(mod_data):,d} bytes)")

    # Lightweight singleton re-export alias at three/three.module.js
    reexport = b"export * from './build/three.module.js';\n"
    with open(os.path.join(three_dir, "three.module.js"), "wb") as f:
        f.write(reexport)
    total_bytes += len(reexport)

    # 2. UMD Addons (examples/js/...)
    umd_addons = [
        "controls/OrbitControls.js",
        "controls/TransformControls.js",
        "exporters/GLTFExporter.js",
        "exporters/OBJExporter.js",
        "utils/BufferGeometryUtils.js",
    ]
    for rel in umd_addons:
        url = f"https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/{rel}"
        data = strip_sourcemap_comment(fetch_bytes(url))
        dest = os.path.join(three_dir, "js", *rel.split("/"))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as f:
            f.write(data)
        total_bytes += len(data)
        print(f"  [3D]   three/js/{rel:31s} ({len(data):,d} bytes)")

    # 3. ES Module Addons (examples/jsm/...) with recursive relative-import resolution!
    seed_jsm = [
        "controls/OrbitControls.js",
        "controls/TransformControls.js",
        "controls/PointerLockControls.js",
        "controls/TrackballControls.js",
        "exporters/GLTFExporter.js",
        "exporters/OBJExporter.js",
        "loaders/GLTFLoader.js",
        "loaders/OBJLoader.js",
        "loaders/RGBELoader.js",
        "geometries/RoundedBoxGeometry.js",
        "environments/RoomEnvironment.js",
        "utils/BufferGeometryUtils.js",
        "postprocessing/EffectComposer.js",
        "postprocessing/RenderPass.js",
        "postprocessing/ShaderPass.js",
        "postprocessing/UnrealBloomPass.js",
        "shaders/CopyShader.js",
        "shaders/LuminosityHighPassShader.js",
    ]
    queue = list(seed_jsm)
    fetched_jsm = set()
    import_re = re.compile(r"""(?:import|export)\s+(?:[\s\S]*?\s+from\s+)?['"](\.[^'"]+)['"]""")

    while queue:
        rel = queue.pop(0)
        if rel in fetched_jsm:
            continue
        fetched_jsm.add(rel)
        url = f"https://cdn.jsdelivr.net/npm/three@0.128.0/examples/jsm/{rel}"
        data = strip_sourcemap_comment(fetch_bytes(url))
        dest = os.path.join(three_dir, "examples", "jsm", *rel.split("/"))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as f:
            f.write(data)
        total_bytes += len(data)
        print(f"  [JSM]  three/examples/jsm/{rel:26s} ({len(data):,d} bytes)")

        src_txt = data.decode("utf-8", errors="ignore")
        cur_dir = posixpath.dirname(f"examples/jsm/{rel}")
        for imp in import_re.findall(src_txt):
            resolved = posixpath.normpath(posixpath.join(cur_dir, imp))
            if resolved == "build/three.module.js":
                continue
            if resolved.startswith("examples/jsm/"):
                sub_rel = resolved[len("examples/jsm/"):]
                if sub_rel not in fetched_jsm and sub_rel not in queue:
                    queue.append(sub_rel)

    return total_bytes


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    vendor_dir = os.path.join(repo_root, "web", "vendor")
    os.makedirs(vendor_dir, exist_ok=True)

    print("=================================================================")
    print("  Fetching Offline Web UI Vendor Assets -> web/vendor/")
    print("=================================================================")
    b_fonts = fetch_fonts(vendor_dir)
    b_marked = fetch_marked(vendor_dir)
    b_three = fetch_three(vendor_dir)
    total = b_fonts + b_marked + b_three
    print("=================================================================")
    print(f"  Completed! Total offline vendor bundle: {total / (1024 * 1024):.2f} MiB ({total:,d} bytes)")
    print("=================================================================")


if __name__ == "__main__":
    main()
