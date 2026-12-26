# Third-Party Notices & Permissive Component Attributions

**MinnieTheMoEcher** (`Minnie` & `Moecher`) is Copyright (C) 2026 **Tino Bruno** and licensed as a whole under the **Artificial Intelligence General Public License, Version 1.0 (`AI-GPL-1.0`, `SPDX-License-Identifier: LicenseRef-AI-GPL-1.0`)** — see [`LICENSE.txt`](LICENSE.txt) and <https://ai-gpl.org/licenses/1.0>.

In accordance with Section 5(c) and Section 1 of `AI-GPL-1.0`, the upstream copyright notices and permissive open-source licenses (`MIT`, `zlib`, `Unlicense / Public Domain`, `SIL OFL-1.1`, and `Apache-2.0`) for separable third-party headers, frontend libraries, fonts, and System Libraries included or linked by MinnieTheMoEcher are preserved below.

---

## 1. C / C++ Single-Header & SIMD Utility Libraries

### 1.1 `ggml-common.h` (`src/cuda/ggml-common.h`) — Quantized Block Struct Definitions
- **Origin:** `ggml` / `llama.cpp` (<https://github.com/ggml-org/llama.cpp>)
- **Copyright:** Copyright (c) 2023–2024 Georgi Gerganov, Iwan Kawrakow, and `ggml` contributors
- **License:** MIT License

```text
MIT License

Copyright (c) 2023-2024 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 1.2 `ThreadPool` (`src/thread_pool.h`)
- **Origin:** <https://github.com/progschj/ThreadPool>
- **Copyright:** Copyright (c) 2012 Jakob Progsch, Václav Zeman
- **License:** `zlib` License

```text
Copyright (c) 2012 Jakob Progsch, Václav Zeman

This software is provided 'as-is', without any express or implied
warranty. In no event will the authors be held liable for any damages
arising from the use of this software.

Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it
freely, subject to the following restrictions:

   1. The origin of this software must not be misrepresented; you must not
   claim that you wrote the original software. If you use this software
   in a product, an acknowledgment in the product documentation would be
   appreciated but is not required.

   2. Altered source versions must be plainly marked as such, and must not be
   misrepresented as being the original software.

   3. This notice may not be removed or altered from any source
   distribution.
```

### 1.3 `cpp-httplib` (`third_party/httplib.h`)
- **Origin:** <https://github.com/yhirose/cpp-httplib>
- **Copyright:** Copyright (c) 2017–present Yuji Hirose
- **License:** MIT License (full notice retained inside `third_party/httplib.h`)

### 1.4 `nlohmann/json` (`third_party/json.hpp`)
- **Origin:** <https://github.com/nlohmann/json>
- **Copyright:** Copyright (c) 2013–2026 Niels Lohmann
- **License:** MIT License (full notice retained inside `third_party/json.hpp`)

### 1.5 `SIMDe` — SIMD Everywhere (`third_party/simde/`)
- **Origin:** <https://github.com/simd-everywhere/simde>
- **Copyright:** Copyright (c) 2017–2021 Evan Nemerson and contributors
- **License:** MIT License (full notice retained inside `third_party/simde/`)

### 1.6 `stb_image.h` & `stb_image_write.h` (`third_party/stb_*.h`)
- **Origin:** <https://github.com/nothings/stb>
- **Author:** Sean Barrett and contributors
- **License:** Dual-licensed under Public Domain (`Unlicense`) or MIT License (full notice retained at the end of `third_party/stb_image.h` and `third_party/stb_image_write.h`)

---

## 2. Bundled Frontend Studio Assets & Typography

- **`Three.js`** (3D Studio viewport & GLTF/OBJ exporter) — Copyright © 2010–2026 Three.js authors, **MIT License** (<https://github.com/mrdoob/three.js>).
- **`marked`** (Markdown renderer) — Copyright © 2011–2026 Christopher Jeffrey & MarkedJS contributors, **MIT License** (<https://github.com/markedjs/marked>).
- **Fonts (`Inter`, `JetBrains Mono`, `Plus Jakarta Sans`)** — Licensed under the **SIL Open Font License 1.1 (`OFL-1.1`)**.
- **Icons (`Material Symbols`)** — Copyright Google LLC, licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**.

---

## 3. Hardware Compute & Platform SDK System Libraries (`AI-GPL-1.0` Section 1)

Under **Section 1 (*Express Hardware & Platform SDK Clarification*)** of `AI-GPL-1.0`, optional hardware compute toolkits and OS WebView/UI runtime SDKs linked by binary releases — including **NVIDIA CUDA Runtime & cuBLAS/cuBLASLt**, **AMD ROCm / HIP / hipBLAS**, **Apple Metal / MPS / Accelerate**, **Khronos OpenCL / Vulkan**, **Intel oneAPI**, and **Microsoft Edge WebView2 Loader (`WebView2LoaderStatic.lib` / `WebView2Loader.dll`, BSD-style redistributable license)** — constitute **System Libraries** and remain governed by their respective vendor SDK licenses.
