#!/usr/bin/env python3
"""
End-to-End Agentic WebGL 2 Fluid Simulation Test for MinnieTheMoEcher.

Drives the live Minnie Web UI (http://127.0.0.1:8001) in headless Chromium/Edge
with hardware-accelerated ANGLE D3D11 WebGL 2 using the exact user prompt from
client_request.log, waits for multi-round agentic generation (with Max Tokens=0
and Thinking Budget=0 unlimited), and verifies the generated fluid-simulation.html:
  1. Zero JS syntax/runtime errors, zero WebGL2 shader/program/FBO errors, and
     zero visible on-screen diagnostic error overlays.
  2. Live requestAnimationFrame loop advancing with vivid non-black fluid plumes
     on startup (automated opening swirl burst over #050508 floor).
  3. Complete collapsible FLUID CONTROLS HUD: 7 sliders with live readouts,
     5-option palette selector, Random Splats / Pause / Clear buttons, live FPS
     footer, FART button (tested via click), and background image URL loader.

Zero external Python dependencies (pure Python 3 standard library + Edge/Chrome CDP).
"""

import argparse
import base64
import json
import os
import pathlib
import random
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request

# Exact verbatim user prompt captured from client_request.log (REQ #3375)
EXACT_USER_PROMPT = (
    "Create a complete, self-contained single-file fluid-simulation.html (zero external libraries or CDN links) "
    "implementing a real-time interactive WebGL 2 Eulerian 2D Navier\u2013Stokes fluid simulation. Output the full "
    "HTML document inside a single ```html code block so it renders directly in the Live Preview panel.\n\n"
    "Requirements:\n"
    "1. WebGL 2 Solver Pipeline (Half-Float / Float FBOs with EXT_color_buffer_float + linear filtering):\n"
    "   - Gaussian velocity & dye splat shader\n"
    "   - Curl computation shader\n"
    "   - Vorticity confinement force shader (configurable swirl strength)\n"
    "   - Divergence shader\n"
    "   - Warm-start Jacobi pressure solver (configurable 10\u201350 iterations, default 25)\n"
    "   - Pressure gradient subtraction (projection to divergence-free velocity field)\n"
    "   - Semi-Lagrangian advection for both velocity and dye with configurable dissipation\n"
    "2. HDR Post-Processing & Visuals:\n"
    "   - Multi-pass mipmap / Kawase or Gaussian HDR Bloom pass with configurable Bloom Intensity\n"
    "   - Exponential HDR tone mapping composited over a pixel-exact #050508 (rgb(5, 5, 8)) dark background floor\n"
    "   - DPR-aware full-viewport responsive <canvas> that handles window resize cleanly without losing context\n"
    "   - Automated opening swirl burst on startup (multiplechoreographed multi-directional splats so the screen "
    "immediately blooms with vivid fluid plumes on load)\n"
    "3. Input & Interactivity:\n"
    "   - Smooth mouse drag + multi-touch pointer trails with velocity-scaled Gaussian splats and smooth time-cycling palette colors\n"
    "   - Keyboard shortcut: Space to Pause/Resume\n"
    "4. Collapsible Glassmorphic HUD (FLUID CONTROLS card in the top-right corner):\n"
    "   - Sliders with live numeric readouts:\n"
    "     * Velocity / Viscosity Dissipation (default 0.25)\n"
    "     * Dye Dissipation (default 1.00)\n"
    "     * Vorticity / Swirl Strength (default 30)\n"
    "     * Pressure Iterations (default 25, range 10\u201360)\n"
    "     * Splat Radius (default 0.28)\n"
    "     * Splat Force (default 6000)\n"
    "     * Bloom Intensity (default 0.80)\n"
    "   - Color Palette dropdown (Neon Cyber default, plus Solar Magma, Bioluminescent, Aurora, and Rainbow Cycle)\n"
    "   - Three action buttons: Random Splats, Pause (toggles Resume), and Clear\n"
    "   - Bottom HUD footer showing Drag / touch to paint \u2022 Space to pause \u2022 FPS: <live fps>\n"
    "5. Robustness:\n"
    "   - Clear on-screen diagnostic error overlay if WebGL 2, EXT_color_buffer_float, or any GLSL shader compile/link "
    "step fails, with zero console errors.\n\n"
    "There should be also a FART button that will produce a brown fart from the left of the screen to the right.\n\n"
    "also it must be possible to set a background image, through a url ."
)


def find_browser_binary() -> str:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge") or "",
        shutil.which("microsoft-edge") or "",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    raise RuntimeError("No Chromium/Edge browser binary found for WebGL2 CDP verification.")


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class MiniCDPClient:
    """Minimal RFC 6455 WebSocket + Chrome DevTools Protocol client using Python stdlib."""

    def __init__(self, ws_url: str, timeout: float = 60.0):
        parsed = urllib.parse.urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query

        self.sock = socket.create_connection((host, port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(handshake.encode("ascii"))

        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("CDP WebSocket handshake closed unexpectedly")
            buf += chunk
        header_end = buf.index(b"\r\n\r\n") + 4
        header_text = buf[:header_end].decode("latin1", errors="replace")
        if "101" not in header_text.splitlines()[0]:
            raise RuntimeError(f"CDP WebSocket handshake failed: {header_text.splitlines()[0]}")
        self._rx_buf = buf[header_end:]
        self._msg_id = 0

    def _recv_exact(self, n: int) -> bytes:
        while len(self._rx_buf) < n:
            chunk = self.sock.recv(max(65536, n - len(self._rx_buf)))
            if not chunk:
                raise EOFError("CDP WebSocket closed while reading frame")
            self._rx_buf += chunk
        out = self._rx_buf[:n]
        self._rx_buf = self._rx_buf[n:]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        fin_op = 0x80 | (opcode & 0x0F)
        mask_key = struct.pack("!I", random.getrandbits(32))
        n = len(payload)
        if n < 126:
            header = struct.pack("!BB", fin_op, 0x80 | n)
        elif n < 65536:
            header = struct.pack("!BBH", fin_op, 0x80 | 126, n)
        else:
            header = struct.pack("!BBQ", fin_op, 0x80 | 127, n)

        masked = bytearray(payload)
        for i in range(n):
            masked[i] ^= mask_key[i & 3]
        self.sock.sendall(header + mask_key + bytes(masked))

    def _recv_message(self) -> str:
        fragments = []
        while True:
            b0, b1 = self._recv_exact(2)
            fin = (b0 & 0x80) != 0
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            length = b1 & 0x7F
            if length == 126:
                (length,) = struct.unpack("!H", self._recv_exact(2))
            elif length == 127:
                (length,) = struct.unpack("!Q", self._recv_exact(8))
            mask_key = self._recv_exact(4) if masked else b""
            payload = bytearray(self._recv_exact(length))
            if masked:
                for i in range(length):
                    payload[i] ^= mask_key[i & 3]

            if opcode == 0x8:  # Close
                raise EOFError("CDP WebSocket closed by browser")
            if opcode == 0x9:  # Ping -> Pong
                self._send_frame(0xA, bytes(payload))
                continue
            if opcode == 0xA:  # Pong
                continue
            fragments.append(bytes(payload))
            if fin:
                return b"".join(fragments).decode("utf-8", errors="replace")

    def call(self, method: str, params: dict = None) -> dict:
        self._msg_id += 1
        req_id = self._msg_id
        msg = json.dumps({"id": req_id, "method": method, "params": params or {}})
        self._send_frame(0x1, msg.encode("utf-8"))
        while True:
            raw = self._recv_message()
            data = json.loads(raw)
            if data.get("id") == req_id:
                if "error" in data:
                    raise RuntimeError(f"CDP error in {method}: {data['error']}")
                return data.get("result", {})

    def evaluate(self, expression: str, await_promise: bool = True):
        res = self.call(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": await_promise,
            },
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception during Runtime.evaluate: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def capture_screenshot(self, out_path: str) -> None:
        res = self.call("Page.captureScreenshot", {"format": "png"})
        png_bytes = base64.b64decode(res["data"])
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(png_bytes)

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


class HeadlessBrowserHarness:
    def __init__(self, width: int = 1440, height: int = 920):
        self.browser_bin = find_browser_binary()
        self.port = pick_free_port()
        self.profile_dir = tempfile.mkdtemp(prefix="moecher_e2e_edge_")
        self.proc = subprocess.Popen(
            [
                self.browser_bin,
                "--headless=new",
                "--use-gl=angle",
                "--use-angle=d3d11",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-popup-blocking",
                "--disable-extensions",
                "--disable-component-extensions-with-background-pages",
                "--disable-sync",
                "--no-pings",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
                "--disable-backgrounding-occluded-windows",
                "--disable-ipc-flooding-protection",
                "--autoplay-policy=no-user-gesture-required",
                f"--window-size={width},{height}",
                f"--remote-debugging-port={self.port}",
                "--remote-allow-origins=*",
                f"--user-data-dir={self.profile_dir}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + 15.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/version", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.25)
        else:
            self.close()
            raise RuntimeError("Timed out waiting for headless browser CDP endpoint.")

    def open_tab(self, url: str = "about:blank") -> MiniCDPClient:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/json/new?{urllib.parse.quote(url, safe=':/?=&')}",
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            target = json.loads(r.read().decode("utf-8"))
        cdp = MiniCDPClient(target["webSocketDebuggerUrl"], timeout=120.0)
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        try:
            cdp.call("Page.bringToFront")
        except Exception:
            pass
        return cdp

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        shutil.rmtree(self.profile_dir, ignore_errors=True)


def check_server_ready(server_url: str) -> dict:
    with urllib.request.urlopen(f"{server_url}/health", timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def verify_fluid_simulation_html(harness: HeadlessBrowserHarness, html_path: str, out_dir: str) -> dict:
    """
    Opens fluid-simulation.html in a clean hardware-WebGL2 tab with instrumentation
    hooks, checks shaders/FBOs/FPS/pixels/HUD controls/FART button/bg-URL input,
    and saves opening + post-FART screenshots.
    """
    abs_html = os.path.abspath(html_path)
    file_url = pathlib.Path(abs_html).as_uri()
    cdp = harness.open_tab("about:blank")
    try:
        cdp.call("Emulation.setDeviceMetricsOverride", {
            "width": 1366,
            "height": 840,
            "deviceScaleFactor": 1,
            "mobile": False,
        })

        # Install pre-navigation WebGL2 + error + rAF telemetry hooks
        hook_script = r"""
        (() => {
            window.__e2e = {
                jsErrors: [],
                consoleErrors: [],
                shadersCompiled: 0,
                shaderErrors: [],
                programsLinked: 0,
                programErrors: [],
                fboChecks: 0,
                fboErrors: [],
                glErrors: [],
                rafCount: 0,
                webgl2Contexts: []
            };
            window.addEventListener('error', (ev) => {
                window.__e2e.jsErrors.push(String(ev.message || ev.error || 'error') + ' @' + (ev.lineno || 0));
            });
            window.addEventListener('unhandledrejection', (ev) => {
                window.__e2e.jsErrors.push('UnhandledRejection: ' + String(ev.reason));
            });
            const origErr = console.error.bind(console);
            console.error = (...args) => {
                window.__e2e.consoleErrors.push(args.map(a => String(a)).join(' '));
                origErr(...args);
            };
            const origRaf = window.requestAnimationFrame.bind(window);
            window.requestAnimationFrame = (cb) => {
                return origRaf((ts) => {
                    window.__e2e.rafCount++;
                    return cb(ts);
                });
            };
            const origGetContext = HTMLCanvasElement.prototype.getContext;
            HTMLCanvasElement.prototype.getContext = function(type, attrs) {
                if (type === 'webgl2' || type === 'webgl' || type === 'experimental-webgl') {
                    attrs = Object.assign({}, attrs || {}, { preserveDrawingBuffer: true });
                }
                const ctx = origGetContext.call(this, type, attrs);
                if (ctx && type === 'webgl2' && !ctx.__e2eWrapped) {
                    ctx.__e2eWrapped = true;
                    window.__e2e.webgl2Contexts.push({ canvas: this, gl: ctx });
                    const origCompile = ctx.compileShader.bind(ctx);
                    ctx.compileShader = (sh) => {
                        origCompile(sh);
                        if (ctx.getShaderParameter(sh, ctx.COMPILE_STATUS)) {
                            window.__e2e.shadersCompiled++;
                        } else {
                            window.__e2e.shaderErrors.push(ctx.getShaderInfoLog(sh) || 'shader compile failed');
                        }
                    };
                    const origLink = ctx.linkProgram.bind(ctx);
                    ctx.linkProgram = (prog) => {
                        origLink(prog);
                        if (ctx.getProgramParameter(prog, ctx.LINK_STATUS)) {
                            window.__e2e.programsLinked++;
                        } else {
                            window.__e2e.programErrors.push(ctx.getProgramInfoLog(prog) || 'program link failed');
                        }
                    };
                    const origCheckFbo = ctx.checkFramebufferStatus.bind(ctx);
                    ctx.checkFramebufferStatus = (target) => {
                        const status = origCheckFbo(target);
                        window.__e2e.fboChecks++;
                        if (status !== ctx.FRAMEBUFFER_COMPLETE) {
                            window.__e2e.fboErrors.push('FBO incomplete: 0x' + status.toString(16));
                        }
                        return status;
                    };
                    let glErrBudget = 400;
                    ['drawArrays', 'drawElements', 'uniform1i', 'uniform1f', 'uniform2f', 'uniform3f', 'uniform4f'].forEach((fn) => {
                        const origFn = ctx[fn];
                        if (typeof origFn !== 'function') return;
                        ctx[fn] = function(...a) {
                            const rv = origFn.apply(ctx, a);
                            if (glErrBudget > 0 && window.__e2e.glErrors.length < 10) {
                                glErrBudget--;
                                const err = ctx.getError();
                                if (err !== ctx.NO_ERROR) {
                                    window.__e2e.glErrors.push(`gl.${fn} -> 0x${err.toString(16)}`);
                                }
                            }
                            return rv;
                        };
                    });
                }
                return ctx;
            };
        })();
        """
        cdp.call("Page.addScriptToEvaluateOnNewDocument", {"source": hook_script})
        cdp.call("Page.navigate", {"url": file_url})

        # Wait up to 3.0s for cold D3D11/ANGLE shader compilation to render frame #1
        t_boot = time.time()
        while time.time() - t_boot < 3.0:
            try:
                rc = cdp.evaluate("(window.__e2e && window.__e2e.rafCount) || 0")
                if isinstance(rc, (int, float)) and rc >= 1:
                    cdp.evaluate("window.__e2e.rafCount = 0;")
                    break
            except Exception:
                pass
            time.sleep(0.08)

        # Sample opening swirl burst both early (~0.15s after frame #1, peak of t=0 bursts before Dye Dissipation=1.0/s)
        # and at ~0.95s (peak of staggered multi-splat bursts + full FPS window).
        time.sleep(0.15)
        early_pixels = cdp.evaluate(r"""
        (() => {
            const e2e = window.__e2e || {};
            let st = { width: 0, height: 0, sampled: 0, vividPixels: 0, nonFloorPixels: 0, whitePixels: 0, maxChannel: 0, meanR: 0, meanG: 0, meanB: 0 };
            if (e2e.webgl2Contexts && e2e.webgl2Contexts.length > 0) {
                const { canvas, gl } = e2e.webgl2Contexts[0];
                const w = canvas.width, h = canvas.height;
                st.width = w; st.height = h;
                if (w > 0 && h > 0) {
                    const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
                    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                    const gx = 64, gy = 40, px = new Uint8Array(4);
                    let sumR = 0, sumG = 0, sumB = 0;
                    for (let iy = 0; iy < gy; iy++) {
                        for (let ix = 0; ix < gx; ix++) {
                            gl.readPixels(Math.floor(((ix + 0.5) / gx) * w), Math.floor(((iy + 0.5) / gy) * h), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
                            st.sampled++;
                            sumR += px[0]; sumG += px[1]; sumB += px[2];
                            const mx = Math.max(px[0], px[1], px[2]);
                            if (mx > st.maxChannel) st.maxChannel = mx;
                            if (Math.abs(px[0] - 5) > 8 || Math.abs(px[1] - 5) > 8 || Math.abs(px[2] - 8) > 8) st.nonFloorPixels++;
                            if (mx >= 38) st.vividPixels++;
                            if (px[0] >= 245 && px[1] >= 245 && px[2] >= 245) st.whitePixels++;
                        }
                    }
                    st.meanR = +(sumR / st.sampled).toFixed(2);
                    st.meanG = +(sumG / st.sampled).toFixed(2);
                    st.meanB = +(sumB / st.sampled).toFixed(2);
                    gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
                }
            }
            return st;
        })()
        """)
        early_png = os.path.join(out_dir, "fluid_opening_early.png")
        cdp.capture_screenshot(early_png)

        time.sleep(0.80)
        opening_png = os.path.join(out_dir, "fluid_opening_burst.png")
        cdp.capture_screenshot(opening_png)

        probe_expr = r"""
        (() => {
            const e2e = window.__e2e || {};
            // 1. Check for visible error overlays
            const visibleErrorOverlays = [];
            const errEls = document.querySelectorAll('[id*="err" i], [class*="err" i], [id*="fail" i], [id*="diag" i]');
            for (const el of errEls) {
                const st = window.getComputedStyle(el);
                if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0) continue;
                const rect = el.getBoundingClientRect();
                if (rect.width < 10 || rect.height < 10) continue;
                const txt = (el.innerText || '').trim();
                if (txt.length > 0 && /(error|exception|failed|unsupported|not defined|shader|compile|link)/i.test(txt)) {
                    visibleErrorOverlays.push(txt.slice(0, 300));
                }
            }

            // 2. Sample WebGL2 canvas pixels via readPixels on default framebuffer (0)
            let pixelStats = { width: 0, height: 0, sampled: 0, vividPixels: 0, nonFloorPixels: 0, whitePixels: 0, maxChannel: 0, meanR: 0, meanG: 0, meanB: 0 };
            if (e2e.webgl2Contexts && e2e.webgl2Contexts.length > 0) {
                const { canvas, gl } = e2e.webgl2Contexts[0];
                const w = canvas.width, h = canvas.height;
                pixelStats.width = w;
                pixelStats.height = h;
                if (w > 0 && h > 0) {
                    const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
                    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                    // Sample a 64x40 grid across the screen
                    const gx = 64, gy = 40;
                    const px = new Uint8Array(4);
                    let sumR = 0, sumG = 0, sumB = 0;
                    for (let iy = 0; iy < gy; iy++) {
                        for (let ix = 0; ix < gx; ix++) {
                            const x = Math.floor(((ix + 0.5) / gx) * w);
                            const y = Math.floor(((iy + 0.5) / gy) * h);
                            gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
                            pixelStats.sampled++;
                            sumR += px[0]; sumG += px[1]; sumB += px[2];
                            const mx = Math.max(px[0], px[1], px[2]);
                            if (mx > pixelStats.maxChannel) pixelStats.maxChannel = mx;
                            // Floor is #050508 -> rgb(5, 5, 8)
                            if (Math.abs(px[0] - 5) > 8 || Math.abs(px[1] - 5) > 8 || Math.abs(px[2] - 8) > 8) {
                                pixelStats.nonFloorPixels++;
                            }
                            if (mx >= 38) {
                                pixelStats.vividPixels++;
                            }
                            if (px[0] >= 245 && px[1] >= 245 && px[2] >= 245) {
                                pixelStats.whitePixels++;
                            }
                        }
                    }
                    pixelStats.meanR = +(sumR / pixelStats.sampled).toFixed(2);
                    pixelStats.meanG = +(sumG / pixelStats.sampled).toFixed(2);
                    pixelStats.meanB = +(sumB / pixelStats.sampled).toFixed(2);
                    gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
                }
            }

            // 3. Inspect HUD & required controls
            const bodyText = document.body ? (document.body.innerText || '') : '';
            let unrenderedBlackQuadrants = 0;
            const rangeInputs = Array.from(document.querySelectorAll('input[type="range"]')).map(el => {
                const r = el.getBoundingClientRect();
                return {
                    id: el.id || '',
                    value: el.value,
                    min: el.min,
                    max: el.max,
                    overflowRight: Math.round(r.right - window.innerWidth)
                };
            });
            if (e2e.webgl2Contexts && e2e.webgl2Contexts.length > 0) {
                const { canvas, gl } = e2e.webgl2Contexts[0];
                if (canvas.width > 0 && canvas.height > 0) {
                    const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
                    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                    const px = new Uint8Array(4);
                    // Probe all 4 cardinal interior regions for broken bow-tie quad geometry (opaque #000000 when alpha=false;
                    // note: alpha===0 is valid premultiplied-alpha compositing over CSS #050508 floor)
                    const probes = [[0.50, 0.12], [0.50, 0.88], [0.12, 0.50], [0.88, 0.50]];
                    for (const [uvx, uvy] of probes) {
                        gl.readPixels(Math.floor(uvx * canvas.width), Math.floor(uvy * canvas.height), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
                        if (px[0] === 0 && px[1] === 0 && px[2] === 0 && px[3] === 255) unrenderedBlackQuadrants++;
                    }
                    gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
                }
            }
            const selects = Array.from(document.querySelectorAll('select')).map(s => ({
                id: s.id || '',
                options: Array.from(s.options).map(o => o.text.trim())
            }));
            const buttons = Array.from(document.querySelectorAll('button')).map(b => ({
                id: b.id || '',
                text: (b.innerText || b.textContent || '').trim()
            }));
            const textUrlInputs = Array.from(document.querySelectorAll('input[type="url"], input[type="text"], input:not([type])')).map(i => ({
                id: i.id || '',
                placeholder: i.placeholder || ''
            }));

            return {
                jsErrors: e2e.jsErrors || [],
                consoleErrors: e2e.consoleErrors || [],
                shadersCompiled: e2e.shadersCompiled || 0,
                shaderErrors: e2e.shaderErrors || [],
                programsLinked: e2e.programsLinked || 0,
                programErrors: e2e.programErrors || [],
                fboErrors: e2e.fboErrors || [],
                glErrors: e2e.glErrors || [],
                rafCount: e2e.rafCount || 0,
                visibleErrorOverlays,
                pixelStats,
                unrenderedBlackQuadrants,
                hasFluidControlsTitle: /FLUID\s*CONTROLS/i.test(bodyText),
                hasFpsFooter: /FPS\s*:/i.test(bodyText),
                rangeCount: rangeInputs.length,
                rangeInputs,
                selects,
                buttons,
                textUrlInputs
            };
        })()
        """
        report = cdp.evaluate(probe_expr)
        if early_pixels and early_pixels.get("vividPixels", 0) > report["pixelStats"].get("vividPixels", 0):
            report["pixelStats"] = early_pixels
            shutil.copyfile(early_png, opening_png)

        # Click Clear (to isolate FART from opening Neon Cyber plumes) and then FART!
        fart_result = cdp.evaluate(r"""
        (async () => {
            const btns = Array.from(document.querySelectorAll('button'));
            const clearBtn = btns.find(b => {
                const norm = String((b.innerText || b.textContent || '') + ' ' + (b.id || '')).replace(/\s+/g, '');
                return /clear/i.test(norm);
            });
            if (clearBtn) {
                clearBtn.click();
                await new Promise(r => setTimeout(r, 120));
            }
            const fartBtn = btns.find(b => {
                const norm = String((b.innerText || b.textContent || '') + ' ' + (b.id || '')).replace(/\s+/g, '');
                return /fart/i.test(norm);
            });
            if (!fartBtn) return { clicked: false };
            fartBtn.click();
            const sampleBrown = () => {
                let brownPixels = 0, whiteBlowout = 0;
                const e2e = window.__e2e || {};
                if (e2e.webgl2Contexts && e2e.webgl2Contexts.length > 0) {
                    const { canvas, gl } = e2e.webgl2Contexts[0];
                    const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
                    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                    const px = new Uint8Array(4);
                    for (let iy = 0; iy < 32; iy++) {
                        for (let ix = 0; ix < 48; ix++) {
                            const x = Math.floor(((ix + 0.5) / 48) * canvas.width);
                            const y = Math.floor(((iy + 0.5) / 32) * canvas.height);
                            gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
                            if (px[0] >= 245 && px[1] >= 245 && px[2] >= 245) {
                                whiteBlowout++;
                            } else if (px[0] >= 35 && px[0] > px[1] + 8 && px[1] >= px[2] + 5 && px[2] < 215) {
                                brownPixels++;
                            }
                        }
                    }
                    gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
                }
                return { brownPixels, whiteBlowout };
            };
            await new Promise(r => setTimeout(r, 220));
            let best = sampleBrown();
            await new Promise(r => setTimeout(r, 450));
            const later = sampleBrown();
            if (later.brownPixels >= best.brownPixels || later.whiteBlowout > best.whiteBlowout) {
                best = later;
            }
            return { clicked: true, buttonText: (fartBtn.innerText || '').trim(), brownPixels: best.brownPixels, whiteBlowout: Math.max(best.whiteBlowout, later.whiteBlowout) };
        })()
        """)
        report["fartTest"] = fart_result

        fart_png = os.path.join(out_dir, "fluid_after_fart.png")
        cdp.capture_screenshot(fart_png)
        report["screenshots"] = {"opening": opening_png, "afterFart": fart_png}

        # Evaluate pass/fail checklist
        failures = []
        if report["jsErrors"]:
            failures.append(f"JS runtime errors: {report['jsErrors']}")
        if report["consoleErrors"]:
            failures.append(f"Console errors: {report['consoleErrors']}")
        if report["shaderErrors"]:
            failures.append(f"GLSL shader compile errors: {report['shaderErrors']}")
        if report["programErrors"]:
            failures.append(f"GLSL program link errors: {report['programErrors']}")
        if report["fboErrors"]:
            failures.append(f"WebGL2 FBO errors: {report['fboErrors']}")
        if report["glErrors"]:
            failures.append(f"WebGL2 GL runtime errors (uniform/feedback-loop/draw): {report['glErrors']}")
        if report["visibleErrorOverlays"]:
            failures.append(f"Visible error overlay on screen: {report['visibleErrorOverlays']}")
        if report["shadersCompiled"] < 6 or report["programsLinked"] < 5:
            failures.append(
                f"Too few Navier-Stokes shaders/programs compiled ({report['shadersCompiled']} shaders, {report['programsLinked']} programs)"
            )
        if report["rafCount"] < 20:
            failures.append(f"Animation loop stalled or too slow: rafCount={report['rafCount']} in 0.95s")
        if report["pixelStats"]["vividPixels"] < 90:
            failures.append(
                f"Canvas looks dark/faint on startup (vividPixels={report['pixelStats']['vividPixels']}/{report['pixelStats']['sampled']}, maxChannel={report['pixelStats']['maxChannel']} — expected >= 90 vivid pixels)"
            )
        if report["pixelStats"]["nonFloorPixels"] > int(report["pixelStats"]["sampled"] * 0.94):
            failures.append(
                f"Canvas flooded entire #050508 background floor ({report['pixelStats']['nonFloorPixels']}/{report['pixelStats']['sampled']} non-floor pixels)"
            )
        if report["pixelStats"]["whitePixels"] > int(report["pixelStats"]["sampled"] * 0.20):
            failures.append(
                f"Canvas over-exposed / blown out to white ({report['pixelStats']['whitePixels']}/{report['pixelStats']['sampled']} white pixels)"
            )
        if (report.get("unrenderedBlackQuadrants", 0) > 0):
            failures.append(
                f"Broken fullscreen quad geometry: {report['unrenderedBlackQuadrants']}/4 cardinal canvas quadrants are unpainted #000000 instead of #050508 floor"
            )
        if report["rangeCount"] < 7:
            failures.append(f"Expected >= 7 HUD sliders, found {report['rangeCount']}")
        all_options = " | ".join(" / ".join(s["options"]) for s in report["selects"])
        for pal in ["Neon Cyber", "Solar Magma", "Bioluminescent", "Aurora", "Rainbow"]:
            if pal.lower() not in all_options.lower():
                failures.append(f"Missing palette option '{pal}' in dropdowns ({all_options})")
        all_btn_text = " | ".join(b["text"] for b in report["buttons"])
        all_btn_norm = "".join((b["text"] + " " + b.get("id", "")).replace(" ", "") for b in report["buttons"]).lower()
        for req_btn in ["Random", "Pause", "Clear", "Fart"]:
            if req_btn.lower() not in all_btn_norm:
                failures.append(f"Missing button '{req_btn}' ({all_btn_text})")
        if not report["fartTest"].get("clicked"):
            failures.append("FART button could not be clicked")
        elif report["fartTest"].get("whiteBlowout", 0) > 400:
            failures.append(f"FART button over-exposed screen to white ({report['fartTest'].get('whiteBlowout', 0)}/1536 white pixels)")
        elif report["fartTest"].get("brownPixels", 0) < 30:
            failures.append(f"FART button produced too few visible brown plume pixels ({report['fartTest'].get('brownPixels', 0)})")
        if len(report["textUrlInputs"]) < 1:
            failures.append("Missing background image URL text/url input control")

        report["passed"] = len(failures) == 0
        report["failures"] = failures
        return report
    finally:
        cdp.close()


def run_e2e_webui_generation(
    harness: HeadlessBrowserHarness,
    server_url: str,
    workspace_dir: str,
    log_path: str,
    out_dir: str,
    timeout_sec: int = 2400,
) -> str:
    """
    Opens http://127.0.0.1:8001 in headless Edge, confirms Agentic mode with
    Max Tokens = 0 and Thinking Budget = 0, submits EXACT_USER_PROMPT, monitors
    rounds + moecher.log in real time, captures the Web UI screenshot, and returns
    the path to the generated fluid-simulation.html.
    """
    log_offset = os.path.getsize(log_path) if os.path.isfile(log_path) else 0
    target_disk_file = os.path.join(workspace_dir, "fluid-simulation.html")

    print(f"[E2E] Opening Minnie Web UI at {server_url} ...", flush=True)
    cdp = harness.open_tab(server_url)
    try:
        # Wait for Web UI initialization
        deadline = time.time() + 20.0
        while time.time() < deadline:
            ready = cdp.evaluate(
                "document.readyState === 'complete' && !!document.getElementById('chat-input') && typeof sendMessage === 'function'"
            )
            if ready:
                break
            time.sleep(0.4)
        else:
            raise RuntimeError("Minnie Web UI did not finish initializing within 20s.")

        # Allow initial /v1/models and /api/config sync to settle
        time.sleep(2.0)

        ui_cfg = cdp.evaluate(
            """
            (() => {
                if (typeof setOperationalMode === 'function' && currentOperationalMode !== 'agentic') {
                    setOperationalMode('agentic');
                }
                const tokEl = document.getElementById('tokens-input');
                const budEl = document.getElementById('thinking-budget');
                const thkEl = document.getElementById('thinking-enabled');
                const effEl = document.getElementById('reasoning-effort');
                if (tokEl) tokEl.value = '0';
                if (budEl) budEl.value = '0';
                if (thkEl && !thkEl.checked) thkEl.checked = true;
                return {
                    mode: typeof currentOperationalMode !== 'undefined' ? currentOperationalMode : 'unknown',
                    maxTokens: tokEl ? tokEl.value : null,
                    thinkingBudget: budEl ? budEl.value : null,
                    thinkingEnabled: thkEl ? thkEl.checked : null,
                    reasoningEffort: effEl ? effEl.value : null
                };
            })()
            """
        )
        print(f"[E2E] Web UI Config verified: {json.dumps(ui_cfg)}", flush=True)

        # Inject exact user prompt and start generation
        prompt_json = json.dumps(EXACT_USER_PROMPT)
        cdp.evaluate(
            f"""
            (() => {{
                const input = document.getElementById('chat-input');
                input.value = {prompt_json};
                input.dispatchEvent(new Event('input', {{ bubbles: true }}));
                sendMessage();
                return true;
            }})()
            """,
            await_promise=False,
        )
        print(f"[E2E] Submitted exact {len(EXACT_USER_PROMPT)}-char user prompt via Web UI.", flush=True)

        t0 = time.time()
        saw_generating = False
        while time.time() - t0 < timeout_sec:
            time.sleep(5.0)
            elapsed = int(time.time() - t0)

            state = cdp.evaluate(
                """
                (() => {
                    const rounds = document.querySelectorAll('details.agentic-round-card');
                    const lastRound = rounds.length ? rounds[rounds.length - 1] : null;
                    const roundTitle = lastRound ? ((lastRound.querySelector('summary') || {}).innerText || '').replace(/\\s+/g, ' ').trim() : '';
                    const ed = document.getElementById('preview-code-editor');
                    const assistantMsgs = document.querySelectorAll('.message.assistant .message-content');
                    const lastAssistantLen = assistantMsgs.length ? (assistantMsgs[assistantMsgs.length - 1].innerText || '').length : 0;
                    return {
                        isGenerating: typeof isGenerating !== 'undefined' ? !!isGenerating : false,
                        stopMode: document.getElementById('send-btn')?.classList.contains('stop-mode') || false,
                        rounds: rounds.length,
                        roundTitle: roundTitle.slice(0, 110),
                        previewChars: ed && ed.value ? ed.value.length : 0,
                        lastAssistantLen,
                        historyLen: Array.isArray(chatHistory) ? chatHistory.length : 0
                    };
                })()
                """
            )
            if state["isGenerating"] or state["stopMode"]:
                saw_generating = True

            disk_size = os.path.getsize(target_disk_file) if os.path.isfile(target_disk_file) else 0
            print(
                f"[+{elapsed:4d}s] generating={state['isGenerating']} rounds={state['rounds']} "
                f"history={state['historyLen']} disk={disk_size}B preview={state['previewChars']}c | {state['roundTitle']}",
                flush=True,
            )

            # Stream interesting new engine log events
            if os.path.isfile(log_path):
                cur_size = os.path.getsize(log_path)
                if cur_size > log_offset:
                    with open(log_path, "r", encoding="utf-8", errors="replace") as lf:
                        lf.seek(log_offset)
                        new_lines = lf.read()
                    log_offset = cur_size
                    for line in new_lines.splitlines():
                        if any(
                            k in line
                            for k in (
                                "PREFILL STATS",
                                "COMPACT",
                                "KV",
                                "Reclaim",
                                "write_file",
                                "edit_file",
                                "Shrink",
                                "ERROR",
                                "WARN",
                                "tok/s",
                            )
                        ):
                            print(f"    [moecher.log] {line}", flush=True)

            if saw_generating and not state["isGenerating"] and not state["stopMode"]:
                # Double-check after 1.5s that a multi-round transition isn't just between awaits
                time.sleep(1.5)
                still_busy = cdp.evaluate("typeof isGenerating !== 'undefined' && !!isGenerating")
                if not still_busy:
                    print(f"[E2E] Generation completed in {int(time.time() - t0)}s!", flush=True)
                    break
        else:
            raise TimeoutError(f"Generation did not finish within {timeout_sec}s.")

        # Capture full Minnie Web UI screenshot (chat + Live Preview) and verify Live Preview was not clobbered
        webui_shot = os.path.join(out_dir, "minnie_webui_completed.png")
        cdp.capture_screenshot(webui_shot)
        live_preview_len = cdp.evaluate(
            "(() => { const ed = document.getElementById('preview-code-editor'); return ed && ed.value ? ed.value.length : 0; })()"
        )
        print(f"[E2E] Saved Web UI screenshot -> {webui_shot} (Live Preview buffer: {live_preview_len} chars)", flush=True)
        if os.path.isfile(target_disk_file) and os.path.getsize(target_disk_file) > 4096 and live_preview_len < 4096:
            raise RuntimeError(
                f"Web UI Live Preview buffer was clobbered ({live_preview_len} chars) despite {os.path.getsize(target_disk_file)}-byte workspace HTML!"
            )

        # Extract final HTML: prefer workspace/fluid-simulation.html if written, else preview editor / markdown code block
        if os.path.isfile(target_disk_file) and os.path.getsize(target_disk_file) > 1024:
            print(
                f"[E2E] Found generated workspace file: {target_disk_file} ({os.path.getsize(target_disk_file)} bytes)",
                flush=True,
            )
            return target_disk_file

        extracted_html = cdp.evaluate(
            """
            (() => {
                const ed = document.getElementById('preview-code-editor');
                if (ed && ed.value && ed.value.includes('<html')) return ed.value;
                if (typeof currentHtmlCode === 'string' && currentHtmlCode.includes('<html')) return currentHtmlCode;
                if (Array.isArray(chatHistory)) {
                    for (let i = chatHistory.length - 1; i >= 0; i--) {
                        const c = String(chatHistory[i]?.content || '');
                        const m = c.match(/```html\\s*([\\s\\S]*?)```/i);
                        if (m && m[1].includes('<html')) return m[1].trim();
                    }
                }
                return '';
            })()
            """
        )
        if extracted_html:
            os.makedirs(workspace_dir, exist_ok=True)
            with open(target_disk_file, "w", encoding="utf-8") as f:
                f.write(extracted_html)
            print(
                f"[E2E] Saved extracted Live Preview HTML to {target_disk_file} ({len(extracted_html)} chars)",
                flush=True,
            )
            return target_disk_file

        raise RuntimeError("Minnie finished without producing workspace/fluid-simulation.html or an HTML preview block.")
    finally:
        cdp.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="MinnieTheMoEcher WebGL 2 Fluid Simulation E2E Test")
    parser.add_argument("--server-url", default="http://127.0.0.1:8001", help="Minnie server base URL")
    parser.add_argument("--workspace", default="./workspace", help="Active workspace directory")
    parser.add_argument("--log-file", default="./moecher.log", help="Path to moecher.log for live telemetry")
    parser.add_argument("--out-dir", default="", help="Directory for verification screenshots and JSON report")
    parser.add_argument("--verify-only", default="", help="Skip generation and verify an existing HTML file directly")
    parser.add_argument("--timeout", type=int, default=2400, help="Max generation timeout in seconds")
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(tempfile.gettempdir(), "moecher_fluid_e2e_artifacts")
    os.makedirs(out_dir, exist_ok=True)

    harness = HeadlessBrowserHarness(width=1440, height=920)
    try:
        if args.verify_only:
            html_path = args.verify_only
        else:
            health = check_server_ready(args.server_url)
            print(f"[E2E] Server healthy: {json.dumps(health)}", flush=True)
            html_path = run_e2e_webui_generation(
                harness=harness,
                server_url=args.server_url,
                workspace_dir=args.workspace,
                log_path=args.log_file,
                out_dir=out_dir,
                timeout_sec=args.timeout,
            )

        print(f"[E2E] Running WebGL 2 + DOM + FART verification on {html_path} ...", flush=True)
        report = verify_fluid_simulation_html(harness, html_path, out_dir)
        report_path = os.path.join(out_dir, "fluid_verification_report.json")
        with open(report_path, "w", encoding="utf-8") as rf:
            json.dump(report, rf, indent=2)

        print("\n================ FLUID SIMULATION E2E REPORT ================", flush=True)
        print(f"HTML File        : {html_path} ({os.path.getsize(html_path)} bytes)", flush=True)
        print(f"Shaders / Progs  : {report['shadersCompiled']} shaders, {report['programsLinked']} programs", flush=True)
        print(f"rAF Frames (0.95s): {report['rafCount']}", flush=True)
        print(f"Pixel Stats      : {json.dumps(report['pixelStats'])}", flush=True)
        print(f"Sliders / Btns   : {report['rangeCount']} sliders, {len(report['buttons'])} buttons", flush=True)
        print(f"FART Button Test : {json.dumps(report['fartTest'])}", flush=True)
        print(f"Screenshots      : {json.dumps(report['screenshots'])}", flush=True)
        print(f"Full JSON Report : {report_path}", flush=True)
        if report["passed"]:
            print("RESULT           : PASS (All WebGL 2, visual, and HUD checks succeeded!)", flush=True)
            return 0
        else:
            print("RESULT           : FAIL", flush=True)
            for fail in report["failures"]:
                print(f"  - {fail}", flush=True)
            return 1
    finally:
        harness.close()


if __name__ == "__main__":
    sys.exit(main())

