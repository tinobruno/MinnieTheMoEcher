#!/usr/bin/env bash
# ==============================================================================
#  MinnieTheMoEcher — Native Apple Silicon Minnie.app Bundle & .dmg Builder
# ==============================================================================
#  Produces:
#    - dist/Minnie.app                    (Minnie UI + bundled moecher Runtime)
#    - dist/Minnie-<version>-macos-arm64.dmg
#
#  Usage:
#    bash installer/build_macos_dmg.sh [--version v2.10] [--engine-bin build/moecher]
#                                      [--out-dir dist]  [--skip-engine-build]
#
#  Optional Code-Signing & Apple Notarization Environment Variables:
#    APPLE_SIGN_IDENTITY   e.g. "Developer ID Application: Your Name (TEAMID)"
#                          (defaults to "-" ad-hoc signing when unset)
#    APPLE_NOTARY_PROFILE  Keychain profile name for `xcrun notarytool submit`
#    (or APPLE_ID + APPLE_TEAM_ID + APPLE_APP_PASSWORD)
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "[ERROR] installer/build_macos_dmg.sh must be run on macOS." >&2
    exit 1
fi

RAW_VER="$(sed -n 's/.*VERSION *= *"\([^"]*\)".*/\1/p' src/version.hpp | head -n 1)"
[[ -z "${RAW_VER}" ]] && RAW_VER="2.10"
VERSION_LABEL="v${RAW_VER#v}"
ENGINE_BIN=""
OUT_DIR="${REPO_ROOT}/dist"
SKIP_ENGINE_BUILD=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version)
            VERSION_LABEL="$2"
            shift 2
            ;;
        --engine-bin)
            ENGINE_BIN="$2"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --skip-engine-build)
            SKIP_ENGINE_BUILD=1
            shift
            ;;
        -h|--help)
            sed -n '2,20p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

NUMERIC_VER="${VERSION_LABEL#v}"

find_cmake() {
    if command -v cmake >/dev/null 2>&1; then
        command -v cmake
        return 0
    fi
    for cand in /opt/homebrew/bin/cmake /usr/local/bin/cmake /Applications/CMake.app/Contents/bin/cmake; do
        if [[ -x "${cand}" ]]; then
            echo "${cand}"
            return 0
        fi
    done
    local py_cmake
    py_cmake="$(python3 -c 'import cmake, os; print(os.path.join(cmake.CMAKE_BIN_DIR, "cmake"))' 2>/dev/null || true)"
    if [[ -n "${py_cmake}" && -x "${py_cmake}" ]]; then
        echo "${py_cmake}"
        return 0
    fi
    return 1
}

# 1. Build (or locate) the bare-metal Metal 4 `moecher` engine binary
if [[ -z "${ENGINE_BIN}" ]]; then
    ENGINE_BIN="${REPO_ROOT}/build/moecher"
fi

if [[ "${SKIP_ENGINE_BUILD}" -eq 0 ]]; then
    CMAKE_EXE="$(find_cmake || true)"
    if [[ -z "${CMAKE_EXE}" ]]; then
        echo "[ERROR] cmake not found. Install via 'brew install cmake' or 'python3 -m pip install cmake'." >&2
        exit 1
    fi
    echo "==> [1/6] Embedding Web UI & Metal shaders..."
    python3 "${REPO_ROOT}/scripts/embed_web.py"

    echo "==> [2/6] Building Release Metal engine binary (${ENGINE_BIN})..."
    # Compile with ENABLE_UNSAFE_HOST_EXEC=ON so opt-in Agentic Shell & stdio MCP tools work when explicitly enabled;
    # runtime still defaults strictly to Safe Mode (host execution & tools OFF) unless the user accepts the risk warning.
    "${CMAKE_EXE}" -B "${REPO_ROOT}/build" -DCMAKE_BUILD_TYPE=Release -DENABLE_UNSAFE_HOST_EXEC=ON
    NPROCS="$(sysctl -n hw.ncpu 2>/dev/null || echo 8)"
    "${CMAKE_EXE}" --build "${REPO_ROOT}/build" --config Release --target moecher -j "${NPROCS}"
    ENGINE_BIN="${REPO_ROOT}/build/moecher"
else
    echo "==> [1-2/6] Skipping engine rebuild (using ${ENGINE_BIN})..."
fi

if [[ ! -x "${ENGINE_BIN}" ]]; then
    echo "[ERROR] Engine binary not found or not executable: ${ENGINE_BIN}" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

APP_NAME="Minnie"
APP_BUNDLE="${OUT_DIR}/${APP_NAME}.app"
DMG_NAME="${APP_NAME}-${VERSION_LABEL}-macos-arm64.dmg"
DMG_PATH="${OUT_DIR}/${DMG_NAME}"

WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/moecher_dmg.XXXXXX")"
trap 'rm -rf "${WORK_TMP}"' EXIT

rm -rf "${APP_BUNDLE}" "${DMG_PATH}"
mkdir -p "${APP_BUNDLE}/Contents/MacOS" \
         "${APP_BUNDLE}/Contents/Resources/scripts"

# 2. Compile native Cocoa + WKWebView + Menu-Bar macOS GUI wrapper
echo "==> [3/6] Compiling native Cocoa + WKWebView launcher (${APP_NAME})..."
clang++ -std=c++17 -O2 -Wall -Wextra \
    -arch arm64 \
    -mmacosx-version-min=15.0 \
    -fobjc-arc \
    "${REPO_ROOT}/installer/macos/MoecherMacApp.mm" \
    -framework Cocoa \
    -framework WebKit \
    -o "${APP_BUNDLE}/Contents/MacOS/${APP_NAME}"

# 3. Copy Metal engine binary, Hugging Face downloader, and Info.plist
cp -f "${ENGINE_BIN}" "${APP_BUNDLE}/Contents/MacOS/moecher"
chmod +x "${APP_BUNDLE}/Contents/MacOS/moecher" "${APP_BUNDLE}/Contents/MacOS/${APP_NAME}"
strip -x "${APP_BUNDLE}/Contents/MacOS/moecher" "${APP_BUNDLE}/Contents/MacOS/${APP_NAME}" 2>/dev/null || true

cp -f "${REPO_ROOT}/scripts/download_model.py" "${APP_BUNDLE}/Contents/Resources/scripts/download_model.py"
chmod +x "${APP_BUNDLE}/Contents/Resources/scripts/download_model.py"

sed "s/@MOECHER_VERSION@/${NUMERIC_VER}/g" \
    "${REPO_ROOT}/installer/macos/Info.plist.in" > "${APP_BUNDLE}/Contents/Info.plist"

# 4. Generate Retina multi-resolution Minnie.icns from graphics/minnie_logo.png
LOGO_SRC="${REPO_ROOT}/graphics/minnie_logo.png"
if [[ ! -f "${LOGO_SRC}" ]]; then
    LOGO_SRC="${REPO_ROOT}/graphics/moecher_logo.png"
fi
if [[ -f "${LOGO_SRC}" ]]; then
    echo "==> [4/6] Generating Retina app icon (${APP_NAME}.icns)..."
    ICONSET_DIR="${WORK_TMP}/${APP_NAME}.iconset"
    mkdir -p "${ICONSET_DIR}"
    sips -z 16 16     "${LOGO_SRC}" --out "${ICONSET_DIR}/icon_16x16.png"      >/dev/null
    sips -z 32 32     "${LOGO_SRC}" --out "${ICONSET_DIR}/icon_16x16@2x.png"   >/dev/null
    sips -z 32 32     "${LOGO_SRC}" --out "${ICONSET_DIR}/icon_32x32.png"      >/dev/null
    sips -z 64 64     "${LOGO_SRC}" --out "${ICONSET_DIR}/icon_32x32@2x.png"   >/dev/null
    sips -z 128 128   "${LOGO_SRC}" --out "${ICONSET_DIR}/icon_128x128.png"    >/dev/null
    sips -z 256 256   "${LOGO_SRC}" --out "${ICONSET_DIR}/icon_128x128@2x.png" >/dev/null
    sips -z 256 256   "${LOGO_SRC}" --out "${ICONSET_DIR}/icon_256x256.png"    >/dev/null
    sips -z 512 512   "${LOGO_SRC}" --out "${ICONSET_DIR}/icon_256x256@2x.png" >/dev/null
    sips -z 512 512   "${LOGO_SRC}" --out "${ICONSET_DIR}/icon_512x512.png"    >/dev/null
    sips -z 1024 1024 "${LOGO_SRC}" --out "${ICONSET_DIR}/icon_512x512@2x.png" >/dev/null
    iconutil -c icns "${ICONSET_DIR}" -o "${APP_BUNDLE}/Contents/Resources/${APP_NAME}.icns"
fi

# 5. Sign inner binaries & outer .app bundle
SIGN_ID="${APPLE_SIGN_IDENTITY:--}"
echo "==> [5/6] Signing ${APP_NAME}.app (identity: '${SIGN_ID}')..."
if [[ "${SIGN_ID}" == "-" ]]; then
    codesign --force --sign - "${APP_BUNDLE}/Contents/MacOS/moecher"
    codesign --force --sign - "${APP_BUNDLE}/Contents/MacOS/${APP_NAME}"
    codesign --force --sign - "${APP_BUNDLE}"
else
    codesign --force --options runtime --timestamp --sign "${SIGN_ID}" "${APP_BUNDLE}/Contents/MacOS/moecher"
    codesign --force --options runtime --timestamp --sign "${SIGN_ID}" "${APP_BUNDLE}/Contents/MacOS/${APP_NAME}"
    codesign --force --options runtime --timestamp --sign "${SIGN_ID}" "${APP_BUNDLE}"
fi
codesign --verify --deep --strict "${APP_BUNDLE}"

# 6. Build compressed drag-and-drop UDZO .dmg
echo "==> [6/6] Packaging drag-and-drop disk image (${DMG_PATH})..."
DMG_STAGE="${WORK_TMP}/dmg_root"
mkdir -p "${DMG_STAGE}"
cp -R "${APP_BUNDLE}" "${DMG_STAGE}/${APP_NAME}.app"
ln -s /Applications "${DMG_STAGE}/Applications"

cat > "${DMG_STAGE}/README - First Launch.txt" <<EOF
MinnieTheMoEcher ${VERSION_LABEL} — Minnie UI + Moecher Runtime (Apple Silicon Metal 4)
==============================================================================
  * Minnie  (Minnie.app) : Native macOS User Interface & Interactive Workbench
  * Moecher (moecher)    : Bare-Metal Local AI Server, Inference & Agentic Runtime

1. INSTALL
   Drag "Minnie.app" onto the "Applications" folder shortcut.

2. FIRST LAUNCH (macOS Gatekeeper Note for Unsigned Community Builds)
   If macOS displays an "unidentified developer" / Gatekeeper prompt on first open:
     - Right-click (Control-click) Minnie.app in /Applications -> click "Open", OR
     - Run once in Terminal:
         xattr -cr /Applications/Minnie.app

3. MODELS & STORAGE
   - Launch Minnie.app to open the built-in Model Hub:
       * One-click download pre-quantized models from Hugging Face into:
           ~/Library/Application Support/MinnieTheMoEcher/models/
       * Or click "+ Add Existing Model Folder..." to point directly at weights already on disk.
   - Closing the main window (Cmd+W) keeps the local Moecher OpenAI-compatible server
     (http://127.0.0.1:8001/v1) running in the top-right macOS menu bar ("Minnie").

4. OPTIONAL TERMINAL CLI
   To also use the 'moecher' runtime directly from Terminal, open the app menu:
     Minnie -> "Install 'moecher' Runtime CLI to ~/.local/bin..."
   (creates ~/.local/bin/moecher -> /Applications/Minnie.app/Contents/MacOS/moecher).
EOF

hdiutil create \
    -volname "${APP_NAME} ${VERSION_LABEL}" \
    -srcfolder "${DMG_STAGE}" \
    -ov \
    -format UDZO \
    -imagekey zlib-level=9 \
    "${DMG_PATH}" >/dev/null

if [[ "${SIGN_ID}" != "-" ]]; then
    codesign --force --timestamp --sign "${SIGN_ID}" "${DMG_PATH}"
fi

# Optional Apple Notarization + Stapling
if [[ -n "${APPLE_NOTARY_PROFILE:-}" ]]; then
    echo "==> Submitting ${DMG_NAME} to Apple Notary Service (profile: ${APPLE_NOTARY_PROFILE})..."
    xcrun notarytool submit "${DMG_PATH}" --keychain-profile "${APPLE_NOTARY_PROFILE}" --wait
    xcrun stapler staple "${DMG_PATH}"
elif [[ -n "${APPLE_ID:-}" && -n "${APPLE_TEAM_ID:-}" && -n "${APPLE_APP_PASSWORD:-}" ]]; then
    echo "==> Submitting ${DMG_NAME} to Apple Notary Service (Apple ID: ${APPLE_ID})..."
    xcrun notarytool submit "${DMG_PATH}" \
        --apple-id "${APPLE_ID}" \
        --team-id "${APPLE_TEAM_ID}" \
        --password "${APPLE_APP_PASSWORD}" \
        --wait
    xcrun stapler staple "${DMG_PATH}"
fi

echo ""
echo "=============================================================================="
echo "  macOS App Bundle & DMG Ready!"
echo "    App: ${APP_BUNDLE}"
echo "    DMG: ${DMG_PATH} ($(du -h "${DMG_PATH}" | awk '{print $1}'))"
echo "=============================================================================="

