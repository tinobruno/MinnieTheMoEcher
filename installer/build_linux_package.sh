#!/usr/bin/env bash
# ==============================================================================
#  MinnieTheMoEcher — Native Linux Launcher, .deb & Portable .tar.gz Builder
# ==============================================================================
#  Produces (in dist/):
#    - dist/MinnieTheMoEcher-<version>-linux-amd64.deb      (Ubuntu 24.x / Debian)
#    - dist/MinnieTheMoEcher-<version>-linux-x86_64.tar.gz  (Portable any distro)
#
#  Usage:
#    bash installer/build_linux_package.sh [--backend cpu|cuda|amd]
#                                          [--portable]
#                                          [--auto-deps]
#                                          [--version v2.10]
#                                          [--engine-bin build/moecher]
#                                          [--skip-engine-build]
#                                          [--out-dir dist]
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "[ERROR] installer/build_linux_package.sh must be run on Linux (e.g. Ubuntu 24.04 / 24.10)." >&2
    exit 1
fi

RAW_VER="$(sed -n 's/.*VERSION *= *"\([^"]*\)".*/\1/p' src/version.hpp | head -n 1)"
[[ -z "${RAW_VER}" ]] && RAW_VER="2.10"
VERSION_LABEL="v${RAW_VER#v}"
NUMERIC_VER="${VERSION_LABEL#v}"

BACKEND="cpu"
PORTABLE=0
AUTO_DEPS=0
ENGINE_BIN=""
SKIP_ENGINE_BUILD=0
OUT_DIR="${REPO_ROOT}/dist"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend)
            BACKEND="$2"
            shift 2
            ;;
        --portable)
            PORTABLE=1
            shift
            ;;
        --auto-deps)
            AUTO_DEPS=1
            shift
            ;;
        --version)
            VERSION_LABEL="$2"
            NUMERIC_VER="${VERSION_LABEL#v}"
            shift 2
            ;;
        --engine-bin)
            ENGINE_BIN="$2"
            shift 2
            ;;
        --skip-engine-build)
            SKIP_ENGINE_BUILD=1
            shift
            ;;
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,18p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

# 0. Verify GTK3 + WebKit2GTK (Ubuntu 24.x uses webkit2gtk-4.1; Ubuntu 22.04 uses webkit2gtk-4.0)
if [[ "${AUTO_DEPS}" -eq 1 ]] && command -v apt-get >/dev/null 2>&1; then
    echo "==> Installing Ubuntu/Debian build dependencies via apt..."
    sudo apt-get update
    sudo apt-get install -y git cmake build-essential pkg-config python3 \
        libgtk-3-dev libwebkit2gtk-4.1-dev || \
    sudo apt-get install -y git cmake build-essential pkg-config python3 \
        libgtk-3-dev libwebkit2gtk-4.0-dev
fi

for tool in pkg-config g++ python3; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "[ERROR] Missing required build tool '${tool}'." >&2
        echo "        On Ubuntu 24.04 / 24.10, run:" >&2
        echo "          sudo apt update && sudo apt install -y git cmake build-essential pkg-config python3 libgtk-3-dev libwebkit2gtk-4.1-dev" >&2
        exit 1
    fi
done

if ! pkg-config --exists gtk+-3.0; then
    echo "[ERROR] GTK 3 development headers (gtk+-3.0) not found." >&2
    echo "        On Ubuntu 24.04 / 24.10, run:" >&2
    echo "          sudo apt update && sudo apt install -y libgtk-3-dev libwebkit2gtk-4.1-dev" >&2
    exit 1
fi

WEBKIT_PKG=""
if pkg-config --exists webkit2gtk-4.1; then
    WEBKIT_PKG="webkit2gtk-4.1"
elif pkg-config --exists webkit2gtk-4.0; then
    WEBKIT_PKG="webkit2gtk-4.0"
else
    echo "[ERROR] WebKit2GTK development headers not found (checked webkit2gtk-4.1 and webkit2gtk-4.0)." >&2
    echo "        On Ubuntu 24.04 / 24.10, run:" >&2
    echo "          sudo apt update && sudo apt install -y libgtk-3-dev libwebkit2gtk-4.1-dev" >&2
    exit 1
fi

echo "==> Using native Linux GUI stack: gtk+-3.0 + ${WEBKIT_PKG} (backend=${BACKEND})"

BUILD_DIR="${REPO_ROOT}/build_linux_${BACKEND}"

# 1 & 2. Build (or locate) the `moecher` engine binary
if [[ "${SKIP_ENGINE_BUILD}" -eq 0 ]]; then
    if ! command -v cmake >/dev/null 2>&1; then
        echo "[ERROR] cmake not found. Install via: sudo apt install -y cmake" >&2
        exit 1
    fi

    if [[ -f "${REPO_ROOT}/scripts/embed_web.py" && -d "${REPO_ROOT}/web" ]]; then
        echo "==> [1/5] Embedding Web UI assets..."
        python3 "${REPO_ROOT}/scripts/embed_web.py"
    fi

    CMAKE_ARGS=(
        -B "${BUILD_DIR}"
        -DCMAKE_BUILD_TYPE=Release
        # Compile with ENABLE_UNSAFE_HOST_EXEC=ON so opt-in Agentic Shell & stdio MCP tools work when explicitly enabled;
        # runtime still defaults strictly to Safe Mode (host execution & tools OFF) unless the user accepts the risk modal.
        -DENABLE_UNSAFE_HOST_EXEC=ON
    )
    if [[ "${BACKEND}" == "cpu" ]]; then
        CMAKE_ARGS+=(-DUSE_CPU=ON)
    elif [[ "${BACKEND}" == "amd" ]]; then
        CMAKE_ARGS+=(-DUSE_AMD=ON)
    elif [[ "${BACKEND}" != "cuda" ]]; then
        echo "[ERROR] Invalid --backend '${BACKEND}' (expected: cpu, cuda, or amd)." >&2
        exit 1
    fi
    if [[ "${PORTABLE}" -eq 1 ]]; then
        CMAKE_ARGS+=(-DPORTABLE_RELEASE=ON)
    fi

    echo "==> [2/5] Building Release '${BACKEND}' engine binary (${BUILD_DIR}/moecher)..."
    cmake "${CMAKE_ARGS[@]}"
    NPROCS="$(nproc 2>/dev/null || echo 8)"
    cmake --build "${BUILD_DIR}" --config Release --target moecher -j "${NPROCS}"
    ENGINE_BIN="${BUILD_DIR}/moecher"
else
    [[ -z "${ENGINE_BIN}" ]] && ENGINE_BIN="${REPO_ROOT}/build/moecher"
    echo "==> [1-2/5] Skipping engine rebuild (using ${ENGINE_BIN})..."
fi

if [[ ! -x "${ENGINE_BIN}" ]]; then
    echo "[ERROR] Engine binary not found or not executable: ${ENGINE_BIN}" >&2
    exit 1
fi

# Locate nlohmann/json.hpp (from CMake FetchContent cache or system include)
JSON_INC=""
for cand in \
    "${BUILD_DIR}/_deps/nlohmann_json-src/single_include" \
    "${BUILD_DIR}/_deps/nlohmann_json-src/include" \
    "${REPO_ROOT}/build/_deps/nlohmann_json-src/single_include" \
    "${REPO_ROOT}/build/_deps/nlohmann_json-src/include" \
    "/usr/include"; do
    if [[ -f "${cand}/nlohmann/json.hpp" ]]; then
        JSON_INC="${cand}"
        break
    fi
done

WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/moecher_linux_pkg.XXXXXX")"
trap 'rm -rf "${WORK_TMP}"' EXIT

if [[ -z "${JSON_INC}" ]]; then
    echo "==> Downloading single-header nlohmann/json.hpp..."
    mkdir -p "${WORK_TMP}/inc/nlohmann"
    curl -fsSL "https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp" \
        -o "${WORK_TMP}/inc/nlohmann/json.hpp"
    JSON_INC="${WORK_TMP}/inc"
fi

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

APP_NAME="MinnieTheMoEcher"
ARCH_UNAME="$(uname -m)"
DEB_ARCH="amd64"
[[ "${ARCH_UNAME}" == "aarch64" ]] && DEB_ARCH="arm64"
SUFFIX=""
[[ "${BACKEND}" != "cpu" ]] && SUFFIX="-${BACKEND}"

# 3. Compile native GTK3 + WebKit2GTK launcher binary
echo "==> [3/5] Compiling native GTK3 + WebKit2GTK launcher (${APP_NAME})..."
LAUNCHER_BIN="${WORK_TMP}/${APP_NAME}"
# shellcheck disable=SC2046
g++ -std=c++17 -O2 -Wall -Wextra -Wno-deprecated-declarations \
    -I"${JSON_INC}" \
    $(pkg-config --cflags gtk+-3.0 "${WEBKIT_PKG}") \
    "${REPO_ROOT}/installer/linux/MoecherLinuxApp.cpp" \
    $(pkg-config --libs gtk+-3.0 "${WEBKIT_PKG}") \
    -ldl -lpthread \
    -o "${LAUNCHER_BIN}"

strip "${LAUNCHER_BIN}" 2>/dev/null || true

# 4. Assemble Portable Bundle & .tar.gz
TAR_FOLDER_NAME="${APP_NAME}-${VERSION_LABEL}${SUFFIX}-linux-${ARCH_UNAME}"
TAR_STAGE="${WORK_TMP}/tar/${TAR_FOLDER_NAME}"
mkdir -p "${TAR_STAGE}/scripts"

cp -f "${LAUNCHER_BIN}" "${TAR_STAGE}/${APP_NAME}"
cp -f "${ENGINE_BIN}"   "${TAR_STAGE}/moecher"
strip "${TAR_STAGE}/moecher" 2>/dev/null || true
chmod 755 "${TAR_STAGE}/${APP_NAME}" "${TAR_STAGE}/moecher"

cp -f "${REPO_ROOT}/scripts/download_model.py" "${TAR_STAGE}/scripts/download_model.py"
chmod 755 "${TAR_STAGE}/scripts/download_model.py"

if [[ -f "${REPO_ROOT}/graphics/moecher_logo.png" ]]; then
    cp -f "${REPO_ROOT}/graphics/moecher_logo.png" "${TAR_STAGE}/moecher_logo.png"
fi

cat > "${TAR_STAGE}/install-desktop-entry.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${HOME}/.local/share/applications" \
         "${HOME}/.local/share/icons/hicolor/512x512/apps" \
         "${HOME}/.local/bin"

if [[ -f "${APP_DIR}/moecher_logo.png" ]]; then
    cp -f "${APP_DIR}/moecher_logo.png" "${HOME}/.local/share/icons/hicolor/512x512/apps/minnie-the-moecher.png"
fi
ln -sf "${APP_DIR}/MinnieTheMoEcher" "${HOME}/.local/bin/minnie"
ln -sf "${APP_DIR}/MinnieTheMoEcher" "${HOME}/.local/bin/minniemoe"
ln -sf "${APP_DIR}/MinnieTheMoEcher" "${HOME}/.local/bin/minnie-the-moecher"
ln -sf "${APP_DIR}/moecher"          "${HOME}/.local/bin/moecher"

cat > "${HOME}/.local/share/applications/minnie-the-moecher.desktop" <<DESK
[Desktop Entry]
Version=1.0
Type=Application
Name=MinnieTheMoEcher
GenericName=Local AI Runtime & Agentic Workbench
Comment=Native Linux Local LLM Server, Model Hub & Agentic Workbench
Exec="${APP_DIR}/MinnieTheMoEcher"
Icon=${HOME}/.local/share/icons/hicolor/512x512/apps/minnie-the-moecher.png
Terminal=false
Categories=Development;Science;ArtificialIntelligence;Utility;
StartupNotify=true
StartupWMClass=minnie-the-moecher
DESK
chmod 644 "${HOME}/.local/share/applications/minnie-the-moecher.desktop"
update-desktop-database "${HOME}/.local/share/applications" 2>/dev/null || true
echo "Installed MinnieTheMoEcher desktop launcher and ~/.local/bin/{minnie,minniemoe,minnie-the-moecher,moecher}!"
EOF
chmod 755 "${TAR_STAGE}/install-desktop-entry.sh"

cat > "${TAR_STAGE}/README - First Launch.txt" <<EOF
MinnieTheMoEcher ${VERSION_LABEL} — Native Linux (${BACKEND^^} Backend)
==============================================================================

1. RUN DIRECTLY
   ./MinnieTheMoEcher

   Or install into your desktop app menu + ~/.local/bin (no sudo required):
   ./install-desktop-entry.sh

2. MODELS & STORAGE
   - Launch MinnieTheMoEcher to open the built-in Model Hub:
       * One-click download pre-quantized models from Hugging Face into:
           ~/.local/share/MinnieTheMoEcher/models/
       * Or click "+ Add Existing Model Folder..." to point directly at weights already on disk.
   - Safe Chat Mode is active by default. You can opt into Agentic Mode, Tools,
     Workspace File Write, or Host Execution (with risk warnings) right in the Hub.
EOF

TAR_PATH="${OUT_DIR}/${TAR_FOLDER_NAME}.tar.gz"
echo "==> [4/5] Creating portable archive (${TAR_PATH})..."
tar -C "${WORK_TMP}/tar" -czf "${TAR_PATH}" "${TAR_FOLDER_NAME}"

# 5. Build Ubuntu 24.x / Debian .deb package if dpkg-deb is present
DEB_PATH=""
ALIAS_DEBS=()
if command -v dpkg-deb >/dev/null 2>&1; then
    PKG_NAME="minnie-the-moecher${SUFFIX}"
    DEB_NAME="${APP_NAME}-${VERSION_LABEL}${SUFFIX}-linux-${DEB_ARCH}.deb"
    DEB_PATH="${OUT_DIR}/${DEB_NAME}"
    DEB_ROOT="${WORK_TMP}/deb_root"

    mkdir -p "${DEB_ROOT}/DEBIAN" \
             "${DEB_ROOT}/opt/MinnieTheMoEcher/scripts" \
             "${DEB_ROOT}/usr/bin" \
             "${DEB_ROOT}/usr/share/applications" \
             "${DEB_ROOT}/usr/share/icons/hicolor/512x512/apps"

    cp -f "${TAR_STAGE}/${APP_NAME}" "${DEB_ROOT}/opt/MinnieTheMoEcher/${APP_NAME}"
    cp -f "${TAR_STAGE}/moecher"     "${DEB_ROOT}/opt/MinnieTheMoEcher/moecher"
    cp -f "${TAR_STAGE}/scripts/download_model.py" "${DEB_ROOT}/opt/MinnieTheMoEcher/scripts/download_model.py"
    if [[ -f "${TAR_STAGE}/moecher_logo.png" ]]; then
        cp -f "${TAR_STAGE}/moecher_logo.png" "${DEB_ROOT}/opt/MinnieTheMoEcher/moecher_logo.png"
        cp -f "${TAR_STAGE}/moecher_logo.png" "${DEB_ROOT}/usr/share/icons/hicolor/512x512/apps/minnie-the-moecher.png"
    fi

    ln -sf /opt/MinnieTheMoEcher/MinnieTheMoEcher "${DEB_ROOT}/usr/bin/minnie"
    ln -sf /opt/MinnieTheMoEcher/MinnieTheMoEcher "${DEB_ROOT}/usr/bin/minniemoe"
    ln -sf /opt/MinnieTheMoEcher/MinnieTheMoEcher "${DEB_ROOT}/usr/bin/minnie-the-moecher"
    ln -sf /opt/MinnieTheMoEcher/moecher          "${DEB_ROOT}/usr/bin/moecher"

    sed -e "s|@EXEC_PATH@|/opt/MinnieTheMoEcher/MinnieTheMoEcher|g" \
        -e "s|@ICON_PATH@|minnie-the-moecher|g" \
        "${REPO_ROOT}/installer/linux/minnie-the-moecher.desktop.in" \
        > "${DEB_ROOT}/usr/share/applications/minnie-the-moecher.desktop"
    chmod 644 "${DEB_ROOT}/usr/share/applications/minnie-the-moecher.desktop"

        INSTALLED_KB="$(du -sk "${DEB_ROOT}/opt" "${DEB_ROOT}/usr" | awk '{s+=$1} END {print s}')"
    WEBKIT_DEP="libwebkit2gtk-4.1-0"
    if [[ "${WEBKIT_PKG}" == "webkit2gtk-4.0" ]]; then
        WEBKIT_DEP="libwebkit2gtk-4.0-37"
    fi

    {
        echo "Package: ${PKG_NAME}"
        echo "Version: ${NUMERIC_VER}"
        echo "Section: devel"
        echo "Priority: optional"
        echo "Architecture: ${DEB_ARCH}"
        echo "Installed-Size: ${INSTALLED_KB}"
        echo "Provides: minnie, minniemoe"
        if [[ "${BACKEND}" != "cpu" ]]; then
            echo "Conflicts: minnie-the-moecher"
            echo "Replaces: minnie-the-moecher"
        fi
        echo "Depends: libc6, libstdc++6, python3, libgtk-3-0t64 | libgtk-3-0, ${WEBKIT_DEP}"
        if [[ "${BACKEND}" == "cpu" ]]; then
            echo "Recommends: libayatana-appindicator3-1, ocl-icd-libopencl1, intel-opencl-icd"
        else
            echo "Recommends: libayatana-appindicator3-1"
        fi
        echo "Maintainer: MinnieTheMoEcher Team <support@moecher.local>"
        echo "Description: MinnieTheMoEcher Local AI Runtime, Model Hub & Agentic Workbench"
        echo " High-performance local MoE LLM inference server (${BACKEND^^} backend) with"
        echo " native GTK3 + WebKit2GTK desktop launcher, 1-click Hugging Face Model Hub,"
        echo " and opt-in sandboxed Agentic & Tooling permissions."
    } > "${DEB_ROOT}/DEBIAN/control"
    chmod 755 "${DEB_ROOT}/DEBIAN"
    chmod 644 "${DEB_ROOT}/DEBIAN/control"

    echo "==> [5/5] Building Debian/Ubuntu package (${DEB_PATH})..."
    dpkg-deb --build --root-owner-group "${DEB_ROOT}" "${DEB_PATH}" >/dev/null

    # Also build 'minnie' & 'minniemoe' convenience metapackages so all three:
    #   sudo apt-get install minnie
    #   sudo apt-get install minniemoe
    #   sudo apt-get install minnie-the-moecher
    # work identically in APT (including apt search & apt-get upgrade)!
    if [[ "${BACKEND}" == "cpu" ]]; then
        for alias_pkg in minnie minniemoe; do
            alias_deb="${OUT_DIR}/${alias_pkg}-${VERSION_LABEL}-linux-${DEB_ARCH}.deb"
            alias_root="${WORK_TMP}/deb_alias_${alias_pkg}"
            mkdir -p "${alias_root}/DEBIAN" "${alias_root}/usr/share/doc/${alias_pkg}"
            echo "${alias_pkg} (${NUMERIC_VER}) metapackage for minnie-the-moecher" > "${alias_root}/usr/share/doc/${alias_pkg}/README"
            cat > "${alias_root}/DEBIAN/control" <<EOF
Package: ${alias_pkg}
Version: ${NUMERIC_VER}
Section: metapackages
Priority: optional
Architecture: ${DEB_ARCH}
Installed-Size: 8
Depends: minnie-the-moecher (= ${NUMERIC_VER})
Maintainer: MinnieTheMoEcher Team <support@moecher.local>
Description: Minnie Local AI Runtime & Agentic Workbench (${alias_pkg} convenience package)
 Convenience metapackage that installs minnie-the-moecher so you can install
 and update Minnie via 'sudo apt-get install ${alias_pkg}'.
EOF
            chmod 755 "${alias_root}/DEBIAN"
            chmod 644 "${alias_root}/DEBIAN/control"
            dpkg-deb --build --root-owner-group "${alias_root}" "${alias_deb}" >/dev/null
            ALIAS_DEBS+=("${alias_deb}")
        done
    fi
else
    echo "==> [5/5] dpkg-deb not found; skipped .deb creation (portable .tar.gz is ready)."
fi

echo ""
echo "=============================================================================="
echo "  Linux Launcher & Packages Ready!"
echo "    Tarball: ${TAR_PATH} ($(du -h "${TAR_PATH}" | awk '{print $1}'))"
if [[ -n "${DEB_PATH}" && -f "${DEB_PATH}" ]]; then
    echo "    Main .deb:  ${DEB_PATH} ($(du -h "${DEB_PATH}" | awk '{print $1}'))"
    for alias_deb in "${ALIAS_DEBS[@]}"; do
        if [[ -f "${alias_deb}" ]]; then
            echo "    Alias .deb: ${alias_deb} ($(du -h "${alias_deb}" | awk '{print $1}'))"
        fi
    done
    echo ""
    echo "  Install / update locally on Ubuntu 24.04 / 24.10:"
    echo "    sudo apt install -y --reinstall \"${DEB_PATH}\""
    echo "  Then launch 'MinnieTheMoEcher' from Ubuntu Apps or run: minnie (or minniemoe)"
fi
echo "=============================================================================="

