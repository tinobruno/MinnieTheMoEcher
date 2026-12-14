#!/usr/bin/env bash
# ==============================================================================
#  publish_apt_repo.sh — Build a Debian/Ubuntu APT Repository Tree (GitHub Pages)
# ==============================================================================
#  Generates a standards-compliant APT repository supporting ALL THREE:
#    - sudo apt-get install minnie
#    - sudo apt-get install minniemoe
#    - sudo apt-get install minnie-the-moecher
#
#  Usage:
#    bash installer/publish_apt_repo.sh --deb-dir artifacts \
#                                       --out-dir gh_pages_out/apt \
#                                       --repo-url "https://tinobruno.github.io/MinnieTheMoEcher/apt"
#
#  Optional environment variables for GPG signing:
#    APT_GPG_PRIVATE_KEY   ASCII-armored GPG private key
#    APT_GPG_PASSPHRASE    Optional passphrase for APT_GPG_PRIVATE_KEY
# ==============================================================================
set -euo pipefail

DEB_DIR=""
OUT_DIR=""
REPO_URL="https://tinobruno.github.io/MinnieTheMoEcher/apt"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --deb-dir)
            DEB_DIR="$2"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --repo-url)
            REPO_URL="${2%/}"
            shift 2
            ;;
        -h|--help)
            sed -n '2,17p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [[ -z "${DEB_DIR}" || -z "${OUT_DIR}" ]]; then
    echo "[ERROR] Both --deb-dir and --out-dir are required." >&2
    exit 1
fi

for tool in dpkg-scanpackages apt-ftparchive gzip; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "[ERROR] Missing '${tool}'. Install via: sudo apt-get install -y dpkg-dev apt-utils" >&2
        exit 1
    fi
done

mkdir -p "${OUT_DIR}/pool/main/m/minnie" \
         "${OUT_DIR}/dists/stable/main/binary-amd64"

shopt -s nullglob
DEBS=("${DEB_DIR}"/*.deb)
if [[ "${#DEBS[@]}" -eq 0 ]]; then
    echo "[ERROR] No .deb files found in ${DEB_DIR}" >&2
    exit 1
fi

for deb in "${DEBS[@]}"; do
    pkg="$(dpkg-deb -f "${deb}" Package)"
    ver="$(dpkg-deb -f "${deb}" Version)"
    arch="$(dpkg-deb -f "${deb}" Architecture)"
    dest="${OUT_DIR}/pool/main/m/minnie/${pkg}_${ver}_${arch}.deb"
    cp -f "${deb}" "${dest}"
    echo "==> Indexed ${pkg} (${ver}, ${arch}) -> pool/main/m/minnie/$(basename "${dest}")"
done

# Generate Packages & Packages.gz with relative pool/main/... paths
(
    cd "${OUT_DIR}"
    dpkg-scanpackages --multiversion pool/main > dists/stable/main/binary-amd64/Packages
    gzip -9c dists/stable/main/binary-amd64/Packages > dists/stable/main/binary-amd64/Packages.gz
)

# Generate Release metadata inside dists/stable
(
    cd "${OUT_DIR}/dists/stable"
    rm -f Release InRelease Release.gpg
    apt-ftparchive \
        -o APT::FTPArchive::Release::Origin="MinnieTheMoEcher" \
        -o APT::FTPArchive::Release::Label="MinnieTheMoEcher" \
        -o APT::FTPArchive::Release::Suite="stable" \
        -o APT::FTPArchive::Release::Codename="stable" \
        -o APT::FTPArchive::Release::Architectures="amd64" \
        -o APT::FTPArchive::Release::Components="main" \
        -o APT::FTPArchive::Release::Description="MinnieTheMoEcher Local AI Runtime APT Repository" \
        release . > Release
)

SIGNED=0
if [[ -n "${APT_GPG_PRIVATE_KEY:-}" ]]; then
    GPG_TMP="$(mktemp -d "${TMPDIR:-/tmp}/moecher_gpg.XXXXXX")"
    trap 'rm -rf "${GPG_TMP}"' EXIT
    chmod 700 "${GPG_TMP}"
    export GNUPGHOME="${GPG_TMP}"

    printf '%s\n' "${APT_GPG_PRIVATE_KEY}" | gpg --batch --import >/dev/null 2>&1
    KEY_ID="$(gpg --batch --list-secret-keys --with-colons | awk -F: '/^sec:/ {print $5; exit}')"

    if [[ -n "${KEY_ID}" ]]; then
        gpg --batch --yes --export "${KEY_ID}" > "${OUT_DIR}/minnie.gpg"
        gpg --batch --yes --armor --export "${KEY_ID}" > "${OUT_DIR}/minnie.asc"

        GPG_SIGN_ARGS=(--batch --yes --pinentry-mode loopback --default-key "${KEY_ID}" --digest-algo SHA256)
        if [[ -n "${APT_GPG_PASSPHRASE:-}" ]]; then
            GPG_SIGN_ARGS+=(--passphrase "${APT_GPG_PASSPHRASE}")
        fi

        gpg "${GPG_SIGN_ARGS[@]}" -abs -o "${OUT_DIR}/dists/stable/Release.gpg" "${OUT_DIR}/dists/stable/Release"
        gpg "${GPG_SIGN_ARGS[@]}" --clearsign -o "${OUT_DIR}/dists/stable/InRelease" "${OUT_DIR}/dists/stable/Release"
        SIGNED=1
        echo "==> GPG-signed APT Release (key ${KEY_ID}) -> InRelease, Release.gpg, minnie.gpg"
    else
        echo "[WARN] APT_GPG_PRIVATE_KEY could not be parsed; publishing unsigned APT metadata." >&2
    fi
fi

# Generate 1-line setup script: curl -fsSL <REPO_URL>/install.sh | sudo bash
if [[ "${SIGNED}" -eq 1 ]]; then
    cat > "${OUT_DIR}/install.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
echo "==> Adding MinnieTheMoEcher GPG keyring & APT repository..."
sudo mkdir -p /usr/share/keyrings
curl -fsSL "${REPO_URL}/minnie.gpg" | sudo tee /usr/share/keyrings/minnie-archive-keyring.gpg >/dev/null
sudo chmod 644 /usr/share/keyrings/minnie-archive-keyring.gpg
echo "deb [arch=amd64 signed-by=/usr/share/keyrings/minnie-archive-keyring.gpg] ${REPO_URL} stable main" | sudo tee /etc/apt/sources.list.d/minnie.list >/dev/null
sudo apt-get update
echo "==> Done! Install Minnie anytime with:"
echo "      sudo apt-get install -y minnie"
echo "    (or: sudo apt-get install -y minniemoe | minnie-the-moecher)"
EOF
else
    cat > "${OUT_DIR}/install.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
echo "==> Adding MinnieTheMoEcher APT repository..."
echo "deb [arch=amd64 trusted=yes] ${REPO_URL} stable main" | sudo tee /etc/apt/sources.list.d/minnie.list >/dev/null
sudo apt-get update
echo "==> Done! Install Minnie anytime with:"
echo "      sudo apt-get install -y minnie"
echo "    (or: sudo apt-get install -y minniemoe | minnie-the-moecher)"
EOF
fi
chmod 755 "${OUT_DIR}/install.sh"
echo "==> APT repository ready at ${OUT_DIR}"

