#!/usr/bin/env bash
# =============================================================================
# Step 3 — WSL2 Ubuntu GNINA 1.3.2 GPU Binary Installer & Verifier
# =============================================================================
# Prerequisites (run once in Windows PowerShell as Administrator, then reboot):
#   wsl --install -d Ubuntu-24.04
#
# Usage inside WSL2 (or from Windows via `wsl bash scripts/setup_wsl_gnina.sh`):
#   bash scripts/setup_wsl_gnina.sh
# =============================================================================
set -euo pipefail

GNINA_VERSION="${GNINA_VERSION:-1.3.2}"
INSTALL_DIR="${HOME}/.local/bin"
GNINA_BIN="${INSTALL_DIR}/gnina"
GNINA_URL="https://github.com/gnina/gnina/releases/download/v${GNINA_VERSION}/gnina.${GNINA_VERSION}"

echo "==> [1/3] Checking system packages and GPU visibility inside WSL2..."
if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update -y
    sudo apt-get install -y --no-install-recommends \
        ca-certificates curl wget libgomp1 libopenbabel-dev openbabel
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
else
    echo "WARNING: nvidia-smi not detected in WSL2; GNINA can still run with --no_gpu."
fi

echo "==> [2/3] Installing GNINA v${GNINA_VERSION} to ${GNINA_BIN}..."
mkdir -p "${INSTALL_DIR}"
if [[ ! -x "${GNINA_BIN}" ]]; then
    curl -fL "${GNINA_URL}" -o "${GNINA_BIN}"
    chmod +x "${GNINA_BIN}"
fi

if ! grep -q '.local/bin' "${HOME}/.bashrc" 2>/dev/null; then
    echo 'export PATH="$HOME/.local/bin:$PATH"' >> "${HOME}/.bashrc"
fi
export PATH="${INSTALL_DIR}:${PATH}"

echo "==> [3/3] Verifying GNINA binary..."
"${GNINA_BIN}" --version
echo "OK: GNINA is ready at ${GNINA_BIN}"
