#!/usr/bin/env bash
# =============================================================================
#  Faz 0 — WSL2 Ubuntu 24.04 Ortam Kurulumu
# =============================================================================
#  Asama asama calistirilir. Tek seferde HEPSINI calistirma: her asamanin
#  sonunda cikti kontrol edilir, cunku bir asama sessizce yarim kurulursa
#  hatayi Faz 3'te bulmak cok pahaliya gelir.
#
#  Kullanim (WSL Ubuntu terminalinden):
#      cd /mnt/c/dev/egfr-denovo
#      bash env/setup_wsl.sh asama1      # sistem paketleri
#      bash env/setup_wsl.sh asama2      # miniconda
#      bash env/setup_wsl.sh asama3      # dd-core  (RDKit + Chemprop v2 + torch)
#      bash env/setup_wsl.sh asama4      # dd-rl    (REINVENT4)
#      bash env/setup_wsl.sh asama5      # dd-admet (ADMET-AI / chemprop v1)
#      bash env/setup_wsl.sh asama6      # GNINA binary
#      bash env/setup_wsl.sh dogrula     # her seyi kontrol et
# =============================================================================
set -euo pipefail

PROJE_DIZINI="/mnt/c/dev/egfr-denovo"
CONDA_DIZINI="${HOME}/miniconda3"
BIN_DIZINI="${HOME}/bin"
UCUNCU_PARTI="${HOME}/third_party"

bilgi()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
basari() { printf '\033[1;32m  OK  %s\033[0m\n' "$*"; }
hata()   { printf '\033[1;31m  HATA  %s\033[0m\n' "$*" >&2; }

conda_yukle() {
    if [[ ! -f "${CONDA_DIZINI}/etc/profile.d/conda.sh" ]]; then
        hata "Miniconda bulunamadi. Once: bash env/setup_wsl.sh asama2"
        exit 1
    fi
    # shellcheck disable=SC1091
    source "${CONDA_DIZINI}/etc/profile.d/conda.sh"
}

# -----------------------------------------------------------------------------
asama1_sistem() {
    bilgi "Asama 1/6: Sistem paketleri"
    sudo apt-get update -y
    sudo apt-get install -y --no-install-recommends \
        build-essential git curl wget ca-certificates \
        libxrender1 libxext6 libsm6 libgl1 \
        libboost-all-dev libeigen3-dev \
        openbabel \
        unzip bzip2 jq
    basari "Sistem paketleri kuruldu"

    bilgi "GPU'nun WSL icinden gorunurlugu"
    if nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; then
        basari "GPU WSL icinden gorunuyor"
    else
        hata "nvidia-smi WSL icinde calismadi. Windows tarafinda guncel NVIDIA surucusu gerekli (ayrica WSL icine CUDA surucusu KURULMAZ)."
        exit 1
    fi
}

# -----------------------------------------------------------------------------
asama2_miniconda() {
    bilgi "Asama 2/6: Miniconda"
    if [[ -d "${CONDA_DIZINI}" ]]; then
        basari "Miniconda zaten kurulu: ${CONDA_DIZINI}"
    else
        local kurucu="/tmp/miniconda_kurucu.sh"
        wget -q --show-progress \
            "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh" \
            -O "${kurucu}"
        bash "${kurucu}" -b -p "${CONDA_DIZINI}"
        rm -f "${kurucu}"
        basari "Miniconda kuruldu"
    fi

    conda_yukle
    conda config --set auto_activate_base false
    # libmamba cozucu: conda'nin varsayilan cozucusu bu kadar paketle cok yavas
    conda install -n base -y -c conda-forge conda-libmamba-solver
    conda config --set solver libmamba
    "${CONDA_DIZINI}/bin/conda" init bash >/dev/null
    basari "conda hazir (yeni terminal acmayi unutma)"
}

# -----------------------------------------------------------------------------
asama3_core() {
    bilgi "Asama 3/6: dd-core ortami (RDKit + Chemprop v2 + PyTorch CUDA)"
    conda_yukle
    if conda env list | grep -qE '^dd-core\s'; then
        basari "dd-core zaten var (yeniden kurmak icin: conda env remove -n dd-core)"
    else
        conda create -y -n dd-core python=3.11
    fi
    conda activate dd-core

    bilgi "PyTorch (CUDA 12.x tekerlekleri)"
    pip install --upgrade pip
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

    bilgi "Kimya ve modelleme yigini"
    pip install \
        "rdkit" \
        "chemprop" \
        "pandas" "numpy" "scipy" "scikit-learn" \
        "pyyaml" "tqdm" "typer" "rich" \
        "matplotlib" "seaborn" \
        "posebusters" "prolif" "MDAnalysis" \
        "PyTDC" \
        "chembl_webresource_client" \
        "py3Dmol" \
        "pytest"

    bilgi "Kurulum dogrulamasi"
    python - <<'PY'
import torch, rdkit, sys
print(f"  python          : {sys.version.split()[0]}")
print(f"  torch           : {torch.__version__}")
print(f"  cuda var mi     : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  gpu             : {torch.cuda.get_device_name(0)}")
    print(f"  vram (GB)       : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}")
print(f"  rdkit           : {rdkit.__version__}")
import chemprop; print(f"  chemprop        : {chemprop.__version__}")
import posebusters; print(f"  posebusters     : {posebusters.__version__}")
import prolif; print(f"  prolif          : {prolif.__version__}")
assert torch.cuda.is_available(), "CUDA WSL icinden gorunmuyor!"
PY
    basari "dd-core hazir"
}

# -----------------------------------------------------------------------------
asama4_rl() {
    bilgi "Asama 4/6: dd-rl ortami (AstraZeneca REINVENT4)"
    conda_yukle
    if conda env list | grep -qE '^dd-rl\s'; then
        basari "dd-rl zaten var"
    else
        conda create -y -n dd-rl python=3.10
    fi
    conda activate dd-rl

    mkdir -p "${UCUNCU_PARTI}"
    if [[ ! -d "${UCUNCU_PARTI}/REINVENT4" ]]; then
        git clone --depth 1 https://github.com/MolecularAI/REINVENT4.git "${UCUNCU_PARTI}/REINVENT4"
    fi
    cd "${UCUNCU_PARTI}/REINVENT4"

    pip install --upgrade pip
    # REINVENT4 kendi kilit dosyasini sunar; varsa onu kullan, yoksa duz kurulum.
    if [[ -f requirements-linux-64.lock ]]; then
        pip install -r requirements-linux-64.lock
        pip install --no-deps .
    else
        pip install .
    fi

    bilgi "REINVENT4 dogrulamasi"
    reinvent --help >/dev/null && basari "reinvent CLI calisiyor"
    ls -1 priors/ 2>/dev/null | head -20 || hata "priors/ bulunamadi - prior model dosyalari gerekli"
    cd "${PROJE_DIZINI}"
}

# -----------------------------------------------------------------------------
asama5_admet() {
    bilgi "Asama 5/6: dd-admet ortami (ADMET-AI — chemprop v1 cakismasi nedeniyle AYRI)"
    conda_yukle
    if conda env list | grep -qE '^dd-admet\s'; then
        basari "dd-admet zaten var"
    else
        conda create -y -n dd-admet python=3.10
    fi
    conda activate dd-admet
    pip install --upgrade pip
    pip install admet-ai
    python -c "import admet_ai; print('  admet-ai yuklendi')"
    basari "dd-admet hazir (dd-core ile dosya uzerinden konusur, import ile DEGIL)"
}

# -----------------------------------------------------------------------------
asama6_gnina() {
    bilgi "Asama 6/6: GNINA binary"
    mkdir -p "${BIN_DIZINI}"
    local hedef="${BIN_DIZINI}/gnina"

    if [[ -x "${hedef}" ]]; then
        basari "GNINA zaten kurulu: ${hedef}"
    else
        bilgi "Son surum GitHub'dan sorgulaniyor"
        local url
        url=$(curl -fsSL https://api.github.com/repos/gnina/gnina/releases/latest \
              | jq -r '.assets[] | select(.name=="gnina") | .browser_download_url')
        if [[ -z "${url}" || "${url}" == "null" ]]; then
            hata "GNINA binary'si otomatik bulunamadi. Elle indir: https://github.com/gnina/gnina/releases"
            exit 1
        fi
        echo "  indiriliyor: ${url}"
        curl -fL "${url}" -o "${hedef}"
        chmod +x "${hedef}"
    fi

    if ! grep -q 'HOME/bin' "${HOME}/.bashrc" 2>/dev/null; then
        echo 'export PATH="$HOME/bin:$PATH"' >> "${HOME}/.bashrc"
    fi
    export PATH="${BIN_DIZINI}:${PATH}"

    bilgi "GNINA dogrulamasi"
    "${hedef}" --version || { hata "GNINA calismadi (eksik paylasimli kutuphane olabilir: ldd ile bak)"; exit 1; }
    basari "GNINA hazir"
}

# -----------------------------------------------------------------------------
dogrula() {
    bilgi "Ortam dogrulama ozeti"
    conda_yukle
    echo "-- conda ortamlari --"
    conda env list | grep -E '^dd-' || hata "dd-* ortami yok"
    echo
    echo "-- gnina --"
    ("${BIN_DIZINI}/gnina" --version 2>/dev/null | head -3) || hata "gnina yok"
    echo
    echo "-- gpu --"
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || hata "gpu yok"
    echo
    echo "-- dd-core / torch cuda --"
    conda run -n dd-core python -c "import torch;print('cuda:',torch.cuda.is_available())" || hata "dd-core bozuk"
    echo
    echo "-- dd-rl / reinvent --"
    conda run -n dd-rl reinvent --help >/dev/null 2>&1 && echo "reinvent: OK" || hata "dd-rl bozuk"
    echo
    echo "-- dd-admet --"
    conda run -n dd-admet python -c "import admet_ai;print('admet-ai: OK')" || hata "dd-admet bozuk"
}

# -----------------------------------------------------------------------------
case "${1:-}" in
    asama1)  asama1_sistem ;;
    asama2)  asama2_miniconda ;;
    asama3)  asama3_core ;;
    asama4)  asama4_rl ;;
    asama5)  asama5_admet ;;
    asama6)  asama6_gnina ;;
    dogrula) dogrula ;;
    *)
        cat <<'YARDIM'
Kullanim: bash env/setup_wsl.sh <asama>

  asama1   Sistem paketleri + GPU gorunurluk testi
  asama2   Miniconda + libmamba
  asama3   dd-core   : RDKit, Chemprop v2, PyTorch CUDA, PoseBusters, ProLIF
  asama4   dd-rl     : REINVENT4
  asama5   dd-admet  : ADMET-AI (ayri ortam - chemprop v1 cakismasi)
  asama6   GNINA binary
  dogrula  Hepsini kontrol et

Sirayla calistir, her asamadan sonra ciktiyi oku.
YARDIM
        exit 1 ;;
esac
