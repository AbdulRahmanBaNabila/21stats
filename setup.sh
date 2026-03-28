#!/usr/bin/env bash
# setup.sh — Create (or update) the 21Beater conda environment.
#
# Tested on: macOS 14+ with Apple Silicon (M1/M2/M3/M4).
# Requires:  Miniconda3 or Mambaforge built for arm64 (NOT the x86_64 installer).
#
# Usage:
#   bash setup.sh          # create / update env
#   bash setup.sh --force  # destroy and recreate from scratch
set -euo pipefail

ENV_NAME="21beater"
FORCE=false
[[ "${1:-}" == "--force" ]] && FORCE=true

# ── Colour helpers ────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'
info()  { echo -e "${CYAN}[info]${RESET}  $*"; }
ok()    { echo -e "${GREEN}[ ok ]${RESET}  $*"; }
warn()  { echo -e "${YELLOW}[warn]${RESET}  $*"; }
die()   { echo -e "${RED}[err ]${RESET}  $*" >&2; exit 1; }

echo ""
echo -e "${BOLD}=============================="
echo -e "       21Beater  Setup"
echo -e "==============================${RESET}"
echo ""

# ── 1. Detect OS / architecture ───────────────────────────────────────────────
ARCH="$(uname -m)"          # arm64 | x86_64
OS="$(uname -s)"            # Darwin | Linux

info "Detected OS: ${OS}  |  arch: ${ARCH}"

if [[ "${OS}" != "Darwin" ]]; then
    warn "This script was written for macOS. Proceed with caution on ${OS}."
fi

# Guard against running an x86_64 conda inside a Rosetta shell on Apple Silicon.
if [[ "${ARCH}" == "arm64" ]]; then
    CONDA_ARCH="$(python3 -c 'import platform; print(platform.machine())' 2>/dev/null || echo unknown)"
    # conda itself may report differently — check the conda binary directly.
    CONDA_BIN_ARCH="$(file "$(command -v conda)" 2>/dev/null | grep -oE 'arm64|x86_64' | head -1 || echo unknown)"
    if [[ "${CONDA_BIN_ARCH}" == "x86_64" ]]; then
        die "Your conda is an x86_64 binary running under Rosetta on an arm64 Mac.\n" \
            "    Install the native arm64 Miniconda from:\n" \
            "    https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.sh\n" \
            "    Then re-run this script."
    fi
    ok "Native arm64 conda detected — no Rosetta issues."
fi

# ── 2. Verify conda is available ──────────────────────────────────────────────
if ! command -v conda &>/dev/null; then
    die "conda not found in PATH.\n" \
        "    Install Miniconda (arm64) from:\n" \
        "    https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.sh"
fi

CONDA_VERSION="$(conda --version 2>&1)"
info "Using: ${CONDA_VERSION}"

# ── 3. Prefer mamba for faster solves (optional) ──────────────────────────────
if command -v mamba &>/dev/null; then
    SOLVER="mamba"
    info "mamba found — using it for faster dependency solving."
else
    SOLVER="conda"
    info "mamba not found — using conda (slower). Install mamba for faster solves:"
    info "  conda install -n base -c conda-forge mamba"
fi

# ── 4. Create or update environment ───────────────────────────────────────────
ENV_EXISTS=false
if conda env list | grep -qE "^${ENV_NAME}[[:space:]]"; then
    ENV_EXISTS=true
fi

if $FORCE && $ENV_EXISTS; then
    warn "--force flag set: removing existing '${ENV_NAME}' environment..."
    conda env remove -n "${ENV_NAME}" -y
    ENV_EXISTS=false
fi

if $ENV_EXISTS; then
    info "Environment '${ENV_NAME}' already exists — updating..."
    ${SOLVER} env update -n "${ENV_NAME}" -f environment.yml --prune
    ok "Environment updated."
else
    info "Creating environment '${ENV_NAME}' from environment.yml..."
    ${SOLVER} env create -f environment.yml
    ok "Environment created."
fi

# ── 5. Verify the installed Python is arm64 (Apple Silicon only) ──────────────
if [[ "${ARCH}" == "arm64" ]]; then
    PYTHON_BIN="$(conda run -n "${ENV_NAME}" python -c \
        'import sys; print(sys.executable)')"
    PYTHON_ARCH="$(file "${PYTHON_BIN}" 2>/dev/null | grep -oE 'arm64|x86_64' | head -1 || echo unknown)"
    if [[ "${PYTHON_ARCH}" == "x86_64" ]]; then
        warn "Python in the env is x86_64 — it will run under Rosetta (slower)."
        warn "Consider re-creating with the arm64 Miniconda installer."
    else
        ok "Python binary arch: ${PYTHON_ARCH} (native)."
    fi
fi

# ── 6. Quick import smoke-test ────────────────────────────────────────────────
info "Running import smoke-test..."
conda run -n "${ENV_NAME}" python - <<'PYEOF'
import numpy, pandas, matplotlib, seaborn, yaml, tqdm
print(f"  numpy    {numpy.__version__}")
print(f"  pandas   {pandas.__version__}")
print(f"  matplotlib {matplotlib.__version__}")
print(f"  seaborn  {seaborn.__version__}")
try:
    import pygame
    print(f"  pygame   {pygame.__version__}")
except ImportError:
    print("  pygame   NOT FOUND (pip install pygame)")
PYEOF
ok "All core packages imported successfully."

# ── 7. Print usage instructions ───────────────────────────────────────────────
echo ""
echo -e "${BOLD}=============================="
echo -e "         Ready to run"
echo -e "==============================${RESET}"
echo ""
echo -e "  ${CYAN}conda activate ${ENV_NAME}${RESET}"
echo ""
echo "  # Show all CLI options:"
echo "  python main.py --help"
echo ""
echo "  # Experiment 1 — validate basic strategy (1M episodes quick test):"
echo "  python main.py --experiment 1 --episodes 1000000"
echo ""
echo "  # Full run (5M episodes per agent):"
echo "  python main.py --experiment 1"
echo ""
echo "  # Experiments 2 & 3:"
echo "  python main.py --experiment 2"
echo "  python main.py --experiment 3"
echo ""
echo "  # Generate plots after training:"
echo "  python main.py --plot --experiment 1"
echo ""
echo "  # Visualise a trained agent (pygame):"
echo "  python main.py --visualize --agent q_learning"
echo ""
echo -e "${BOLD}==============================${RESET}"
echo ""
