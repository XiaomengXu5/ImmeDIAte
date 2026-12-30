#!/usr/bin/env bash
# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.
#
# Cross-platform bootstrap for:
#   1. Linux / WSL2 Ubuntu GPU nodes (RTX 3060 / 3090 / 4090 / A100)
#   2. Windows native workstations via Git Bash (MINGW64 / MSYS)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

UNAME_S="$(uname -s 2>/dev/null || echo Unknown)"
IS_WINDOWS=0
case "${UNAME_S}" in
  MINGW*|MSYS*|CYGWIN*)
    IS_WINDOWS=1
    ;;
esac

if [ "${IS_WINDOWS}" -eq 1 ] && command -v cygpath >/dev/null 2>&1; then
  HOST_REPO_ROOT="$(cygpath -w "${REPO_ROOT}")"
  PY_PATH_SEP=";"
else
  HOST_REPO_ROOT="${REPO_ROOT}"
  PY_PATH_SEP=":"
fi

echo "=== [1/5] GPU & Memory Environment Audit (OS=${UNAME_S}) ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
else
  echo "[WARN] nvidia-smi not found in PATH."
fi

if [ "${IS_WINDOWS}" -eq 1 ]; then
  echo "Platform: Native Windows (using file mmap + PyTorch pinned memory; /dev/shm & ulimit -l skipped)"
else
  df -h /dev/shm || true
  echo "ulimit -l (memlock): $(ulimit -l 2>/dev/null || echo 'N/A')"
fi

echo "=== [2/5] Locating Real Python (>=3.10) & Installing Dependencies ==="
# Note: On Windows, `python3` often points to a dummy Microsoft Store stub (exit 9009).
# Probe candidates cleanly before enabling strict calls.
PYTHON_CMD=()
for cand in "python" "python3" "py -3"; do
  # shellcheck disable=SC2206
  arr=(${cand})
  if "${arr[@]}" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >/dev/null 2>&1; then
    PYTHON_CMD=("${arr[@]}")
    break
  fi
done

if [ "${#PYTHON_CMD[@]}" -eq 0 ]; then
  echo "[ERROR] Could not find Python >= 3.10 in PATH."
  echo "        If you use Anaconda/Miniconda on Windows, run this script inside 'Anaconda Prompt' or activate conda first!"
  exit 1
fi

echo "Using Python: $("${PYTHON_CMD[@]}" -c 'import sys; print(sys.executable, sys.version.split()[0])')"
"${PYTHON_CMD[@]}" -m pip install numpy polars pyarrow
"${PYTHON_CMD[@]}" -m pip install --no-build-isolation --no-deps -e "${HOST_REPO_ROOT}/engine"

echo "=== [3/5] Checking .NET 8 SDK ==="
if ! command -v dotnet >/dev/null 2>&1 || ! dotnet --list-sdks 2>/dev/null | grep -q "^8\."; then
  if [ "${IS_WINDOWS}" -eq 1 ]; then
    echo ".NET 8 SDK not found. Attempting automatic install via winget..."
    if command -v winget >/dev/null 2>&1; then
      winget install --id Microsoft.DotNet.SDK.8 -e --accept-package-agreements --accept-source-agreements
      export PATH="/c/Program Files/dotnet:$PATH"
    else
      echo "[ERROR] Please install .NET 8 SDK (x64) for Windows: https://dotnet.microsoft.com/download/dotnet/8.0"
      exit 1
    fi
  elif command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq wget ca-certificates dotnet-sdk-8.0 || {
      wget -q https://dot.net/v1/dotnet-install.sh -O /tmp/dotnet-install.sh
      chmod +x /tmp/dotnet-install.sh
      /tmp/dotnet-install.sh --channel 8.0 --install-dir "$HOME/.dotnet"
      export PATH="$HOME/.dotnet:$PATH"
    }
  fi
fi
dotnet --version

echo "=== [4/5] Fetching Official Thermo RawFileReader (.NET 8) NuGet Packages & Building raw2csr ==="
NUPKG_DIR="${REPO_ROOT}/decoder/local_nupkgs"
mkdir -p "${NUPKG_DIR}"
if [ -z "$(ls -A "${NUPKG_DIR}"/*.nupkg 2>/dev/null || true)" ]; then
  TMP_THERMO="$(mktemp -d)"
  git clone --depth 1 https://github.com/thermofisherlsms/RawFileReader.git "${TMP_THERMO}"
  # Prefer Net8 packages specifically so Net471 packages never overwrite .NET 8 targets!
  find "${TMP_THERMO}" -ipath "*net8*/*.nupkg" -exec cp {} "${NUPKG_DIR}/" \;
  if [ -z "$(ls -A "${NUPKG_DIR}"/*.nupkg 2>/dev/null || true)" ]; then
    find "${TMP_THERMO}" -name "*.nupkg" ! -ipath "*net47*" -exec cp {} "${NUPKG_DIR}/" \;
  fi
  rm -rf "${TMP_THERMO}"
fi
dotnet build "${HOST_REPO_ROOT}/decoder/Raw2Csr.csproj" -c Release --nologo

echo "=== [5/5] Running Protocol, Narrow-Peak Golden Reference & Causal QC Self-Tests ==="
PYTHONPATH="${HOST_REPO_ROOT}/engine${PY_PATH_SEP}${HOST_REPO_ROOT}" \
  "${PYTHON_CMD[@]}" -m unittest discover -s "${HOST_REPO_ROOT}/tests" -v

echo "=== Bootstrap Complete! ==="
if [ "${IS_WINDOWS}" -eq 1 ]; then
  echo "[TIP] Native Windows is ready for Step 1 (raw2csr .raw -> .csrbin) & Step 2 (Single-Bucket DIA-NN Alignment)!"
  echo "[TIP] For Step 3 (OpenAI Triton GPU kernel on this RTX 3060), run inside WSL2 Ubuntu (recommended) or install triton-windows."
fi
