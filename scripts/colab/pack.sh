#!/usr/bin/env bash
# Package OV-Augment source code and immutable processed CT dataset (never raw DICOMs).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CANCER_MAMBA_ROOT="${CANCER_MAMBA_ROOT:-/home/gokul-p/Project/Cancer-Mamba}"
OUT_DIR="${1:-${REPO_ROOT}/dist/colab}"
mkdir -p "${OUT_DIR}"

CODE_TAR="${OUT_DIR}/ov_augment_code.tar.gz"
DATA_TAR="${OUT_DIR}/ov_augment_data.tar.gz"

echo "[pack] OV-Augment root: ${REPO_ROOT}"
echo "[pack] Cancer-Mamba data root: ${CANCER_MAMBA_ROOT}"

cd "${REPO_ROOT}"
EXTRA_ITEMS=()
if [[ -d "runs/phase5_vae/fold_0" ]]; then
    for d in runs/phase5_vae/fold_{0..4}; do
        [[ -d "$d" ]] && EXTRA_ITEMS+=("$d")
    done
fi
if [[ -d "runs/phase6_diffusion/fold_0" ]]; then
    for f in runs/phase6_diffusion/fold_{0..4}/diffusion_fold_*.pt runs/phase6_diffusion/fold_{0..4}/latents_a4_fold_*.pt; do
        [[ -f "$f" ]] && EXTRA_ITEMS+=("$f")
    done
fi
if [[ -d "runs/phase7_flow/fold_0" ]]; then
    for f in runs/phase7_flow/fold_{0..4}/latents_a5_fold_*.pt; do
        [[ -f "$f" ]] && EXTRA_ITEMS+=("$f")
    done
fi
if [[ -d "runs/phase8b_generators" ]]; then
    for f in runs/phase8b_generators/G{1,2}/fold_{0..4}/{vae_fold_*.pt,latents_fold_*.pt,manifest_a3_x8.json,latents_a4_fold_*.pt,latents_a5_fold_*.pt}; do
        [[ -f "$f" ]] && EXTRA_ITEMS+=("$f")
    done
fi
if [[ -d "runs/phase10b/p0_tensors" ]]; then
    EXTRA_ITEMS+=("runs/phase10b/p0_tensors" "runs/phase10b/p1_tensors" "runs/phase10b/frozen_v3_training_manifest.json")
fi
if [[ -d "runs/phase10e/hist_p0_tensors" ]]; then
    EXTRA_ITEMS+=("runs/phase10e/hist_p0_tensors")
fi
tar -czf "${CODE_TAR}" \
    --exclude='./data' \
    --exclude='./runs' \
    --exclude='./dist' \
    --exclude='./.git' \
    --exclude='./.pytest_cache' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='*.egg-info' \
    --exclude='./venv' \
    --exclude='./.venv' \
    . "${EXTRA_ITEMS[@]}"

cd "${CANCER_MAMBA_ROOT}"
tar -czf "${DATA_TAR}" \
    --exclude='DATA' \
    --exclude='__pycache__' \
    data/processed \
    data/manifests \
    data/splits

if tar -tzf "${DATA_TAR}" | grep -qiE "TCGA-OV|\.dcm$"; then
    echo "[pack] ERROR: Raw DICOM files detected in data tarball!" >&2
    rm -f "${DATA_TAR}"
    exit 1
fi

(
    cd "${OUT_DIR}"
    sha256sum "$(basename "${CODE_TAR}")" > "$(basename "${CODE_TAR}").sha256"
    sha256sum "$(basename "${DATA_TAR}")" > "$(basename "${DATA_TAR}").sha256"
)
ls -lh "${CODE_TAR}" "${DATA_TAR}"

