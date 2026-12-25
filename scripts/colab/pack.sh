#!/usr/bin/env bash
# Package OV-Augment-US source code and cached 224x224 dataset (never raw images or credentials).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${1:-${REPO_ROOT}/dist/colab}"
mkdir -p "${OUT_DIR}"

CODE_TAR="${OUT_DIR}/ov_augment_us_code.tar.gz"
DATA_TAR="${OUT_DIR}/ov_augment_us_data.tar.gz"

cd "${REPO_ROOT}"
tar -czf "${CODE_TAR}" \
    --exclude='./data' \
    --exclude='./runs' \
    --exclude='./dist' \
    --exclude='./.git' \
    --exclude='./.pytest_cache' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='*.egg-info' \
    .

EXTRA_DATA=()
if [[ -f "runs/v2_full/full100_ext/full100_conv_x2.pt" ]]; then
    EXTRA_DATA+=(
        "runs/v2_full/full100_ext/full100_conv_x2.pt"
        "runs/v2_full/full100_ext/G0/full100_a3_x2.pt"
        "runs/v2_full/full100_ext/G1/full100_a3_x2.pt"
        "runs/v2_full/full100_ext/G2/full100_a3_x2.pt"
    )
fi

tar -czf "${DATA_TAR}" \
    data/processed/images_224_u8.pt \
    data/splits/manifest_us_v1.json \
    data/splits/manifest_us_v2.json \
    "${EXTRA_DATA[@]}"

(cd "${OUT_DIR}" && sha256sum "$(basename "${CODE_TAR}")" > "$(basename "${CODE_TAR}").sha256" && sha256sum "$(basename "${DATA_TAR}")" > "$(basename "${DATA_TAR}").sha256")
ls -lh "${CODE_TAR}" "${DATA_TAR}"

