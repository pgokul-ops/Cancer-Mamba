#!/usr/bin/env bash
# OV-Augment-US Colab CLI remote execution harness (/content/ov-augment-us).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIST_DIR="${REPO_ROOT}/dist/colab"
RESULTS_DIR="${DIST_DIR}/results"
LEDGER_CSV="${REPO_ROOT}/runs/compute_units_log.csv"

AUTH="${COLAB_AUTH:-adc}"
GPU="T4"
SESSION_NAME="ovus-$(date +%Y%m%d-%H%M%S)"
RECONNECT=0
KEEP_SESSION=0
CMD=""
CONFIG_LABEL="unspecified"
POLL_INTERVAL=20
SKIP_PACK=0
SKIP_UPLOAD=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cmd) CMD="$2"; shift 2 ;;
        --config) CONFIG_LABEL="$2"; shift 2 ;;
        --gpu) GPU="$2"; shift 2 ;;
        --session) SESSION_NAME="$2"; shift 2 ;;
        --reconnect) RECONNECT=1; shift ;;
        --keep-session) KEEP_SESSION=1; shift ;;
        --poll-interval) POLL_INTERVAL="$2"; shift 2 ;;
        --skip-pack) SKIP_PACK=1; shift ;;
        --skip-upload) SKIP_UPLOAD=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) echo "Usage: $0 --cmd <cmd> [--config <lbl>] [--gpu T4] [--session <name>]"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

if [[ -z "${CMD}" ]]; then
    echo "Error: --cmd is required." >&2
    exit 1
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] OV-Augment-US Remote Plan: session=${SESSION_NAME}, gpu=${GPU}, cmd=${CMD}"
    exit 0
fi

get_usage_balance() {
    colab --auth "${AUTH}" usage 2>/dev/null | awk -F': ' '/Current balance:/ {print $2}' | awk '{print $1}'
}

UNITS_BEFORE="$(get_usage_balance || echo "0")"
START_EPOCH="$(date +%s)"
SESSION_ACTIVE=0
JOB_STATUS="failed"

cleanup() {
    local exit_code=$?
    set +e
    if [[ "${SESSION_ACTIVE}" -eq 1 && "${KEEP_SESSION}" -eq 0 ]]; then
        echo "[harness] Stopping session '${SESSION_NAME}'..."
        colab --auth "${AUTH}" stop -s "${SESSION_NAME}" || true
        local end_epoch wall_sec units_after units_used
        end_epoch="$(date +%s)"
        wall_sec=$(( end_epoch - START_EPOCH ))
        units_after="$(get_usage_balance || echo "${UNITS_BEFORE}")"
        units_used="$(python3 -c "print(f'{max(0.0, float(\"${UNITS_BEFORE:-0}\") - float(\"${units_after:-0}\")):.4f}')" 2>/dev/null || echo "0.0000")"
        mkdir -p "$(dirname "${LEDGER_CSV}")"
        if [[ ! -f "${LEDGER_CSV}" ]]; then
            echo "timestamp,session,config,gpu,wall_time_sec,units_before,units_after,units_used,status" > "${LEDGER_CSV}"
        fi
        echo "$(date -Iseconds),${SESSION_NAME},${CONFIG_LABEL},${GPU},${wall_sec},${UNITS_BEFORE},${units_after},${units_used},${JOB_STATUS}" >> "${LEDGER_CSV}"
    fi
    exit "${exit_code}"
}
trap cleanup EXIT INT TERM

if [[ "${SKIP_PACK}" -eq 0 || ! -f "${DIST_DIR}/ov_augment_us_code.tar.gz" || ! -f "${DIST_DIR}/ov_augment_us_data.tar.gz" ]]; then
    "${REPO_ROOT}/scripts/colab/pack.sh" "${DIST_DIR}"
fi

if [[ "${RECONNECT}" -eq 0 ]]; then
    for attempt in 1 2 3 4 5 6; do
        if colab --auth "${AUTH}" new --gpu "${GPU}" --session "${SESSION_NAME}"; then
            SESSION_ACTIVE=1
            break
        fi
        [[ "${attempt}" -eq 6 ]] && exit 1
        sleep 20
    done
else
    SESSION_ACTIVE=1
fi

upload_file_smart() {
    local local_path="$1"
    local remote_name="$2"
    local size_bytes
    size_bytes="$(stat -c%s "${local_path}")"
    if (( size_bytes <= 25 * 1024 * 1024 )); then
        colab --auth "${AUTH}" upload -s "${SESSION_NAME}" "${local_path}" "/content/${remote_name}"
    else
        local tmp_dir
        tmp_dir="$(mktemp -d)"
        split -b 25M -d "${local_path}" "${tmp_dir}/${remote_name}.part."
        for part in "${tmp_dir}/${remote_name}.part."*; do
            colab --auth "${AUTH}" upload -s "${SESSION_NAME}" "${part}" "/content/$(basename "${part}")"
        done
        rm -rf "${tmp_dir}"
        colab --auth "${AUTH}" exec -s "${SESSION_NAME}" --timeout 120 <<PYEOF
import subprocess
subprocess.check_call("cd /content && cat ${remote_name}.part.* > ${remote_name} && rm -f ${remote_name}.part.*", shell=True)
PYEOF
    fi
}

if [[ "${SKIP_UPLOAD}" -eq 0 ]]; then
    upload_file_smart "${DIST_DIR}/ov_augment_us_code.tar.gz" "ov_augment_us_code.tar.gz"
    colab --auth "${AUTH}" upload -s "${SESSION_NAME}" "${DIST_DIR}/ov_augment_us_code.tar.gz.sha256" "/content/ov_augment_us_code.tar.gz.sha256"
    upload_file_smart "${DIST_DIR}/ov_augment_us_data.tar.gz" "ov_augment_us_data.tar.gz"
    colab --auth "${AUTH}" upload -s "${SESSION_NAME}" "${DIST_DIR}/ov_augment_us_data.tar.gz.sha256" "/content/ov_augment_us_data.tar.gz.sha256"

    colab --auth "${AUTH}" exec -s "${SESSION_NAME}" --timeout 300 <<'PYEOF'
import subprocess, sys, torch

def sh(cmd):
    res = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if res.stdout: print(res.stdout, end="")
    if res.stderr: print(res.stderr, end="", file=sys.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"Failed: {cmd}")

sh("cd /content && sha256sum -c ov_augment_us_code.tar.gz.sha256 && sha256sum -c ov_augment_us_data.tar.gz.sha256")
sh("mkdir -p /content/ov-augment-us /content/ov-augment-us/runs")
sh("tar -xzf /content/ov_augment_us_code.tar.gz -C /content/ov-augment-us")
sh("tar -xzf /content/ov_augment_us_data.tar.gz -C /content/ov-augment-us")
sh("cd /content/ov-augment-us && pip install -q -e . --no-deps")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"[remote] GPU={props.name}, VRAM={props.total_memory/(1024**3):.2f}GB, torch={torch.__version__}")
PYEOF
fi

colab --auth "${AUTH}" exec -s "${SESSION_NAME}" --env "JOB_CMD=${CMD}" --timeout 60 <<'PYEOF'
import os, pathlib, subprocess

job_cmd = os.environ["JOB_CMD"]
wrapper = f"""#!/usr/bin/env bash
set -uo pipefail
cd /content/ov-augment-us
{job_cmd}
ec=$?
echo "$ec" > /content/ov-augment-us/runs/job.exit
exit "$ec"
"""
pathlib.Path("/content/run_job.sh").write_text(wrapper)
os.chmod("/content/run_job.sh", 0o755)
os.system("rm -f /content/ov-augment-us/runs/job.exit /content/ov-augment-us/runs/job.pid /content/ov-augment-us/runs/job.log")

log_f = open("/content/ov-augment-us/runs/job.log", "w")
proc = subprocess.Popen(
    ["nohup", "bash", "/content/run_job.sh"],
    stdout=log_f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
    start_new_session=True, close_fds=True,
)
pathlib.Path("/content/ov-augment-us/runs/job.pid").write_text(str(proc.pid))
print(f"[remote] Detached PID={proc.pid}")
PYEOF

POLL_FAILS=0
while true; do
    sleep "${POLL_INTERVAL}"
    POLL_OUT="$(timeout 60 colab --auth "${AUTH}" exec -s "${SESSION_NAME}" --timeout 45 <<'PYEOF' 2>&1 || true
import pathlib, subprocess
pid_file = pathlib.Path("/content/ov-augment-us/runs/job.pid")
exit_file = pathlib.Path("/content/ov-augment-us/runs/job.exit")
pid = int(pid_file.read_text().strip()) if pid_file.exists() else -1
alive = False
if pid > 0:
    res = subprocess.run(["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True)
    stat = res.stdout.strip()
    alive = bool(stat) and not stat.startswith("Z")
if exit_file.exists():
    print(f"STATE:DONE:{int(exit_file.read_text().strip())}")
elif alive:
    print(f"STATE:RUNNING:{pid}")
else:
    print(f"STATE:LOST:{pid}")
PYEOF
)"
    STATE_LINE="$(echo "${POLL_OUT}" | grep -E '^STATE:' | tail -n 1 || true)"
    if [[ -z "${STATE_LINE}" ]]; then
        POLL_FAILS=$(( POLL_FAILS + 1 ))
        [[ "${POLL_FAILS}" -ge 10 ]] && exit 1
        continue
    fi
    POLL_FAILS=0
    echo "[harness] Poll -> ${STATE_LINE}"
    if [[ "${STATE_LINE}" == STATE:DONE:* ]]; then
        REMOTE_EC="${STATE_LINE#STATE:DONE:}"
        if [[ "${REMOTE_EC}" -ne 0 ]]; then
            colab --auth "${AUTH}" exec -s "${SESSION_NAME}" --timeout 30 <<'PYEOF' || true
import pathlib
print(pathlib.Path("/content/ov-augment-us/runs/job.log").read_text()[-4000:])
PYEOF
            exit "${REMOTE_EC}"
        fi
        break
    elif [[ "${STATE_LINE}" == STATE:LOST:* ]]; then
        exit 1
    fi
done

RESULTS_TAR="results_${SESSION_NAME}.tar.gz"
colab --auth "${AUTH}" exec -s "${SESSION_NAME}" --env "RESULTS_TAR=${RESULTS_TAR}" --timeout 180 <<'PYEOF'
import os, subprocess
rt = os.environ["RESULTS_TAR"]
subprocess.check_call(f"cd /content/ov-augment-us/runs && tar -czf /content/{rt} .", shell=True)
subprocess.check_call(f"cd /content && sha256sum {rt} > {rt}.sha256", shell=True)
PYEOF

mkdir -p "${RESULTS_DIR}"
colab --auth "${AUTH}" download -s "${SESSION_NAME}" "/content/${RESULTS_TAR}" "${RESULTS_DIR}/${RESULTS_TAR}"
colab --auth "${AUTH}" download -s "${SESSION_NAME}" "/content/${RESULTS_TAR}.sha256" "${RESULTS_DIR}/${RESULTS_TAR}.sha256"
(cd "${RESULTS_DIR}" && sha256sum -c "${RESULTS_TAR}.sha256")
mkdir -p "${REPO_ROOT}/runs"
tar -xzf "${RESULTS_DIR}/${RESULTS_TAR}" -C "${REPO_ROOT}/runs"

JOB_STATUS="success"
echo "[harness] Results extracted to ${REPO_ROOT}/runs/"

