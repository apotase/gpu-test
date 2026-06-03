#!/usr/bin/env bash
set -Eeuo pipefail

DEFAULT_DURATION_SECONDS=3600
GPU_BURN_REPO="https://github.com/wilicc/gpu-burn.git"

usage() {
  cat <<'EOF'
Usage:
  ./run_gpu_burn.sh [--cuda-path PATH] [--compute CAP] <gpu_count> [duration_seconds]

Examples:
  ./run_gpu_burn.sh 1 60
  ./run_gpu_burn.sh 8
  ./run_gpu_burn.sh --cuda-path /usr/local/cuda 1 60
  CUDA_HOME=/usr/local/cuda ./run_gpu_burn.sh 1 60

Arguments:
  gpu_count          Number of GPUs to burn, using GPU IDs 0..N-1.
  duration_seconds   Optional burn duration in seconds. Default: 3600.

Options:
  --cuda-path PATH   Manually set the CUDA toolkit path used by make.
                     The path must contain bin/nvcc and include/cublas_v2.h.
  --compute CAP      Manually set the GPU compute capability for gpu-burn make.
                     Example: 8.9 or 89 for RTX 4090.
EOF
}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

require_command() {
  local cmd="$1"
  command -v "$cmd" >/dev/null 2>&1 || die "missing required command: $cmd"
}

is_positive_integer() {
  [[ "${1:-}" =~ ^[1-9][0-9]*$ ]]
}

is_compute_capability() {
  [[ "${1:-}" =~ ^[0-9]+(\.[0-9]+)?$ ]]
}

join_by_comma() {
  local joined=""
  local item
  for item in "$@"; do
    if [[ -z "$joined" ]]; then
      joined="$item"
    else
      joined="${joined},${item}"
    fi
  done
  printf '%s\n' "$joined"
}

normalize_compute_capability() {
  printf '%s\n' "$1" | tr -d '.[:space:]'
}

print_cuda_help() {
  cat >&2 <<'EOF'
Please set the CUDA toolkit path manually, then rerun one of:
  CUDA_HOME=/usr/local/cuda ./run_gpu_burn.sh <gpu_count> [duration_seconds]
  ./run_gpu_burn.sh --cuda-path /usr/local/cuda <gpu_count> [duration_seconds]

If your CUDA toolkit is elsewhere, use that directory. It must contain:
  bin/nvcc
  include/cublas_v2.h
EOF
}

validate_cuda_path() {
  local cuda_path="$1"
  local ok=0

  if [[ ! -d "$cuda_path" ]]; then
    echo "CUDA path is not a directory: $cuda_path" >&2
    ok=1
  fi
  if [[ ! -x "${cuda_path}/bin/nvcc" ]]; then
    echo "Missing executable: ${cuda_path}/bin/nvcc" >&2
    ok=1
  fi
  if [[ ! -f "${cuda_path}/include/cublas_v2.h" ]]; then
    echo "Missing header: ${cuda_path}/include/cublas_v2.h" >&2
    ok=1
  fi

  return "$ok"
}

detect_cuda_path() {
  local candidates=()
  local candidate

  [[ -n "${CUDA_HOME:-}" ]] && candidates+=("$CUDA_HOME")
  [[ -n "${CUDA_PATH:-}" ]] && candidates+=("$CUDA_PATH")
  candidates+=("/usr/local/cuda")
  for candidate in /usr/local/cuda-*; do
    [[ -d "$candidate" ]] && candidates+=("$candidate")
  done
  candidates+=("/usr")

  for candidate in "${candidates[@]}"; do
    if validate_cuda_path "$candidate" >/dev/null 2>&1; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done

  return 1
}

write_summary() {
  local status="$1"
  local exit_code="$2"

  mkdir -p "$REPORT_DIR"
  {
    echo "# GPU Burn Summary"
    echo
    echo "- Status: ${status}"
    echo "- Exit code: ${exit_code}"
    echo "- Started at: ${STARTED_AT}"
    echo "- Finished at: $(date -Is)"
    echo "- Requested GPUs: ${GPU_COUNT}"
    echo "- CUDA_VISIBLE_DEVICES: ${VISIBLE_DEVICES:-not_selected}"
    echo "- Duration seconds: ${DURATION_SECONDS}"
    echo "- CUDA path: ${CUDA_PATH_DETECTED:-not_detected}"
    echo "- Compute capability: ${COMPUTE_CAPABILITY:-not_detected}"
    echo "- Compare kernel: ${GPU_BURN_COMPARE:-not_detected}"
    echo "- Log directory: ${LOG_ROOT}"
    echo "- Build log: ${BUILD_LOG}"
    echo "- Run log: ${RUN_LOG}"
    echo
    echo "## GPUs"
    echo
    if [[ -f "$GPU_LIST_LOG" ]]; then
      sed 's/^/- /' "$GPU_LIST_LOG"
    else
      echo "- GPU list was not captured."
    fi
  } >"$SUMMARY_MD"
}

MANUAL_CUDA_PATH=""
MANUAL_COMPUTE=""
POSITIONAL_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --cuda-path)
      [[ $# -ge 2 ]] || die "--cuda-path requires a value"
      MANUAL_CUDA_PATH="$2"
      shift 2
      ;;
    --cuda-path=*)
      MANUAL_CUDA_PATH="${1#--cuda-path=}"
      shift
      ;;
    --compute)
      [[ $# -ge 2 ]] || die "--compute requires a value"
      MANUAL_COMPUTE="$2"
      shift 2
      ;;
    --compute=*)
      MANUAL_COMPUTE="${1#--compute=}"
      shift
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        POSITIONAL_ARGS+=("$1")
        shift
      done
      ;;
    -*)
      usage >&2
      die "unknown option: $1"
      ;;
    *)
      POSITIONAL_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ ${#POSITIONAL_ARGS[@]} -lt 1 || ${#POSITIONAL_ARGS[@]} -gt 2 ]]; then
  usage >&2
  exit 2
fi

GPU_COUNT="${POSITIONAL_ARGS[0]}"
DURATION_SECONDS="${POSITIONAL_ARGS[1]:-$DEFAULT_DURATION_SECONDS}"

is_positive_integer "$GPU_COUNT" || die "gpu_count must be a positive integer"
is_positive_integer "$DURATION_SECONDS" || die "duration_seconds must be a positive integer"
if [[ -n "$MANUAL_COMPUTE" ]]; then
  is_compute_capability "$MANUAL_COMPUTE" || die "--compute must look like 8.9 or 89"
fi

require_command nvidia-smi
require_command git
require_command make

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STARTED_AT="$(date -Is)"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_ROOT="${SCRIPT_DIR}/gpu_check_logs_gpu_burn_${STAMP}"
GPU_BURN_LOG_DIR="${LOG_ROOT}/gpu_burn"
REPORT_DIR="${LOG_ROOT}/report"
GPU_LIST_LOG="${LOG_ROOT}/nvidia_smi_gpus.txt"
GPU_LIST_ERR="${LOG_ROOT}/nvidia_smi_gpus.err"
GPU_COMPUTE_LOG="${LOG_ROOT}/nvidia_smi_compute.txt"
BUILD_LOG="${GPU_BURN_LOG_DIR}/build.log"
RUN_LOG="${GPU_BURN_LOG_DIR}/run.log"
SUMMARY_MD="${REPORT_DIR}/summary.md"
TOOLS_DIR="${SCRIPT_DIR}/tools"
GPU_BURN_DIR="${TOOLS_DIR}/gpu-burn"
GPU_BURN_BIN="${GPU_BURN_DIR}/gpu_burn"
GPU_BURN_COMPARE="${GPU_BURN_DIR}/compare.fatbin"

mkdir -p "$GPU_BURN_LOG_DIR" "$REPORT_DIR"

set +e
nvidia-smi --query-gpu=index,name --format=csv,noheader >"$GPU_LIST_LOG" 2>"$GPU_LIST_ERR"
status=$?
set -e
if [[ "$status" -ne 0 ]]; then
  write_summary "gpu_query_failed" "$status"
  echo "GPU query failed. See: $GPU_LIST_LOG and $GPU_LIST_ERR" >&2
  exit "$status"
fi

AVAILABLE_GPUS="$(wc -l <"$GPU_LIST_LOG" | tr -d '[:space:]')"
if (( GPU_COUNT > AVAILABLE_GPUS )); then
  die "gpu_count=${GPU_COUNT} exceeds available GPUs=${AVAILABLE_GPUS}"
fi

GPU_IDS=()
for ((gpu_id = 0; gpu_id < GPU_COUNT; gpu_id++)); do
  GPU_IDS+=("$gpu_id")
done
VISIBLE_DEVICES="$(join_by_comma "${GPU_IDS[@]}")"

if [[ -n "$MANUAL_CUDA_PATH" ]]; then
  CUDA_PATH_DETECTED="$MANUAL_CUDA_PATH"
  if ! validate_cuda_path "$CUDA_PATH_DETECTED"; then
    write_summary "cuda_toolkit_invalid" 1
    print_cuda_help
    exit 1
  fi
else
  CUDA_PATH_DETECTED="$(detect_cuda_path || true)"
fi

if [[ -z "$CUDA_PATH_DETECTED" ]]; then
  write_summary "cuda_toolkit_missing" 1
  echo "ERROR: CUDA toolkit with nvcc and cublas_v2.h was not found." >&2
  print_cuda_help
  exit 1
fi

if [[ -n "$MANUAL_COMPUTE" ]]; then
  COMPUTE_CAPABILITY="$(normalize_compute_capability "$MANUAL_COMPUTE")"
else
  set +e
  nvidia-smi --query-gpu=compute_cap --format=csv,noheader >"$GPU_COMPUTE_LOG" 2>/dev/null
  status=$?
  set -e
  if [[ "$status" -eq 0 && -s "$GPU_COMPUTE_LOG" ]]; then
    COMPUTE_CAPABILITY="$(normalize_compute_capability "$(sed -n '1p' "$GPU_COMPUTE_LOG")")"
  else
    COMPUTE_CAPABILITY=""
  fi
fi

echo "Log directory: $LOG_ROOT"
echo "Using CUDA_VISIBLE_DEVICES=$VISIBLE_DEVICES"
echo "Burn duration: ${DURATION_SECONDS}s"
echo "Using CUDAPATH=$CUDA_PATH_DETECTED"
if [[ -n "$COMPUTE_CAPABILITY" ]]; then
  echo "Using COMPUTE=$COMPUTE_CAPABILITY"
else
  echo "Using gpu-burn default COMPUTE"
fi

if [[ ! -d "$GPU_BURN_DIR" ]]; then
  mkdir -p "$TOOLS_DIR"
  echo "Cloning GPU Burn into $GPU_BURN_DIR"
  git clone "$GPU_BURN_REPO" "$GPU_BURN_DIR" >"$BUILD_LOG" 2>&1 || {
    status=$?
    write_summary "clone_failed" "$status"
    echo "Clone failed. See: $BUILD_LOG" >&2
    exit "$status"
  }
fi

echo "Building GPU Burn"
set +e
make -C "$GPU_BURN_DIR" clean >>"$BUILD_LOG" 2>&1
status=$?
if [[ "$status" -eq 0 && -n "$COMPUTE_CAPABILITY" ]]; then
  make -C "$GPU_BURN_DIR" CUDAPATH="$CUDA_PATH_DETECTED" COMPUTE="$COMPUTE_CAPABILITY" >>"$BUILD_LOG" 2>&1
  status=$?
elif [[ "$status" -eq 0 ]]; then
  make -C "$GPU_BURN_DIR" CUDAPATH="$CUDA_PATH_DETECTED" >>"$BUILD_LOG" 2>&1
  status=$?
fi
set -e
if [[ "$status" -ne 0 ]]; then
  write_summary "build_failed" "$status"
  echo "Build failed. See: $BUILD_LOG" >&2
  exit "$status"
fi

if [[ ! -x "$GPU_BURN_BIN" ]]; then
  write_summary "binary_missing" 1
  die "GPU Burn binary not found after build: $GPU_BURN_BIN"
fi
if [[ ! -f "$GPU_BURN_COMPARE" ]]; then
  write_summary "compare_kernel_missing" 1
  die "GPU Burn compare kernel not found after build: $GPU_BURN_COMPARE"
fi

echo "Running GPU Burn"
set +e
CUDA_VISIBLE_DEVICES="$VISIBLE_DEVICES" "$GPU_BURN_BIN" -c "$GPU_BURN_COMPARE" "$DURATION_SECONDS" >"$RUN_LOG" 2>&1
RUN_STATUS=$?
set -e

if [[ "$RUN_STATUS" -eq 0 ]]; then
  write_summary "passed" "$RUN_STATUS"
  echo "GPU Burn completed successfully."
else
  write_summary "run_failed" "$RUN_STATUS"
  echo "GPU Burn failed with exit code $RUN_STATUS. See: $RUN_LOG" >&2
fi

echo "Summary: $SUMMARY_MD"
exit "$RUN_STATUS"
