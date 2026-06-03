#!/usr/bin/env bash
set -Eeuo pipefail

NCCL_TESTS_REPO="https://github.com/NVIDIA/nccl-tests.git"
DEFAULT_BEGIN_SIZE="8M"
DEFAULT_END_SIZE="4G"
DEFAULT_FACTOR="2"
DEFAULT_ITERS="20"
DEFAULT_WARMUP="5"

usage() {
  cat <<'EOF'
Usage:
  ./run_all_reduce_perf.sh [OPTIONS] <gpu_count>

Examples:
  ./run_all_reduce_perf.sh 8
  ./run_all_reduce_perf.sh --begin 1M --end 1G 4
  ./run_all_reduce_perf.sh --cuda-path /usr/local/cuda --nccl-path /path/to/nccl 8
  NCCL_HOME=/path/to/nccl ./run_all_reduce_perf.sh 8

Arguments:
  gpu_count          Number of GPUs to test, using GPU IDs 0..N-1.

Options:
  --cuda-path PATH   CUDA toolkit path. Must contain bin/nvcc and include/cuda.h.
  --nccl-path PATH   NCCL path. Must contain include/nccl.h and lib/libnccl.so*.
  --begin SIZE       Start message size. Default: 8M.
  --end SIZE         End message size. Default: 4G.
  --factor N         Size multiplication factor. Default: 2.
  --iters N          Timed iterations per size. Default: 20.
  --warmup N         Warmup iterations per size. Default: 5.
  -h, --help         Show this help message.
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

print_cuda_help() {
  cat >&2 <<'EOF'
Please set the CUDA toolkit path manually, then rerun one of:
  CUDA_HOME=/usr/local/cuda ./run_all_reduce_perf.sh <gpu_count>
  ./run_all_reduce_perf.sh --cuda-path /usr/local/cuda <gpu_count>
EOF
}

print_nccl_help() {
  cat >&2 <<'EOF'
Please set the NCCL path manually, then rerun one of:
  NCCL_HOME=/path/to/nccl ./run_all_reduce_perf.sh <gpu_count>
  ./run_all_reduce_perf.sh --nccl-path /path/to/nccl <gpu_count>

The NCCL path must contain:
  include/nccl.h
  lib/libnccl.so*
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
  if [[ ! -f "${cuda_path}/include/cuda.h" ]]; then
    echo "Missing header: ${cuda_path}/include/cuda.h" >&2
    ok=1
  fi

  return "$ok"
}

validate_nccl_path() {
  local nccl_path="$1"
  local ok=0

  if [[ ! -d "$nccl_path" ]]; then
    echo "NCCL path is not a directory: $nccl_path" >&2
    ok=1
  fi
  if [[ ! -f "${nccl_path}/include/nccl.h" ]]; then
    echo "Missing header: ${nccl_path}/include/nccl.h" >&2
    ok=1
  fi
  if ! compgen -G "${nccl_path}/lib/libnccl.so*" >/dev/null; then
    echo "Missing library: ${nccl_path}/lib/libnccl.so*" >&2
    ok=1
  fi

  return "$ok"
}

prepare_nccl_build_path() {
  local nccl_path="$1"
  local compat_path="$2"
  local nccl_lib

  if [[ -f "${nccl_path}/lib/libnccl.so" ]]; then
    printf '%s\n' "$nccl_path"
    return 0
  fi

  nccl_lib="$(find "${nccl_path}/lib" -maxdepth 1 -name 'libnccl.so*' -type f -o -name 'libnccl.so*' -type l | sort | head -n 1)"
  [[ -n "$nccl_lib" ]] || return 1

  mkdir -p "${compat_path}/lib"
  ln -sfn "${nccl_path}/include" "${compat_path}/include"
  ln -sfn "$nccl_lib" "${compat_path}/lib/libnccl.so"
  printf '%s\n' "$compat_path"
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

detect_nccl_path() {
  local candidates=()
  local candidate

  [[ -n "${NCCL_HOME:-}" ]] && candidates+=("$NCCL_HOME")
  [[ -n "${NCCL_PATH:-}" ]] && candidates+=("$NCCL_PATH")
  candidates+=("/usr/local/nccl" "/usr")
  for candidate in "${CONDA_PREFIX:-}"/lib/python*/site-packages/nvidia/nccl; do
    [[ -d "$candidate" ]] && candidates+=("$candidate")
  done
  for candidate in "$HOME"/miniforge3/lib/python*/site-packages/nvidia/nccl; do
    [[ -d "$candidate" ]] && candidates+=("$candidate")
  done
  for candidate in "$HOME"/miniconda3/lib/python*/site-packages/nvidia/nccl; do
    [[ -d "$candidate" ]] && candidates+=("$candidate")
  done

  for candidate in "${candidates[@]}"; do
    if validate_nccl_path "$candidate" >/dev/null 2>&1; then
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
    echo "# NCCL All-Reduce Perf Summary"
    echo
    echo "- Status: ${status}"
    echo "- Exit code: ${exit_code}"
    echo "- Started at: ${STARTED_AT}"
    echo "- Finished at: $(date -Is)"
    echo "- Requested GPUs: ${GPU_COUNT}"
    echo "- CUDA_VISIBLE_DEVICES: ${VISIBLE_DEVICES:-not_selected}"
    echo "- CUDA path: ${CUDA_PATH_DETECTED:-not_detected}"
    echo "- NCCL path: ${NCCL_PATH_DETECTED:-not_detected}"
    echo "- NCCL build path: ${NCCL_BUILD_PATH:-not_prepared}"
    echo "- Begin size: ${BEGIN_SIZE}"
    echo "- End size: ${END_SIZE}"
    echo "- Factor: ${FACTOR}"
    echo "- Iterations: ${ITERS}"
    echo "- Warmup: ${WARMUP}"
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
MANUAL_NCCL_PATH=""
BEGIN_SIZE="$DEFAULT_BEGIN_SIZE"
END_SIZE="$DEFAULT_END_SIZE"
FACTOR="$DEFAULT_FACTOR"
ITERS="$DEFAULT_ITERS"
WARMUP="$DEFAULT_WARMUP"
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
    --nccl-path)
      [[ $# -ge 2 ]] || die "--nccl-path requires a value"
      MANUAL_NCCL_PATH="$2"
      shift 2
      ;;
    --nccl-path=*)
      MANUAL_NCCL_PATH="${1#--nccl-path=}"
      shift
      ;;
    --begin)
      [[ $# -ge 2 ]] || die "--begin requires a value"
      BEGIN_SIZE="$2"
      shift 2
      ;;
    --begin=*)
      BEGIN_SIZE="${1#--begin=}"
      shift
      ;;
    --end)
      [[ $# -ge 2 ]] || die "--end requires a value"
      END_SIZE="$2"
      shift 2
      ;;
    --end=*)
      END_SIZE="${1#--end=}"
      shift
      ;;
    --factor)
      [[ $# -ge 2 ]] || die "--factor requires a value"
      FACTOR="$2"
      shift 2
      ;;
    --factor=*)
      FACTOR="${1#--factor=}"
      shift
      ;;
    --iters)
      [[ $# -ge 2 ]] || die "--iters requires a value"
      ITERS="$2"
      shift 2
      ;;
    --iters=*)
      ITERS="${1#--iters=}"
      shift
      ;;
    --warmup)
      [[ $# -ge 2 ]] || die "--warmup requires a value"
      WARMUP="$2"
      shift 2
      ;;
    --warmup=*)
      WARMUP="${1#--warmup=}"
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

if [[ ${#POSITIONAL_ARGS[@]} -ne 1 ]]; then
  usage >&2
  exit 2
fi

GPU_COUNT="${POSITIONAL_ARGS[0]}"
is_positive_integer "$GPU_COUNT" || die "gpu_count must be a positive integer"
is_positive_integer "$FACTOR" || die "--factor must be a positive integer"
is_positive_integer "$ITERS" || die "--iters must be a positive integer"
is_positive_integer "$WARMUP" || die "--warmup must be a positive integer"

require_command nvidia-smi
require_command git
require_command make

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STARTED_AT="$(date -Is)"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_ROOT="${SCRIPT_DIR}/gpu_check_logs_all_reduce_perf_${STAMP}"
NCCL_TESTS_LOG_DIR="${LOG_ROOT}/nccl_tests"
REPORT_DIR="${LOG_ROOT}/report"
GPU_LIST_LOG="${LOG_ROOT}/nvidia_smi_gpus.txt"
GPU_LIST_ERR="${LOG_ROOT}/nvidia_smi_gpus.err"
BUILD_LOG="${NCCL_TESTS_LOG_DIR}/build.log"
RUN_LOG="${NCCL_TESTS_LOG_DIR}/run.log"
SUMMARY_MD="${REPORT_DIR}/summary.md"
NCCL_COMPAT_DIR="${LOG_ROOT}/nccl_compat"
TOOLS_DIR="${SCRIPT_DIR}/tools"
NCCL_TESTS_DIR="${TOOLS_DIR}/nccl-tests"
ALL_REDUCE_BIN="${NCCL_TESTS_DIR}/build/all_reduce_perf"

mkdir -p "$NCCL_TESTS_LOG_DIR" "$REPORT_DIR"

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
  echo "ERROR: CUDA toolkit was not found." >&2
  print_cuda_help
  exit 1
fi

if [[ -n "$MANUAL_NCCL_PATH" ]]; then
  NCCL_PATH_DETECTED="$MANUAL_NCCL_PATH"
  if ! validate_nccl_path "$NCCL_PATH_DETECTED"; then
    write_summary "nccl_invalid" 1
    print_nccl_help
    exit 1
  fi
else
  NCCL_PATH_DETECTED="$(detect_nccl_path || true)"
fi
if [[ -z "$NCCL_PATH_DETECTED" ]]; then
  write_summary "nccl_missing" 1
  echo "ERROR: NCCL headers and libraries were not found." >&2
  print_nccl_help
  exit 1
fi
NCCL_BUILD_PATH="$(prepare_nccl_build_path "$NCCL_PATH_DETECTED" "$NCCL_COMPAT_DIR" || true)"
if [[ -z "$NCCL_BUILD_PATH" ]]; then
  write_summary "nccl_link_compat_failed" 1
  echo "ERROR: failed to prepare NCCL build path from $NCCL_PATH_DETECTED" >&2
  print_nccl_help
  exit 1
fi

echo "Log directory: $LOG_ROOT"
echo "Using CUDA_VISIBLE_DEVICES=$VISIBLE_DEVICES"
echo "Using CUDA_HOME=$CUDA_PATH_DETECTED"
echo "Using NCCL_HOME=$NCCL_PATH_DETECTED"
echo "Using NCCL build path=$NCCL_BUILD_PATH"
echo "Range: ${BEGIN_SIZE}..${END_SIZE}, factor=${FACTOR}, iters=${ITERS}, warmup=${WARMUP}"

if [[ ! -d "$NCCL_TESTS_DIR" ]]; then
  mkdir -p "$TOOLS_DIR"
  echo "Cloning nccl-tests into $NCCL_TESTS_DIR"
  git clone "$NCCL_TESTS_REPO" "$NCCL_TESTS_DIR" >"$BUILD_LOG" 2>&1 || {
    status=$?
    write_summary "clone_failed" "$status"
    echo "Clone failed. See: $BUILD_LOG" >&2
    exit "$status"
  }
fi

echo "Building all_reduce_perf"
set +e
make -C "${NCCL_TESTS_DIR}/src" "$ALL_REDUCE_BIN" BUILDDIR="${NCCL_TESTS_DIR}/build" MPI=0 CUDA_HOME="$CUDA_PATH_DETECTED" NCCL_HOME="$NCCL_BUILD_PATH" >>"$BUILD_LOG" 2>&1
status=$?
set -e
if [[ "$status" -ne 0 ]]; then
  write_summary "build_failed" "$status"
  echo "Build failed. See: $BUILD_LOG" >&2
  exit "$status"
fi

if [[ ! -x "$ALL_REDUCE_BIN" ]]; then
  write_summary "binary_missing" 1
  die "all_reduce_perf binary not found after build: $ALL_REDUCE_BIN"
fi

echo "Running all_reduce_perf"
set +e
LD_LIBRARY_PATH="${NCCL_PATH_DETECTED}/lib:${CUDA_PATH_DETECTED}/lib64:${LD_LIBRARY_PATH:-}" \
  CUDA_VISIBLE_DEVICES="$VISIBLE_DEVICES" \
  "$ALL_REDUCE_BIN" -b "$BEGIN_SIZE" -e "$END_SIZE" -f "$FACTOR" -n "$ITERS" -w "$WARMUP" -g "$GPU_COUNT" \
  >"$RUN_LOG" 2>&1
RUN_STATUS=$?
set -e

if [[ "$RUN_STATUS" -eq 0 ]]; then
  write_summary "passed" "$RUN_STATUS"
  echo "all_reduce_perf completed successfully."
else
  write_summary "run_failed" "$RUN_STATUS"
  echo "all_reduce_perf failed with exit code $RUN_STATUS. See: $RUN_LOG" >&2
fi

echo "Summary: $SUMMARY_MD"
exit "$RUN_STATUS"
