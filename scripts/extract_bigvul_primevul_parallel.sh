#!/usr/bin/env bash
set -euo pipefail

# Parallel hidden-state extraction for BigVul, PrimeVul, and PreciseBugs.
# Processes all datasets across multiple models with all extraction modes.
# Splits each dataset into shards, assigns them to the requested GPUs, and
# merges shard outputs into a single .npy per split.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON=${PYTHON:-python}
EXTRACT_SCRIPT="${PROJECT_ROOT}/scripts/extract_features.py"
CONFIG_PATH="${PROJECT_ROOT}/configs/bigvul_config.json"

OUTPUT_BASE="/data/shanzy/hidden_state_pb_long"
DATA_ROOT="/home/shanzy/data"
BIGVUL_DIR="${DATA_ROOT}/bigvul"
PRIMEVUL_DIR="${DATA_ROOT}/primevul"
PRECISEBUGS_DIR="${DATA_ROOT}/preciseBugs"

# Define models: MODEL_NAME|MODEL_PATH|LAYERS
# Layers vary by model architecture
declare -A MODELS
MODELS["codellama-7b"]="/home/shanzy/CodeLlama-7B|0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31"
MODELS["llama3-8b"]="/home/shanzy/Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3___1-8B-Instruct|0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31"
MODELS["mistral-7b"]="/home/shanzy/mistral-7b|0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31"
MODELS["qwencoder-7b"]="/home/shanzy/qwencoder-7b|0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27"

TEXT_KEY_BIGVUL="processed_func"
TEXT_KEY_PRIMEVUL="func_code"
TEXT_KEY_PRECISEBUGS="processed_func"
EXTRACTION_MODE="all"
PROMPT=$'Does this code have vulnerability? Answer Yes or No:\n{code}\nAnswer:'

BATCH_SIZE=1
MAX_LENGTH=4096
NUM_SHARDS=6
CLEAN_SHARDS=${CLEAN_SHARDS:-true}
PROGRESS_INTERVAL=${PROGRESS_INTERVAL:-60}  # seconds between status prints

# Quantization options: set to "true" to enable 8-bit or 4-bit quantization
LOAD_IN_8BIT=${LOAD_IN_8BIT:-false}
LOAD_IN_4BIT=${LOAD_IN_4BIT:-true}

BIGVUL_GPUS=(0 2 3 4 5 6 7 8 9)
PRIMEVUL_GPUS=(0 2 3 4 5 6 7 8 9)
PRECISEBUGS_GPUS=(4 5 6 8 9)

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

# Current model settings (will be set per model)
MODEL_PATH=""
LAYERS=""
OUTPUT_ROOT=""

ensure_dir() {
  mkdir -p "$1"
}

merge_shards() {
  local final_output="$1"
  shift
  local shard_paths=("$@")

  "${PYTHON}" - "${final_output}" "${shard_paths[@]}" <<'PY'
import sys
import numpy as np
from pathlib import Path

def load_payload(path: Path):
    raw = np.load(path, allow_pickle=True)
    if isinstance(raw, np.ndarray) and raw.shape == ():
        raw = raw.item()
    if not isinstance(raw, dict):
        raise ValueError(f"Unexpected payload type in {path}")
    return raw

def main():
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python - <final_output> <shard1> <shard2> ...")

    final_output = Path(sys.argv[1])
    shard_paths = [Path(p) for p in sys.argv[2:]]

    merged = {"features": [], "sample_ids": [], "labels": [], "metadata": []}
    shard_payloads = []

    for shard in shard_paths:
        payload = load_payload(shard)
        info = payload.get("processing_info") or {}
        shard_payloads.append((info.get("start_index", 0), shard, payload))

    shard_payloads.sort(key=lambda x: x[0])

    total = 0
    for _, shard, payload in shard_payloads:
        feats = list(payload.get("features", []))
        merged["features"].extend(feats)
        merged["sample_ids"].extend(list(payload.get("sample_ids", [])))
        merged["labels"].extend(list(payload.get("labels", [])))
        merged["metadata"].extend(list(payload.get("metadata", [])))
        total += len(feats)
        print(f"Merged {len(feats):5d} samples from {shard}")

    merged["processing_info"] = {
        "merged_from": [str(p) for p in shard_paths],
        "total_samples": total,
    }

    parent_dir = final_output.parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    np.save(final_output, merged, allow_pickle=True)
    print(f"Saved merged features to {final_output} ({total} samples)")

if __name__ == "__main__":
    main()
PY
}

monitor_progress() {
  local label="$1"
  local -n pids_ref="$2"
  local -n logs_ref="$3"

  while true; do
    local any_alive=0
    for pid in "${pids_ref[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then
        any_alive=1
        break
      fi
    done

    local ts
    ts="$(date '+%H:%M:%S')"
    echo "[${ts}] [${label}] shard progress:"
    for idx in "${!logs_ref[@]}"; do
      local line="(log pending)"
      if [[ -f "${logs_ref[$idx]}" ]]; then
        line=$(tail -n 1 "${logs_ref[$idx]}" 2>/dev/null || true)
      fi
      printf "  shard %d: %s\n" "$idx" "$line"
    done

    if [[ "$any_alive" -eq 0 ]]; then
      break
    fi
    sleep "${PROGRESS_INTERVAL}"
  done
}

run_sharded_extraction() {
  local dataset_group="$1"
  local dataset_path="$2"
  local text_key="$3"
  local -n gpu_list="$4"

  if [[ ! -f "$dataset_path" ]]; then
    echo "[WARN] Dataset not found: $dataset_path" >&2
    return 1
  fi

  local shard_count="${#gpu_list[@]}"
  if [[ "$shard_count" -ne "${NUM_SHARDS}" ]]; then
    echo "[WARN] GPU count (${shard_count}) differs from NUM_SHARDS (${NUM_SHARDS}); using ${shard_count} shards" >&2
  fi

  local stem
  stem="$(basename "${dataset_path}")"
  stem="${stem%.csv}"

  local output_dir="${OUTPUT_ROOT}/${dataset_group}"
  local shard_dir="${output_dir}/shards"
  local log_dir="${output_dir}/logs"

  ensure_dir "$output_dir"
  ensure_dir "$shard_dir"
  ensure_dir "$log_dir"

  local final_output="${output_dir}/${stem}_features.npy"
  local shard_outputs=()
  local shard_logs=()
  local pids=()

  local label="${dataset_group}:${stem}"
  echo "-> Processing ${label} with ${shard_count} shards -> ${final_output}"

  # Build quantization flags
  local quant_flags=""
  if [[ "${LOAD_IN_8BIT}" == "true" ]]; then
    quant_flags="--load_in_8bit"
    echo "   [Quantization: 8-bit]"
  elif [[ "${LOAD_IN_4BIT}" == "true" ]]; then
    quant_flags="--load_in_4bit"
    echo "   [Quantization: 4-bit]"
  fi

  for idx in "${!gpu_list[@]}"; do
    local gpu="${gpu_list[$idx]}"
    local shard_out="${shard_dir}/${stem}_shard${idx}.npy"
    local log_file="${log_dir}/${stem}_shard${idx}.log"

    shard_outputs+=("$shard_out")
    shard_logs+=("$log_file")

    CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" "${EXTRACT_SCRIPT}" \
      --config "${CONFIG_PATH}" \
      --model_path "${MODEL_PATH}" \
      --data_path "${dataset_path}" \
      --output_path "${shard_out}" \
      --data_format "csv" \
      --text_key "${text_key}" \
      --extraction_mode "${EXTRACTION_MODE}" \
      --layers "${LAYERS}" \
      --batch_size "${BATCH_SIZE}" \
      --max_length "${MAX_LENGTH}" \
      --prompt_template "${PROMPT}" \
      --num_shards "${shard_count}" \
      --shard_id "${idx}" \
      --checkpoint_interval 0 \
      --max_checkpoints 1 \
      ${quant_flags} \
      >"${log_file}" 2>&1 &

    pids+=("$!")
  done

  # Periodic progress tailer
  monitor_progress "${label}" pids shard_logs &
  local monitor_pid=$!

  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "[ERROR] Shard ${i} failed; see log ${shard_logs[$i]}" >&2
      kill "$monitor_pid" 2>/dev/null || true
      exit 1
    fi
  done
  wait "$monitor_pid" || true

  merge_shards "$final_output" "${shard_outputs[@]}"

  if [[ "${CLEAN_SHARDS}" == "true" ]]; then
    rm -f "${shard_outputs[@]}"
  else
    echo "[INFO] Shard files preserved under ${shard_dir}"
  fi
}

run_bigvul_splits() {
  # Process train, test, and their subsets (no val)
  local bigvul_splits=(test train_subset)
  for split in "${bigvul_splits[@]}"; do
    run_sharded_extraction "bigvul" "${BIGVUL_DIR}/${split}.csv" "${TEXT_KEY_BIGVUL}" BIGVUL_GPUS
  done
}

run_primevul_splits() {
  # Process train, test, and their subsets (no valid, no paired)
  local primevul_splits=(test train_subset)
  for split in "${primevul_splits[@]}"; do
    run_sharded_extraction "primevul" "${PRIMEVUL_DIR}/primevul_${split}.csv" "${TEXT_KEY_PRIMEVUL}" PRIMEVUL_GPUS
  done
}

run_precisebugs_splits() {
  # Process train, val, test, and their subsets/paired versions
  local precisebugs_splits=(train test)
  for split in "${precisebugs_splits[@]}"; do
    run_sharded_extraction "preciseBugs" "${PRECISEBUGS_DIR}/${split}.csv" "${TEXT_KEY_PRECISEBUGS}" PRECISEBUGS_GPUS
  done
}

run_model() {
  local model_name="$1"
  local model_config="${MODELS[$model_name]}"

  # Parse model config: PATH|LAYERS
  MODEL_PATH="${model_config%%|*}"
  LAYERS="${model_config##*|}"
  OUTPUT_ROOT="${OUTPUT_BASE}/${model_name}/no_padding"

  echo "============================================================"
  echo "[MODEL] ${model_name}"
  echo "[PATH]  ${MODEL_PATH}"
  echo "[LAYERS] ${LAYERS}"
  echo "[EXTRACTION_MODE] ${EXTRACTION_MODE}"
  echo "[OUTPUT] ${OUTPUT_ROOT}"
  echo "============================================================"

  ensure_dir "$OUTPUT_ROOT"

  # # Step 1: Process BigVul
  # echo "[INFO] Processing BigVul for ${model_name}..."
  # if ! run_bigvul_splits; then
  #   echo "[ERROR] BigVul extraction failed for ${model_name}" >&2
  #   return 1
  # fi
  # echo "[INFO] BigVul extraction completed for ${model_name}."

  # # Step 2: Process PrimeVul
  # echo "[INFO] Processing PrimeVul for ${model_name}..."
  # if ! run_primevul_splits; then
  #   echo "[ERROR] PrimeVul extraction failed for ${model_name}" >&2
  #   return 1
  # fi
  # echo "[INFO] PrimeVul extraction completed for ${model_name}."

  # Step 3: Process PreciseBugs
  echo "[INFO] Processing PreciseBugs for ${model_name}..."
  if ! run_precisebugs_splits; then
    echo "[ERROR] PreciseBugs extraction failed for ${model_name}" >&2
    return 1
  fi
  echo "[INFO] PreciseBugs extraction completed for ${model_name}."

  echo "[INFO] All datasets completed for ${model_name}."
}

main() {
  echo "[INFO] Starting extraction for BigVul, PrimeVul, and PreciseBugs across 4 models..."
  echo "[INFO] Extraction mode: ${EXTRACTION_MODE} (last_token + mean + max)"
  echo "[INFO] Total experiments: 4 models x 3 datasets = 12 experiments"
  echo ""

  local model_names=("codellama-7b" "llama3-8b" "mistral-7b" "qwencoder-7b")
  # local model_names=("mistral-7b" "qwencoder-7b")
  local total_models=${#model_names[@]}
  local current=0

  for model_name in "${model_names[@]}"; do
    ((++current))
    echo ""
    echo "################################################################"
    echo "# Model ${current}/${total_models}: ${model_name}"
    echo "################################################################"
    echo ""

    if ! run_model "$model_name"; then
      echo "[ERROR] Model ${model_name} failed" >&2
      exit 1
    fi
  done

  echo ""
  echo "################################################################"
  echo "# ALL EXPERIMENTS COMPLETED SUCCESSFULLY"
  echo "################################################################"
  echo ""
  echo "Output locations:"
  for model_name in "${model_names[@]}"; do
    echo "  ${model_name}:"
    echo "    - ${OUTPUT_BASE}/${model_name}/no_padding/bigvul/"
    echo "    - ${OUTPUT_BASE}/${model_name}/no_padding/primevul/"
    echo "    - ${OUTPUT_BASE}/${model_name}/no_padding/preciseBugs/"
  done
}

main "$@"
