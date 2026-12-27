#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY_DIR="$ROOT_DIR/python_scripts"

if [[ $# -lt 1 ]]; then
  echo "Usage: bash workflow.sh <pdb_name> [chain_lengths_csv] [frame_range|auto] [jobs] [model_path] [cg_only] [load_full_model] [minmax|fragment-local] [local_padding] [end-aligned|sliding] [mean|cg-gated] [cg_gate_threshold]"
  echo "Example: bash workflow.sh IgE 546,215,546,215,121 auto 12 weights/backbone_model_refined26_multi_input.h5 0 0 minmax 4.0 end-aligned mean 3.0"
  echo "CG-gated CG-only: bash workflow.sh IgE 546,215,546,215,121 auto 12 weights/backbone_model_refined26_multi_input.h5 1 0 minmax 4.0 sliding cg-gated 3.0"
  exit 1
fi

PDB_NAME="$1"
CHAIN_LENGTHS="${2:-546,215,546,215,121}"
FRAME_RANGE="${3:-auto}"
JOBS="${4:-8}"
MODEL_PATH="${5:-$ROOT_DIR/weights/backbone_model_refined26_multi_input.h5}"
CG_ONLY="${6:-0}"
LOAD_FULL_MODEL="${7:-0}"
BACKBONE_NORMALIZATION="${8:-minmax}"
BACKBONE_LOCAL_PADDING="${9:-4.0}"
BACKBONE_WINDOW_LAYOUT="${10:-end-aligned}"
BACKBONE_WINDOW_AGGREGATION="${11:-mean}"
BACKBONE_CG_GATE_THRESHOLD="${12:-3.0}"

if [[ "$LOAD_FULL_MODEL" != "0" && "$LOAD_FULL_MODEL" != "1" ]]; then
  echo "load_full_model must be 0 or 1"
  exit 1
fi

if [[ "$BACKBONE_NORMALIZATION" != "minmax" && "$BACKBONE_NORMALIZATION" != "fragment-local" ]]; then
  echo "backbone normalization must be minmax or fragment-local"
  exit 1
fi

if ! python3 -c 'import math,sys; value=float(sys.argv[1]); raise SystemExit(0 if math.isfinite(value) and value > 0.0 else 1)' "$BACKBONE_LOCAL_PADDING"; then
  echo "local padding must be a finite positive number"
  exit 1
fi

case "$BACKBONE_WINDOW_LAYOUT" in
  end-aligned|end_aligned|non-overlap|non-overlapping)
    BACKBONE_WINDOW_LAYOUT="end-aligned" ;;
  sliding|overlap|overlapping|legacy)
    BACKBONE_WINDOW_LAYOUT="sliding" ;;
  *)
    echo "backbone window layout must be end-aligned or sliding"
    exit 1 ;;
esac

case "$BACKBONE_WINDOW_AGGREGATION" in
  mean)
    BACKBONE_WINDOW_AGGREGATION="mean" ;;
  cg-gated|cg_gated|gated)
    BACKBONE_WINDOW_AGGREGATION="cg-gated" ;;
  *)
    echo "backbone window aggregation must be mean or cg-gated"
    exit 1 ;;
esac

if ! python3 -c 'import math,sys; value=float(sys.argv[1]); raise SystemExit(0 if math.isfinite(value) and value > 0.0 else 1)' "$BACKBONE_CG_GATE_THRESHOLD"; then
  echo "CG gate threshold must be a finite positive number"
  exit 1
fi

if [[ "$BACKBONE_WINDOW_AGGREGATION" == "cg-gated" ]]; then
  if [[ "$BACKBONE_NORMALIZATION" != "minmax" ]]; then
    echo "CG-gated aggregation requires minmax backbone normalization"
    exit 1
  fi
  if [[ "$BACKBONE_WINDOW_LAYOUT" != "sliding" ]]; then
    echo "CG-gated aggregation requires sliding backbone windows"
    exit 1
  fi
fi

if [[ ! -f "$MODEL_PATH" && -f "$ROOT_DIR/weights/$MODEL_PATH" ]]; then
  MODEL_PATH="$ROOT_DIR/weights/$MODEL_PATH"
fi

resolve_frames() {
  local spec="$1"
  if [[ "$spec" == "auto" ]]; then
    if [[ -f cluster_ALL_CG.npy ]]; then
      echo "ALL"
      return
    fi
    local numeric
    numeric="$(ls cluster_*_CG.npy 2>/dev/null | sed -nE 's/cluster_([0-9]+)_CG\.npy/\1/p' | sort -n | uniq)"
    if [[ -n "${numeric// }" ]]; then
      echo "$numeric"
    fi
  elif [[ "$spec" == *"-"* ]]; then
    local start="${spec%-*}"
    local end="${spec#*-}"
    seq "$start" "$end"
  else
    echo "$spec" | tr ',' '\n'
  fi
}

FRAMES="$(resolve_frames "$FRAME_RANGE")"
if [[ -z "${FRAMES// }" ]]; then
  echo "No frames resolved. If using 'auto', make sure cluster_<idx>_CG.npy files exist."
  exit 1
fi
FRAME_ARG="$(echo "$FRAMES" | paste -sd, -)"

echo "[0/4] Cleanup previous intermediates for ${PDB_NAME}"
rm -f \
  train_feat_B*_"$PDB_NAME"_chain*.npy \
  train_LAB_B*_"$PDB_NAME"_chain*.npy \
  custom_min_B*_"$PDB_NAME"_chain*.npy \
  custom_range_B*_"$PDB_NAME"_chain*.npy \
  train_feat_local_B*_"$PDB_NAME"_chain*.npy \
  train_LAB_local_B*_"$PDB_NAME"_chain*.npy \
  local_range_B*_"$PDB_NAME"_chain*.npy \
  local_frame_B*_"$PDB_NAME"_chain*.npz \
  RAMAPROIR_yhat_frame_*_chain_*.npy \
  LOCAL_yhat_frame_*_chain_*.npy \
  LOCAL_yhat_bulk_"$PDB_NAME".npy \
  LOCAL_yhat_bulk_"$PDB_NAME"_index.npz \
  pred_chaincustom_range_B*_"$PDB_NAME"_chain*.npy \
  actual_chaincustom_range_B*_"$PDB_NAME"_chain*.npy \
  ramaP_pred_chaincustom_range_B*_"$PDB_NAME"_chain*.npy \
  ramaP_actual_chaincustom_range_B*_"$PDB_NAME"_chain*.npy \
  pred_"$PDB_NAME"_frame*_chain*_frames*.npy \
  actual_"$PDB_NAME"_frame*_chain*_frames*.npy \
  rmsd_"$PDB_NAME"_frame*_chain*_frames*.npy

echo "[1/4] Build backbone windows (${BACKBONE_NORMALIZATION}, ${BACKBONE_WINDOW_LAYOUT}, ${BACKBONE_WINDOW_AGGREGATION}, parallel)"
subset_args=(
  --chain-lengths "$CHAIN_LENGTHS"
  --backbone-normalization "$BACKBONE_NORMALIZATION"
  --backbone-local-padding "$BACKBONE_LOCAL_PADDING"
  --backbone-window-layout "$BACKBONE_WINDOW_LAYOUT"
)
if [[ "$CG_ONLY" == "1" ]]; then
  subset_args+=(--cg-only)
  echo "$FRAMES" | xargs -I{} -P "$JOBS" python3 "$PY_DIR/AA_subset_ml3.py" "$PDB_NAME" {} "${subset_args[@]}"
else
  echo "$FRAMES" | xargs -I{} -P "$JOBS" python3 "$PY_DIR/AA_subset_ml3.py" "$PDB_NAME" {} "${subset_args[@]}"
fi

# If ALL mode was used, derive numeric frame indices from generated train_feat files.
if [[ "$FRAME_ARG" == "ALL" ]]; then
  if [[ "$BACKBONE_NORMALIZATION" == "fragment-local" ]]; then
    FRAME_ARG="$(ls train_feat_local_B*_"$PDB_NAME"_chain1.npy 2>/dev/null | sed -nE 's/.*train_feat_local_B([0-9]+)_.*$/\1/p' | sort -n | uniq | paste -sd, -)"
  else
    FRAME_ARG="$(ls train_feat_B*_"$PDB_NAME"_chain1.npy 2>/dev/null | sed -nE 's/.*train_feat_B([0-9]+)_.*$/\1/p' | sort -n | uniq | paste -sd, -)"
  fi
  if [[ -z "${FRAME_ARG// }" ]]; then
    echo "Could not infer numeric frame list from train_feat outputs after ALL mode."
    exit 1
  fi
fi

echo "[2/4] Optional model inference"
if [[ -f "$PY_DIR/evaluate3.py" ]]; then
  # Build command incrementally to avoid empty-array expansion issues on bash 3.2 + set -u.
  eval_cmd=(python3 "$PY_DIR/evaluate3.py" "$PDB_NAME" ALL "$MODEL_PATH" --batch-size 5000)
  eval_cmd+=(--backbone-normalization "$BACKBONE_NORMALIZATION")

  if [[ "$CG_ONLY" == "1" ]]; then
    eval_cmd+=(--cg-only)
  fi
  if [[ "$LOAD_FULL_MODEL" == "1" ]]; then
    eval_cmd+=(--load-full-model)
  fi

  time "${eval_cmd[@]}"
else
  echo "evaluate3.py not found; skipping inference step."
  echo "Expected prediction files from your existing evaluate pipeline."
fi

echo "[3/4] Reverse scaling (parallel)"
reverse_cmd=(
  python3 "$PY_DIR/backone_scripts/run_reverse_scaling_batch.py"
  --pdb-name "$PDB_NAME"
  --chain-lengths "$CHAIN_LENGTHS"
  --frames "$FRAME_ARG"
  --jobs "$JOBS"
  --backbone-normalization "$BACKBONE_NORMALIZATION"
  --backbone-window-layout "$BACKBONE_WINDOW_LAYOUT"
  --backbone-window-aggregation "$BACKBONE_WINDOW_AGGREGATION"
  --backbone-cg-gate-threshold "$BACKBONE_CG_GATE_THRESHOLD"
)
if [[ "$CG_ONLY" == "1" ]]; then
  reverse_cmd+=(--cg-only)
  "${reverse_cmd[@]}"
else
  "${reverse_cmd[@]}"
fi

echo "[4/4] Reattach chains and compute RMSD"
BACKBONE_PREFIX="backbone_${PDB_NAME}"
if [[ "$CG_ONLY" == "1" ]]; then
  python3 "$PY_DIR/reAttachment.py" --pdb-name "$PDB_NAME" --output-prefix "$BACKBONE_PREFIX" --pred-only
else
  python3 "$PY_DIR/reAttachment.py" --pdb-name "$PDB_NAME" --output-prefix "$BACKBONE_PREFIX"
fi

echo "Done:"
echo "  ${BACKBONE_PREFIX}_prediction.npy"
if [[ "$CG_ONLY" != "1" ]]; then
  echo "  ${BACKBONE_PREFIX}_actual.npy"
  echo "  ${BACKBONE_PREFIX}_rmsd.npy"
fi
