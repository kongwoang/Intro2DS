#!/usr/bin/env bash
# HypSeek Intro2DS — reconstructed Kaggle command entrypoint from 2026-10-24 notebook.
# This is a REPLAY SCRIPT, not a byte-for-byte transcription of Jupyter cell commands.
# Historical notebook-source record: notebook_source_restored.ipynb (not included here).
# Source commits/versions/data sources match the measured Kaggle A1/A2.35 path.
# Modes: help, a1, a2-inha, and one final A2 session per fresh Kaggle runtime.
# 2026-12-11 command provenance clarification (comments only; no execution changes):
# - `a1` and `a2-inha` are RECONSTRUCTED Kaggle replay modes, not the exact
#   historical notebook command transcript; they do not cover the 198-target A2.
# - A2_reproduce/log.txt contains archived metric excerpts, NOT complete commands.
# - An executed A3 Kaggle notebook cell is archived separately at
#   code/a3_training_notebook_cell.py with A3_smoke evidence; no A3 mode exists here.
# - Historical A2 full-campaign command order is NOT established. See REPORT.md
#   section on command coverage and code/command_record.md. This script does not satisfy verbatim-command
#   provenance for the whole A2 campaign by itself.
# Never alter upstream source, regenerate code/frozen.sha256, or push/commit automatically.
set -Eeuo pipefail

MODE="${1:-help}"
# Descriptive public aliases preserve the original replay dispatch.
case "$MODE" in
  a2-dude-remaining) MODE=a2-f83 ;;
  a2-dekois) MODE=a2-f85 ;;
  a2-lit-pcba) MODE=a2-f861 ;;
  a2-dude-remeasurement) MODE=a2-f87 ;;
  historical-dude-commands) MODE=f4-commands ;;
esac
WORK=/kaggle/working
RUNTIME="$WORK/a234_runtime"
HYPSEEK="$WORK/HypSeek"
UNICORE="$RUNTIME/Uni-Core"
VENV="$RUNTIME/venv"
PY="$VENV/bin/python"
DATA="/kaggle/input/datasets/namchuc/hypseek-screening-full/test_datasets"
CHECKPOINT="/kaggle/input/datasets/namchuc/hypseek-vs-checkpoint/checkpoint_avg_41-50_vs.pt"
SOURCE_HYPSEEK_SHA=65520f347ac98a2cf2d6f80c64873763211248cc
SOURCE_UNICORE_SHA=ace6fae1c8479a9751f2bb1e1d6e4047427bc134
CHECKPOINT_SHA=d66859cd964e370df01d77697d517b7a5e52dbf821236a25622f326417c419d4
ESM_REV=6fbf070e65b0b7291e7bbcd451118c216cff79d8
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1

usage() {
  cat "$CODE_DIR/run_help.txt"
}

need_kaggle() {
  [[ -d "$WORK" && -d /kaggle/input ]] || {
    echo 'ERROR: Kaggle /kaggle/working and /kaggle/input required' >&2; exit 2;
  }
}

ensure_pinned_repos() {
  mkdir -p "$RUNTIME"
  if [[ ! -d "$HYPSEEK/.git" ]]; then
    [[ ! -e "$HYPSEEK" ]] || { echo 'Unexpected HypSeek directory' >&2; exit 2; }
    git clone https://github.com/jianhuiwemi/HypSeek.git "$HYPSEEK"
  fi
  if [[ ! -d "$UNICORE/.git" ]]; then
    [[ ! -e "$UNICORE" ]] || { echo 'Unexpected Uni-Core directory' >&2; exit 2; }
    git clone https://github.com/dptech-corp/Uni-Core.git "$UNICORE"
  fi
  # No checkout if already on the correct commit: guard dirty repository.
  for spec in "$HYPSEEK:$SOURCE_HYPSEEK_SHA" "$UNICORE:$SOURCE_UNICORE_SHA"; do
    local repo="${spec%%:*}" expected="${spec#*:}"
    [[ -z "$(git -C "$repo" status --porcelain)" ]] || {
      echo "Repository dirty (stop): $repo" >&2; exit 2;
    }
    if [[ "$(git -C "$repo" rev-parse HEAD)" != "$expected" ]]; then
      git -C "$repo" checkout --detach "$expected"
    fi
    [[ "$(git -C "$repo" rev-parse HEAD)" == "$expected" ]]
    [[ -z "$(git -C "$repo" status --porcelain)" ]]
    printf 'PINNED REPO PASS: %s %s\n' "$repo" "$expected"
  done
}

ensure_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install --user uv
    export PATH="$HOME/.local/bin:$PATH"
  fi
  command -v uv >/dev/null 2>&1 || { echo 'uv missing' >&2; exit 2; }
}

a1() {
  for f in a1_import_check.py a1_evidence_export.py; do
    [[ -f "$CODE_DIR/$f" ]] || { echo "Missing helper: $CODE_DIR/$f" >&2; exit 2; }
  done
  need_kaggle
  ensure_pinned_repos
  ensure_uv
  uv python install 3.11.8
  if [[ ! -x "$PY" ]]; then uv venv --python 3.11.8 "$VENV"; fi
  uv pip install --python "$PY" --no-cache --link-mode copy \
    torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
    --index-url https://download.pytorch.org/whl/cu118
  uv pip install --python "$PY" --no-cache --link-mode copy \
    numpy==1.26.4 scipy==1.15.2 pandas==2.2.3 scikit-learn==1.6.1 \
    lmdb==1.6.2 rdkit==2023.9.6 biopython==1.85 biopandas==0.5.1 \
    transformers==4.51.3 tokenizers==0.21.1 huggingface-hub==0.30.2 \
    ml-collections==1.1.0 tensorboardX==2.6.2.2 wandb==0.19.10 \
    tqdm==4.67.1 loguru==0.7.3 psutil==7.0.0 setproctitle==1.3.5

  local out="$WORK/a238_a1_export/A1_env"
  mkdir -p "$out"
  uv pip freeze --python "$PY" > "$out/requirements.txt"
  nvidia-smi > "$out/nvidia-smi.txt"
  export PYTHONPATH="$HYPSEEK:$UNICORE"
  (
    cd "$RUNTIME"
    "$PY" -B "$CODE_DIR/a1_import_check.py"
  ) > "$out/import_test.txt" 2>&1
  cat "$out/import_test.txt"
  [[ "$(git -C "$HYPSEEK" rev-parse HEAD)" == "$SOURCE_HYPSEEK_SHA" ]]
  [[ "$(git -C "$UNICORE" rev-parse HEAD)" == "$SOURCE_UNICORE_SHA" ]]
  [[ -z "$(git -C "$HYPSEEK" status --porcelain)" ]]
  [[ -z "$(git -C "$UNICORE" status --porcelain)" ]]
  "$PY" -B "$CODE_DIR/a1_evidence_export.py"
  sha256sum "$WORK/a238_hypseek_a1_evidence.zip"
  echo 'SAVE THIS ZIP OUTSIDE KAGGLE BEFORE RESET; no benchmark was run.'
}

a2_inha() {
  need_kaggle
  [[ -x "$PY" ]] || { echo 'Run bash run.sh a1 first' >&2; exit 2; }
  for f in inha_smoke_runner.py inha_smoke_preflight.py \
    inha_strict_state_guard.py inha_prepare.py inha_verify.py; do
    [[ -f "$CODE_DIR/$f" ]] || { echo "Missing companion runner $CODE_DIR/$f" >&2; exit 2; }
  done
  ensure_pinned_repos
  [[ -f "$CHECKPOINT" && -d "$DATA/DUD-E/inha" ]] || {
    echo 'Attach official VS checkpoint and screening-full Kaggle datasets' >&2; exit 2;
  }
  [[ "$(stat -c%s "$CHECKPOINT")" == 1555412457 ]]
  echo "$CHECKPOINT_SHA  $CHECKPOINT" | sha256sum -c -
  export HF_HOME="$RUNTIME/hf-cache"
  export HF_HUB_CACHE="$HF_HOME/hub"
  export HF_HUB_OFFLINE=0
  export TRANSFORMERS_OFFLINE=0
  export CUDA_VISIBLE_DEVICES=0
  export PYTHONPATH="$CODE_DIR:$HYPSEEK:$UNICORE"
  export DATA RUNTIME ESM_REV

  "$PY" -B "$CODE_DIR/inha_prepare.py"

  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export PYTHONDONTWRITEBYTECODE=1
  unset TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE || true
  local run_id="inha_smoke_$(date -u +%Y%m%dT%H%M%SZ)"
  local log_dir="$WORK/a235_runner_logs" results_dir="$WORK/a235_gpu_smoke_results/$run_id"
  mkdir -p "$log_dir"
  echo "GPU inference will run ONLY one target: DUD-E/inha, run_id=$run_id"
  (
    cd "$RUNTIME"
    "$PY" -B "$CODE_DIR/inha_smoke_runner.py" --execute --run-id "$run_id"
  ) 2>&1 | tee "$log_dir/$run_id.log"
  [[ -f "$results_dir/a235_smoke_report.json" ]]
  export RUN_ID="$run_id"
  "$PY" -B "$CODE_DIR/inha_verify.py"
  echo 'SAVE EVIDENCE OUTSIDE KAGGLE BEFORE RESET. A2 102-target benchmark NOT RUN.'
}

case "$MODE" in
  help|--help|-h) usage ;;
  a2-record)
    # Display the preserved calls with their evidence status. Never evaluate notebook text.
    cat "$CODE_DIR/command_record.md" "$CODE_DIR/additional_provenance.md"
    ;;
  f4-commands) cat "$CODE_DIR/historical_dude_70_commands.txt" ;;
  a2-final-record) cat "$CODE_DIR/final_commands.txt" ;;
  a2-f83|a2-f87)
    need_kaggle
    if [[ "$MODE" == a2-f83 ]]; then SESSION=F83; else SESSION=F87; fi
    /usr/bin/python3 -B "$CODE_DIR/stage_final_run.py" "$SESSION"
    cd /kaggle/working
    /usr/bin/python3 -u -B /kaggle/working/measure.py
    ;;
  a2-f85)
    need_kaggle
    /usr/bin/python3 -B "$CODE_DIR/stage_final_run.py" F85
    cd /kaggle/working
    /usr/bin/python3 -u /kaggle/working/F85/measure85.py
    ;;
  a2-f861)
    need_kaggle
    /usr/bin/python3 -B "$CODE_DIR/stage_final_run.py" F861
    cd /kaggle/working
    /usr/bin/python3 -u -B /kaggle/working/F86/measure86.py
    ;;
  a1) a1 ;;
  a2-inha) a2_inha ;;
  *) echo "Unknown mode: $MODE" >&2; usage; exit 2 ;;
esac
