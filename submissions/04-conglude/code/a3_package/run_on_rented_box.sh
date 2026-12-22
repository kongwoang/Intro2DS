#!/usr/bin/env bash
# One command to run the 04-conglude checkpoint-A3 package on a box you rent yourself.
#
#   tmux new -s a3            # so a dropped SSH session does not kill the run
#   bash run_on_rented_box.sh [GPU_INDEX]
#
# Re-runnable: finished steps are skipped or re-verified against their manifests (README_RUN.md).
# It checks the box before spending anything, and stops with a reason rather than continuing.
set -euo pipefail

GPU_INDEX="${1:-0}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
mkdir -p out/sessions
LOG="out/sessions/driver_$(date -u +%Y-%m-%d_%H-%M-%S).log"

say() { printf '%s\n' "$*" | tee -a "$LOG"; }
die() { printf 'STOP: %s\n' "$*" | tee -a "$LOG" >&2; exit 1; }

say "=== 04-conglude A3 package | GPU_INDEX=$GPU_INDEX | $(date -u) | $HERE ==="

# ---------------- preflight ----------------
missing=()
for c in git wget tar python3 sha256sum md5sum cmp du df timeout nvidia-smi; do
    command -v "$c" >/dev/null 2>&1 || missing+=("$c")
done
if [ ${#missing[@]} -ne 0 ]; then
    die "missing commands: ${missing[*]}
On Debian/Ubuntu: apt-get update && apt-get install -y git wget tar coreutils procps"
fi

nvidia-smi -i "$GPU_INDEX" --query-gpu=name,memory.total,driver_version --format=csv,noheader \
    | tee -a "$LOG" || die "no GPU at index $GPU_INDEX (nvidia-smi failed)"
vram="$(nvidia-smi -i "$GPU_INDEX" --query-gpu=memory.total --format=csv,noheader,nounits)"
if [ "$vram" -lt 40000 ]; then
    say "WARNING: GPU $GPU_INDEX has ${vram} MiB. The shipped config reached 23.43 GiB of 23.55 on an idle 24 GB
card and still ran out of memory at batch 2 of 20. Processing will work; the training steps will probably
not. The run records the peak it reaches either way (out/A3_smoke/vram_<run>.csv). See README_RUN.md."
fi

free_gb="$(df -BG --output=avail "$HERE" | tail -n1 | tr -dc '0-9')"
say "free disk under $HERE: ${free_gb} GB"
[ "${free_gb:-0}" -ge 300 ] || die "need about 300 GB free here; found ${free_gb} GB.
The processed SB tree alone is 156 GB, plus two copies of LB processed/ (26 GB each), the raw data and the env."

ram_gb="$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo)"
say "RAM: ${ram_gb} GB | cores: $(nproc)"
[ "${ram_gb:-0}" -ge 24 ] || die "need at least ~24 GB RAM (--check-source holds 81M SMILES lines); found ${ram_gb} GB"

[ -f prev_out/code/frozen.sha256 ] || die "prev_out/code/frozen.sha256 is missing.
Unpack the whole package, including its prev_out/ directory (the A1/A2 output this run builds on)."

say "PROCESS_WORKERS is 8 in the notebook's config cell. This box has $(nproc) cores; raising it speeds up
SB parsing, which took 3 h 15 m at 8 workers. Edit the config cell before starting if you want to."

# ---------------- the notebook's own kernel ----------------
# The model runs in a conda env the notebook builds from the A1 lockfile. This venv is only for papermill
# and the handful of packages the notebook itself imports.
if [ ! -x .driver_venv/bin/papermill ]; then
    say "creating .driver_venv (papermill, ipykernel, requests, pandas)"
    python3 -m venv .driver_venv
    .driver_venv/bin/python -m pip install --quiet --upgrade pip
    .driver_venv/bin/python -m pip install --quiet papermill ipykernel requests pandas
fi
.driver_venv/bin/papermill --version | tee -a "$LOG"

# ---------------- run ----------------
say "starting papermill (also tee'd to $LOG)"
set +e
.driver_venv/bin/papermill run_a3.ipynb run_a3.executed.ipynb \
    -p GPU_INDEX "$GPU_INDEX" --log-output --no-progress-bar 2>&1 | tee -a "$LOG"
rc="${PIPESTATUS[0]}"
set -e

say "=== papermill exit=$rc ==="
if [ "$rc" -eq 0 ]; then
    say "Done. Send back out/ and run_a3.executed.ipynb."
else
    say "Stopped. The reason is the last traceback above and in $LOG.
out/ still holds everything finished so far: fix the cause and run this script again, it resumes."
fi
say "out/ is $(du -sh out 2>/dev/null | cut -f1) | timings: out/timings.json | cost: out/A3_smoke/cost_inputs.json"
exit "$rc"
