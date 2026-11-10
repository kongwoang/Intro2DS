#!/usr/bin/env bash
set -euo pipefail
pack_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
config="${1:?Usage: bash launch.sh CONFIG STAGE [run.py arguments]}"
stage="${2:-checkpoint-a}"
if (( $# >= 2 )); then shift 2; else shift; fi
config="$(python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$config")"
if [[ "$stage" == "plan" ]]; then
  exec python3 "$pack_dir/run.py" plan
fi
mapfile -t settings < <(python3 -c '
import json,pathlib,sys
c=json.load(open(sys.argv[1])); root=pathlib.Path(c["work_root"]).expanduser().resolve()
t=json.load(open(pathlib.Path(sys.argv[2])/"bootstrap-tool.json"))
for value in (str(root/"tools"),str(root/c["paths"]["environment"]),t["url"],t["sha256"]): print(value)
' "$config" "$pack_dir")
tool_dir="${settings[0]}"
environment_dir="${settings[1]}"
mkdir -p "$tool_dir"
manager="$tool_dir/micromamba"
if [[ ! -f "$manager" ]]; then
  curl --fail --location --retry 3 "${settings[2]}" --output "$manager.download"
  printf '%s  %s\n' "${settings[3]}" "$manager.download" | sha256sum --check
  mv -- "$manager.download" "$manager"
  chmod +x "$manager"
fi
printf '%s  %s\n' "${settings[3]}" "$manager" | sha256sum --check
export MAMBA_ROOT_PREFIX="$tool_dir/mamba-root"
if [[ "$stage" == "setup" || "$stage" == "checkpoint-a" ]]; then
  python3 "$pack_dir/run.py" setup --config "$config" --manager "$manager"
fi
if [[ "$stage" != "setup" ]]; then
  exec "$environment_dir/bin/python" "$pack_dir/run.py" "$stage" --config "$config" --manager "$manager" "$@"
fi
