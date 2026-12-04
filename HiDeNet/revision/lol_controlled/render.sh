#!/usr/bin/env bash
# Render the controlled-comparison configs for one machine.
# usage: render.sh <PRIVATE_ROOT> <DEVICE: cpu | cuda:0> <GPU_BUDGET_HOURS> [OUTPUT_DIR]
set -euo pipefail
root=$(realpath "$1"); device=$2; budget=$3
out=${4:-$root/lol_controlled/configs}
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
for name in pairlie_original.yml hidenet_full.yml runner.json.template; do
  sed -e "s#<PRIVATE_ROOT>#$root#g" -e "s#<DEVICE>#$device#g" -e "s#<GPU_BUDGET_HOURS>#$budget#g" \
    "$here/$name" > "$out/${name%.template}"
done
echo "$out/runner.json"
