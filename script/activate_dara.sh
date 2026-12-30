#!/usr/bin/env bash
# Source this file after activating the DARA Python environment.

dara_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [ -f "$dara_root/.env" ]; then
  source "$dara_root/.env"
fi

dara_module_paths="$dara_root/gaussiansplatting/submodules/diff-gaussian-rasterization:$dara_root"
case "${PYTHONPATH:-}" in
  "$dara_module_paths"|"$dara_module_paths":*) ;;
  *) export PYTHONPATH="$dara_module_paths${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
unset dara_root dara_module_paths
