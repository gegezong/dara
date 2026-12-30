#!/usr/bin/env bash
set -euo pipefail

# One small dispatcher for the four maintained DARA examples.
# It deliberately forwards all optional flags to the underlying entrypoint.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

usage() {
    cat <<'EOF'
Usage:
  examples/run_example.sh localization <bundle> <output> [extra paper-eval flags]
  examples/run_example.sh segmentation <scene> <text target> [extra dara_run flags]
  examples/run_example.sh removal      <scene> <text target> [extra dara_run flags]
  examples/run_example.sh recolor      <scene> <text target> <color> [extra dara_run flags]

Examples:
  examples/run_example.sh localization logs/dara_paper/ramen/bundle logs/dara_paper/ramen/localization
  examples/run_example.sh segmentation figurines "elephant toy" --force-segment
  examples/run_example.sh removal figurines "rubber duck" --threshold otsu
  examples/run_example.sh recolor figurines "toy elephant" red --preserve-sh

The segmentation, removal, and recolor commands use the maintained
applications/dara/dara_run.py frontend. They require the normal DINOv2/CLIP
runtime and a prepared Gaussian scene. This dispatcher does not run anything
unless a subcommand is supplied.
EOF
}

if [[ $# -lt 1 ]]; then
    usage >&2
    exit 2
fi

command="$1"
shift

case "$command" in
    localization)
        if [[ $# -lt 2 ]]; then
            usage >&2
            exit 2
        fi
        bundle="$1"
        output="$2"
        shift 2
        exec python script/dara_paper.py evaluate \
            --task localization --bundle "$bundle" --out "$output" "$@"
        ;;
    segmentation|removal|recolor)
        if [[ "$command" == "recolor" ]]; then
            if [[ $# -lt 3 ]]; then
                usage >&2
                exit 2
            fi
            scene="$1"
            target="$2"
            color="$3"
            shift 3
            action_args=(--action recolor --color "$color")
        else
            if [[ $# -lt 2 ]]; then
                usage >&2
                exit 2
            fi
            scene="$1"
            target="$2"
            shift 2
            if [[ "$command" == "segmentation" ]]; then
                action_args=(--action extract)
            else
                action_args=(--action delete)
            fi
        fi
        exec python applications/dara/dara_run.py \
            "$scene" "$target" "${action_args[@]}" "$@"
        ;;
    *)
        echo "Unknown example: $command" >&2
        usage >&2
        exit 2
        ;;
esac
