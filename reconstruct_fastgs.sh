#!/bin/sh
set -eu

usage() {
    cat <<'EOF'
Usage: dash reconstruct_fastgs.sh [new-output-directory]
       dash reconstruct_fastgs.sh --images DIR --timestamps CSV --output DIR
                                  [--calibration FILE] [--holdout-every N] [--iterations N]
                                  [--long-edge 518|896|1280] [--preprocessing vggt|colmap]
                                  [--reconstruction fastgs|3dgs|sds-gs] [--live-preview] [--acceptance-20261201]

With no input options, reconstructs 01-daylight-tight-turn at 1.5 fps (30 frames).
In that mode the default output is runs/fastgs/YYYYMMDD-HHMMSS beside this script.
With input options, the CSV requires filename,timestamp_ns columns and the output
must be a new directory. This mode also exports a trajectory and held-out previews.

Environment variables:
  FASTGS_ITERATIONS    Training steps in the default scene mode, default 30000.
EOF
}

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

job_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
config="$job_dir/workbench_config.py"

case "${1:-}" in
    --images|--timestamps|--output|--calibration|--holdout-every|--iterations|--long-edge|--live-preview|--acceptance-20261201|--preprocessing|--reconstruction|--colmap-matching)
        vggt_python=$(python3 "$config" vggt-python)
        [ -x "$vggt_python" ] || fail "VGGT Python not found: $vggt_python. See SETUP.md."
        exec "$vggt_python" "$job_dir/offline_fastgs.py" "$@"
        ;;
    -h|--help) usage; exit 0 ;;
    -*) usage >&2; exit 2 ;;
esac
[ "$#" -le 1 ] || { usage >&2; exit 2; }

vggt_python=$(python3 "$config" vggt-python)
vggt_weights=$(python3 "$config" vggt-weights)
fastgs_repo=$(python3 "$config" fastgs-repo)
fastgs_python=$(python3 "$config" fastgs-python)
trainer="$job_dir/train_fastgs.py"
helper="$job_dir/prepare_vggt_inputs.py"
iterations=${FASTGS_ITERATIONS:-30000}

case "$iterations" in ''|*[!0-9]*) fail "FASTGS_ITERATIONS must be a positive integer." ;; esac
iterations=$(printf '%s' "$iterations" | sed 's/^0*//')
[ -n "$iterations" ] || fail "FASTGS_ITERATIONS must be a positive integer."
[ -x "$vggt_python" ] || fail "VGGT Python not found: $vggt_python"
[ -r "$vggt_weights" ] || fail "Local VGGT weights not found: $vggt_weights"
[ -x "$fastgs_python" ] || fail "FastGS Python not found: $fastgs_python"
[ -r "$fastgs_repo/render.py" ] || fail "FastGS renderer not found: $fastgs_repo/render.py"
[ -r "$trainer" ] || fail "FastGS training entry not found: $trainer"
[ -r "$helper" ] || fail "Input helper not found: $helper"

if [ "$#" -eq 1 ]; then
    mkdir -- "$1"
    run_dir=$(CDPATH= cd -- "$1" && pwd -P)
else
    . "$job_dir/run_directory.sh"
    run_dir=$(create_run_directory "$job_dir/runs/fastgs")
fi

unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}

stage() {
    label=$1
    logfile=$2
    shift 2
    printf '%s | %s\n' "$label" "$logfile"
    if "$@" > "$logfile" 2>&1; then
        return 0
    fi
    tail -n 30 "$logfile" >&2
    fail "$label failed. See $logfile"
}

printf 'Output directory: %s\n' "$run_dir"
stage "Preparing the 30 source frames" "$run_dir/prepare.log" \
    "$vggt_python" "$helper" frames "$run_dir"
stage "Estimating cameras and initial points with VGGT" "$run_dir/vggt.log" \
    "$vggt_python" "$helper" geometry "$run_dir"

cd "$fastgs_repo"
stage "Training FastGS" "$run_dir/train.log" \
    "$fastgs_python" "$trainer" -s "$run_dir/scene" -m "$run_dir/model" \
        --iterations "$iterations"

cloud="$run_dir/model/point_cloud/iteration_$iterations/point_cloud.ply"
[ -s "$cloud" ] || fail "The expected output point cloud is missing: $cloud"
printf 'Point cloud: %s\n' "$cloud"

stage "Rendering the final FastGS model" "$run_dir/render.log" \
    "$fastgs_python" render.py -m "$run_dir/model" --iteration "$iterations" --skip_test

render_dir="$run_dir/model/train/ours_$iterations"
for folder in renders gt; do
    count=$(find "$render_dir/$folder" -maxdepth 1 -type f -name '*.png' -size +0c | wc -l)
    [ "$count" -eq 30 ] || fail "Expected 30 images in $render_dir/$folder, found $count"
done
printf 'Rendered images: %s\nReference images: %s\n' "$render_dir/renders" "$render_dir/gt"
