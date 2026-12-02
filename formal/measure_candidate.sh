#!/usr/bin/env bash
set -eu
# The caller freezes executable, scheduling options, physical CPU pair and geometry before launch.
exe=$1
dataset=$2
out=$3
group=$4
batch=$5
slots=$6
mkdir "$out"
model=model/stride-32-aug
img=$dataset/t10k-images-idx3-ubyte
lab=$dataset/t10k-labels-idx1-ubyte
args=("$model/weights.raw" "$model/calibration.json" "$img")
unset NUT_FORMAL_SMOKE NUT_FORMAL_REFERENCE NUT_TRAINING_PILOT
{ date -Is; uname -srmo; g++ --version | head -1; env | sort | grep '^NUT_'; taskset -pc $$;
  echo "group=$group batch=$batch slots=$slots"; sha256sum "$img" "$lab" "$model/weights.raw" "$exe"; } > "$out/environment.txt"
"$exe" "${args[@]}" "$out/reference" "$group" "$batch" persist8 "$slots" > "$out/preflight.json"
python3 tools/check_run.py evidence/stride-32-aug-ref.json "$lab" "$out/reference" > "$out/correctness.json"
python3 tests/check_request.py "$exe" "${args[@]}" "$group" "$batch" persist8 "$slots" > "$out/perturb.json"
export NUT_FORMAL_REFERENCE="$out/reference"
"$exe" "${args[@]}" "$out/official" "$group" "$batch" persist8 "$slots" > "$out/process.json"
python3 formal/score.py "$out"
