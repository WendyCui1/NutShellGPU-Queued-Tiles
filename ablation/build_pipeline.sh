#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
base=$(cd .. && pwd)
flags=(-std=c++17 -O3 -march=native -ffp-contract=off -frounding-math -pthread -Ioptimized -I"$base/nutshell" -I"$base/include" -I"$base/third_party" '-DMNIST_NUT_IMPL="paper-ablation"' '-DMNIST_NUT_CPUFLAGS="native"')
g++ "${flags[@]}" "$base/patch.cpp" "$base/nutshell/runtime.cpp" "$base/src/io.cpp" optimized/func/func_sim.cpp optimized/timing/cycle_sim.cpp -o build/pipeline
python3 run_rounds.py
