#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sim=third_party/nutshellgpu-optimized/NutShellGPU_sim
flags=(-pthread -std=c++17 -O3 -march=native -ffp-contract=off -frounding-math -I"$sim" -Inutshell -Iinclude -Ithird_party '-DMNIST_NUT_IMPL="patch5242"' '-DMNIST_NUT_CPUFLAGS="native"')
dir=${1:-patch-build}
mkdir -p "$dir"
link_flags=()
if [[ ${NUT_SPR_BUILD:-0} == 1 ]]; then
    flags+=(-march=sapphirerapids -mtune=sapphirerapids -mprefer-vector-width=512 -flto -fno-semantic-interposition)
    link_flags+=(-O3 -march=sapphirerapids -mtune=sapphirerapids -flto=1)
fi
case ${2:-} in
    pgo-generate)
        mkdir -p "$dir/counters"
        flags+=("-fprofile-generate=$PWD/$dir/counters" -fprofile-update=atomic)
        link_flags+=(-fprofile-generate)
        ;;
    pgo-use)
        flags+=("-fprofile-use=$PWD/$dir/counters" -Werror=missing-profile -Werror=coverage-mismatch)
        if [[ ${NUT_SPR_BUILD:-0} == 1 ]]; then link_flags+=("-fprofile-use=$PWD/$dir/counters"); fi
        ;;
esac
if [[ ${2:-} == scalar ]]; then flags+=(-DNUT_QUANT_SCALAR); fi
if [[ ${2:-} == profile ]]; then flags+=(-DNUT_STAGE_CLOCK); fi
if [[ ${2:-} == paired ]]; then flags+=(-DNUT_Q4_ROW_PAIR); fi
for s in "$sim"/{func/func_sim,timing/cycle_sim}.cpp nutshell/runtime.cpp src/io.cpp patch.cpp; do
    g++ "${flags[@]}" -c "$s" -o "$dir/$(basename "$s" .cpp).o"
done
g++ -pthread "${link_flags[@]}" "$dir"/{func_sim,cycle_sim,runtime,io,patch}.o -o "$dir/patch"
