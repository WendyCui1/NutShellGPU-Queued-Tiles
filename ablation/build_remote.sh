#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
base=$(cd .. && pwd)
if [ ! -d optimized ]; then cp -a "$base/third_party/nutshellgpu-optimized/NutShellGPU_sim" optimized; fi
python3 - <<'PY'
from pathlib import Path
p=Path('optimized/func/host_int8.inc');s=p.read_text();s=s.replace('static bool host_matrix_tiles() {','static bool host_matrix_tiles() {\n#ifdef NUT_DISABLE_AMX\n    return false;\n#endif',1);p.write_text(s)
PY
mkdir -p build results
flags=(-std=c++17 -O3 -march=native -ffp-contract=off -frounding-math -pthread)
g++ "${flags[@]}" -Iteacher/NutShellGPU_sim -I. teacher.cpp teacher/NutShellGPU_sim/func/func_sim.cpp -o build/teacher
printf 'teacher built\n'
for variant in scalar noamx native; do
 extra=()
 if [ "$variant" = scalar ]; then extra+=(-DNUT_QUANT_SCALAR); fi
 if [ "$variant" = noamx ]; then extra+=(-DNUT_DISABLE_AMX); fi
 g++ "${flags[@]}" "${extra[@]}" -Ioptimized -I"$base/nutshell" -I"$base/third_party" -I. '-DMNIST_NUT_IMPL="paper-ablation"' '-DMNIST_NUT_CPUFLAGS="native"' tile_serial.cpp "$base/nutshell/runtime.cpp" optimized/func/func_sim.cpp optimized/timing/cycle_sim.cpp -o "build/$variant"
 printf '%s built\n' "$variant"
done
