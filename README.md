# NutShellGPU Queued Tiles

Code and research artifact for **From Scalar Interpretation to Queued Tiles: Accelerating CNN Inference in NutShellGPU FuncSim**.

[Read the paper (PDF)](paper/paper.pdf) · [LaTeX source](paper/main.tex)

**Author:** Cui Wenjun · College of Computer Sciences, UCAS · cuiwenjun26@mails.ucas.ac.cn

The frozen implementation achieves **96.52% MNIST accuracy** and a **0.462971037 ms fastest-decile mean per complete 10,000-image request** in the archived experiment. This is CPU execution of a GPU functional simulator on an Intel Xeon Platinum 8580 in an H20 server, not CUDA inference or a measured RTL latency. The original IDX file is reopened and read for every request. File pages and process state are warmed; all scores and classes are produced.

## What is included

- `patch.cpp`, `nutshell/`, `include/`, `src/`: complete inference driver, TILE emitter/runtime, input queues and model packing.
- `third_party/nutshellgpu-optimized/`: extended NTAS1 decoder, FuncSim, contiguous simulated storage and scalar/vector/AMX operator implementations.
- `model/stride-32-aug/`: final 2,682-parameter FP32 weights and calibration metadata.
- `model/training-teacher/`, `tools/train_model.py`: optional model-training dependencies and training/export implementation. No retraining is needed to reproduce inference.
- `ablation/teacher/`: unchanged teacher simulator source needed by the matching baseline.
- `ablation/`: baseline adapter, staged variants and the cumulative comparison driver.
- `tools/linear_reference.py`, `tools/check_run.py`, `tests/check_request.py`: independent numerical reference, exact-output checks and input perturbation tests.
- `formal/`, `config/final.json`: complete-request measurement and frozen scheduling configuration.
- `paper/`: LaTeX, PDF, five figures, eight tables, final measurement records and the same-model ablation records.

The numerical/inference source is copied from the frozen implementation. Publication changes relocate build/run paths and organize artifacts; the archived numbers were not remeasured during publication. Unused compatibility/operator branches remain in the full source, but only the final path and its ablations are reported in the paper. Historical tuning logs and datasets are not distributed.

## Requirements

For the measured fast path: Linux x86-64, GCC 11.4 or compatible C++17 compiler, AVX-512/VNNI/AMX INT8 CPU support and Linux AMX permission support. Two distinct physical cores are used: one performs **all** inference and can assist reads; the other only reads input. There is one FuncSim context.

Python 3 and NumPy are used for independent validation and PGO profile generation. PyTorch is needed only for optional model training. LaTeX (`acmart`) is needed only to rebuild the paper; Matplotlib/NumPy are optional for regenerating plots.

Obtain the official handwritten MNIST IDX files separately and set a local data directory containing `t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`, `train-images-idx3-ubyte`, and `train-labels-idx1-ubyte`. The repository does not use Fashion-MNIST.

## Build and validate

Run commands from the repository root. Replace the example data location with your local directory:

```sh
export MNIST_DIR=/path/to/mnist
bash build-patch.sh build/native
mkdir -p runs
OPENBLAS_NUM_THREADS=1 python3 tools/linear_reference.py \
  model/stride-32-aug/weights.raw model/stride-32-aug/calibration.json \
  "$MNIST_DIR/t10k-images-idx3-ubyte" "$MNIST_DIR/t10k-labels-idx1-ubyte" \
  runs/independent-reference.json
```

The expected reference has 9,652 correct predictions and matches `evidence/stride-32-aug-ref.json`. For a complete formal group (preflight, exact outputs, reversed/changed inputs, malformed-input rejection, 100 warm-ups and 10,000 measured requests):

```sh
python3 formal/run_selected.py config/final.json build/native/patch \
  "$MNIST_DIR" runs/native-formal --mode feed
```

Use a new output-directory name for each run. The archived CPU IDs are 118 (compute) and 76 (reader). On another host, edit indices 6 and 7 of `shape` in a copy of `config/final.json` to an available pair of distinct physical cores, then pass that copy. Other fields preserve the paper's queue/operator settings. The `shape` array is the authoritative input to the existing runner; top-level fields are descriptive.

## Profile-guided build

The preserved profile recipe uses two disjoint slices of the **training** set and verifies numerical outputs. It exercises multiple internal paths to collect compiler profiles; the paper's deployment remains the fixed final configuration.

```sh
bash build-patch.sh build-pgo pgo-generate
OPENBLAS_NUM_THREADS=1 NUT_IO_CPU=76 taskset -c 118 python3 tools/train_pgo.py \
  "$MNIST_DIR/train-images-idx3-ubyte" "$MNIST_DIR/train-labels-idx1-ubyte" \
  --numpy-python python3 --exe ./build-pgo/patch
bash build-patch.sh build-pgo pgo-use
python3 formal/run_selected.py config/final.json build-pgo/patch \
  "$MNIST_DIR" runs/pgo-formal --mode feed
```

Keep the same compiler and build directory for profile generation and use. Host load, filesystem/cache state, CPU selection, compiler and profiles affect elapsed time; rebuilding is not a guarantee of the archived numerical timing score.

## Same-model cumulative comparison

First produce a checked reference through the formal runner above. Then build and run the comparison:

```sh
bash ablation/build_remote.sh
export NUT_ABLATION_REFERENCE="$PWD/runs/pgo-formal/reference"
export NUT_PGO_EXECUTABLE="$PWD/build-pgo/patch"
export COMPUTE_CPU=118 READER_CPU=76
bash ablation/build_pipeline.sh
```

`build_pipeline.sh` compiles the non-PGO pipeline and starts three rotated-order rounds, each with 12 warm-ups and 48 timed complete requests per stage. Results are under `ablation/results/`. T0 uses unchanged teacher simulator code with a workload adapter; interstage conversion and argmax in that adapter are timed. T0→T1 is a bundled backend change, including intermediate transfers and a vector-to-scalar preparation change. T1–T6 then enable the documented cumulative mechanisms. The final ablation statistics and formal fastest-decile score are separate measurement groups.

## Recheck the supplied results and paper

No server or dataset is needed to verify the archived measurement tables:

```sh
python3 paper/tools/verify.py
# Optional plot regeneration:
python3 paper/tools/plot_analysis.py
# PDF compilation with a current TeX Live installation:
cd paper
latexmk -pdf main.tex
```

## Optional training

The inference artifact includes the trained weights. To train the same 32-hidden-unit architecture using the supplied training teacher:

```sh
OPENBLAS_NUM_THREADS=1 python3 tools/train_model.py "$MNIST_DIR" runs/retrained-model \
  --stride-three --hidden 32 --augment --teacher model/training-teacher
```

This is optional and does not overwrite the frozen weights. Training-library versions can affect reproducibility; use the supplied final weights for the paper's exact numerical contract.

## Attribution and licenses

NutShellGPU originates from [the course repository](https://gitee.com/gpuap/nutshellgpu). This project preserves the upstream MulanPSL-2.0 license and source attribution; its extensions and publication helpers are distributed under that license. The vendored JSON library retains its MIT license in `third_party/JSON-LICENSE.MIT`. See `NOTICE.md` for component boundaries. Source provenance identifiers are retained in machine-readable metadata for reproducibility, not printed in the paper.
