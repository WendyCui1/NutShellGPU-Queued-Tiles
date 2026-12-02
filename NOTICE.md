# Attribution

The NutShellGPU simulator and NTAS1 instruction definitions are derived from the course project by Di Zhao, Tonghui Ming and its contributors: https://gitee.com/gpuap/nutshellgpu . The original MulanPSL-2.0 license is preserved at the repository root and with vendored components.

`ablation/teacher/` contains the unmodified simulator subset used by the paper's baseline. `third_party/nutshellgpu-optimized/` contains the extended functional implementation. TILE execution is a host functional backend; this artifact does not provide a corresponding TILE RTL implementation.

Inference extensions, model-processing/input-pipeline code, experimental adapters and the manuscript were prepared by Cui Wenjun with OpenAI Codex assistance. The final model weights and a dependent training teacher are provided for reproduction. Official MNIST datasets are not included.

`third_party/json.hpp` is nlohmann/json and is covered by `third_party/JSON-LICENSE.MIT`.
