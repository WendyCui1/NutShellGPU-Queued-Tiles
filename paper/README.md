# NutShellGPU manuscript

English ACM-format manuscript, with five vector figures (three architecture diagrams and two analysis figures), cumulative same-model ablations, and an appendix describing the deployed configuration.

## Build

Upload the contents to an Overleaf project and select `main.tex` as the main document. Select pdfLaTeX with a current TeX Live distribution. Alternatively, run locally:

```sh
latexmk -pdf main.tex
```

Tectonic can also compile the document:

```sh
tectonic main.tex
```

The required LaTeX class is `acmart`; the bibliography style is `ACM-Reference-Format`. All included figure PDFs are supplied. SVG versions are provided for editing; the manuscript itself uses PDF assets.

## Measurements

Two experiments are deliberately kept separate:

- Frozen deployment: 100 warm-up requests and 10,000 measured requests; fastest-decile mean **0.462971037 ms per 10,000 images**, accuracy **96.52%**.
- Same-model cumulative comparison: three rounds, each with 12 warm-ups and 48 measured requests per stage. The reported summary is the median of the three round medians. The paper reports speedups relative to the teacher baseline within this comparison; its teacher-to-frozen ratio is **1,445.2×**. Absolute times remain in the supplied CSV and JSON records and are not substituted for the formal score.

Both use complete original-IDX-to-output requests on the host CPU. AMX and VNNI implement host arithmetic inside functional-simulator operations. These are not CUDA or fabricated-GPU latency results.

The baseline uses unchanged teacher simulator source plus a workload adapter for the deployed quantized model. Interstage conversion and classification occur in the adapter and are included in the timer. Stages are cumulative implementation bundles, not independent causal measurements of every individual optimization. The direct-dispatch bundle has a small mixed effect; PGO is slightly slower in this comparison. These results are retained in the manuscript.

## Contents

- `main.tex`: paper body and figure placement.
- `hardware-appendix.tex`: final host, guest and queue parameters.
- `references.bib`: bibliography.
- `figures/`: vector figure assets.
- `tables/`: generated ablation table and discussion.
- `evidence/`: final measurements, cumulative comparison records, and correctness summaries.
- `tools/summarize.py`: regenerate the cumulative table from CSV records.
- `tools/verify.py`: validate records, reported final statistics and source-package structure.

Regenerate and validate with Python 3 (standard library only):

```sh
python3 tools/summarize.py
python3 tools/verify.py
```

No datasets, weights, test-set predictions, credentials, source fingerprints, or retired-method experiment records are included in this manuscript package. The evidence files support the numerical report; they are not a substitute for the simulator's separate runnable source distribution.

## Added analysis figures

- Figure 4: teacher-relative speedup (explicit logarithmic scale) and incremental time reductions. Three round-level results are displayed as points; they are not confidence intervals.
- Figure 5: a central-window histogram and full-range empirical CDF of all 10,000 frozen requests. The histogram states its overflow count; the CDF includes all outliers.

The old final-normalized relative-time column was removed to avoid confusing a dimensionless ratio such as 0.995 with milliseconds. The formal score remains 0.462971037 ms per 10,000 images.

To regenerate the analysis figures, install `matplotlib` and `numpy`, then run:

```sh
python3 tools/plot_analysis.py
```

The existing PDF figures can be compiled into the paper without Python or plotting dependencies.
