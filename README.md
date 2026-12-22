# RadioProof

A small radio-modulation classifier, pruned and quantized to INT8, executed in Lean 4, with a machine-checked proof that its multiply-accumulate sums cannot overflow.

## What this project does

1. Trains a 1D CNN on [RadioML 2016.10a](https://www.deepsig.ai/datasets) (11 modulation types, SNR from -20 to +18 dB; synthetic data).
2. Prunes whole filters and neurons, retraining after each step, until validation accuracy at SNR >= 0 dB drops more than 3 points below the baseline.
3. Quantizes the networks to INT8 with a fixed integer arithmetic contract.
4. Runs the INT8 network in Lean 4 and checks it matches a Python integer reference bit for bit.
5. Proves in Lean that for **every** INT8 input, every partial sum in every MAC stays inside the accumulator range, and reports the **smallest accumulator width** that can be proven safe for each layer.

## Why the interesting result is not "INT32 is safe"

With INT8 x INT8 products and fan-in of at most 512, INT32 has a huge margin. The useful question is how narrow the accumulator can be made while still being provably safe, and how that width changes as the network is pruned. That is a chip-area question.

## Results

P is top-1 accuracy on synthetic examples at SNR ≥ 0 dB. Selection uses float validation P.

| Model | Parameters | MACs per input | Float validation P | Float test P | INT8 validation P |
|---|---:|---:|---:|---:|---:|
| Baseline | 25,579 | 483,680 | 82.47% | 82.48% | 82.30% |
| Smallest found (step 7) | 4,470 | 89,791 | 80.76% | 80.75% | 80.34% |

The selected model uses 82.52% fewer parameters and 81.44% fewer MACs per input.

| Signed bits per layer | Conv1 | Conv2 | Conv3 | Dense1 | Dense2 |
|---|---:|---:|---:|---:|---:|
| Baseline, proven | 18 | 20 | 19 | 21 | 18 |
| Baseline, observed on validation | 17 | 19 | 17 | 19 | 16 |
| Selected, proven | 18 | 20 | 18 | 21 | 17 |
| Selected, observed on validation | 18 | 18 | 17 | 19 | 16 |

Across 9 checkpoints, the longest clean Lean build took 118.96 seconds. Python and Lean agreed on all 99,000 logits across these runs.

[All checkpoints](results/trajectory.csv) · [Accuracy](results/params_vs_val_p.png) · [Proven widths](results/proven_width_vs_channels.png) · [Observed widths](results/observed_vs_proven.png)

## What "proved" means here

| Component | Evidence or assumption |
|---|---|
| Lean kernel and core library | Trusted |
| Generic bounds and per-model prefix safety | Kernel-checked proofs |
| Inputs to each dot product | First layer [-128, 127], later layers [0, 127] |
| Lean inference and Python weight export | Tested against the integer reference on 1000 vectors per model. Export remains trusted. |
| Training, pruning, calibration and quantization | Trusted code with empirical tests |
| Floating-point behavior | Outside the proof |

The proof starts at the bias and includes every partial sum. The boxes allow combinations that may never occur together in a real activation tensor. Observed widths therefore describe validation data only. The widths above are the smallest signed widths certified by the box checker.

“Smallest found” refers to the checkpoints visited by this pruning procedure. The terminal rejected checkpoint is included in the plots. Accuracy on synthetic data does not establish accuracy on real radio signals.

## Reproduce

Use Windows PowerShell, Git, CPU Python 3.13.7 and elan with the toolchain pinned in `lean/lean-toolchain`. From a fresh checkout, place the trusted DeepSig file `RML2016.10a_dict.pkl` in the repository root. Pickle can execute code. Obtain the dataset separately and follow its license.

### Smoke run

The initial integrity check reads the whole dataset. Preparation retains five percent of each split. Training and fine-tuning each run for one epoch. The Lean builds check the smoke baseline and a pruned model in isolation. The synthetic scaling experiment is a separate design study. Its recorded evidence is checked by the test suite.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -e .
if ($LASTEXITCODE) { throw "Installation failed" }
$env:Path = "$HOME\.elan\bin;$env:Path"
foreach ($stage in 'verify-data','prepare','train','export','export-lean','bounds','prune','trajectory') {
    .\.venv\Scripts\python.exe -m radioproof.cli --smoke $stage
    if ($LASTEXITCODE) { throw "Failed $stage" }
}
.\.venv\Scripts\python.exe -m radioproof.cli --smoke report
```

Inspect `artifacts/int8/smoke/report.json`. Smoke accuracy is excluded from model selection and published results.

### Full run

After the smoke run, use the same environment. Full training and pruning replace local checkpoints and measurements. The training schedule depends on CPU timing, so a new run may produce different results. Review any changed numbers against the generated reports before updating the tables.

```powershell
foreach ($stage in 'prepare','train','export','export-lean','bounds','prune','trajectory') {
    .\.venv\Scripts\python.exe -m radioproof.cli $stage
    if ($LASTEXITCODE) { throw "Failed $stage" }
}
.\.venv\Scripts\python.exe -m pytest
Push-Location lean
try { lake build } finally { Pop-Location }
.\.venv\Scripts\python.exe -m radioproof.cli report
```

The report command checks the published tables, claims and repository contents. The full trajectory compiles each checkpoint in a separate clean Lean project. The top-level Lake target builds the baseline.

## Repository map

See the [architecture](ARCH.md), [specification](SPECS.md), [phase plan](PHASES.md) and [acceptance tests](TESTS.md).

## Acknowledgments

DeepSig and the RadioML authors O'Shea and West provided the dataset. The Lean FRO and community develop Lean.
