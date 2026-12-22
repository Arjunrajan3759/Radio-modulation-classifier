# RadioProof

A small radio-modulation classifier, pruned and quantized to INT8, executed in Lean 4, with a machine-checked proof that its multiply-accumulate sums cannot overflow.

> **Status: in progress.** Sections marked `TBD` are filled in Phase 9 from `results/*.json` only. Nothing here is a result until a script wrote it.

## What this project does

1. Trains a 1D CNN on [RadioML 2016.10a](https://www.deepsig.ai/datasets) (11 modulation types, SNR from -20 to +18 dB; synthetic data).
2. Prunes whole filters and neurons, retraining after each step, until validation accuracy at SNR >= 0 dB drops more than 3 points below the baseline.
3. Quantizes the networks to INT8 with a fixed integer arithmetic contract.
4. Runs the INT8 network in Lean 4 and checks it matches a Python integer reference bit for bit.
5. Proves in Lean that for **every** INT8 input, every partial sum in every MAC stays inside the accumulator range, and reports the **smallest accumulator width** that can be proven safe for each layer.

## Why the interesting result is not "INT32 is safe"

With INT8 x INT8 products and fan-in of at most 512, INT32 has a huge margin. The useful question is how narrow the accumulator can be made while still being provably safe, and how that width changes as the network is pruned. That is a chip-area question.

## Results

`TBD` — filled in Phase 9.

| Item | Value |
|---|---|
| Baseline val / test accuracy at SNR >= 0 dB | TBD |
| Smallest network found (within 3 pts) | TBD |
| Parameters: baseline to selected | TBD |
| Proven minimum accumulator width per layer (baseline) | TBD |
| Proven minimum accumulator width per layer (selected) | TBD |
| Lean build time for the proofs | TBD |

## What "proved" means here

| Component | Status |
|---|---|
| Generic bound theorems (any weights) | proved in Lean |
| Per-model "no overflow" theorems | proved in Lean (kernel-checked) |
| Lean forward pass equals Python integer reference | tested on 1000 vectors, not proved |
| Python-to-Lean weight export | tested, not proved |
| Training, pruning, quantization code | tested, not proved |

Assumptions and limits:
- The bound holds for all inputs in the INT8 box (layer 1) and the [0, 127] box (hidden layers). Deeper layers' bounds can be looser than what real data produces; the repo reports observed versus proven widths.
- The model is "smallest found" by this pruning procedure, not a proven minimum.
- The proof says nothing about accuracy or floating-point behavior.
- RadioML 2016.10a is synthetic; results do not transfer automatically to real radio signals.

## Reproduce

`TBD` — final commands added in Phase 9 (each stage has a `--smoke` mode).

Requirements: Windows or Linux, Python 3.10+, Lean 4 (via elan), CPU only. The dataset is not included; download RadioML 2016.10a yourself and place `RML2016.10a_dict.pkl` in the project root. Note the dataset's license terms.

## Repository map

See [ARCH.md](ARCH.md). Specs: [SPECS.md](SPECS.md). Plan: [PHASES.md](PHASES.md). Tests: [TESTS.md](TESTS.md).

## Acknowledgments

RadioML dataset by DeepSig (O'Shea and West). Lean 4 by the Lean FRO and community.
