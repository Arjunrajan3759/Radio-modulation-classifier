# SPECS.md — RadioProof

Human-owned. Codex must not edit numbers or definitions here without explicit human approval.

## 1. Purpose and the claim ladder

Train a small 1D CNN that classifies radio modulation (RadioML 2016.10a), prune it structurally, export it as INT8, run it in Lean 4, and **prove that no accumulator overflows**.

Allowed claims, in order of strength. The README may only state a claim whose tests have passed.

| # | Claim | Needs |
|---|---|---|
| C1 | "Smallest network found by this pruning procedure that stays within 3 pts of baseline" | P7 |
| C2 | "A Lean implementation of the INT8 network is bit-exact with the Python integer reference on 1000 test vectors" | P5 |
| C3 | "For every INT8 input, every partial sum in every MAC of this model fits in INT32 (Lean-checked)" | P6/P8 |
| C4 | "The tightest signed accumulator width proven safe per layer is B bits" | P6/P8 |
| C5 | "Layer 1's bound is tight: an input exists that reaches it" | T6.7 |

**Never claim:** a true minimum network; accuracy on real radio signals; correctness of the Python training code; correctness of the Python-to-Lean export (that is the trusted boundary, see ARCH.md section 6); safety of floating-point execution.

## 2. Dataset

- RadioML 2016.10a, file `RML2016.10a_dict.pkl` (about 640 MB) in the project root. Do not move, rename or modify it.
- Python pickle: dict keyed by `(modulation:str, snr:int)` with values of shape `(1000, 2, 128)`. Load with `pickle.load(f, encoding="latin1")`.
- Expected: 11 modulations (8PSK, AM-DSB, AM-SSB, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK, WBFM), 20 SNRs (-20 to +18 dB, step 2), 220 keys, 220,000 samples. Verify in Phase 0; stop and report if different.
- Rows are I and Q, 128 time samples each. The data is synthetic.
- Check the dataset license before any redistribution. Never commit the data.

## 3. Splits and metrics

- **Split:** stratified per `(mod, snr)` key, 600 train / 200 val / 200 test, fixed seed `1337`. Totals 132,000 / 44,000 / 44,000. Split indices are saved to `data/processed/split.npz`.
- **Overall accuracy:** top-1 over all samples of a split.
- **Pruning metric P:** mean top-1 accuracy over samples with SNR >= 0 dB (SNR in {0, 2, ..., 18}; 22,000 samples per split). All pruning decisions use **val**. Test is only for reporting.
- **Per-SNR accuracy table:** accuracy for each of the 20 SNRs.
- Test metrics are computed after selection and are never used to choose anything.

## 4. Float model (baseline architecture)

Defaults below. Codex may change channel counts only in Phase 2, and must record the change and reason in `results/ASSUMPTIONS.md`.

```
input  (2, 128)
Conv1d(2 -> 32, k=5, pad=2)  + BN + ReLU + MaxPool(2)    # (32, 64)
Conv1d(32 -> 32, k=5, pad=2) + BN + ReLU + MaxPool(2)    # (32, 32)
Conv1d(32 -> 32, k=3, pad=1) + BN + ReLU + MaxPool(2)    # (32, 16)
Flatten (channel-major)                                   # 512
Linear(512 -> 32) + ReLU
Linear(32 -> 11)                                          # logits
```

About 25k parameters (25,248 weights plus biases and BN). Rules: no dropout layers that change inference graph (dropout in training only is fine), no residual connections, no softmax in the exported graph, no layer other than those listed. Training: Adam, cross-entropy, CPU only. Epoch count is set from measured epoch time (see TESTS T2.2).

Expected difficulty (from memory of published small-CNN results; **not a requirement**): overall accuracy roughly in the 50-60% range, low SNRs near chance, confusion between AM-DSB/WBFM and between QAM16/QAM64. Do not tune to hit a number.

## 5. Pruning spec

- Structured: remove whole conv filters and hidden Linear neurons. Physically rebuild a smaller model after each step (no masks in the final model).
- Importance: L1 norm of each filter's (or neuron's) weights, computed after the last fine-tune.
- Each step: remove 10% (rounded up, at least 1) of the remaining units of each prunable layer, keeping at least 4 per layer. The last Linear (11 outputs) is never pruned.
- After each step: fine-tune 3 epochs, Adam, LR 1e-3 cosine to 1e-4. Evaluate P and overall accuracy on val.
- Baseline reference: **P0** = P of the float baseline on val.
- Accept a step if `P >= P0 - 3.0` (absolute percentage points). On first failure, retry that step once with 10 epochs of fine-tuning. If it still fails, stop.
- **Selected model** = last accepted step. Call it "smallest found", never "minimum".
- Record per step: channel counts, params, MACs, val P, val overall, and (after selection) test P and test overall.

## 6. INT8 numeric spec (the contract between Python and Lean)

All arithmetic after input quantization is integer. No floats in the reference.

- **BN folding:** fold every BatchNorm into the preceding conv weights/bias before quantization.
- **Input quantization:** `x_q = clamp(round(x / s_in), -128, 127)` (int8). `s_in` is one global scalar computed from the **train split only** as `p99.9(|x|) / 127`.
- **Weights:** symmetric per-tensor int8, range [-127, 127]. Bias: int32, scale `s_in_layer * s_w`.
- **Zero point:** 0 everywhere (symmetric). Conv padding inserts 0.
- **Accumulator (the thing being proved):** `acc_j = b_j + sum_i w_ji * x_i`, summed in a fixed order (input channel outer, kernel position inner for conv; index order for dense). Mathematical integers in Lean/Python-int. The claim is that every **prefix** of this sum (starting from `b_j`) lies in the accumulator range.
- **Requantization (hidden layers):** `y = clamp(floor((acc * M + 2^(sh-1)) / 2^sh), 0, 127)`, with `M` a positive int32 multiplier, `sh` in [8, 40], and `acc * M` computed in int64 (floor division by a positive power of two, i.e. arithmetic shift). This folds ReLU into the clamp at 0. Hidden activations are therefore in [0, 127].
- **MaxPool(2):** elementwise max over int8 pairs.
- **Final layer:** raw int32 accumulators are the logits; prediction is argmax (lowest index wins ties).
- **Quantization accuracy gate:** INT8 val P must be within 1.0 point of the float val P, and overall within 1.5 points. Post-training quantization first. If that fails, report; QAT is a stretch (S2) needing human approval.

## 7. Lean proof spec

- Lean 4, toolchain pinned in `lean/lean-toolchain`. Core only (no Mathlib) unless the human approves.
- **Input box assumption:** layer-1 inputs range over all of [-128, 127]. Hidden-layer inputs range over [0, 127]. This is a sound over-approximation: the bound holds for every input in the box, including ones the real earlier layers can never produce. Say so in the README.
- **General theorem (proved once, for arbitrary weights):** if each `x_i` is in `[lo, hi]`, then every prefix sum `b + sum_{i<k} w_i x_i` lies in `[b + sum_{i<k} minTerm(w_i), b + sum_{i<k} maxTerm(w_i)]`, where `minTerm w = min(w*lo, w*hi)` and `maxTerm w = max(w*lo, w*hi)`.
- **Checker (computed per model):** for each neuron compute the extreme prefix bounds over all k, and check they lie in a target range `[-2^(B-1), 2^(B-1)-1]`.
- **Soundness theorem:** checker returns `true` implies no overflow for every input in the box.
- **Per-model theorems:** `layer<K>_int32_safe : checkLayer ... = true`, discharged by kernel computation (`decide` / `rfl`) if Phase 3 shows it is feasible.
- **Proven width:** per layer, the smallest B for which the check passes (max over neurons). Report B alongside the INT32 result.
- **Also checked (required):** requantization product `acc * M` fits in int64 for every neuron, using the proven acc bounds.
- **Allowed axioms:** `propext`, `Classical.choice`, `Quot.sound`. No `sorry`. `Lean.ofReduceBool` (from `native_decide`) is **not** allowed unless the human approves it in the Phase 3 decision.
- **Honest baseline:** with INT8 x INT8 products and fan-in under 1000, INT32 is almost certainly safe with a huge margin (about 2^31 / (127 * 128) = 132,000 terms before overflow is even possible). The interesting result is therefore C4/C5: the **minimum provable width** per layer, and how it shrinks as the network is pruned.

## 8. Deliverables

1. Python package `radioproof` (data, model, train, prune, quant, integer reference, export, CLI).
2. Lean project with generic theorems, generated per-model files, an inference runner, and per-model safety theorems.
3. `results/`: JSON metrics, per-SNR tables, pruning trajectory table and plots, proof-width table, observed-vs-proven width plot.
4. README with claims limited to section 1.

## 9. Success criteria

- **Minimum viable:** C2 and C3 for the baseline model (Phase 6 complete).
- **Target:** C1 to C4 for the full pruning trajectory.
- **Stretch:** C5 (tightness), S1 (BitVec 32 execution equals Int execution under the proof), S2 (QAT).

## 10. Non-goals

GPU training, other datasets, deployment to real hardware, Verilog generation, proving accuracy, proving the Python code, floating-point reasoning, Mathlib.
