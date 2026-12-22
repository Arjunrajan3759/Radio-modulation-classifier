# TESTS.md — RadioProof

Human-owned. A phase is complete only when **every** test in its gate passes. Codex must not edit thresholds, drop tests, or weaken assertions to make a gate pass. If a test fails after honest debugging, stop and report with the raw output.

Conventions:
- Python tests live in `python/tests/` and run with `pytest python/tests/phase<N>`. Lean checks run with `lake build` inside `lean/`.
- Every stage supports `--smoke` (5% of data, 1 epoch) so tests can run quickly. Gates that depend on real accuracy run in full mode only.
- Each phase writes machine-readable results to `results/phase<N>.json` and a short `results/phase<N>.md` report.

---

## Phase 0 — Environment and baseline validation

| ID | Check | Pass criterion |
|---|---|---|
| T0.1 | Python env | `import torch, numpy` works; CPU only; versions pinned in `requirements.txt` |
| T0.2 | Lean toolchain | `lean --version` matches `lean/lean-toolchain`; `lake build` succeeds on a trivial theorem |
| T0.3 | Pickle contents | 220 keys; 11 modulations; 20 SNRs from -20 to 18 step 2; every array shape `(1000, 2, 128)`; no NaN/inf |
| T0.4 | Repo hygiene | `.gitignore` excludes the pickle, `data/processed`, `artifacts`, `.lake`, venv; `git status` shows no data files |

## Phase 1 — Data pipeline and splits

| ID | Check | Pass criterion |
|---|---|---|
| T1.1 | Processed arrays | `X` shape `(220000, 2, 128)` float32; `y` and `snr` length 220000 |
| T1.2 | Split sizes | train/val/test = 132000/44000/44000; per `(mod, snr)` key exactly 600/200/200 |
| T1.3 | Disjointness | index sets are pairwise disjoint and their union is all 220000 |
| T1.4 | Determinism | two independent runs give identical SHA-256 of `split.npz` |
| T1.5 | Scale from train only | unit test: changing val/test data does not change `s_in`; `s_in` equals `p99.9(|x_train|)/127` |

## Phase 2 — Float baseline CNN

| ID | Check | Pass criterion |
|---|---|---|
| T2.1 | Architecture | matches SPECS section 4 (or a documented change); parameter count <= 40,000 |
| T2.2 | Training budget | epoch time logged; if one epoch > 10 min, stop and ask the human |
| T2.3 | Sanity floors (bug catchers) | val overall accuracy >= 0.40 and val accuracy at SNR=+18 >= 0.70. If missed by a correct implementation, **report; do not lower the floor** |
| T2.4 | Required outputs | per-SNR table (20 rows), confusion matrix at SNR=+18, saved checkpoint |
| T2.5 | Reference metric | `results/baseline.json` contains val P0, val overall, test P, test overall |
| T2.6 | Reproducible eval | reloading the checkpoint reproduces the same predictions on val |

## Phase 3 — Lean scaling spike

| ID | Check | Pass criterion |
|---|---|---|
| T3.1 | Measurements | for each option A/B/C (and D if needed) and each of the layer sizes in PHASES.md: wall time and peak memory recorded in `results/phase3.json` |
| T3.2 | Correctness on synthetic data | for random INT8 layers, the Lean check agrees with a Python calculator on the minimum width for every neuron |
| T3.3 | Negative case | a layer built to exceed a chosen width makes the Lean check return `false` / the theorem fail to build |
| T3.4 | Decision | `results/phase3_decision.md` exists, states the chosen option with numbers, and the human has approved it |

## Phase 4 — INT8 export and integer reference

| ID | Check | Pass criterion |
|---|---|---|
| T4.1 | BN folding | folded float model vs original: max abs logit difference <= 1e-4 on 1000 val samples |
| T4.2 | Ranges | weights in [-127, 127]; hidden activations in [0, 127]; `M` in (0, 2^31); `sh` in [8, 40] |
| T4.3 | Pure integer reference | `intref.py` forward pass uses integer dtypes only (a test fails if any float array enters after input quantization) |
| T4.4 | Quantization gate | INT8 val P within 1.0 pt of float val P; overall within 1.5 pts. Failure triggers the Phase 4 decision point |
| T4.5 | No-overflow observation | simulated INT32-wrapping run equals the unbounded-integer run on all val samples; max observed `|acc|` per layer recorded |
| T4.6 | Export | `model.json` validates against the schema in ARCH.md; `test_vectors.json` has 1000 vectors with logits |

## Phase 5 — Lean inference runner

| ID | Check | Pass criterion |
|---|---|---|
| T5.1 | Bit-exact logits | all 11 logits equal exactly for all 1000 vectors; argmax identical |
| T5.2 | Intermediate activations | per-layer activations equal exactly for the first 50 vectors |
| T5.3 | Sensitivity (mutation) | changing one weight in the Lean model changes at least one output among the 1000 vectors |
| T5.4 | Builds clean | `lake build` has no errors and no `sorry` warnings |

## Phase 6 — Lean overflow proof (baseline)

| ID | Check | Pass criterion |
|---|---|---|
| T6.1 | Build | `lake build` succeeds within 15 minutes |
| T6.2 | Generic theorems exist | `prefix_sum_mem_range` and `check_sound` (names may be adjusted but must be listed in `results/phase6.md`) |
| T6.3 | Per-layer safety | a theorem per layer states INT32 safety of every prefix sum for all inputs in the box |
| T6.4 | Requant product | a theorem per hidden layer states `acc * M` fits int64 |
| T6.5 | Axioms | `#print axioms` for every final theorem is a subset of `propext`, `Classical.choice`, `Quot.sound` (unless the human approved `native_decide`) |
| T6.6 | No cheating | `grep` finds no `sorry`, no `axiom`, no `native_decide` (unless approved) in `lean/` |
| T6.7 | Independent cross-check | Python bound calculator gives exactly the per-layer minimum widths the Lean check reports |
| T6.8 | Tightness (layer 1) | witness input built from the weights reaches the proven bound exactly in simulation; a (B-1)-bit signed accumulator overflows on it |
| T6.9 | Negative test | tampered model (one weight enlarged) fails a width claim that the original passes |

## Phase 7 — Pruning loop

| ID | Check | Pass criterion |
|---|---|---|
| T7.1 | Rebuild equivalence | physically rebuilt model matches the masked model: max abs logit diff <= 1e-5 before fine-tuning |
| T7.2 | Step log | each step records channels, params, MACs, val P, val overall |
| T7.3 | Stop rule | selected model is the last step with `val P >= P0 - 3.0`; the first failing step and its retry are logged |
| T7.4 | Strict shrink | params strictly decrease each step; no layer below 4 units; final 11-way layer untouched |
| T7.5 | No test leakage | decisions use val only (code review item plus a test that the selection function never receives test data) |
| T7.6 | Test reporting | test P and overall computed once per trajectory point after selection |

## Phase 8 — Pruned models, proofs and tables

| ID | Check | Pass criterion |
|---|---|---|
| T8.1 | Per-model gates | baseline, selected and every other proven model pass T4.1-T4.6, T5.1 and T6.1-T6.7 |
| T8.2 | Result table | `results/trajectory.csv`: step, channels, params, MACs, val P, test P, proven width per layer, observed width per layer |
| T8.3 | Soundness check | for every model and layer, observed bits <= proven bits; any violation is a bug |
| T8.4 | Plots | params vs val P; proven width vs channel count; observed vs proven width; PNG files exist |

## Phase 9 — Integration and documentation

| ID | Check | Pass criterion |
|---|---|---|
| T9.1 | Clean-clone smoke | fresh clone + README commands with `--smoke` completes through all stages |
| T9.2 | README numbers | a script verifies every number in the README against `results/*.json` |
| T9.3 | Claim audit | every sentence of the README claims section maps to a row of SPECS section 1 whose tests passed |
| T9.4 | Everything green | full `pytest` and `lake build` pass |
| T9.5 | Repo size | no tracked file larger than 5 MB; no dataset files tracked |
