# PHASES.md — RadioProof

Each phase ends with its gate in TESTS.md passing, a `results/phase<N>.md` report, and a **stop**. Codex never starts the next phase until the human says "go". Codex may tick checkboxes in this file; nothing else here is editable without approval.

Order is chosen to de-risk early: the full train-to-proof pipeline runs on the **unpruned** model (Phase 6) before any pruning happens (Phase 7).

---

## Phase 0 — Environment and baseline validation
- [x] done
- **Goal:** prove the toolchain and the dataset work before writing any project logic.
- **Tasks:**
  - Create `python/` package skeleton `radioproof`, a venv, and pinned `requirements.txt` (numpy, torch CPU, matplotlib, pytest). No CUDA.
  - Install Lean 4 through elan; create `lean/` with `lakefile`, `lean-toolchain` (pin a recent stable version), and one trivial theorem that builds with `lake build`.
  - Write `radioproof.cli verify-data`: load the pickle (`encoding="latin1"`), print key count, modulation list, SNR list, array shapes, dtype, NaN/inf check.
  - Add `.gitignore` for the pickle, `data/processed`, `artifacts`, `.lake`, venv.
- **Exit criterion:** T0.* pass.

## Phase 1 — Data pipeline and splits
- [x] done
- **Goal:** one deterministic, leak-free dataset representation.
- **Tasks:**
  - Convert the pickle once to `data/processed/rml2016a.npz` (float32 `X`, int `y`, int `snr`).
  - Stratified 600/200/200 split per `(mod, snr)`, seed 1337, saved to `split.npz`.
  - Compute `s_in` (SPECS section 6) from train only; save to `data/processed/scales.json`.
  - Dataset/loader helpers (`num_workers=0` on Windows).
- **Exit criterion:** T1.* pass.

## Phase 2 — Float baseline CNN
- [x] done
- **Goal:** a trained baseline and the reference metric P0.
- **Tasks:**
  - Implement the SPECS section 4 model; train on CPU. Time one epoch first; set epoch count so total training is reasonable (stop and ask the human if one epoch exceeds 10 minutes).
  - Save checkpoint, per-SNR accuracy table, confusion matrix at SNR=+18, and `results/baseline.json` with P0 (val and test) and overall accuracies.
- **Exit criterion:** T2.* pass.
- **Uncertainty:** medium. Accuracy depends on training details. Report what you get; do not tune to a target.

## Phase 3 — Lean scaling spike (DECISION POINT)
- [x] done
- **Goal:** find out whether Lean can check real-size weight data, *before* building on an assumption.
- **Why first:** this is the highest-uncertainty item. Large array literals and kernel computation over tens of thousands of integers can be very slow or run out of stack.
- **Tasks:** with **random** INT8 weights (no trained model needed), generate Lean data for the largest layers (512x32 dense, 32x32x5 conv, 32x11 dense) and measure time and memory for each of these options:
  - **A:** one `decide`/`rfl` theorem per layer using a kernel-computed checker.
  - **B:** one theorem per neuron (smaller terms).
  - **C:** `native_decide` (adds `Lean.ofReduceBool` to the trusted base; documented, needs human approval).
  - **D:** architecture change to reduce fan-in (e.g. add pooling before the Linear); needs human approval because it changes Phase 2.
- **Decision rule:** prefer A, then B, then C, then D. Per-model proof build must stay under 15 minutes on the dev laptop. Write `results/phase3_decision.md` and stop for human approval.
- **Exit criterion:** T3.* pass and the human approves the decision.

## Phase 4 — INT8 export and Python integer reference
- [x] done
- **Goal:** a frozen numeric contract (SPECS section 6) implemented in pure integer Python.
- **Tasks:**
  - Fold BN, calibrate scales on train data, quantize weights/biases, compute `M` and `sh` per layer.
  - Implement `intref.py`: pure integer forward pass (numpy int64 or Python ints, no floats).
  - Export `artifacts/int8/<name>/model.json` (format in ARCH.md section 4) and `test_vectors.json` (1000 test samples: int8 inputs, per-layer activations for the first 50, final int32 logits, argmax).
  - Record the largest observed `|acc|` per layer on the val set.
- **Exit criterion:** T4.* pass.
- **Decision point:** if PTQ misses the accuracy gate, report and let the human choose between QAT (S2) and accepting a wider tolerance.

## Phase 5 — Lean inference runner
- [x] done
- **Goal:** "run it in Lean": a Lean program that reproduces the Python integer reference exactly.
- **Tasks:**
  - Implement the forward pass in Lean over `Int` (Conv1d, requant, MaxPool, Dense, argmax).
  - Generate the model data module from `model.json` (using the Phase 3 decision for data layout).
  - CLI runner: reads `test_vectors.json`, prints logits, compared by a Python script.
- **Exit criterion:** T5.* pass.

## Phase 6 — Lean overflow proof on the baseline model
- [x] done
- **Goal:** the full proof pipeline, end to end, on the unpruned model.
- **Tasks:**
  - Prove the generic theorems of SPECS section 7 (once, for arbitrary weights).
  - Generate `Check.lean` for the baseline: INT32 safety per layer, requant product fits int64, minimum proven width per layer.
  - Write an **independent** Python bound calculator; its results must equal the Lean-checked widths.
  - Tightness witness for layer 1 (C5), and the negative test (tampered model must fail a too-narrow width claim).
- **Exit criterion:** T6.* pass. This is the minimum viable deliverable.

## Phase 7 — Structured pruning loop
- [ ] done
- **Goal:** the pruning trajectory and the selected "smallest found" model.
- **Tasks:** implement SPECS section 5; physically rebuild after each step; log every step; save a float checkpoint per step.
- **Exit criterion:** T7.* pass.
- **Decision point:** the 3-point tolerance is a human choice; if the trajectory shows a sharp cliff or none at all, report the curve before choosing anything else.

## Phase 8 — Quantize, run and prove the pruned models
- [ ] done
- **Goal:** apply Phases 4-6 to the trajectory and produce the width-vs-size result.
- **Tasks:** for baseline, selected and (if the Lean time budget allows) every trajectory step: export INT8, check bit-exactness, run the proofs, and build the tables and plots (params vs val P; proven width vs channel count; observed vs proven width).
- **Exit criterion:** T8.* pass.

## Phase 9 — Integration, testing, documentation
- [ ] done
- **Goal:** a repo a stranger can clone and reproduce.
- **Tasks:** `--smoke` modes for every stage (5% data, 1 epoch); clean-clone reproduction; fill README results **only** from `results/*.json`; claim audit against SPECS section 1; final `pytest` + `lake build`.
- **Exit criterion:** T9.* pass.

---

## Stretch (only after Phase 9, human approval needed)
- **S1:** define a `BitVec 32` execution of the network and prove it equals the `Int` execution whenever the Phase 6 checks pass.
- **S2:** quantization-aware training if PTQ was borderline.

## Biggest risk
Lean cannot check the full-size weight data in reasonable time or memory (Phase 3). If so, the architecture needs a smaller fan-in, which is why Phase 3 runs before the export and proof tooling is built. If option D is chosen, the Phase 2 baseline is retrained with the new architecture.

## First action
Phase 0: create the venv and `python -m radioproof.cli verify-data` against `RML2016.10a_dict.pkl`, then paste the printed output into `results/phase0.md`.
