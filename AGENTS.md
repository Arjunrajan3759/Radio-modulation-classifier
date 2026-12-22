# AGENTS.md — Rules for Codex on RadioProof

## 0. Project in three lines
Train a small 1D CNN on RadioML 2016.10a, prune it, export INT8, run it in Lean 4, and prove no accumulator overflows. The human plans and reviews; you implement.

## 1. Read order
`SPECS.md` (what and exact numbers) → `ARCH.md` (how it fits together) → `PHASES.md` (order of work) → `TESTS.md` (what counts as done).

## 2. Working loop
1. Read the current phase in `PHASES.md` (the first one without a ticked checkbox).
2. Implement only that phase.
3. Run its gate from `TESTS.md`.
4. Write `results/phase<N>.md` using the report template (section 6) and `results/phase<N>.json`.
5. Tick the checkbox in `PHASES.md`, commit with prefix `P<N>:`, and **stop**. Do not start the next phase until the human says "go".

## 3. Hard rules
1. **Stay in scope.** Do not touch unrelated features, files or settings unless strictly necessary for the current phase. If it is necessary, say why in the phase report.
2. **Human-owned files.** `SPECS.md`, `TESTS.md`, `ARCH.md`, `AGENTS.md` and the README claims section are not edited without approval. In `PHASES.md` you may only tick checkboxes.
3. **Never weaken a test.** Do not change a threshold, delete a test or loosen an assertion to make a gate pass. If a test fails after honest effort, stop and report.
4. **Evidence before fixes.** When something fails, first capture the actual failing output (full traceback, terminal output, relevant file contents) and put it in the report. No speculative patches without diagnostic output.
5. **No fake results.** Every number in docs comes from a script in the repo that wrote it to `results/`. Never write a metric from memory or estimate.
6. **Lean integrity.** No `sorry`. No new `axiom`. No `native_decide` unless the human approved it in `results/phase3_decision.md`. Final theorems must pass the `#print axioms` check in T6.5.
7. **No Mathlib** unless the human approves (build time and disk).
8. **Honest labels.** Say "smallest found" (never "minimum" for the network). Say "proven for all inputs in the INT8 box" (never "proven safe in general"). Do not describe the Python-to-Lean export as verified.
9. **Ambiguity.** If the specs leave something open, ask. If you must proceed, record the assumption and reason in `results/ASSUMPTIONS.md`.
10. **Determinism.** Seed everything (`1337`), record library versions in each results JSON.

## 4. Environment and data rules
- Windows 11, PowerShell. Use `pathlib`; no bash-only commands in scripts or docs.
- CPU only (laptop with i5 12th gen, 16 GB RAM, no usable GPU). `torch.set_num_threads` sensibly, `DataLoader(num_workers=0)`.
- The dataset `RML2016.10a_dict.pkl` sits in the project root. Do not move, rename, modify or commit it. Pickle can execute code: load only this trusted local file, and never unpickle anything else.
- Check the dataset license before any redistribution. Never commit data, processed arrays or checkpoints over 5 MB.
- Keep dependencies minimal and pinned (numpy, torch CPU, matplotlib, pytest). Ask before adding anything heavy.
- Lean toolchain pinned in `lean/lean-toolchain`.

## 5. Context you need for good decisions
- The data is synthetic; 11 modulation classes; low-SNR samples are close to chance, so do not expect high overall accuracy.
- INT32 safety is expected to hold with a large margin, so the **interesting result is the minimum provable accumulator width** per layer and how it changes with pruning. Make sure widths are computed and reported, not just the pass/fail at 32 bits.
- The biggest technical risk is Lean's performance on large integer data (Phase 3). Measure before building on assumptions.
- The proof covers the INT8 network arithmetic only. Data loading, training, quantization calibration and the export script are trusted, not proven.
- The portfolio value comes from the README being accurate. Over-claiming is the worst outcome.

## 6. Phase report template (`results/phase<N>.md`)
```
# Phase N report
Status: PASS / FAIL / BLOCKED
Commands run: (exact commands)
Gate results: T<N>.1 pass/fail with the value measured, ...
Key numbers: (copied from results/phase<N>.json)
Deviations / assumptions: (or "none")
Problems and raw evidence: (full output of anything that failed)
Questions for the human: (or "none")
```

## 7. Definition of done for any phase
All gate tests pass, report written, results JSON present, checkbox ticked, commit made, working tree clean, and you have stopped.
