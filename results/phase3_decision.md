# Phase 3 decision

**Approved by the user. Option A, one kernel-checked theorem per layer.**

A clean Lake build of the shared checker and five synthetic layer theorems took **27.74 seconds** against the 900-second budget. All five theorem audits reported no axioms. This build measured INT32 prefix checks on synthetic weights. The later soundness proofs, inference code and requantization checks were outside this experiment.

Use one named list of weights and a bias per neuron, grouped into a list per layer. Use `decide +kernel` on the layer check. This follows the project preference for A and keeps generated proof statements short.

## Trade-offs

| Option | Sum of five isolated runs (s) | Largest isolated peak (MiB) | Dense1 2× time ratio | Dense1 2× memory ratio |
|---|---:|---:|---:|---:|
| A | 22.82 | 1150.4 | 2.00 | 1.87 |
| B | 21.45 | 557.2 | 2.84 | 1.70 |
| C | 19.99 | 418.5 | 2.78 | 1.65 |

- **B** is the approved fallback if a real model exceeds available memory. Dense1 used 557.2 MiB versus 1150.4 MiB for A. Each neuron needs a separate theorem. Both kernel options fit the budget in the isolated runs.
- **C** was measured only in temporary source files. Lean reported a generated native computation axiom. The user declined adoption.
- **D** remains hypothetical. If A, B and C all fail, propose an additional width-2, stride-2 max pool before flattening to halve dense1 fan-in from 512 to 256. This requires approval and retraining. No architecture change was made.

Only A received a clean combined Lake build. Isolated peaks are Windows working sets for individual Lean processes. They do not measure combined Lake memory. Each case was run once, so small timing differences carry little weight.

- [x] T3.4 approved for A with named per-neuron weight lists grouped by layer.

[Full report](phase3.md) · [Raw evidence](phase3.json)
