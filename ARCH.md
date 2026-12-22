# ARCH.md — RadioProof architecture

## 1. Data flow

```
RML2016.10a_dict.pkl
        |  (P1: convert once, stratified split, scales from train only)
        v
 data/processed/{rml2016a.npz, split.npz, scales.json}
        |
        v  (P2)                          (P7)
  float CNN training  --------->  structured pruning loop
        |                                   |  (one float checkpoint per step)
        v                                   v
   baseline.pt                      artifacts/float/step_XX.pt
        \_______________  ______________/
                        \/
        (P4) BN fold -> PTQ INT8 -> pure-integer Python reference
                        |
                        v
   artifacts/int8/<name>/{model.json, test_vectors.json}
              |                          |
              v (P5)                     v (P6/P8)
   Lean generated model data    Lean generated checks (per layer)
   + Lean inference runner      + generic proved theorems
              |                          |
              v                          v
   bit-exact vs Python           "no overflow" theorems + proven widths
              \__________________  _____/
                                 \/
                      results/*.json, plots, README
```

## 2. Repository layout

```
LEAN_Proj/
  RML2016.10a_dict.pkl            user-provided, gitignored, never modified
  SPECS.md PHASES.md TESTS.md AGENTS.md ARCH.md README.md
  requirements.txt  .gitignore
  python/
    radioproof/
      data.py        load pickle, build npz, splits, scales
      model.py       float CNN, rebuild-from-channel-counts
      train.py       training and evaluation, metrics (per-SNR, P)
      prune.py       structured pruning loop
      quant.py       BN fold, calibration, quantization, M/sh
      intref.py      pure-integer reference forward pass
      export.py      model.json, test_vectors.json, Lean data generation
      bounds.py      independent Python accumulator-bound calculator
      cli.py         subcommands: verify-data, prepare, train, prune, export, bounds, report
    tests/phase0 ... phase9
  lean/
    lakefile.lean  lean-toolchain
    RadioProof/
      Defs.lean      Int semantics: dot, prefix sums, requant, pool
      Bounds.lean    generic theorems (proved once, arbitrary weights)
      Net.lean       forward pass over Int
      Check.lean     computable per-layer checker + soundness theorem
      Model/<name>.lean   GENERATED weights (do not edit by hand)
      Proofs/<name>.lean  GENERATED per-model theorems
    Main.lean        CLI runner for test vectors
  data/processed/    gitignored
  artifacts/         gitignored (float checkpoints, int8 exports)
  results/           JSON, CSV, PNG, phase reports (small files tracked)
```

## 3. Float model
See SPECS section 4. `model.py` must be able to construct the network from a list of channel counts (for pruning) and copy weights into the smaller shape. Flatten order is channel-major `(c, t)`, so removing channel `c` of the last conv removes the 16 contiguous input columns `c*16 .. c*16+15` of the first Linear.

## 4. Export format (`model.json`)

```
{
  "name": "baseline",
  "input": {"channels": 2, "length": 128, "scale": <float, informational>, "lo": -128, "hi": 127},
  "layers": [
    {"type": "conv1d", "in_ch": 2, "out_ch": 32, "k": 5, "pad": 2,
     "w": [[[int]]]   // [out][in][k], int8 range
     "b": [int],      // int32
     "requant": {"M": int, "sh": int},      // hidden layers only
     "pool": 2},
    ... more conv1d ...,
    {"type": "dense", "in": 512, "out": 32, "w": [[int]], "b": [int],
     "requant": {"M": int, "sh": int}},
    {"type": "dense", "in": 32, "out": 11, "w": [[int]], "b": [int]}   // logits, no requant
  ],
  "meta": {"classes": [...], "versions": {...}, "val_P": ..., "split_seed": 1337}
}
```

`test_vectors.json`: `{"inputs": [[[int]]], "logits": [[int]], "argmax": [int], "activations_first50": {...}}`.

The exact arithmetic is defined in SPECS section 6; the Lean and Python implementations must both match it.

## 5. Lean design

- **Defs.lean:** `dot`, prefix sums (`List.scanl`), `requant (acc M sh : Int) : Int`, `maxPool`.
- **Bounds.lean (proved once, any weights):**
  - `prefix_sum_mem_range`: for inputs in `[lo, hi]`, each prefix sum lies between the prefix sums of `minTerm` and `maxTerm`.
  - Monotone step lemma: `minTerm w <= w * x <= maxTerm w` when `lo <= x <= hi`.
- **Check.lean:**
  - `checkNeuron ws b lo hi B : Bool` computes extreme prefix bounds and compares to `[-2^(B-1), 2^(B-1)-1]`.
  - `check_sound : checkNeuron ... = true -> forall xs in box, forall k, prefix sum in range`.
  - `minWidth` function returning the smallest passing B per layer.
- **Proofs/<name>.lean (generated):** one theorem per layer (`layerK_int32_safe`), plus `layerK_requant_int64_safe`, plus `#print axioms` lines.
- **Data layout of weights** (one big array vs per neuron vs external file) is decided in Phase 3 from measurements.
- **Conv as dense:** a conv output position is one dot product over `in_ch * k` terms in the order fixed by SPECS section 6, with padded positions contributing zero terms. The bound is the same for every output position, so check each output channel once, using the worst case over padding (padding terms are 0, so they only tighten the bound; check without them).

## 6. Trust boundary

| Component | Status |
|---|---|
| Lean kernel, Lean core library | trusted |
| Generic theorems in `Bounds.lean` / `Check.lean` | proved |
| Per-model safety theorems | proved (kernel-checked computation) |
| Lean forward pass equals Python integer reference | tested on 1000 vectors (T5.1), **not proved** |
| `export.py` produces Lean data matching `model.json` | tested via T5.1 and T6.7, **not proved** |
| Input box [-128,127] and [0,127] assumption | stated assumption; sound over-approximation |
| Training, pruning, calibration, quantization code | trusted, tested only |
| Floating-point behavior of training | out of scope |

The README must reproduce this table (adapted) so a reader knows exactly what "proved" covers.

## 7. Numeric widths (what to expect)
Layer fan-in is at most 512 (and 160 for conv), weights at most 127 in magnitude, inputs at most 128 in magnitude. The largest possible partial sum is therefore roughly `512 * 127 * 128`, about 8.3 million, which needs 24 signed bits, far less than 32. The reported minimum widths will land well below INT32. That gap is the result, and it is also why the result is a reduction in accumulator size, not a rescue from overflow.
