# Phase 6 report

Status: PASS

The baseline's signed INT32 prefix sums are proven for all inputs in the INT8 box. Each first-layer dot product takes inputs in [-128, 127]. Each later layer takes inputs in [0, 127]. This over-approximates the hidden activations that earlier layers can produce. The bounds include the initial bias, every MAC prefix and the final sum. The same proof covers padded convolutions because zero is in each box.

## Gate results and key numbers

| Layer | Lower bound | Upper bound | Observed max absolute prefix | Minimum proven signed bits | INT32 |
|---|---:|---:|---:|---:|---|
| conv1 | -73214 | 70861 | 55021 | 18 | PASS |
| conv2 | -433740 | 345356 | 134601 | 20 | PASS |
| conv3 | -214538 | 244694 | 42159 | 19 | PASS |
| dense1 | -723186 | 597144 | 151928 | 21 | PASS |
| dense2 | -67241 | 32740 | 19504 | 18 | PASS |

The observation column comes from Phase 4 validation. The other bounds use the full layer input boxes. The signed width is the smallest passing width for this interval checker. Reachability of hidden-layer endpoints is not assumed.

- T6.1 PASS. A fresh copy of the Lean project without previous build outputs completed `lake build` in 134.11755260000064 seconds, within the 15-minute budget. The full build log, hashes and dependencies are in [phase6.json](phase6.json).
- T6.2 PASS. [Bounds.lean](../lean/RadioProof/Bounds.lean) proves `prefix_sum_mem_range` and `check_sound`. The product endpoint inequalities and a separate induction over the running extrema connect each prefix to the checker.
- T6.3 PASS. Each layer has a kernel-computed certificate, an INT32 theorem, a theorem at its minimum checked width and a numerical interval theorem. The [generated file](../lean/RadioProof/Proofs/Baseline.lean) uses the named Phase 5 neuron lists.
- T6.4 PASS. The four `layerK_requant_int64_safe` theorems apply the proven INT32 limit and each actual positive INT32 multiplier. They cover every prefix product, including the completed accumulator. Dense2 has no requantization.
- T6.5 PASS. Audited 33 theorem declarations. Only propext, Classical.choice and Quot.sound appeared. All five layer certificates used kernel computation.
- T6.6 PASS. Scanned 9 project Lean sources for forbidden declarations, tactics and placeholders. No matches.
- T6.7 PASS. The independent Python integer calculator and Lean agree on every layer. The kernel also checked each reported width, rejection at one fewer bit, and the stated prefix intervals.
- T6.8 PASS. At conv1 output channel 12, time 2 (zero-based), the channel-major window `[127, 127, 127, 127, -128, 127, 127, -128, -128, -128]` with zeros elsewhere reaches -73214. Lean checked the window, row membership, sum and bound. Simulating 17 bits first overflowed at product 10 and returned 57858. This establishes first-layer tightness.
- T6.9 PASS. In a separate copy of conv3 row 8, changing flattened coefficient 25 from 0 to 138 raised the upper bound to 262220. Lean rejected the original 19-bit claim. Python returned 20 bits. The enlarged coefficient deliberately lies outside the INT8 weight range. The original model stayed unchanged.

### Product intervals from the certified prefix bounds

| Layer | M | Lower product | Upper product |
|---|---:|---:|---:|
| conv1 | 1275377318 | -93375474960052 | 90374512130798 |
| conv2 | 1730197626 | -750455918301240 | 597534131324856 |
| conv3 | 1360373286 | -291851764031868 | 332875180844484 |
| dense1 | 1808426461 | -1307828698624746 | 1079891010627384 |

## Commands run

PowerShell from the project root. The generic Lean check was repeated during proof development. Both generation and build were repeated after adding interval certificates. The final test runs each use a fresh copy of the Lean project.

```powershell
$env:Path="$HOME\.elan\bin;$env:Path"
.\.venv\Scripts\python.exe -m pytest python/tests/phase5 -q
Push-Location lean
lake env lean RadioProof/Bounds.lean
Pop-Location
.\.venv\Scripts\python.exe -m radioproof.cli bounds
if ($LASTEXITCODE) { exit $LASTEXITCODE }
Set-Location lean
lake build
Set-Location ..
.\.venv\Scripts\python.exe -m pytest python/tests/phase6 -v
git diff --check
```

## Deviations / assumptions

The library is now a default Lake target as well as the executable. The root library imports the generated proof module, so an ordinary build includes the proof obligations. The generic soundness proofs live together in Bounds.lean and import the existing Check.lean definitions. The Phase 5 timing refresh during readiness testing was reverted to preserve the existing report.

Only the mathematical integer arithmetic on the named Lean model is covered. The Python export, calibration, executable equivalence and accuracy remain outside the proof. See [assumptions](ASSUMPTIONS.md). No commit or push per user instruction.

## Problems and raw evidence

The first generic check exposed the argument order of the nonpositive multiplication lemma and incomplete running-extrema induction goals. The subsequent checker proof needed explicit conversion of Boolean decisions into propositions. Both diagnostics are preserved below.

```text
RadioProof/Bounds.lean:24:42: error: Application type mismatch: The argument
  hx.left
has type
  lo ≤ x
but is expected to have type
  ?m.69 ≤ 0
in the application
  Int.mul_le_mul_of_nonpos_left hx.left
RadioProof/Bounds.lean:55:8: error: unsolved goals
case nil
lo hi l r low high : Int
k : Nat
⊢ low ≤ l → r ≤ high → low ≤ l ∧ r ≤ high
RadioProof/Bounds.lean:63:86: error: omega could not prove the goal:
a possible counterexample may satisfy the constraints
  m - n ≥ 0
  h - j ≤ 0
  h - j + m ≥ 0
  f - h - i - m ≥ 0
  f - h - m ≥ 0
  d - e ≥ 0
  d - k ≤ -1
  c - d ≥ 0
  c - d + n ≥ 0
  c - e + g + n ≥ 0
where
 c := l
 d := if low ≤ l + min (w * lo) (w * hi) then low else l + min (w * lo) (w * hi)
 e := (prefixBoundsAux lo hi ws (l + min (w * lo) (w * hi)) (r + max (w * lo) (w * hi))
    (min low (l + min (w * lo) (w * hi))) (max high (r + max (w * lo) (w * hi)))).fst
 f := (prefixBoundsAux lo hi ws (l + min (w * lo) (w * hi)) (r + max (w * lo) (w * hi))
    (min low (l + min (w * lo) (w * hi))) (max high (r + max (w * lo) (w * hi)))).snd
 g := (List.map (minTerm lo hi) (List.take (0 - 1) ws)).sum
 h := r
 i := (List.map (maxTerm lo hi) (List.take (0 - 1) ws)).sum
 j := high
 k := hl.fst
 m := w * hi
 n := w * lo
RadioProof/Bounds.lean:63:86: error: omega could not prove the goal:
a possible counterexample may satisfy the constraints
  m - n ≥ 0
  h - j ≤ 0
  h - j + m ≥ 0
  f - h - i - m ≥ 0
  f - h - m ≥ 0
  d - e ≥ 0
  d - k ≤ -1
  c - d ≥ 0
  c - d + n ≥ 0
  c - e + g + n ≥ 0
where
 c := l
 d := if low ≤ l + min (w * lo) (w * hi) then low else l + min (w * lo) (w * hi)
 e := (prefixBoundsAux lo hi ws (l + min (w * lo) (w * hi)) (r + max (w * lo) (w * hi))
    (min low (l + min (w * lo) (w * hi))) (max high (r + max (w * lo) (w * hi)))).fst
 f := (prefixBoundsAux lo hi ws (l + min (w * lo) (w * hi)) (r + max (w * lo) (w * hi))
    (min low (l + min (w * lo) (w * hi))) (max high (r + max (w * lo) (w * hi)))).snd
 g := (List.map (minTerm lo hi) (List.take n✝ ws)).sum
 h := r
 i := (List.map (maxTerm lo hi) (List.take n✝ ws)).sum
 j := high
 k := hl.fst
 m := w * hi
 n := w * lo
RadioProof/Bounds.lean:61:15: warning: This simp argument is unused:
  prefixBoundsAux

Hint: Omit it from the simp argument list.
  [apply] simp only [minTerm, maxTerm, a, b] at next ⊢

Note: This linter can be disabled with `set_option linter.unusedSimpArgs false`
RadioProof/Bounds.lean:78:54: error: Application type mismatch: The argument
  ok.right
has type
  decide ((prefixBoundsAux lo hi ws b b b b).snd < 2 ^ (bits - 1)) = true
but is expected to have type
  (prefixBoundsAux lo hi ws b b b b).snd < 2 ^ (bits - 1)
in the application
  Int.lt_of_le_of_lt (Int.le_trans h.right outer.right.right.right) ok.right
RadioProof/Bounds.lean:77:22: error: Application type mismatch: The argument
  ok.left.right
has type
  decide (-2 ^ (bits - 1) ≤ (prefixBoundsAux lo hi ws b b b b).fst) = true
but is expected to have type
  -2 ^ (bits - 1) ≤ (prefixBoundsAux lo hi ws b b b b).fst
in the application
  Int.le_trans ok.left.right
```

The first gate run passed the nine requirements but still collected the old skipped placeholder. It was replaced by a check of the baseline after mutation. Final gate output

```text
============================= test session starts =============================
platform win32 -- Python 3.13.7, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\91961\Desktop\LEAN_Proj\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\91961\Desktop\LEAN_Proj
configfile: pyproject.toml
collecting ... collected 10 items

python/tests/phase6/test_phase6.py::test_t6_1_clean_build PASSED         [ 10%]
python/tests/phase6/test_phase6.py::test_t6_2_generic_theorems PASSED    [ 20%]
python/tests/phase6/test_phase6.py::test_t6_3_all_prefixes PASSED        [ 30%]
python/tests/phase6/test_phase6.py::test_t6_4_requant PASSED             [ 40%]
python/tests/phase6/test_phase6.py::test_t6_5_axioms PASSED              [ 50%]
python/tests/phase6/test_phase6.py::test_t6_6_source_scan PASSED         [ 60%]
python/tests/phase6/test_phase6.py::test_t6_7_independent_widths PASSED  [ 70%]
python/tests/phase6/test_phase6.py::test_t6_8_tight_witness PASSED       [ 80%]
python/tests/phase6/test_phase6.py::test_t6_9_single_weight PASSED       [ 90%]
python/tests/phase6/test_phase6.py::test_export_unchanged_after_mutation PASSED [100%]

======================= 10 passed in 139.59s (0:02:19) ========================
```

## Questions for the human

None.
