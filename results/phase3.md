# Phase 3 report

Status: PASS. The user approved [the decision](phase3_decision.md).

## Commands run

```powershell
& "$HOME\.elan\bin\elan.exe" toolchain install leanprover/lean4:stable
$env:Path="$HOME\.elan\bin;$env:Path"
Set-Location lean
lean --version
lake build
elan which lean
lake build
Set-Location ..
.\.venv\Scripts\python.exe python/tests/phase3/spike.py
.\.venv\Scripts\python.exe python/tests/phase3/spike.py --retry-literal
.\.venv\Scripts\python.exe -m pytest python/tests/phase3 -v
```

The [official Windows guide](https://lean-lang.org/install/manual/) uses elan. It was already installed. The stable release matched the existing pin in `lean/lean-toolchain`.

```text
info: toolchain 'leanprover/lean4:v4.37.1' is already installed
Lean (version 4.37.1, x86_64-w64-windows-gnu, commit 6be762c4573d467cf3159beda61a8e74cc269a36, Release)
Build completed successfully (22 jobs).
```

After adding the checker, the workspace build printed

```text
✔ [13/22] Built RadioProof.Check (651ms)
✔ [15/22] Built RadioProof (498ms)
✔ [18/22] Built RadioProof.Check:c.o (599ms)
✔ [19/22] Built Main (476ms)
✔ [22/22] Built radioproof:exe (385ms)
Build completed successfully (22 jobs).
```

## Gate results and key numbers

**T3.1 PASS.** Each measurement is **wall seconds / peak MiB**. Width is the maximum of the minimum signed widths for all neurons in that synthetic layer. Proofs checked INT32.

| Layer | Fan-in × outputs | Width (bits) | A | B | C |
|---|---:|---:|---:|---:|---:|
| conv1 | 10 × 32 | 18 | 0.87 / 179.4 | 1.01 / 194.5 | 0.92 / 168.3 |
| conv2 | 160 × 32 | 21 | 4.41 / 476.4 | 4.06 / 316.0 | 4.13 / 256.7 |
| conv3 | 96 × 32 | 20 | 2.98 / 354.9 | 3.67 / 264.6 | 2.99 / 220.9 |
| dense1 | 512 × 32 | 23 | 13.52 / 1150.4 | 11.78 / 557.2 | 10.95 / 418.5 |
| dense2 | 32 × 11 | 19 | 1.03 / 179.0 | 0.93 / 177.1 | 1.00 / 166.3 |
| dense1_2x | 512 × 64 | 23 | 26.99 / 2147.8 | 33.41 / 948.6 | 30.47 / 688.7 |

[Raw results](phase3.json) include exact bytes, seconds, tool versions, both width vectors and axiom diagnostics. A uses one `decide +kernel` theorem per layer. B uses one per neuron. C uses one temporary `native_decide` theorem per layer. The isolated runs print axioms for the layer theorem or the first B theorem. D was excluded by instruction.

**T3.2 PASS.** Python and Lean agreed on all 139 original neurons and all 64 scaling-case neurons. The first half of the scaling case repeats dense1. Lean uses the bit length of the larger endpoint magnitude adjusted for two's complement. Python independently accumulates by weight sign and searches signed widths upwards. The width comparison uses Lean evaluation separately from proof timing.

**T3.3 PASS.** A single weight 127 with zero bias over the full INT8 box failed at 14 bits and passed at 15. A separate 8-bit check failed when the starting bias was 128 and the only term reduced the final value to 127. This tests the empty prefix. Raw Lean output follows.

```text
false
true
false
```

**T3.4 PASS.** The user approved A. The clean temporary Lake build took 27.74 seconds including compilation of the generic checker and all five original layers.

```text
info: bench: no previous manifest, creating one from scratch
info: toolchain not updated; already up-to-date
✔ [4/8] Built RadioProof.Check (715ms)
ℹ [6/8] Built Model (26s)
info: Model.lean:40:0: 'conv1.safe' does not depend on any axioms
info: Model.lean:77:0: 'conv2.safe' does not depend on any axioms
info: Model.lean:114:0: 'conv3.safe' does not depend on any axioms
info: Model.lean:151:0: 'dense1.safe' does not depend on any axioms
info: Model.lean:167:0: 'dense2.safe' does not depend on any axioms
Build completed successfully (8 jobs).
```

### Literal probe

A single `Array Int` literal containing 16384 dense1 weights failed at default elaborator limits after 3.87 seconds (252.6 MiB). The same unchunked literal completed in **8.90 seconds** (368.5 MiB) with `maxRecDepth 100000` and `maxHeartbeats 0`. Both runs used `-s65536`. No external data files or chunking were needed. These timings include Lean startup, elaboration and writing the compiled module. The proof benchmark used named neuron lists separately.

## Deviations / assumptions

- Seed 1337, Python Random, uniform weights in [-127, 127] following SPECS, synthetic biases in [-32768, 32767] to exercise both signs without dominating wide layers. No trained model or dataset was read.
- Conv1 uses [-128, 127]. All later layers use [0, 127]. Each convolution row represents a channel in the full fan-in case. Doubling the output count preserves the dense1 fan-in.
- Each isolated run launches the pinned lean.exe directly with `-j1 -s65536 -o Spike.olean Spike.lean`, prebuilt checker, identical data per option and a 900-second subprocess timeout. The timer covers process launch through completion. PeakWorkingSetSize comes from Windows K32GetProcessMemoryInfo using the process handle after exit. No psutil dependency.
- The temporary Lake project used its own clean build directory and default Lake settings. The combined time includes its checker build, so it differs from the sum of isolated times. The spike checks computation only. Generic soundness remains Phase 6 work.
- Phase 3 was checked off after approval. No commit or push.

## Problems and raw evidence

Initial literal failure

```text
Spike.lean:1:4: error: maximum recursion depth has been reached
use `set_option maxRecDepth <num>` to increase limit
use `set_option diagnostics true` to get diagnostic information
```

The first benchmark saved complete measurements in its finally block. Printing the successful combined build failed on the console encoding. The script now escapes non-ASCII output. The retry reused the saved measurements, added the literal retry and successfully printed the saved build output.

```text
Traceback (most recent call last):
  File "C:\Users\91961\Desktop\LEAN_Proj\python\tests\phase3\spike.py", line 184, in <module>
    report["model_A"] = {"seconds": time.perf_counter() - start,
            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\Users\91961\Desktop\LEAN_Proj\python\tests\phase3\spike.py", line 175, in benchmark
    encoding="utf-8")
  File "C:\Python313\Lib\encodings\cp1252.py", line 19, in encode
    return codecs.charmap_encode(input,self.errors,encoding_table)[0]
           ~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
UnicodeEncodeError: 'charmap' codec can't encode character '\u2714' in position 164: character maps to <undefined>
```

Automated evidence checks

```text
============================= test session starts =============================
platform win32 -- Python 3.13.7, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\91961\Desktop\LEAN_Proj\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\91961\Desktop\LEAN_Proj
configfile: pyproject.toml
collecting ... collected 4 items

python/tests/phase3/test_phase3.py::test_t3_1_measurements PASSED        [ 25%]
python/tests/phase3/test_phase3.py::test_t3_2_all_neurons PASSED         [ 50%]
python/tests/phase3/test_phase3.py::test_t3_3_negative PASSED            [ 75%]
python/tests/phase3/test_phase3.py::test_literal_and_scaling PASSED      [100%]

============================== 4 passed in 0.14s ==============================
```

## Questions for the human

None.
