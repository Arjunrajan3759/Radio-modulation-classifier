# Phase 8 report

Status: PASS

## Gate results

- T8.1 passed for all 9 checkpoints. The largest absolute BN folding error was 2.9843e-13. The largest absolute PTQ changes were 0.9409 points in validation P and 0.5886 points overall. Wrapping and reference outputs agreed on all 44,000 validation inputs per model.
- Lean matched Python on all 99,000 logits and 9,000 predictions across the same 1,000 vectors per model, including intermediate outputs for the first 50. Each clean Lake build passed within the 900-second limit. The slowest took 118.96 seconds. All theorem audits used only permitted axioms. Python and Lean agreed on every layer width.
- T8.2 passed. [Trajectory CSV](trajectory.csv) contains all checkpoints, channels, parameters, MACs, float validation and test P, INT8 validation accuracy and both widths for each layer.
- T8.3 passed. All 45 observed signed prefix ranges were inside their proven intervals. No observed width exceeded its proven width.
- T8.4 passed. See [parameters vs validation P](params_vs_val_p.png), [proven widths vs retained units](proven_width_vs_channels.png) and [observed vs proven widths](observed_vs_proven.png).

## Key numbers

[Machine-readable evidence](phase8.json) includes validation extrema, per-layer bounds, versions, artifact hashes, build output and axiom audits. Widths are in signed bits, ordered conv1, conv2, conv3, dense1, dense2. P measures top-1 accuracy at SNR ≥ 0 dB.

| Step | Parameters | Float val P | INT8 val P | Proven | Observed | Clean build (s) |
|---|---:|---:|---:|---|---|---:|
| 0 | 25579 | 82.468% | 82.300% | 18 / 20 / 19 / 21 / 18 | 17 / 19 / 17 / 19 / 16 | 72.34 |
| 1 | 19695 | 82.123% | 81.555% | 18 / 20 / 19 / 21 / 18 | 17 / 19 / 17 / 19 / 16 | 61.19 |
| 2 | 15786 | 81.691% | 81.518% | 18 / 20 / 19 / 21 / 18 | 17 / 19 / 17 / 19 / 16 | 60.14 |
| 3 | 12309 | 80.959% | 80.786% | 18 / 20 / 19 / 21 / 18 | 17 / 18 / 17 / 19 / 16 | 25.42 |
| 4 | 9264 | 80.145% | 79.705% | 18 / 20 / 19 / 20 / 18 | 17 / 18 / 16 / 19 / 16 | 16.18 |
| 5 | 7474 | 79.468% | 79.541% | 18 / 19 / 18 / 20 / 18 | 17 / 18 / 16 / 19 / 16 | 14.35 |
| 6 | 5876 | 80.400% | 80.555% | 18 / 20 / 18 / 20 / 17 | 18 / 18 / 16 / 19 / 16 | 11.70 |
| 7 selected | 4470 | 80.759% | 80.341% | 18 / 20 / 18 / 21 / 17 | 18 / 18 / 17 / 19 / 16 | 118.96 |
| 8 rejected | 3256 | 74.455% | 73.514% | 18 / 20 / 18 / 20 / 18 | 17 / 18 / 16 / 18 / 16 | 8.33 |

Step 7 remains the smallest found under the float pruning rule. Its conv3 and dense2 each require one fewer bit than the baseline. Dense1 still needs 21 bits. Widths can increase after a pruning step because the quantized weights and biases also change.

INT32 prefix safety and hidden INT64 requantization products are proven for all inputs in the respective INT8 boxes. Python export remains trusted. The inference comparison covers the sampled vectors.

## Deviations and assumptions

See [Phase 8 assumptions](ASSUMPTIONS.md#phase-8). The shared exporter, reference and proof generator needed checkpoint-specific names, shapes and signed extrema. Baseline Lean entry points remain unchanged. A clean temporary project selects each model for compilation. The validation and build commands ran concurrently, so timings include contention. The isolated smoke run is excluded from the table.

## Commands run

The first test checked readiness. The export and verification blocks ran in separate PowerShell sessions. For a sequential rerun with Lake on PATH, use `.\.venv\Scripts\python.exe -m radioproof.cli trajectory`.

```powershell
.\.venv\Scripts\python.exe -m pytest python/tests/phase7 -q

@'
import json
from radioproof.export import export_model, RESULTS
r=json.loads((RESULTS/"phase7.json").read_text())
for i in [7,0,1,2,3,4,5,6,8]:
    print("POINT",i,flush=True)
    if not export_model(point=r["steps"][i]):
        raise SystemExit(1)
'@ | .\.venv\Scripts\python.exe -

$env:Path="$HOME\.elan\bin;$env:Path"
@'
from radioproof.trajectory import *
from time import sleep
r=read(RESULTS/"phase7.json")
for i in [7,0,1,2,3,4,5,6,8]:
    row=r["steps"][i]
    folder,_=location(row)
    for attempt in range(900):
        if (folder/"validation.json").exists():
            val=read(folder/"validation.json")
            if not val['T4_4']:
                print("PTQ gate stopped at",i)
                break
            if val.get("vectors")==1000:
                verify(row)
                break
        sleep(2)
    else:
        raise TimeoutError(i)
    if not val["T4_4"]: break
'@ | .\.venv\Scripts\python.exe -

$env:Path="$HOME\.elan\bin;$env:Path"
.\.venv\Scripts\python.exe -m radioproof.cli --smoke trajectory

.\.venv\Scripts\python.exe -m radioproof.cli trajectory --summarize

.\.venv\Scripts\python.exe -m pytest python/tests/phase8 -v

.\.venv\Scripts\python.exe -m pytest python/tests/phase4 -q
```

### Phase 8 test output

```text
============================= test session starts =============================
platform win32 -- Python 3.13.7, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\91961\Desktop\LEAN_Proj\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\91961\Desktop\LEAN_Proj
configfile: pyproject.toml
collecting ... collected 4 items

python/tests/phase8/test_phase8.py::test_t8_1_per_model PASSED           [ 25%]
python/tests/phase8/test_phase8.py::test_t8_2_table PASSED               [ 50%]
python/tests/phase8/test_phase8.py::test_t8_3_prefix_soundness PASSED    [ 75%]
python/tests/phase8/test_phase8.py::test_t8_4_plots PASSED               [100%]

============================= 4 passed in 11.78s ==============================
```

Phase 7 readiness and Phase 4 regression tests each passed all seven tests.

## Problems and raw evidence

No gate failures. The individual Lake transcripts are stored under `models[].build_log` in phase8.json.

## Questions for the human

None.
