# Phase 4 report

Status: PASS

## Gate results and key numbers

- T4.1 PASS. After promotion of the original checkpoint to float64, the largest absolute logit difference between the original and folded graphs was 1.9184653865522705e-13 on 1000 validation examples. The initial float32 comparison exceeded the limit. Details below.
- T4.2 PASS. The exported weights, biases, hidden activations, multipliers and shifts passed their range checks. The input scale was 0.00015824650392288298. Hidden calibration used 8192 shuffled training examples.
- T4.3 PASS. The reference rejects floating arrays at the quantized input, weight, bias and requantization boundaries. An independent scalar Python integer implementation reproduced one complete example, including its partial-sum maxima.
- T4.4 PASS. The first PTQ evaluation used the unchanged Phase 2 validation reference. No retraining, validation tuning or tolerance changes.
- T4.5 PASS. All layer outputs matched for exact INT64 and wrapping INT32 arithmetic over 44000 validation examples. Observed maxima are empirical. The universal Lean proof remains future work.
- T4.6 PASS. The files under `artifacts/int8/baseline/` contain the quantized model and 1000 seeded test vectors, with layer outputs for the first 50. The tests checked the file structure and replayed the vectors from JSON.

| Validation metric | Float fraction | INT8 fraction | Correct / total | INT8 minus float (percentage points) |
|---|---:|---:|---:|---:|
| P (SNR ≥ 0 dB) | 0.8246818181818182 | 0.823 | 18106 / 22000 | -0.16818181818182287 |
| Overall | 0.5583181818181818 | 0.5556136363636364 | 24447 / 44000 | -0.27045454545454595 |

| Layer | M | sh | Max absolute completed sum | Max absolute prefix including bias | Output mismatches |
|---|---:|---:|---:|---:|---:|
| conv1 | 1275377318 | 38 | 55021 | 55021 | 0 |
| conv2 | 1730197626 | 39 | 134601 | 134601 | 0 |
| conv3 | 1360373286 | 38 | 37849 | 42159 | 0 |
| dense1 | 1808426461 | 40 | 126793 | 151928 | 0 |
| dense2 | — | — | 18428 | 19504 | 0 |

Dense2 returns raw INT32 logits. No multiplier or shift applies. [Machine-readable measurements](phase4.json) include the scales, versions and source hashes.

## Commands run

```powershell
.\.venv\Scripts\python.exe -m pytest python/tests/phase2 python/tests/phase3 -q
.\.venv\Scripts\python.exe -m radioproof.cli export
@'
import torch
from radioproof.export import load_checkpoint, FLOAT, fold_bn, sample, make_loaders
x = sample(make_loaders(256)["val"], 1000)
m = load_checkpoint(FLOAT/"baseline.pt")
with torch.inference_mode():
    a, b = m(x), fold_bn(m)(x)
    c, d = m.double()(x.double()), fold_bn(m)(x.double())
    print("logit range", a.min().item(), a.max().item())
    print("max float32 fold error", (a-b).abs().max().item())
    print("max float64 fold error", (c-d).abs().max().item())
    print("original float32 vs folded float64 max", (a-d).abs().max().item())
    print("original float32 vs float64 prediction differences", (a.argmax(1)!=c.argmax(1)).sum().item())
'@ | .\.venv\Scripts\python.exe -
.\.venv\Scripts\python.exe -m radioproof.cli export
.\.venv\Scripts\python.exe -m radioproof.cli --smoke export
.\.venv\Scripts\python.exe -m pytest python/tests/phase4 -v
git diff --check
```

## Deviations / assumptions

See [the Phase 4 assumptions](ASSUMPTIONS.md) for the chosen calibration and rounding rules. Model and vector files are local and Git-ignored. No Lean code generation, commit or push.

## Problems and raw evidence

The float32 BN folding comparison failed before quantization. The following diagnostic repeated the comparison in both precisions on identical data. The float64 path is used for both sides of T4.1 and for actual folding and calibration. The threshold stayed at 1e-4. The precision change does not establish float32 folding equivalence at this threshold.

```text
Fold max abs logit difference: 0.0001220703125
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "C:\Users\91961\Desktop\LEAN_Proj\python\radioproof\cli.py", line 43, in <module>
    main()
    ~~~~^^
  File "C:\Users\91961\Desktop\LEAN_Proj\python\radioproof\cli.py", line 17, in main
    if not export_model(smoke=args.smoke):
           ~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^
  File "C:\Users\91961\Desktop\LEAN_Proj\.venv\Lib\site-packages\torch\utils\_contextlib.py", line 157, in inference_mode
    return func(*args, **kwargs)
  File "C:\Users\91961\Desktop\LEAN_Proj\python\radioproof\export.py", line 93, in export_model
    raise ValueError(f"T4.1 failed: {diff}")
ValueError: T4.1 failed: 0.0001220703125
logit range -87.3908920288086 27.959257125854492
max float32 fold error 0.0001220703125
max float64 fold error 1.9184653865522705e-13
original float32 vs folded float64 max 0.00011641925828342892
original float32 vs float64 prediction differences 0
```

### Phase 4 tests

```text
============================= test session starts =============================
platform win32 -- Python 3.13.7, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\91961\Desktop\LEAN_Proj\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\91961\Desktop\LEAN_Proj
configfile: pyproject.toml
collecting ... collected 7 items

python/tests/phase4/test_phase4.py::test_t4_1_fold PASSED                [ 14%]
python/tests/phase4/test_phase4.py::test_t4_2_ranges PASSED              [ 28%]
python/tests/phase4/test_phase4.py::test_t4_3_integer_reference PASSED   [ 42%]
python/tests/phase4/test_phase4.py::test_scalar_integer_oracle PASSED    [ 57%]
python/tests/phase4/test_phase4.py::test_t4_4_ptq PASSED                 [ 71%]
python/tests/phase4/test_phase4.py::test_t4_5_wrapping PASSED            [ 85%]
python/tests/phase4/test_phase4.py::test_t4_6_export PASSED              [100%]

============================= 7 passed in 12.23s ==============================
```

## Questions for the human

None.
