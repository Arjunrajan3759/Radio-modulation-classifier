# Phase 1 report

Status: PASS

## Commands run

```powershell
$env:Path="$HOME\.elan\bin;$env:Path"
.\.venv\Scripts\python.exe -m pytest python/tests/phase0 -q
.\.venv\Scripts\python.exe -m radioproof.cli prepare
.\.venv\Scripts\python.exe -m radioproof.cli --smoke prepare
.\.venv\Scripts\python.exe -m pytest python/tests/phase1 -v
Get-FileHash data/processed/split.npz | Select-Object -ExpandProperty Hash
git check-ignore -v data/processed/rml2016a.npz data/processed/split.npz data/processed/scales.json
```

## Gate results and key numbers

- T1.1 PASS. X has shape (220000, 2, 128) and dtype float32. The integer label and SNR arrays have 220000 and 220000 entries.
- T1.2 PASS. Train, validation and test contain 132000, 44000, 44000 examples respectively. Each of the 220 modulation and SNR pairs contributes 600, 200, 200 examples respectively.
- T1.3 PASS. The sorted indices cover the complete range with 220000 unique indices and 0 duplicates.
- T1.4 PASS. Both independent builds and the workspace split.npz have SHA-256 `934f7eb0c30032810c97d4621ffa22823aa8a5739a4dd9079b9b3579e160b473`.
- T1.5 PASS. Training-only s_in = 0.00015824650392288298. The independent percentile calculation gave 0.00015824650392288298. Replacing the held-out values gave 0.00015824650392288298.

The additional loader check verified CPU batches, single-process loading, smoke partition membership and preservation of the full split. Git ignored the processed files.

## Deviations / assumptions

See ASSUMPTIONS.md for ordering and smoke sampling. The gate ran twice, most recently with automatic cleanup of scratch datasets. The user's instructions prohibit commits and pushes.

## Problems and raw evidence

No failures. Final gate output follows.

```text
============================= test session starts =============================
platform win32 -- Python 3.13.7, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\91961\Desktop\LEAN_Proj\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\91961\Desktop\LEAN_Proj
configfile: pyproject.toml
collecting ... collected 6 items

python/tests/phase1/test_phase1.py::test_t1_1_arrays PASSED              [ 16%]
python/tests/phase1/test_phase1.py::test_t1_2_stratification PASSED      [ 33%]
python/tests/phase1/test_phase1.py::test_t1_3_exact_coverage PASSED      [ 50%]
python/tests/phase1/test_phase1.py::test_t1_4_independent_builds PASSED  [ 66%]
python/tests/phase1/test_phase1.py::test_t1_5_train_only PASSED          [ 83%]
python/tests/phase1/test_phase1.py::test_smoke_and_loaders PASSED        [100%]

============================= 6 passed in 14.45s ==============================
```

## Questions for the human

None.
