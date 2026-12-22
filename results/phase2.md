# Phase 2 report

Status: PASS

## Commands run

```powershell
.\.venv\Scripts\python.exe -m pytest python/tests/phase1 -q
.\.venv\Scripts\python.exe -m radioproof.cli --smoke train
.\.venv\Scripts\python.exe -m radioproof.cli --smoke train
.\.venv\Scripts\python.exe -m radioproof.cli train
.\.venv\Scripts\python.exe -m pytest python/tests/phase2 -v
git diff --check
```

## Gate results and key numbers

- T2.1 PASS. The specified convolution, normalization, pooling and dense layers have 25579 trainable parameters.
- T2.2 PASS. The first epoch took 21.654802600001858 seconds. The longest took 31.47800499999721 seconds. Training and validation took 591.4204256000012 seconds across 24 epochs.
- T2.3 PASS. Overall validation accuracy was 0.5583181818181818. At +18 dB it was 0.8222727272727273.
- T2.4 PASS. [Per-SNR table](baseline_per_snr.csv) has 20 rows. [Validation confusion matrix](baseline_val_confusion_18.csv) covers 2200 examples. The local checkpoint at `artifacts/float/baseline.pt` is 109450 bytes.
- T2.5 PASS. [Baseline metrics and training history](baseline.json) record the selected epoch 23. P is accuracy for SNR at or above 0 dB.
- T2.6 PASS. Reloading the checkpoint gave 0 mismatches over 44000 validation predictions.

| Split | P | Overall accuracy |
|---|---:|---:|
| Validation | 0.8246818181818182 | 0.5583181818181818 |
| Test | 0.8248181818181818 | 0.5588636363636363 |

## Deviations / assumptions

See [assumptions](ASSUMPTIONS.md) for the time budget, learning rate, validation selection and pickle-free checkpoint format. Channel counts were unchanged. No commit or push per user instruction.

## Problems and raw evidence

The first smoke run warned about the scheduler being stepped immediately after construction. Scheduling now starts after the next optimizer update. The repeated smoke run completed without the warning.

```text
epoch 1/1 {"epoch": 1, "seconds": 0.9553555000020424, "lr": 0.003, "loss": 2.2225730352690727, "val_P": 0.09090909090909091, "val_overall": 0.09090909090909091}
C:\Users\91961\Desktop\LEAN_Proj\python\radioproof\train.py:119: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()
{"best_epoch": 1, "val_P0": 0.09090909090909091, "val_overall": 0.09090909090909091, "test_P": 0.09090909090909091, "test_overall": 0.09090909090909091}
epoch 1/1 {"epoch": 1, "seconds": 0.9741303000009793, "lr": 0.003, "loss": 2.2225730352690727, "val_P": 0.09090909090909091, "val_overall": 0.09090909090909091}
{"best_epoch": 1, "val_P0": 0.09090909090909091, "val_overall": 0.09090909090909091, "test_P": 0.09090909090909091, "test_overall": 0.09090909090909091}
```

Removed trailing blank lines flagged during the initial diff check.

```text
python/radioproof/train.py:145: new blank line at EOF.
```

### Phase 2 tests

```text
============================= test session starts =============================
platform win32 -- Python 3.13.7, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\91961\Desktop\LEAN_Proj\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\91961\Desktop\LEAN_Proj
configfile: pyproject.toml
collecting ... collected 6 items

python/tests/phase2/test_phase2.py::test_t2_1_architecture PASSED        [ 16%]
python/tests/phase2/test_phase2.py::test_t2_2_budget PASSED              [ 33%]
python/tests/phase2/test_phase2.py::test_t2_3_floors PASSED              [ 50%]
python/tests/phase2/test_phase2.py::test_t2_4_outputs PASSED             [ 66%]
python/tests/phase2/test_phase2.py::test_t2_5_metrics PASSED             [ 83%]
python/tests/phase2/test_phase2.py::test_t2_6_reload PASSED              [100%]

============================== 6 passed in 5.23s ==============================
```

## Questions for the human

None.
