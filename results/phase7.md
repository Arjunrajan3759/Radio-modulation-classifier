# Phase 7 report

Status: PASS

## Selected model

Step 7 is the smallest found by the specified pruning procedure. Its checkpoint is `artifacts/float/step_07.pt`. Validation P is 80.7591% against a cutoff of 79.4682% (baseline 82.4682%). The selection used unrounded fractions. P measures top-1 accuracy for SNR ≥ 0 dB.

The selected model has 4470 trainable parameters and 89791 MACs per input. The reductions from baseline are 82.5247% and 81.4359% respectively. These are float-model results. No pruned model was quantized or checked in Lean in this phase.

## Gate results and key numbers

| Step | Channels and hidden size | Params | MACs | Validation P (%) | Val overall (%) | Test P (%) | Test overall (%) | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 0 | 32 / 32 / 32 / 32 | 25579 | 483680 | 82.4682 | 55.8318 | 82.4818 | 55.8864 | Baseline |
| 1 | 28 / 28 / 28 / 28 | 19695 | 374836 | 82.1227 | 55.6864 | 81.9045 | 55.3000 | Accepted |
| 2 | 25 / 25 / 25 / 25 | 15786 | 302275 | 81.6909 | 55.5114 | 82.0318 | 55.4886 | Accepted |
| 3 | 22 / 22 / 22 / 22 | 12309 | 237490 | 80.9591 | 55.0045 | 81.2864 | 55.0455 | Accepted |
| 4 | 19 / 19 / 19 / 19 | 9264 | 180481 | 80.1455 | 54.4750 | 79.9318 | 54.3477 | Accepted |
| 5 | 17 / 17 / 17 / 17 | 7474 | 146795 | 79.4682 | 53.9955 | 79.4636 | 54.0159 | Accepted |
| 6 | 15 / 15 / 15 / 15 | 5876 | 116565 | 80.4000 | 54.6409 | 80.4364 | 54.5750 | Accepted |
| 7 | 13 / 13 / 13 / 13 | 4470 | 89791 | 80.7591 | 54.4477 | 80.7455 | 54.6341 | Selected |
| 8 | 11 / 11 / 11 / 11 | 3256 | 66473 | 74.4545 | 50.8591 | 74.3864 | 50.7955 | Rejected |

### Retries

- Step 6 validation P after three epochs was 79.3909%. After restarting for ten epochs it was 80.4000%.
- Step 7 validation P after three epochs was 79.3909%. After restarting for ten epochs it was 80.7591%.
- Step 8 validation P after three epochs was 79.3318%. After restarting for ten epochs it was 74.4545%.

- T7.1 PASS. Maximum pre-training absolute logit difference across rebuilds was 3.552713678800501e-14 on 1024 examples per step.
- T7.2 PASS. Every checkpoint was reloaded, checked against its hash and evaluated on validation again. The [trajectory CSV](pruning.csv) agrees with the [full log](phase7.json).
- T7.3 PASS. The last accepted step was 7. The final width and all attempted validation scores are logged above.
- T7.4 PASS. The physically smaller checkpoints strictly decrease in parameters and MACs. The original class rows and biases were retained on rebuild.
- T7.5 PASS. Code review confirmed that the trajectory function receives training and validation loaders only. Selection receives validation scores and P0. A test exercised this ordering using sentinel data.
- T7.6 PASS. After selection, the reporting loop evaluated each architecture's final checkpoint exactly once on test. The gate replayed this control flow with a counting stub to avoid repeating test evaluation.

## Commands run

```powershell
@'
import hashlib,json,pathlib
p=pathlib.Path
r=json.loads(p('results/phase6.json').read_text())
assert len(r['gates'])==9
b=json.loads(p('results/baseline.json').read_text())
for path,key in {**r["sha256"],'artifacts/float/baseline.pt':b["checkpoint_sha256"],'data/processed/split.npz':b["split_sha256"]}.items():
    assert hashlib.sha256(p(path).read_bytes()).hexdigest()==key,path
    print(path,'OK')
print(b['val_P0'],b['val_P0']-.03)
'@ | .\.venv\Scripts\python.exe -
.\.venv\Scripts\python.exe -m radioproof.cli --smoke prune
.\.venv\Scripts\python.exe -m radioproof.cli prune
.\.venv\Scripts\python.exe -m pytest python/tests/phase7 -v
git diff --check
```

## Deviations / assumptions

[Assumptions](ASSUMPTIONS.md) records the retry, numerical comparison and MAC conventions. The checkpoint loader infers widths from stored tensor shapes so the same loader can read the baseline and each physically smaller model. No commit or push was made.

## Problems and raw evidence

An initial tooling call failed before the readiness script ran. Restoring the session helper allowed the same hash checks to run successfully.

```text
Script error:
TypeError: eval(...) is not a function
    at exec_main.mjs:12:22
```

The pruning threshold applies to selection. A rejected candidate triggers the prescribed retry and stop rule. Full run and gate output follow.

```text
Step 1: [28, 28, 28, 28], 3 epochs, diff 2.1316282072803006e-14
  epoch 1/3 elapsed 11.9s
  epoch 2/3 elapsed 24.1s
  epoch 3/3 elapsed 35.7s
{'val_P': 0.8212272727272727, 'val_overall': 0.5568636363636363, 'accepted': True}
Step 2: [25, 25, 25, 25], 3 epochs, diff 2.1316282072803006e-14
  epoch 1/3 elapsed 11.2s
  epoch 2/3 elapsed 22.8s
  epoch 3/3 elapsed 34.2s
{'val_P': 0.8169090909090909, 'val_overall': 0.5551136363636363, 'accepted': True}
Step 3: [22, 22, 22, 22], 3 epochs, diff 2.1316282072803006e-14
  epoch 1/3 elapsed 9.3s
  epoch 2/3 elapsed 18.2s
  epoch 3/3 elapsed 27.4s
{'val_P': 0.8095909090909091, 'val_overall': 0.5500454545454545, 'accepted': True}
Step 4: [19, 19, 19, 19], 3 epochs, diff 2.4868995751603507e-14
  epoch 1/3 elapsed 8.6s
  epoch 2/3 elapsed 17.6s
  epoch 3/3 elapsed 26.3s
{'val_P': 0.8014545454545454, 'val_overall': 0.54475, 'accepted': True}
Step 5: [17, 17, 17, 17], 3 epochs, diff 3.552713678800501e-14
  epoch 1/3 elapsed 8.2s
  epoch 2/3 elapsed 16.6s
  epoch 3/3 elapsed 24.8s
{'val_P': 0.7946818181818182, 'val_overall': 0.5399545454545455, 'accepted': True}
Step 6: [15, 15, 15, 15], 3 epochs, diff 1.4210854715202004e-14
  epoch 1/3 elapsed 6.9s
  epoch 2/3 elapsed 13.8s
  epoch 3/3 elapsed 20.9s
{'val_P': 0.7939090909090909, 'val_overall': 0.538340909090909, 'accepted': False}
Step 6: [15, 15, 15, 15], 10 epochs, diff 1.4210854715202004e-14
  epoch 1/10 elapsed 7.1s
  epoch 2/10 elapsed 14.2s
  epoch 3/10 elapsed 21.3s
  epoch 4/10 elapsed 28.3s
  epoch 5/10 elapsed 35.7s
  epoch 6/10 elapsed 42.9s
  epoch 7/10 elapsed 50.2s
  epoch 8/10 elapsed 57.3s
  epoch 9/10 elapsed 64.5s
  epoch 10/10 elapsed 72.3s
{'val_P': 0.804, 'val_overall': 0.546409090909091, 'accepted': True}
Step 7: [13, 13, 13, 13], 3 epochs, diff 1.0658141036401503e-14
  epoch 1/3 elapsed 7.8s
  epoch 2/3 elapsed 15.2s
  epoch 3/3 elapsed 21.9s
{'val_P': 0.7939090909090909, 'val_overall': 0.5362727272727272, 'accepted': False}
Step 7: [13, 13, 13, 13], 10 epochs, diff 1.0658141036401503e-14
  epoch 1/10 elapsed 6.7s
  epoch 2/10 elapsed 13.8s
  epoch 3/10 elapsed 20.7s
  epoch 4/10 elapsed 27.6s
  epoch 5/10 elapsed 34.5s
  epoch 6/10 elapsed 41.3s
  epoch 7/10 elapsed 48.3s
  epoch 8/10 elapsed 55.3s
  epoch 9/10 elapsed 62.3s
  epoch 10/10 elapsed 69.3s
{'val_P': 0.8075909090909091, 'val_overall': 0.5444772727272728, 'accepted': True}
Step 8: [11, 11, 11, 11], 3 epochs, diff 2.1316282072803006e-14
  epoch 1/3 elapsed 6.5s
  epoch 2/3 elapsed 13.3s
  epoch 3/3 elapsed 20.1s
{'val_P': 0.7933181818181818, 'val_overall': 0.5346590909090909, 'accepted': False}
Step 8: [11, 11, 11, 11], 10 epochs, diff 2.1316282072803006e-14
  epoch 1/10 elapsed 6.8s
  epoch 2/10 elapsed 14.0s
  epoch 3/10 elapsed 21.1s
  epoch 4/10 elapsed 28.0s
  epoch 5/10 elapsed 34.8s
  epoch 6/10 elapsed 41.4s
  epoch 7/10 elapsed 47.8s
  epoch 8/10 elapsed 54.4s
  epoch 9/10 elapsed 61.0s
  epoch 10/10 elapsed 67.6s
{'val_P': 0.7445454545454545, 'val_overall': 0.5085909090909091, 'accepted': False}
Selection fixed at step 7. Evaluating test split.
============================= test session starts =============================
platform win32 -- Python 3.13.7, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\91961\Desktop\LEAN_Proj\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\91961\Desktop\LEAN_Proj
configfile: pyproject.toml
collecting ... collected 7 items

python/tests/phase7/test_phase7.py::test_t7_1_masked_equivalence PASSED  [ 14%]
python/tests/phase7/test_phase7.py::test_t7_2_log_and_validation_replay PASSED [ 28%]
python/tests/phase7/test_phase7.py::test_t7_3_threshold_and_retry PASSED [ 42%]
python/tests/phase7/test_phase7.py::test_t7_4_physical_shrink PASSED     [ 57%]
python/tests/phase7/test_phase7.py::test_t7_5_selection_is_validation_only PASSED [ 71%]
python/tests/phase7/test_phase7.py::test_t7_6_reporting_once_per_step PASSED [ 85%]
python/tests/phase7/test_phase7.py::test_retry_restarts_weights_and_shuffle PASSED [100%]

============================= 7 passed in 16.50s ==============================
```

## Questions for the human

None.
