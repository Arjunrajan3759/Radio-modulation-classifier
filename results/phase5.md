# Phase 5 report

Status: PASS

## Commands run

From the project root in PowerShell

```powershell
$env:Path="$HOME\.elan\bin;$env:Path"
Push-Location lean
lean --version
Pop-Location
.\.venv\Scripts\python.exe -m pytest python/tests/phase4 -q
.\.venv\Scripts\python.exe -m radioproof.cli export-lean
if ($LASTEXITCODE) {exit $LASTEXITCODE}
Set-Location lean
lake build
Set-Location ..
@'
from pathlib import Path
import tempfile, subprocess, json
v=json.loads(Path('artifacts/int8/baseline/test_vectors.json').read_text())
with tempfile.TemporaryDirectory() as folder:
    p=Path(folder)/'inputs.json'
    p.write_text(json.dumps({'inputs':v['inputs'][:51]}))
    lines=subprocess.check_output(['lean/.lake/build/bin/radioproof.exe',p,'--smoke'],text=True).splitlines()
    assert len(lines)==50
    for i,line in enumerate(lines):
        r=json.loads(line)
        assert r['logits']==v['logits'][i] and r['argmax']==v['argmax'][i], (i,r['logits'],v['logits'][i])
        assert r['activations']=={k:a[i] for k,a in v['activations_first50'].items()}
    print('Input-only smoke check passed for all 50 vectors.')
'@ | .\.venv\Scripts\python.exe -
.\.venv\Scripts\python.exe -m pytest python/tests/phase5 -v
git diff --check
```

The Python tests run `lake build` inside lean/ and invoke the executable twice with the Phase 4 vectors, once with `--mutate`.

## Gate results and key numbers

- **T5.1 PASS.** Lean matched all 11000 logits on 1000 vectors. Logit mismatches = 0. Argmax mismatches = 0. The baseline runner took 17.487752700002602 seconds including JSON I/O and process startup.
- **T5.2 PASS.** Exact integer equality on 181350 layer outputs for the first 50 vectors, including the final logits.

| Layer | Values compared |
|---|---:|
| conv1 | 102400 |
| conv2 | 51200 |
| conv3 | 25600 |
| dense1 | 1600 |
| dense2 | 550 |

- **T5.3 PASS.** Changing `dense2[0,3]` from -11 to -10 in memory changed 784 logits across 784 vectors. Only the first logit changed. On the traced examples its change equaled the corresponding dense1 activation.
- **T5.4 PASS.** The initial and incremental builds succeeded with no errors or `sorry` warnings. The incremental build took 1.2681245999992825 seconds.

[Machine-readable results](phase5.json) include source and artifact hashes, tool versions and timings. These tests establish bit-exact agreement on the supplied vectors. Export correctness and equivalence for all inputs remain unproved.

## Deviations / assumptions

See [Phase 5 assumptions](ASSUMPTIONS.md). The existing Phase 3 and Phase 4 changes remain in the workspace. No commit or push was made.

## Problems and raw evidence

No failures. Initial generation and build output

```text
C:\Users\91961\Desktop\LEAN_Proj\lean\RadioProof\Model\Baseline.lean
✔ [7/19] Built RadioProof.Defs (728ms)
✔ [9/19] Built RadioProof.Defs:c.o (318ms)
✔ [10/19] Built RadioProof.Net (782ms)
✔ [12/19] Built RadioProof.Net:c.o (436ms)
✔ [13/19] Built RadioProof.Model.Baseline (8.0s)
✔ [15/19] Built Main (904ms)
✔ [17/19] Built Main:c.o (484ms)
✔ [18/19] Built RadioProof.Model.Baseline:c.o (52s)
✔ [19/19] Built radioproof:exe (5.3s)
Build completed successfully (19 jobs).
```

Smoke and phase gate output

```text
Input-only smoke check passed for all 50 vectors.
============================= test session starts =============================
platform win32 -- Python 3.13.7, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\91961\Desktop\LEAN_Proj\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\91961\Desktop\LEAN_Proj
configfile: pyproject.toml
collecting ... collected 4 items

python/tests/phase5/test_phase5.py::test_t5_1_logits_and_argmax PASSED   [ 25%]
python/tests/phase5/test_phase5.py::test_t5_2_activations PASSED         [ 50%]
python/tests/phase5/test_phase5.py::test_t5_3_mutation PASSED            [ 75%]
python/tests/phase5/test_phase5.py::test_t5_4_clean_build PASSED         [100%]

============================= 4 passed in 54.93s ==============================
```

## Questions for the human

None.
