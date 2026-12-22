# Phase 9 report

Status: PASS

## Gate results and key numbers

- T9.1 passed in a fresh local clone and virtual environment. The split contained 6600 training, 2200 validation and 2200 test examples. Training and fine-tuning each ran for one epoch. Clean smoke builds took 49.25 and 31.32 seconds respectively. Each model matched all 1000 reference vectors with zero logit or prediction mismatches.
- T9.2 passed. The audit covered 75 numeric tokens. The results section is regenerated from Phase 7 and Phase 8 JSON for exact comparison. Other numeric lines use the contract, phase evidence and fixed identifiers. Mutation tests reject altered and extra numbers.
- T9.3 passed. The opening description maps to C3. The numbered sentences map in order to C1, C1, C2, C2 and C3/C4. Training and quantization describe the procedure. They carry no claim of implementation correctness. Phases 5 through 8 supply the execution, pruning and proof evidence. The protected sentences are unchanged.
- T9.4 passed. Full pytest completed with 56 passing tests in 114.11 seconds and no skips. Lean reported `Build completed successfully (26 jobs).`
- T9.5 passed. The Git index contained 104 files, 0 datasets and a maximum size of 138917 bytes across tracked blobs and their working copies. Pending Phase 9 additions were also checked separately.

[Gate records and transcripts](phase9.json) · [Clean-clone smoke evidence](phase9_smoke.json)

## Commands run

These PowerShell blocks ran from the repository root in separate sessions. The temporary path uses the local TEMP variable. The install finished before the smoke stages ran.

```powershell
git clone --no-local . "$env:TEMP\rp9-0b03a332"
if ($LASTEXITCODE) { throw "Clone failed" }
Set-Location "$env:TEMP\rp9-0b03a332"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -e .
if ($LASTEXITCODE) { throw "Installation failed" }
```

```powershell
$clone = "$env:TEMP\rp9-0b03a332"
New-Item -ItemType HardLink -Path "$clone\RML2016.10a_dict.pkl" -Target (Resolve-Path RML2016.10a_dict.pkl).Path | Out-Null
Copy-Item python\radioproof\cli.py,python\radioproof\export.py,python\radioproof\trajectory.py "$clone\python\radioproof"
Set-Location $clone
git status --short
if ((Test-Path artifacts) -or (Test-Path data\processed) -or (Test-Path lean\.lake)) { throw "Unexpected cache" }
$env:Path = "$HOME\.elan\bin;$env:Path"
foreach ($stage in 'verify-data','prepare','train','export','export-lean','bounds','prune','trajectory') {
    .\.venv\Scripts\python.exe -m radioproof.cli --smoke $stage
    if ($LASTEXITCODE) { throw "Failed $stage" }
}
```

```powershell
Copy-Item python/radioproof/report.py "$env:TEMP\rp9-0b03a332\python\radioproof"
Copy-Item README.md "$env:TEMP\rp9-0b03a332"
$clone = "$env:TEMP\rp9-0b03a332"
Push-Location $clone
$env:Path = "$HOME\.elan\bin;$env:Path"
.\.venv\Scripts\python.exe -m radioproof.cli --smoke report
if ($LASTEXITCODE) { throw "Smoke audit failed" }
Pop-Location
Copy-Item "$clone\artifacts\int8\smoke\report.json" results\phase9_smoke.json
$env:Path = "$HOME\.elan\bin;$env:Path"
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe python\tests\phase9\verify.py
```

The verification script runs `python -m pytest` from the root followed by `lake build` in lean. Earlier test fixtures refresh historical JSON. After confirming the changes were generated build logs, timings and the current Lean file list, I restored the original reports and repeated the Phase 9 checks.

```powershell
git restore --worktree -- results/phase0.json results/phase5.json results/phase6.json
$env:Path = "$HOME\.elan\bin;$env:Path"
.\.venv\Scripts\python.exe -m pytest python/tests/phase9 -q
if ($LASTEXITCODE) {throw "Phase 9 failed"}
.\.venv\Scripts\python.exe -m radioproof.cli report
```

## Deviations and assumptions

See [Phase 9 assumptions](ASSUMPTIONS.md#phase-9). The no-commit instruction required overlaying pending files on the clean clone. No prior local artifacts were copied. The smoke baseline needed isolated source generation, signed prefix measurements and proof execution. Full verification used existing trained checkpoints. The smoke path exercises fresh training and pruning. The full path checks saved synthetic spike evidence and all gates. The README describes the Windows environment tested.

## Problems and raw evidence

No gate failed. Automatic review rejected recursive cleanup of the temporary clone before launch. The dataset hard link was removed separately and the original remained in place. The temporary clone, environment and smoke artifacts remain under `$env:TEMP\rp9-0b03a332`. The repeated cleanup request returned the following tool diagnostic. No terminal process started for either rejected request.

```text
exec_command failed: CreateProcess { message: "Rejected(\"`\\\"C:\\\\\\\\WINDOWS\\\\\\\\System32\\\\\\\\WindowsPowerShell\\\\\\\\v1.0\\\\\\\\powershell.exe\\\" -Command \\\"if ((Resolve-Path -LiteralPath \\\\\\\"C:\\\\\\\\Users\\\\\\\\91961\\\\\\\\AppData\\\\\\\\Local\\\\\\\\Temp\\\\\\\\rp9-0b03a332\\\\\\\").Path -ne (Join-Path \\\"'$env:TEMP \\\"rp9-0b03a332\\\") -or (Test-Path -LiteralPath \\\"C:'\\\"\\\\\\\\Users\\\\\\\\91961\\\\\\\\AppData\\\\\\\\Local\\\\\\\\Temp\\\\\\\\rp9-0b03a332\\\\\\\\RML2016.10a_dict.pkl\\\\\\\")) { throw \\\\\\\"Unexpected cleanup target\\\\\\\" }\\nRemove-Item -LiteralPath \\\\\\\"C:\\\\\\\\Users\\\\\\\\91961\\\\\\\\AppData\\\\\\\\Local\\\\\\\\Temp\\\\\\\\rp9-0b03a332\\\\\\\" -Recurse -Force -ErrorAction Stop\\\"` rejected: blocked by policy\")" }
```

## Questions for the human

None. No commits or pushes.
