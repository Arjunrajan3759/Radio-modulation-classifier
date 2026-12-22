# Phase 0 report

Status: PASS

## Commands run

```powershell
.\.venv\Scripts\python.exe -m pip install --progress-bar off numpy matplotlib
.\.venv\Scripts\python.exe -m pip install --progress-bar off --index-url https://download.pytorch.org/whl/cpu torch
$ErrorActionPreference='Stop'
$dir = Join-Path $env:TEMP 'RadioProofElanSetup'
New-Item -ItemType Directory -Force $dir | Out-Null
curl.exe -fLsS https://github.com/leanprover/elan/releases/latest/download/elan-x86_64-pc-windows-msvc.zip -o "$dir\elan.zip"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
Expand-Archive "$dir\elan.zip" $dir -Force
& "$dir\elan-init.exe" -y --default-toolchain none
& "$HOME\.elan\bin\elan.exe" toolchain install leanprover/lean4:stable
$env:Path="$HOME\.elan\bin;$env:Path"
Set-Location lean
lean --version
lake build
Set-Location ..
.\.venv\Scripts\python.exe -m radioproof.cli verify-data
$env:Path="$HOME\.elan\bin;$env:Path"
.\.venv\Scripts\Activate.ps1
python -m pip check
python -m pytest python/tests/phase0 -v
```

## Gate results and key numbers

- T0.1 PASS. Python 3.13.7, numpy 2.5.5, torch 2.16.0+cpu, matplotlib 3.11.2, pytest 9.2.0. CUDA available = false. The installed versions match requirements.txt.
- T0.2 PASS. leanprover/lean4:v4.37.1 matches the compiler. Lake built RadioProof.Defs with the integer identity theorem. Build completed successfully (22 jobs).
- T0.3 PASS. 220000 samples in 220 arrays across 11 modulations and 20 SNR levels. All arrays have shape (1000, 2, 128) and dtype float32. NaNs = 0. Infinities = 0.
- T0.4 PASS. Git reported no tracked or pending data files. The following rules matched.

```text
.gitignore:2:*.pkl	RML2016.10a_dict.pkl
.gitignore:3:data/processed/	data/processed/probe
.gitignore:4:artifacts/	artifacts/probe
.gitignore:10:lean/.lake/	lean/.lake/probe
.gitignore:5:.venv/	.venv/probe
```

## Deviations / assumptions

The user's no-commit and no-push instruction supersedes the commit step. The scaffold already supplied the environment, package layout and ignore rules. Lake generated lean/lake-manifest.json during the build. See ASSUMPTIONS.md for the validation scope.

## Problems and raw evidence

No gate failures.

### verify-data

```text
{
  "key_count": 220,
  "modulations": [
    "8PSK",
    "AM-DSB",
    "AM-SSB",
    "BPSK",
    "CPFSK",
    "GFSK",
    "PAM4",
    "QAM16",
    "QAM64",
    "QPSK",
    "WBFM"
  ],
  "snrs_db": [
    -20,
    -18,
    -16,
    -14,
    -12,
    -10,
    -8,
    -6,
    -4,
    -2,
    0,
    2,
    4,
    6,
    8,
    10,
    12,
    14,
    16,
    18
  ],
  "shapes": [
    [
      1000,
      2,
      128
    ]
  ],
  "dtypes": [
    "float32"
  ],
  "samples": 220000,
  "nan_count": 0,
  "inf_count": 0,
  "valid": true
}
```

### Lean build

```text
Lean (version 4.37.1, x86_64-w64-windows-gnu, commit 6be762c4573d467cf3159beda61a8e74cc269a36, Release)
info: RadioProof: no previous manifest, creating one from scratch
info: toolchain not updated; already up-to-date
✔ [4/22] Built RadioProof.Check (1.0s)
✔ [6/22] Built RadioProof.Defs (1.2s)
✔ [8/22] Built RadioProof.Bounds (1.2s)
✔ [10/22] Built RadioProof.Net (1.1s)
✔ [12/22] Built RadioProof.Check:c.o (351ms)
✔ [13/22] Built RadioProof.Defs:c.o (307ms)
✔ [14/22] Built RadioProof.Bounds:c.o (256ms)
✔ [15/22] Built RadioProof.Net:c.o (257ms)
✔ [16/22] Built RadioProof (1.1s)
✔ [18/22] Built RadioProof:c.o (310ms)
✔ [19/22] Built Main (1.1s)
✔ [21/22] Built Main:c.o (235ms)
✔ [22/22] Built radioproof:exe (670ms)
Build completed successfully (22 jobs).
```

### Final checks

```text
No broken requirements found.
============================= test session starts =============================
platform win32 -- Python 3.13.7, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\91961\Desktop\LEAN_Proj\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\91961\Desktop\LEAN_Proj
configfile: pyproject.toml
collecting ... collected 4 items

python/tests/phase0/test_phase0.py::test_t0_1_cpu_environment PASSED     [ 25%]
python/tests/phase0/test_phase0.py::test_t0_2_lean_build PASSED          [ 50%]
python/tests/phase0/test_phase0.py::test_t0_3_dataset PASSED             [ 75%]
python/tests/phase0/test_phase0.py::test_t0_4_git_hygiene PASSED         [100%]

============================= 4 passed in 13.01s ==============================
```

## Questions for the human

None.
