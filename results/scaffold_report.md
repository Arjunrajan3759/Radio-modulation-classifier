# RadioProof scaffold report

Editable installation succeeded. All ten tests skipped. All seven CLI subcommands with --smoke printed "not implemented yet" and exited with code 2. Phase 0 remains unstarted.

## Scope and assumptions

- Lean, Lake and elan were absent from PATH. The toolchain has a TODO and the build was skipped.
- Installed pytest for step 6b and pinned its installed version. NumPy, Torch and Matplotlib remain unpinned pending installation. Editable installation uses setuptools and leaves the ML dependencies separate.
- Added *.egg-info/ to ignore metadata from editable installation.
- The six planning documents were left unchanged. This is the initial commit, so the empty diff below has no tracked baseline. Their SHA-256 hashes matched across verification. The initial commit includes the original documents.
- The pickle was never opened or staged. Its size was 640919653 bytes before and after verification.
- The first conftest write preceded creation of python/tests. Retrying after the phase directories existed succeeded. The first pip attempt encountered a socket restriction and succeeded on retry with network access.

## Project tree

Excludes Git internals, caches, generated installation metadata, the virtual environment and the dataset. Includes local ignored data and artifact directories.

```text
.
  .gitignore
  AGENTS.md
  ARCH.md
  PHASES.md
  README.md
  SPECS.md
  TESTS.md
  artifacts
    float
    int8
  data
    processed
  lean
    Main.lean
    RadioProof.lean
    RadioProof
      Bounds.lean
      Check.lean
      Defs.lean
      Model
        .gitkeep
      Net.lean
      Proofs
        .gitkeep
    lakefile.lean
    lean-toolchain
  pyproject.toml
  python
    radioproof
      __init__.py
      bounds.py
      cli.py
      config.py
      data.py
      export.py
      intref.py
      model.py
      prune.py
      quant.py
      train.py
    tests
      conftest.py
      phase0
        .gitkeep
        test_phase0_placeholder.py
      phase1
        .gitkeep
        test_phase1_placeholder.py
      phase2
        .gitkeep
        test_phase2_placeholder.py
      phase3
        .gitkeep
        test_phase3_placeholder.py
      phase4
        .gitkeep
        test_phase4_placeholder.py
      phase5
        .gitkeep
        test_phase5_placeholder.py
      phase6
        .gitkeep
        test_phase6_placeholder.py
      phase7
        .gitkeep
        test_phase7_placeholder.py
      phase8
        .gitkeep
        test_phase8_placeholder.py
      phase9
        .gitkeep
        test_phase9_placeholder.py
  requirements.txt
  results
    .gitkeep
    README.txt
    scaffold_report.md
```

## Initial file creation error

```text
Set-Content : Could not find a part of the path 'C:\Users\91961\Desktop\LEAN_Proj\python\tests\conftest.py'.
At line:99 char:48
+ ... adioProof."""' | Set-Content -Encoding ascii python/tests/conftest.py
+                      ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    + CategoryInfo          : ObjectNotFound: (C:\Users\91961\...sts\conftest.py:String) [Set-Content], DirectoryNotFo 
   undException
    + FullyQualifiedErrorId : GetContentWriterDirectoryNotFoundError,Microsoft.PowerShell.Commands.SetContentCommand
 
```

## Step 6 and preservation checks

Commands are followed by their terminal output. Empty blocks indicate silent commands.

```powershell
python -m venv .venv
```

```text
```

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

```text
Obtaining file:///C:/Users/91961/Desktop/LEAN_Proj
  Installing build dependencies: started
  Installing build dependencies: finished with status 'error'
  error: subprocess-exited-with-error
  
  pip subprocess to install build dependencies did not run successfully.
  exit code: 1
  
  [7 lines of output]
  WARNING: Retrying (Retry(total=4, connect=None, read=None, redirect=None, status=None)) after connection broken by 'NewConnectionError('<pip._vendor.urllib3.connection.HTTPSConnection object at 0x000001A6FFF4D7F0>: Failed to establish a new connection: [WinError 10013] An attempt was made to access a socket in a way forbidden by its access permissions')': /simple/setuptools/
  WARNING: Retrying (Retry(total=3, connect=None, read=None, redirect=None, status=None)) after connection broken by 'NewConnectionError('<pip._vendor.urllib3.connection.HTTPSConnection object at 0x000001A6FFF35BD0>: Failed to establish a new connection: [WinError 10013] An attempt was made to access a socket in a way forbidden by its access permissions')': /simple/setuptools/
  WARNING: Retrying (Retry(total=2, connect=None, read=None, redirect=None, status=None)) after connection broken by 'NewConnectionError('<pip._vendor.urllib3.connection.HTTPSConnection object at 0x000001A6FFF35D10>: Failed to establish a new connection: [WinError 10013] An attempt was made to access a socket in a way forbidden by its access permissions')': /simple/setuptools/
  WARNING: Retrying (Retry(total=1, connect=None, read=None, redirect=None, status=None)) after connection broken by 'NewConnectionError('<pip._vendor.urllib3.connection.HTTPSConnection object at 0x000001A6FFF35E50>: Failed to establish a new connection: [WinError 10013] An attempt was made to access a socket in a way forbidden by its access permissions')': /simple/setuptools/
  WARNING: Retrying (Retry(total=0, connect=None, read=None, redirect=None, status=None)) after connection broken by 'NewConnectionError('<pip._vendor.urllib3.connection.HTTPSConnection object at 0x000001A6FFF35F90>: Failed to establish a new connection: [WinError 10013] An attempt was made to access a socket in a way forbidden by its access permissions')': /simple/setuptools/
  ERROR: Could not find a version that satisfies the requirement setuptools>=64 (from versions: none)
  ERROR: No matching distribution found for setuptools>=64
  [end of output]
  
  note: This error originates from a subprocess, and is likely not a problem with pip.
error: subprocess-exited-with-error

pip subprocess to install build dependencies did not run successfully.
exit code: 1

See above for output.

note: This error originates from a subprocess, and is likely not a problem with pip.
```

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m pip install pytest
```

```text
Obtaining file:///C:/Users/91961/Desktop/LEAN_Proj
  Installing build dependencies: started
  Installing build dependencies: finished with status 'done'
  Checking if build backend supports build_editable: started
  Checking if build backend supports build_editable: finished with status 'done'
  Getting requirements to build editable: started
  Getting requirements to build editable: finished with status 'done'
  Preparing editable metadata (pyproject.toml): started
  Preparing editable metadata (pyproject.toml): finished with status 'done'
Building wheels for collected packages: radioproof
  Building editable for radioproof (pyproject.toml): started
  Building editable for radioproof (pyproject.toml): finished with status 'done'
  Created wheel for radioproof: filename=radioproof-0.0.0-0.editable-py3-none-any.whl size=1224 sha256=189c2f09d58fb0b600d6e8f9992393e22e5b32a5f7f9cd7faaf5319389ff5eb4
  Stored in directory: C:\Users\91961\AppData\Local\Temp\pip-ephem-wheel-cache-6w3kheo2\wheels\d0\10\13\8d0e937d54b46e25937a23349e0e3e5257f47ffa27e2dabb9a
Successfully built radioproof
Installing collected packages: radioproof
Successfully installed radioproof-0.0.0

[notice] A new release of pip is available: 25.2 -> 26.3.1
[notice] To update, run: python.exe -m pip install --upgrade pip
Collecting pytest
  Downloading pytest-9.2.0-py3-none-any.whl.metadata (7.9 kB)
Collecting colorama>=0.4 (from pytest)
  Using cached colorama-0.4.6-py2.py3-none-any.whl.metadata (17 kB)
Collecting iniconfig>=2 (from pytest)
  Using cached iniconfig-2.3.1-py3-none-any.whl.metadata (2.8 kB)
Collecting packaging>=24 (from pytest)
  Using cached packaging-26.4-py3-none-any.whl.metadata (3.5 kB)
Collecting pluggy<2,>=1.6 (from pytest)
  Using cached pluggy-1.7.0-py3-none-any.whl.metadata (5.0 kB)
Collecting pygments>=2.15 (from pytest)
  Using cached pygments-2.21.0-py3-none-any.whl.metadata (2.5 kB)
Downloading pytest-9.2.0-py3-none-any.whl (411 kB)
Using cached pluggy-1.7.0-py3-none-any.whl (27 kB)
Using cached colorama-0.4.6-py2.py3-none-any.whl (25 kB)
Using cached iniconfig-2.3.1-py3-none-any.whl (7.6 kB)
Using cached packaging-26.4-py3-none-any.whl (140 kB)
Using cached pygments-2.21.0-py3-none-any.whl (1.3 MB)
Installing collected packages: pygments, pluggy, packaging, iniconfig, colorama, pytest

Successfully installed colorama-0.4.6 iniconfig-2.3.1 packaging-26.4 pluggy-1.7.0 pygments-2.21.0 pytest-9.2.0

[notice] A new release of pip is available: 25.2 -> 26.3.1
[notice] To update, run: python.exe -m pip install --upgrade pip
```

```powershell
.\.venv\Scripts\Activate.ps1
python -m radioproof.cli --help
python -m pytest python/tests -q
```

```text
usage: radioproof [-h] [--smoke]
                  {verify-data,prepare,train,prune,export,bounds,report} ...

positional arguments:
  {verify-data,prepare,train,prune,export,bounds,report}

options:
  -h, --help            show this help message and exit
  --smoke               request a short run
ssssssssss                                                               [100%]
10 skipped in 0.23s
```

```powershell
foreach ($name in 'elan','lean','lake') { if (!(Get-Command $name -ErrorAction SilentlyContinue)) { "$name absent from PATH" } }
```

```text
elan absent from PATH
lean absent from PATH
lake absent from PATH
```

```powershell
git status
git check-ignore -v RML2016.10a_dict.pkl
```

```text
On branch main

No commits yet

Untracked files:
  (use "git add <file>..." to include in what will be committed)
	.gitignore
	AGENTS.md
	ARCH.md
	PHASES.md
	README.md
	SPECS.md
	TESTS.md
	lean/
	pyproject.toml
	python/
	requirements.txt
	results/

nothing added to commit but untracked files present (use "git add" to track)
.gitignore:2:*.pkl	RML2016.10a_dict.pkl
```

```powershell
git diff --stat -- AGENTS.md SPECS.md ARCH.md PHASES.md TESTS.md README.md
```

```text
```

```powershell
(Get-Item -LiteralPath RML2016.10a_dict.pkl).Length
```

```text
640919653
```
