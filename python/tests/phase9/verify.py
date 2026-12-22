"""Run the complete suite and Lake outside pytest to avoid recursive test runs."""

import platform
import re
import subprocess
import sys
from importlib.metadata import version

from radioproof.report import RESULTS, ROOT, SEED, read, report, require, write_json


def run(command, directory):
    process = subprocess.Popen(command, cwd=directory, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, encoding="utf-8")
    lines = []
    for line in process.stdout:
        lines.append(line)
        print(line, end="", flush=True)
    if process.wait():
        raise SystemExit(process.returncode)
    return "".join(lines)


def main():
    tests = run([sys.executable, "-m", "pytest"], ROOT)
    summary = re.search(r"=+ (\d+) passed in ([\d.]+)s", tests)
    require(summary, "Expected a full pass without skips")
    lake = run(["lake", "build"], ROOT / "lean")
    require("Build completed successfully" in lake and "sorry" not in lake, "Unexpected Lake output")
    checks = report()
    smoke = read(RESULTS / "phase9_smoke.json")
    write_json(RESULTS / "phase9.json", {
        "seed": SEED, "python": platform.python_version(),
        "versions": {p: version(p) for p in ("torch", "numpy", "pytest", "matplotlib")},
        "lean": subprocess.check_output(["lean", "--version"], cwd=ROOT / "lean", text=True).strip(),
        "gates": {
            "T9.1": smoke, "T9.2": {"numeric_tokens": checks["numbers"]}, "T9.3": checks["claims"],
            "T9.4": {"passed": int(summary[1]), "seconds": float(summary[2]),
                     "pytest": tests, "lake": lake},
            "T9.5": checks["repository"],
        },
    })


if __name__ == "__main__":
    main()
