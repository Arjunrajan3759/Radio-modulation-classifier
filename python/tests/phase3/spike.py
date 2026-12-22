"""Run the Phase 3 synthetic Lean spike on Windows. No model or dataset I/O."""

import argparse
import ast
import ctypes
import json
import os
import platform
import random
import shutil
import subprocess
import tempfile
import time
from ctypes import wintypes
from importlib.metadata import version
from pathlib import Path

from radioproof.config import SEED

ROOT = Path(__file__).resolve().parents[3]
LEAN = ROOT / "lean"
RESULTS = ROOT / "results"
# name, fan-in, outputs, lower input endpoint
SHAPES = [
    ("conv1", 10, 32, -128), ("conv2", 160, 32, 0), ("conv3", 96, 32, 0),
    ("dense1", 512, 32, 0), ("dense2", 32, 11, 0), ("dense1_2x", 512, 64, 0),
]
HEADER = """import RadioProof.Check
open RadioProof
set_option maxRecDepth 100000
set_option maxHeartbeats 0
"""


def make_layers():
    rng = random.Random(SEED)
    layers = {}
    for name, fan, count, lo in SHAPES:
        rows = []
        if name == "dense1_2x":
            rows.extend(layers["dense1"])
        for _ in range(count - len(rows)):
            weights = [rng.randint(-127, 127) for _ in range(fan)]
            rows.append((weights, rng.randint(-32768, 32767)))
        layers[name] = rows
    return layers


def width_python(weights, bias, lo, hi=127):
    """Search signed ranges using running prefix extrema, including the bias."""
    left = right = low = high = bias
    for w in weights:
        left += w * (lo if w >= 0 else hi)
        right += w * (hi if w >= 0 else lo)
        low, high = min(low, left), max(high, right)
    bits = 1
    while low < -(1 << (bits - 1)) or high >= (1 << (bits - 1)):
        bits += 1
    return bits


class Counters(ctypes.Structure):
    # PROCESS_MEMORY_COUNTERS, Windows SDK psapi.h
    _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                ("peak", ctypes.c_size_t), ("remaining", ctypes.c_size_t * 7)]


def run_lean(exe, directory, code):
    source = directory / "Spike.lean"
    source.write_text(code, encoding="utf-8")
    env = dict(os.environ, LEAN_PATH=str(LEAN / ".lake/build/lib/lean"))
    start = time.perf_counter()
    with subprocess.Popen(
        [exe, "-j1", "-s65536", "-o", "Spike.olean", source.name],
        cwd=directory, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace",
    ) as proc:
        try:
            output, _ = proc.communicate(timeout=900)
        except subprocess.TimeoutExpired:
            proc.kill()
            output, _ = proc.communicate()
            output += "\nTimed out after 900 seconds"
        elapsed = time.perf_counter() - start
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        # The process handle remains valid after exit until Popen releases it.
        if not ctypes.windll.kernel32.K32GetProcessMemoryInfo(
            wintypes.HANDLE(int(proc._handle)), ctypes.byref(counters), counters.cb
        ):
            raise ctypes.WinError()
    record = {"seconds": elapsed, "peak_bytes": counters.peak,
              "exit": proc.returncode, "output": output.strip()}
    if proc.returncode:
        print(output, flush=True)
    return record


def definitions(name, rows):
    code = [f"namespace {name}"]
    for i, (ws, bias) in enumerate(rows):
        code.append(f"def n{i} : Neuron := ({ws}, {bias})")
    refs = ", ".join(f"n{i}" for i in range(len(rows)))
    code.append(f"def layer : List Neuron := [{refs}]")
    return "\n".join(code) + "\n"


def proof(name, rows, lo, option):
    code = definitions(name, rows)
    if option == "B":
        for i in range(len(rows)):
            code += (f"theorem safe{i} : checkNeuron n{i}.1 n{i}.2 ({lo}) 127 32 = true"
                     " := by decide +kernel\n")
        code += "#print axioms safe0\n"
    else:
        tactic = "decide +kernel" if option == "A" else "native_decide"
        code += f"theorem safe : checkLayer layer ({lo}) 127 32 = true := by {tactic}\n"
        code += "#print axioms safe\n"
    return code + f"end {name}\n"


def retry_literal(tmp, report):
    exe = subprocess.check_output(["elan", "which", "lean"], cwd=LEAN, text=True).strip()
    flat = [w for ws, _ in make_layers()["dense1"] for w in ws]
    options = "set_option maxRecDepth 100000\nset_option maxHeartbeats 0\n"
    code = options + f"def weights : Array Int := #{flat}\n"
    report["literal_retry"] = run_lean(exe, tmp, code)
    print("literal_retry", report["literal_retry"], flush=True)


def benchmark(tmp, report):
    exe = subprocess.check_output(["elan", "which", "lean"], cwd=LEAN, text=True).strip()
    report["lean"] = subprocess.check_output([exe, "--version"], text=True).strip()
    layers = make_layers()
    flat = [w for ws, _ in layers["dense1"] for w in ws]
    literal = f"def weights : Array Int := #{flat}\n"
    report["literal"] = run_lean(exe, tmp, literal)
    print("literal", report["literal"], flush=True)
    retry_literal(tmp, report)
    negative = HEADER + """
def bad : List Neuron := [([127], 0)]
#eval checkLayer bad (-128) 127 14
#eval checkLayer bad (-128) 127 15
#eval checkNeuron [-1] 128 1 1 8
"""
    report["negative"] = run_lean(exe, tmp, negative)
    print("negative", report["negative"], flush=True)
    for name, fan, count, lo in SHAPES:
        rows = layers[name]
        entry = {"fan_in": fan, "outputs": count, "box": [lo, 127]}
        report["layers"][name] = entry
        entry["python"] = [width_python(w, b, lo) for w, b in rows]
        code = HEADER + definitions(name, rows)
        code += f"#eval layer.map fun n => minWidth n.1 n.2 ({lo}) 127\n"
        code += f"#eval layerWidth layer ({lo}) 127\nend {name}\n"
        widths = run_lean(exe, tmp, code)
        if widths["exit"]:
            raise RuntimeError(name)
        values, max_width = widths["output"].rsplit("\n", 1)
        entry["lean"] = ast.literal_eval(values)
        entry["width"] = int(max_width)
        if entry["lean"] != entry["python"] or entry["width"] != max(entry["python"]):
            raise ValueError(entry)
        print(name, "widths matched", entry["width"], flush=True)
        for option in "ABC":
            result = run_lean(exe, tmp, HEADER + proof(name, rows, lo, option))
            entry[option] = result
            print(name, option, result, flush=True)
            if result["exit"]:
                raise RuntimeError(f"{name} {option}")
    # Fresh, standalone Lake project: include the shared checker and all five layers.
    (tmp / "lakefile.toml").write_text(
        'name = "bench"\ndefaultTargets = ["Model"]\n[[lean_lib]]\nname = "Model"\n'
        '[[lean_lib]]\nname = "RadioProof"\nroots = ["RadioProof.Check"]\n',
        encoding="utf-8")
    shutil.copy(LEAN / "lean-toolchain", tmp)
    (tmp / "RadioProof").mkdir()
    shutil.copy(LEAN / "RadioProof/Check.lean", tmp / "RadioProof")
    model = HEADER + "".join(proof(n, layers[n], lo, "A") for n, _, _, lo in SHAPES[:-1])
    (tmp / "Model.lean").write_text(model, encoding="utf-8")
    start = time.perf_counter()
    build = subprocess.run(["lake", "build"], cwd=tmp, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    report["model_A"] = {"seconds": time.perf_counter() - start,
                         "exit": build.returncode, "output": build.stdout}
    build.check_returncode()


def save_report(report):
    report["method"] = {
        "weights": "uniform integers -127 through 127",
        "bias": "uniform integers -32768 through 32767",
        "memory": "Windows PeakWorkingSetSize in bytes for lean.exe",
        "timer": "perf_counter from launch through process completion",
        "lean_args": ["-j1", "-s65536", "-o", "Spike.olean", "Spike.lean"],
        "target_bits": 32,
        "literal_elements": len(make_layers()["dense1"]) * 512,
    }
    layers = report["layers"]
    if all(all(opt in layers.get(name, {}) for opt in "ABC") for name, *_ in SHAPES):
        real = [layers[name] for name, *_ in SHAPES[:-1]]
        report["matched_neurons"] = sum(len(r["lean"]) for r in real if r["lean"] == r["python"])
        report["summary"] = {}
        for opt in "ABC":
            base = layers["dense1"][opt]
            double = layers["dense1_2x"][opt]
            report["summary"][opt] = {
                "sum_seconds": sum(r[opt]["seconds"] for r in real),
                "max_peak_bytes": max(r[opt]["peak_bytes"] for r in real),
                "time_ratio": double["seconds"] / base["seconds"],
                "memory_ratio": double["peak_bytes"] / base["peak_bytes"],
            }
    (RESULTS / "phase3.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retry-literal", action="store_true",
                        help="Repeat only the raised-limit literal probe on existing results")
    args = parser.parse_args()
    if args.retry_literal:
        report = json.loads((RESULTS / "phase3.json").read_text(encoding="utf-8"))
    else:
        report = {"seed": SEED, "python": platform.python_version(), "layers": {},
                  "versions": {p: version(p) for p in ("numpy", "torch", "matplotlib", "pytest")}}
    try:
        with tempfile.TemporaryDirectory() as directory:
            if args.retry_literal:
                retry_literal(Path(directory), report)
            else:
                benchmark(Path(directory), report)
    finally:
        save_report(report)
    print(json.dumps(report["model_A"], ensure_ascii=True), flush=True)
