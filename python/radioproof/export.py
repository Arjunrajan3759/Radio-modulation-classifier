"""Export model JSON, test vectors and Lean data."""


import hashlib
import json
import platform
import random
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version

import numpy as np
import torch

from .config import SEED
from .data import MODULATIONS, PROCESSED, make_loaders
from .intref import NAMES, forward
from .quant import calibrate, fold_bn, quantize, quantize_input
from .train import FLOAT, RESULTS, ROOT, load_checkpoint

INT8 = ROOT / "artifacts" / "int8"


def write_json(path, value, *, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False, indent=None if compact else 2,
                               separators=(",", ":") if compact else None) + "\n",
                    encoding="utf-8")


def sample(loader, count):
    dataset = loader.dataset
    indices = np.random.default_rng(SEED).choice(dataset.indices, count, replace=False)
    return dataset.dataset.tensors[0][indices]


def validate(layers, loader, scale, *, wrap=False, reference=None, signed=False):
    with ThreadPoolExecutor(max_workers=3) as pool:
        def infer(batch):
            x, y, db = batch
            outputs, peaks = forward(layers, quantize_input(x.numpy(), scale),
                                     wrap=wrap, signed=signed)
            return outputs, peaks, y, db

        return _collect(pool.map(infer, loader), len(loader.dataset), wrap, reference)


def _collect(batches, size, wrap, reference):
    predictions, labels, snrs = [], [], []
    observed = {name: {} for name in NAMES}
    mismatches = {name: 0 for name in NAMES}
    offset = 0
    traces = {name: [] for name in NAMES}
    for i, (outputs, peaks, y, db) in enumerate(batches):
        for name, values in outputs.items():
            for key, value in peaks[name].items():
                reduce = min if key == "min_prefix" else max
                observed[name][key] = reduce(value, observed[name].get(key, value))
            if name != "dense2":
                if values.dtype != np.int8 or values.min() < 0 or values.max() > 127:
                    raise ValueError(f"{name} hidden range")
            if reference is None:
                traces[name].append(values)
            else:
                expected = reference[name][offset:offset + len(y)]
                mismatches[name] += int(np.count_nonzero(values != expected))
        predictions.append(outputs["dense2"].argmax(axis=1))
        labels.append(y.numpy())
        snrs.append(db.numpy())
        offset += len(y)
        if i % 40 == 0:
            print(f"wrap={wrap}: {offset}/{size}", flush=True)
    correct = np.concatenate(predictions) == np.concatenate(labels)
    high = np.concatenate(snrs) >= 0
    metrics = {"P": float(correct[high].mean()), "overall": float(correct.mean()),
               "samples": len(correct), "P_samples": int(high.sum()),
               "correct": int(correct.sum()), "P_correct": int(correct[high].sum())}
    if reference is None:
        traces = {name: np.concatenate(parts) for name, parts in traces.items()}
    return metrics, observed, traces, mismatches


@torch.inference_mode()
def export_model(*, smoke=False, point=None):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    loaders = make_loaders(256, smoke=smoke)
    processed = PROCESSED / "smoke" if smoke else PROCESSED
    folder = FLOAT / "smoke" if smoke else FLOAT
    dest = INT8 / ("smoke" if smoke else "baseline")
    report_path = (dest if smoke else RESULTS) / "phase4.json"
    baseline = json.loads(((folder if smoke else RESULTS) / "baseline.json").read_text())
    checkpoint = folder / "baseline.pt"
    if point is not None:
        checkpoint = folder / point["checkpoint"]
        dest = (INT8 / "smoke" if smoke else INT8) / checkpoint.stem
        baseline = {**baseline, "val_P0": point["val_P"], "val_overall": point["val_overall"],
                    "checkpoint_sha256": point["checkpoint_sha256"]}
        report_path = dest / "validation.json"
    for path, key in [(checkpoint, "checkpoint_sha256"), (processed / "split.npz", "split_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != baseline[key]:
            raise ValueError(f"Baseline mismatch: {path}")
    scale = json.loads((processed / "scales.json").read_text())["s_in"]
    # Preserve stored parameters exactly and avoid float32 cancellation in BN folding.
    original = load_checkpoint(checkpoint).double()
    folded = fold_bn(original)
    probe = sample(loaders["val"], 1000).double()
    diff = float((folded(probe) - original(probe)).abs().max())
    print("Fold max abs logit difference:", diff, flush=True)
    if diff > 1e-4:
        raise ValueError(f"T4.1 failed: {diff}")
    hidden, count = calibrate(folded, loaders["train"])
    layers, scales = quantize(folded, scale, hidden)
    versions = {p: version(p) for p in ("numpy", "torch", "matplotlib", "pytest")}
    report = {
        "seed": SEED, "smoke": smoke, "python": platform.python_version(), "versions": versions,
        "checkpoint_sha256": baseline["checkpoint_sha256"], "split_sha256": baseline["split_sha256"],
        "fold_samples": len(probe), "fold_max_abs": diff, "calibration_samples": count,
        "s_in": scale, "hidden_scales": hidden,
        "layers": {name: {**params, "requant": layer.get("requant")}
                   for name, params, layer in zip(NAMES, scales, layers)},
    }
    metrics, observed, reference, _ = validate(layers, loaders["val"], scale, signed=smoke or point is not None)
    for name, values in observed.items():
        report["layers"][name].update(values)
    float_val = {"P": baseline["val_P0"], "overall": baseline["val_overall"]}
    delta = {key: 100 * (metrics[key] - val) for key, val in float_val.items()}
    passed = abs(delta["P"]) <= 1.0 and abs(delta["overall"]) <= 1.5
    report.update(float_val=float_val, int8_val=metrics, delta_pts=delta, T4_4=passed)
    write_json(report_path, report)
    print(json.dumps(report, indent=2), flush=True)
    if not passed and not smoke:
        print("T4.4 failed. Stopping for human review.")
        return False

    wrapped, _, _, errors = validate(layers, loaders["val"], scale, wrap=True, reference=reference)
    report.update(wrapped_val=wrapped, mismatches=errors)
    write_json(report_path, report)
    if any(errors.values()) or metrics != wrapped or any(
        v["max_abs_prefix"] >= 2**31 for v in observed.values()
    ):
        raise ValueError(f"T4.5 failed: {errors}")
    model = {"name": dest.name, "input": {"channels": 2, "length": 128, "scale": scale,
                                         "lo": -128, "hi": 127},
             "layers": layers, "meta": {"classes": MODULATIONS, "versions": versions,
                                         "val_P": metrics["P"], "split_seed": SEED}}
    write_json(dest / "model.json", model, compact=True)
    vectors = export_vectors(layers, sample(loaders["test"], 1000).numpy(), scale)
    write_json(dest / "test_vectors.json", vectors, compact=True)
    report.update(vectors=len(vectors["inputs"]), activation_vectors=len(vectors["activations_first50"]["conv1"]))
    write_json(report_path, report)
    print("Validation and vector export complete.", flush=True)
    return True


def export_vectors(layers, samples, scale):
    inputs = quantize_input(samples, scale)
    outputs, _ = forward(layers, inputs)
    logits = outputs["dense2"]
    return {"inputs": inputs.tolist(), "logits": logits.tolist(),
            "argmax": logits.argmax(axis=1).tolist(),
            "activations_first50": {k: v[:50].tolist() for k, v in outputs.items()}}


def baseline_source(model):
    return model_source(model, "Baseline", [32]*4)


def model_source(model, module, channels):
    """Render only checked numeric fields, keeping one named list per neuron."""
    if len(model["layers"]) != len(NAMES) or not module.isalnum():
        raise ValueError("Invalid layer count or module name")
    if module == "Baseline" and model["name"] != "baseline":
        raise ValueError("Expected baseline")
    lines = [
        "-- Generated by radioproof.cli export-lean. Do not edit.",
        "import RadioProof.Net", "", "set_option maxRecDepth 100000",
        "set_option maxHeartbeats 0", "", f"namespace RadioProof.{module}", "",
    ]
    a, b, c, d = channels
    shapes = [(a, 2, 5), (b, a, 5), (c, b, 3), (d, 16*c), (11, d)]
    fields = []
    for name, layer, shape in zip(NAMES, model["layers"], shapes, strict=True):
        w, b = np.asarray(layer["w"]), np.asarray(layer["b"])
        if (w.shape != shape or b.shape != shape[:1] or w.dtype.kind != "i"
                or b.dtype.kind != "i" or w.min() < -127 or w.max() > 127
                or b.min() < -2**31 or b.max() >= 2**31):
            raise ValueError(f"Invalid weights or biases for {name}")
        refs = []
        for i, row in enumerate(w.reshape(shape[0], -1)):
            ref = f"{name}Neuron{i}"
            refs.append(ref)
            lines.append(f"def {ref} : Neuron := ({row.tolist()}, {int(b[i])})")
        lines.extend([f"def {name}Rows : List Neuron := [{', '.join(refs)}]", ""])
        rows = f"toRows {name}Rows"
        if name != "dense2":
            m, sh = layer["requant"]["M"], layer["requant"]["sh"]
            if type(m) is not int or type(sh) is not int or not (0 < m < 2**31 and 8 <= sh <= 40):
                raise ValueError(f"Invalid requantization for {name}")
            scale = f"⟨{m}, {sh}⟩"
        if len(shape) == 3:
            k = shape[2]
            if (layer["type"], layer["in_ch"], layer["out_ch"], layer["k"],
                    layer["pad"], layer["pool"]) != ("conv1d", shape[1], shape[0], k, k // 2, 2):
                raise ValueError(f"Invalid convolution for {name}")
            fields.append(f"  {name} := ⟨{rows}, {k}, {k // 2}, {scale}⟩")
        else:
            if (layer["type"], layer["in"], layer["out"]) != ("dense", shape[1], shape[0]):
                raise ValueError(f"Invalid dense layer for {name}")
            if name == "dense1":
                fields.extend([f"  hidden := {rows}", f"  scale := {scale}"])
            else:
                if "requant" in layer:
                    raise ValueError("Final layer must return raw logits")
                fields.append(f"  output := {rows}")
    lines.extend(["def network : Network where", *fields, "", f"end RadioProof.{module}", ""])
    return "\n".join(lines)


def export_lean():
    source = baseline_source(json.loads((INT8 / "baseline/model.json").read_text(encoding="utf-8")))
    path = ROOT / "lean/RadioProof/Model/Baseline.lean"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8", newline="\n")
    return path
