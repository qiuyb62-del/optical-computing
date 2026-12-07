"""Reproduce the fixed official-MNIST canvas-preprocessing regression audit.

Supply a copy of lumerical/live_digit.py from revision 3bf4707 with
--legacy-script. The same frozen seed 20261109 classifier evaluates original
official pixels and both canvas adapters. There is no training, tuning, data
download, or Lumerical run. These results are not fresh handwriting accuracy.
All generated artifacts are written under --out.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

# Importing the supplied legacy module must not create adjacent cache files.
sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lumerical.live_digit import load_assets, preprocess_canvas
from src.mnist_data import RESOURCES, parse_idx

SEED = 20261109
COUNT = 10000
LEGACY_SOURCE_SHA256 = 'c787bdcb14bd91ea17709d43fbcdceae92ed42f5f8a953206a5b3d6c684f97a6'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def portable_path(path: Path) -> str:
    """Report a repository-relative path, or only the external file's name."""
    path = path.resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def read_official_test(raw_dir: Path):
    arrays, provenance = [], []
    for name, is_images in [
        ("t10k-images-idx3-ubyte.gz", True),
        ("t10k-labels-idx1-ubyte.gz", False),
    ]:
        path = raw_dir / name
        compressed = path.read_bytes()
        actual_md5 = hashlib.md5(compressed).hexdigest()
        if actual_md5 != RESOURCES[name]:
            raise ValueError(f"MNIST checksum mismatch: {name}")
        arrays.append(parse_idx(gzip.decompress(compressed), count=COUNT,
                                images=is_images))
        provenance.append({
            "file": portable_path(path), "md5": actual_md5,
            "expected_md5": RESOURCES[name],
            "sha256": hashlib.sha256(compressed).hexdigest(),
            "bytes": len(compressed), "checksum_passed": True,
            "strict_idx_validation_passed": True,
        })
    return arrays[0], arrays[1], provenance


def summarize(labels: np.ndarray, prediction: np.ndarray, rejections: list):
    accepted = prediction >= 0
    correct = prediction == labels
    return {
        "total_samples": COUNT,
        "accepted_samples": int(accepted.sum()),
        "rejected_samples": int((~accepted).sum()),
        "correct": int(correct.sum()),
        "accuracy_full10000_rejects_count_as_errors": float(correct.mean()),
        "accuracy_accepted_only": (
            float(correct[accepted].mean()) if accepted.any() else None),
        "rejections": rejections,
        "per_class": {
            str(digit): {
                "total_samples": int((labels == digit).sum()),
                "accepted_samples": int((accepted & (labels == digit)).sum()),
                "correct": int((correct & (labels == digit)).sum()),
                "accuracy_full_class": float(correct[labels == digit].mean()),
            } for digit in range(10)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/mnist/raw",
                        help="Directory containing official MNIST test gzip files")
    parser.add_argument("--legacy-script", type=Path, required=True,
                        help="User-supplied live_digit.py backup from revision 3bf4707")
    parser.add_argument("--out", type=Path, default=ROOT / "work/canvas-audit",
                        help="Directory for every generated report and prediction file")
    args = parser.parse_args()
    args.raw_dir = args.raw_dir.expanduser().resolve()
    args.legacy_script = args.legacy_script.expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    started = time.perf_counter()

    paths = {
        "legacy_source": args.legacy_script,
        "new_source": ROOT / "lumerical/live_digit.py",
        "model": ROOT / f"progress/06_mnist/models/seed_{SEED}.json",
        "pca": ROOT / "progress/06_mnist/preprocessor.npz",
        "reproducer": Path(__file__).resolve(),
    }
    hashes_before = {name: sha256(path) for name, path in paths.items()}
    legacy_bytes = args.legacy_script.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(legacy_bytes).hexdigest() != LEGACY_SOURCE_SHA256:
        raise ValueError("Legacy source must match live_digit.py from revision 3bf4707")
    spec = importlib.util.spec_from_file_location("canvas_audit_legacy", args.legacy_script)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load the supplied legacy Python script")
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    if not callable(getattr(legacy, "preprocess_canvas", None)):
        raise ValueError("The supplied legacy script has no preprocess_canvas function")

    images, labels, raw_provenance = read_official_test(args.raw_dir)
    model, pca = load_assets(seed=SEED)
    if model.get("seed") != SEED:
        raise ValueError("Frozen model seed does not match 20261109")
    weights = {key: np.asarray(value, dtype=np.float64)
               for key, value in model["weights"].items()}

    def predict(batch):
        features = pca.transform(batch)
        linear = features @ weights["W1"].T
        logits = np.maximum(linear + weights["b1"], 0) @ weights["W2"].T + weights["b2"]
        if not np.isfinite(logits).all():
            raise ValueError("Classifier produced non-finite logits")
        return logits.argmax(axis=1)

    predictions = {"official_original": predict(images)}
    metrics = {"official_original": summarize(labels, predictions["official_original"], [])}
    for name, preprocess in [
        ("old_canvas_preprocess", legacy.preprocess_canvas),
        ("new_canvas_preprocess", preprocess_canvas),
    ]:
        processed, indices, rejections = [], [], []
        for index, image in enumerate(images):
            try:
                normalized, _ = preprocess((255 - image).ravel(), 28, 28)
            except ValueError as error:
                # The known adapter errors contain no filenames; sanitize all
                # provided machine paths as well, before recording the message.
                message = str(error)
                for path in [*paths.values(), args.raw_dir, args.out, ROOT]:
                    message = message.replace(str(path), portable_path(path))
                rejections.append({"index": index,
                                   "official_label": int(labels[index]),
                                   "error": message})
                continue
            processed.append(normalized)
            indices.append(index)
        prediction = np.full(COUNT, -1, dtype=np.int64)
        if indices:
            prediction[np.asarray(indices)] = predict(np.stack(processed))
        predictions[name] = prediction
        metrics[name] = summarize(labels, prediction, rejections)

    for name, path in paths.items():
        if hashes_before[name] != sha256(path):
            raise RuntimeError(f"Audit source changed during execution: {name}")
    old_prediction = predictions["old_canvas_preprocess"]
    new_prediction = predictions["new_canvas_preprocess"]
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "All 10000 checksum-verified official MNIST test images, converted to "
            "white-background black-ink arrays and sent to each canvas adapter at "
            "28x28. This is not fresh handwritten-canvas accuracy."),
        "plan": (
            "One fixed comparison of legacy and corrected preprocessing using the "
            "same frozen seed20261109 model; no training, tuning, or refitting."),
        "rejection_policy": (
            "Rejected inputs count as errors in the full10000 denominator. "
            "Accepted-only accuracy is also reported; no silent exclusions."),
        "seed": SEED,
        "legacy_revision_expected": "3bf4707",
        "provenance": {
            "official_test_files": raw_provenance,
            "files": {name: {"file": portable_path(path), "sha256": hashes_before[name]}
                      for name, path in paths.items()},
        },
        "metrics": metrics,
        "old_to_new": {
            "prediction_changed": int((old_prediction != new_prediction).sum()),
            "incorrect_to_correct": int(((old_prediction != labels) &
                                          (new_prediction == labels)).sum()),
            "correct_to_incorrect": int(((old_prediction == labels) &
                                          (new_prediction != labels)).sum()),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    report_name = "canvas-pipeline-benchmark.json"
    predictions_name = "canvas-pipeline-benchmark-predictions.npz"
    (args.out / report_name).write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    np.savez_compressed(args.out / predictions_name, labels=labels,
                        test_indices=np.arange(COUNT), **predictions)
    print(json.dumps({
        "report": report_name, "predictions": predictions_name,
        "results": {name: {"correct": row["correct"], "total": COUNT,
                           "rejected": row["rejected_samples"],
                           "accuracy": row["accuracy_full10000_rejects_count_as_errors"]}
                    for name, row in metrics.items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
