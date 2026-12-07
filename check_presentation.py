"""Verify the offline presentation assets and computation on this machine."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from demo_tensor import run_demo
from demo_week05 import replay as replay_iris
from demo_week06 import replay as replay_mnist
from lumerical.live_digit import cached_forward, digital_forward, load_assets, recognize_pixels
from lumerical.live_digit_ui import HISTORY_RECORD, TOPOLOGY_RECORD
from lumerical.validation import compare_complex

ROOT = Path(__file__).resolve().parent


def model_hash_matches(raw, expected):
    """Match historical JSON bytes across Git's LF/CRLF checkout conversion."""
    lf = raw.replace(b"\r\n", b"\n")
    variants = (raw, lf, lf.replace(b"\n", b"\r\n"))
    return any(hashlib.sha256(value).hexdigest() == expected for value in variants)


def check_tensor():
    result = run_demo()
    if not result["passed"]:
        raise ValueError("tensor propagation or passivity check failed")
    return {"shape": result["output_shape"],
            "relative_error": result["restored_check"]["relative_error"]}


def check_iris():
    model = ROOT / "progress/05_ai_extension/models/seed_20261109.json"
    replay = replay_iris(json.loads(model.read_text(encoding="utf-8")))
    ideal = replay["versions"]["ideal_optical"]
    if ideal["prediction_agreement"] != 1.0 or not ideal["passivity_passed"]:
        raise ValueError("Iris ideal optical replay failed")
    return {"samples": len(replay["test_indices"]), "accuracy": ideal["accuracy"]}


def check_mnist():
    replay = replay_mnist()
    ideal = replay["versions"]["ideal_optical"]
    if ideal["prediction_agreement"] != 1.0 or not ideal["passivity_passed"]:
        raise ValueError("MNIST ideal optical replay failed")
    return {"illustration_samples": len(replay["test_indices"]),
            "prediction_agreement": ideal["prediction_agreement"]}


def check_cached_canvas():
    canvas = np.full((280, 280), 255.0)
    canvas[40:240, 130:155] = 0.0
    result = recognize_pixels(canvas.ravel(), 280, 280, mode="cached")
    model, _ = load_assets()
    cached = cached_forward(result["features_x"], weights=model["weights"])
    check = compare_complex(cached["restored"], result["digital"]["linear"])
    if not check["passed"] or not result["prediction_agreement"]:
        raise ValueError("cached optical matrix and digital baseline disagree")
    if result["live_interconnect_called"] or result["status"] != "cached_H_demo":
        raise ValueError("cached demonstration has an incorrect source label")
    return {"status": result["status"], "prediction": result["digital"]["prediction"],
            "relative_error": check["relative_error"]}


def check_saved_live_record():
    record = json.loads(HISTORY_RECORD.read_text(encoding="utf-8"))
    model, pca = load_assets(record["seed"])
    model_path = ROOT / record["model_file"]
    pca_path = ROOT / record["preprocessor_file"]
    if not model_hash_matches(model_path.read_bytes(), record["model_sha256"]):
        raise ValueError("saved live record refers to different model weights")
    if hashlib.sha256(pca_path.read_bytes()).hexdigest() != record["pca_sha256"]:
        raise ValueError("saved live record refers to a different PCA file")
    image = np.asarray(record["image_28"], dtype=np.uint8)
    if image.shape != (28, 28) or hashlib.sha256(image.tobytes()).hexdigest() != record["image_sha256"]:
        raise ValueError("saved live input image does not match its checksum")
    features = pca.transform(image[None])[0]
    if not compare_complex(features, record["features_x"])["passed"]:
        raise ValueError("saved live features differ from the frozen PCA output")
    expected = digital_forward(features, model["weights"])
    saved = record["optical"]["restored_linear"]
    actual = np.asarray(saved["real"]) + 1j * np.asarray(saved["imag"])
    check = compare_complex(actual, expected["linear"])
    if not check["passed"] or not record["live_interconnect_called"] or record["mode"] != "live":
        raise ValueError("saved live trace failed numerical/source validation")
    return {"source": "saved live record", "record": HISTORY_RECORD.stem,
            "recorded_seconds": record["elapsed_seconds"],
            "relative_error": check["relative_error"]}


def check_topology():
    topology = json.loads(TOPOLOGY_RECORD.read_text(encoding="utf-8"))
    count = len(topology["input_mesh"]["ops"]) + len(topology["output_mesh"]["ops"])
    if topology["size"] != 16 or count != 240 or len(topology["amplitude_transmissions"]) != 16:
        raise ValueError("presentation topology must contain 16 channels and 240 MZI")
    return {"channels": 16, "mzi_count": count}


def run_checks():
    checks = []
    for name, check in (("tensor", check_tensor), ("iris", check_iris),
                        ("mnist_illustrations", check_mnist),
                        ("cached_canvas", check_cached_canvas),
                        ("saved_live_record", check_saved_live_record),
                        ("topology", check_topology)):
        try:
            checks.append({"name": name, "passed": True, "details": check()})
        except Exception as exc:
            checks.append({"name": name, "passed": False, "error": str(exc)})
    return {"scope": "offline presentation rehearsal", "native_solver_run": False,
            "checks": checks, "passed": all(check["passed"] for check in checks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="save the rehearsal report as JSON")
    args = parser.parse_args()
    report = run_checks()
    for check in report["checks"]:
        print(f"{'PASS' if check['passed'] else 'FAIL'}  {check['name']}: "
              f"{json.dumps(check.get('details', check.get('error')), ensure_ascii=False)}")
    print("Scope: offline computation and saved live-record validation.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
                               + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
