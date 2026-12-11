"""Assemble checkpointed Qwen v_proj blocks into the full 128x896 matrix."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, required=True, choices=[16, 64])
    parser.add_argument("--full-dir", type=Path,
                        default=Path("progress/10_qwen_vproj/full"))
    parser.add_argument("--weights", type=Path,
                        default=Path("progress/10_qwen_vproj/v_proj_layer0.npz"))
    parser.add_argument("--out", type=Path,
                        default=Path("progress/10_qwen_vproj/assembled"))
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    base = args.full_dir / f"size_{args.size}"
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    W = np.asarray(np.load(args.weights, allow_pickle=False)["weight"], dtype=np.float64)
    H = np.zeros((128, 896), dtype=np.complex128)
    scale = np.ones((128, 896), dtype=float)
    origins = []
    missing = []
    for r in range(0, 128, args.size):
        for c in range(0, 896, args.size):
            rec = manifest["blocks"].get(f"{r},{c}")
            if not rec or not rec.get("complete"):
                missing.append((r, c))
                continue
            d = np.load(base / rec["file"], allow_pickle=False)
            H[r:r + args.size, c:c + args.size] = d["H_real"] + 1j * d["H_imag"]
            scale[r:r + args.size, c:c + args.size] = float(d["recovery_scale"])
            origins.append((r, c))
    if missing and not args.allow_partial:
        raise SystemExit(f"missing {len(missing)} blocks, e.g. {missing[:3]}; "
                         "use --allow-partial only for an incomplete diagnostic")
    W_hat = scale * H
    err = np.abs(W_hat - W)
    rel = float(np.linalg.norm(err) / np.linalg.norm(W)) if np.linalg.norm(W) else float("nan")
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "v_proj_assembled.npz",
                        weight=W_hat.real, original=W, H_real=H.real,
                        H_imag=H.imag, scale=scale, origins=np.asarray(origins),
                        relative_error=rel, max_absolute_error=float(err.max()))
    print(json.dumps({
        "blocks": len(origins), "missing": len(missing),
        "relative_error": rel, "max_absolute_error": float(err.max()),
        "out": str(args.out / "v_proj_assembled.npz"),
    }, indent=2))


if __name__ == "__main__":
    main()
