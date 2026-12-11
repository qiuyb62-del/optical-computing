r"""Full block extraction for the Qwen v_proj optical benchmark.

Usage examples (run from the repository root):

    .\.venv\Scripts\python.exe lumerical\qwen_vproj_full.py --size 16 --resume
    .\.venv\Scripts\python.exe lumerical\qwen_vproj_full.py --size 64 --resume

Each completed block is written atomically to blocks/block_rNNN_cNNN.npz with
H, recovery_scale, row/col origin and shape.  The manifest is updated after each
block, so a stopped run resumes at the first missing block.  This is a long
command: the 16x16 path needs 7,168 ONA solves and 64x64 needs 1,792.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lumerical.interconnect import (  # noqa: E402
    Port, add_ona, add_svd, connect, extract_forward, new_app, relative_error,
    save_json,
)
from lumerical.qwen_vproj_bench import (  # noqa: E402
    MemorySampler, update_svd,
)
from src.svd_matmul import compile_svd  # noqa: E402


def blocks_for(size):
    return [(r, c) for r in range(0, 128, size) for c in range(0, 896, size)]


def block_path(out, r, c):
    return out / "blocks" / f"block_r{r:03d}_c{c:03d}.npz"


def load_manifest(path):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"status": "running", "blocks": {}, "size": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, required=True, choices=[16, 64])
    parser.add_argument("--weights", type=Path,
                        default=ROOT / "progress/10_qwen_vproj/v_proj_layer0.npz")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "progress/10_qwen_vproj/full")
    parser.add_argument("--limit", type=int, default=0,
                        help="stop after N new blocks; 0 means all")
    parser.add_argument("--resume", action="store_true",
                        help="skip blocks already present and marked complete")
    args = parser.parse_args()

    size = args.size
    out = Path(args.out) / f"size_{size}"
    (out / "blocks").mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = load_manifest(manifest_path)
    manifest.update({"size": size, "status": "running",
                     "started": manifest.get("started") or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                     "weights": str(args.weights)})
    print(f"full size={size} out={out} blocks={len(blocks_for(size))}", flush=True)

    W = np.asarray(np.load(args.weights, allow_pickle=False)["weight"], dtype=np.float64)
    if W.shape != (128, 896):
        raise ValueError(f"expected [128,896], got {W.shape}")
    blocks = blocks_for(size)
    sampler = MemorySampler()
    sampler.start()
    app = None
    try:
        # Always build block 0 first.  It is also the reusable topology for all
        # later blocks of the same size.
        template_r, template_c = blocks[0]
        template_block = W[:size, :size]
        first_circuit = compile_svd(template_block)
        app = new_app(hide=True)
        try:
            app.redrawoff()
        except Exception:
            pass
        build_start = time.perf_counter()
        built = add_svd(app, "QWEN", first_circuit)
        ona = add_ona(app, size)
        for j, output in enumerate(built["outputs"]):
            connect(app, output, Port(ona, f"input {j + 1}"))
        try:
            app.redrawon()
        except Exception:
            pass
        manifest["build"] = {
            "seconds": time.perf_counter() - build_start,
            "template_block": [0, 0],
            "mzi_total": size * (size - 1),
        }
        print(f"template circuit built in {manifest['build']['seconds']:.3f}s", flush=True)

        done_new = 0
        for r, c in blocks:
            hp = block_path(out, r, c)
            rec = manifest["blocks"].get(f"{r},{c}")
            if rec and rec.get("complete") and hp.is_file():
                if args.resume:
                    print(f"skip complete {r},{c}", flush=True)
                    continue
            block = W[r:r + size, c:c + size]
            circuit = compile_svd(block)
            if (r, c) != (template_r, template_c):
                t0 = time.perf_counter()
                update_svd(app, built, circuit)
                update_s = time.perf_counter() - t0
            else:
                # update to the template's own parameters as well; harmless but
                # keeps timing comparable.
                t0 = time.perf_counter()
                update_svd(app, built, first_circuit)
                update_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            H = extract_forward(app, ona, built["inputs"], built["outputs"])
            solve_s = time.perf_counter() - t0
            s = float(circuit.recovery_scale)
            target = block / s
            rel = relative_error(H, target)
            np.savez_compressed(
                hp, H_real=H.real, H_imag=H.imag, recovery_scale=s,
                row=int(r), col=int(c), size=int(size),
                relative_error=float(rel),
                max_absolute_error=float(np.max(np.abs(H - target))),
            )
            manifest["blocks"][f"{r},{c}"] = {
                "row": r, "col": c, "file": str(hp.relative_to(out)),
                "complete": True, "update_seconds": update_s,
                "solve_seconds": solve_s, "relative_error": rel,
            }
            manifest["status"] = "running"
            save_json(manifest_path, manifest)
            done_new += 1
            print(f"block {r},{c} done rel={rel:.3e} "
                  f"update={update_s:.3f}s solve={solve_s:.3f}s", flush=True)
            if args.limit and done_new >= args.limit:
                manifest["status"] = "partial_limit"
                save_json(manifest_path, manifest)
                break
        else:
            manifest["status"] = "complete"
        manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        manifest["peak_rss_mb"] = sampler.stop() / (1024.0 * 1024.0)
        save_json(manifest_path, manifest)
        print(f"saved manifest {manifest_path}", flush=True)
    finally:
        sampler.stop()
        if app is not None:
            try:
                app.close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
