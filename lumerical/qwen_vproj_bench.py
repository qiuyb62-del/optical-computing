"""Short ONA benchmark for Qwen2.5-0.5B-Instruct layer-0 v_proj blocks.

This is a frequency-domain INTERCONNECT benchmark, not the older time-domain
MNIST measurement.  It builds one real Qwen weight block, measures a few
dispersed input columns through an ONA, then updates the same circuit with a
second real block to measure topology reuse.

The script deliberately writes partial results after every port so a solver
timeout or memory failure still leaves usable evidence.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import statistics
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lumerical.interconnect import (  # noqa: E402
    Port, add_ona, add_svd, app_version, connect, extract_forward,
    new_app, relative_error, save_json,
)
from src.svd_matmul import compile_svd  # noqa: E402


class MemorySampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self._stop = threading.Event()
        self._proc = None
        try:
            import psutil
            self._proc = psutil.Process(os.getpid())
        except Exception:
            self._proc = None

    def run(self):
        if self._proc is None:
            return
        while not self._stop.is_set():
            try:
                procs = [self._proc] + self._proc.children(recursive=True)
                total = 0
                for p in procs:
                    try:
                        total += p.memory_info().rss
                    except Exception:
                        pass
                self.peak = max(self.peak, total)
            except Exception:
                pass
            self._stop.wait(0.2)

    def stop(self):
        self._stop.set()
        self.join(timeout=1.0)
        return self.peak


def set_phase(app, name, value):
    app.setnamed(name, "phase shift", float(value))


def set_attenuation(app, name, amplitude):
    amplitude = float(amplitude)
    power_db = 300.0 if amplitude == 0.0 else -20.0 * math.log10(amplitude)
    app.setnamed(name, "attenuation", float(power_db))


def update_svd(app, built, circuit):
    """Update an already-built SVD circuit without changing its connections."""
    app.switchtodesign()
    updates = 0
    for mesh, ops, phases in (
        (built["input_mesh"], circuit.input_ops, circuit.input_phases),
        (built["output_mesh"], circuit.output_ops, circuit.output_phases),
    ):
        for idx, (m, theta, phi) in enumerate(ops):
            gate = f"{mesh['name']}_M{idx:04d}"
            for suffix, value in (
                ("PIN", phi), ("PARM", 2.0 * theta),
                ("POUT_U", -theta), ("POUT_L", -theta),
            ):
                try:
                    set_phase(app, f"{gate}_{suffix}", value)
                    updates += 1
                except Exception:
                    pass
        for j, phase in enumerate(phases):
            try:
                set_phase(app, f"{mesh['name']}_OUT{j}", phase)
                updates += 1
            except Exception:
                pass
    for j, amplitude in enumerate(circuit.amplitude_transmissions):
        try:
            set_attenuation(app, f"{built['name']}_ATT{j}", amplitude)
            updates += 1
        except Exception:
            pass
    return updates


def ports_spread(n, count=4):
    if count >= n:
        return list(range(n))
    return sorted(set(int(round(x)) for x in np.linspace(0, n - 1, count)))


def process_tree_rss_mb():
    try:
        import psutil
        p = psutil.Process(os.getpid())
        total = sum(x.memory_info().rss for x in [p] + p.children(recursive=True)
                    if x.is_running())
        return total / 1024 / 1024
    except Exception:
        return None


def run_one(size, weights, outdir, *, port_count=4, skip_reuse=False):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = outdir / f"short_{size}.log"
    result_path = outdir / f"short_{size}.json"
    h_path = outdir / f"partial_H_{size}.npz"

    def log(message):
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    payload = {
        "stage": "qwen_vproj_short_benchmark",
        "size": int(size),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "running",
        "stage_reached": "init",
        "weights_file": str(weights),
        "machine": {
            "cpu": platform.processor(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "lumerical_version": app_version(),
        },
        "ports": [],
        "port_timings": [],
        "peak_rss_mb": None,
        "compile": {},
        "build": {},
        "reuse": None,
        "timing": {},
        "partial_matrix": str(h_path),
    }
    log(f"start size={size} machine={payload['machine']}")

    data = np.load(weights, allow_pickle=False)
    W = np.asarray(data["weight"], dtype=np.float64)
    if W.shape != (128, 896):
        raise ValueError(f"expected Qwen v_proj [128,896], got {W.shape}")
    block = W[:size, :size]
    if not np.all(np.isfinite(block)):
        raise ValueError("non-finite Qwen block")

    sampler = MemorySampler()
    sampler.start()
    app = None
    H = np.zeros((size, size), dtype=np.complex128)
    measured = []
    try:
        payload["stage_reached"] = "compile"
        t0 = time.perf_counter()
        circuit = compile_svd(block)
        payload["compile"] = {
            "seconds": time.perf_counter() - t0,
            "mzi_per_mesh": size * (size - 1) // 2,
            "mzi_total": size * (size - 1),
            "recovery_scale": float(circuit.recovery_scale),
            "sigma_max": float(np.linalg.svd(block, compute_uv=False)[0]),
        }
        log(f"compile done {payload['compile']['seconds']:.3f}s "
            f"scale={circuit.recovery_scale:.6g}")

        payload["stage_reached"] = "app_create"
        t0 = time.perf_counter()
        app = new_app(hide=True)
        # A 16x16 SVD circuit has ~2,880 primitive elements and a 64x64 circuit
        # ~24,000.  Per-element viewport redraws make the latter effectively
        # unusable, so disable them for construction.
        try:
            app.redrawoff()
        except Exception:
            pass
        payload["build"]["app_create_seconds"] = time.perf_counter() - t0
        log("INTERCONNECT process created; redraw off")

        payload["stage_reached"] = "build_svd"
        t0 = time.perf_counter()
        built = add_svd(app, "QWEN", circuit)
        payload["build"]["svd_seconds"] = time.perf_counter() - t0
        log(f"add_svd done {payload['build']['svd_seconds']:.3f}s")

        payload["stage_reached"] = "build_ona"
        t0 = time.perf_counter()
        ona = add_ona(app, size)
        payload["build"]["ona_seconds"] = time.perf_counter() - t0
        log(f"ONA done {payload['build']['ona_seconds']:.3f}s")

        payload["stage_reached"] = "build_connections"
        t0 = time.perf_counter()
        for j, output in enumerate(built["outputs"]):
            connect(app, output, Port(ona, f"input {j + 1}"))
        payload["build"]["connections_seconds"] = time.perf_counter() - t0
        payload["build"].update({
            "seconds": (payload["build"]["svd_seconds"]
                        + payload["build"]["ona_seconds"]
                        + payload["build"]["connections_seconds"]),
            "size": size,
            "elements": 2 * (size * (size - 1) // 2) * 6 + size,
            "ona_inputs": size,
        })
        log(f"build done {payload['build']['seconds']:.3f}s")
        try:
            app.redrawon()
            app.redraw()
        except Exception:
            pass

        target = block / float(circuit.recovery_scale)
        ports = ports_spread(size, port_count)
        payload["ports"] = ports
        payload["stage_reached"] = "ports"

        # One port at a time: this preserves earlier columns if a later solve
        # fails, and gives a clean per-port wall-clock record.
        for j in ports:
            log(f"port {j} solve start")
            t0 = time.perf_counter()
            timing = []
            col = extract_forward(app, ona, built["inputs"], built["outputs"],
                                  ports=[j], timings=timing)
            wall = time.perf_counter() - t0
            H[:, j] = col[:, j]
            measured.append(int(j))
            np.savez_compressed(
                h_path,
                H_real=H.real, H_imag=H.imag, measured=np.asarray(measured),
                size=size, block_origin=[0, 0],
                recovery_scale=float(circuit.recovery_scale),
            )
            expected = target[:, j]
            actual = H[:, j]
            rel = relative_error(actual, expected)
            payload["port_timings"].append({
                "input": int(j),
                "wall_seconds": wall,
                "solve_seconds": timing[0]["solve_seconds"] if timing else None,
                "read_seconds": timing[0]["read_seconds"] if timing else None,
                "outputs_read": size,
                "relative_error": rel,
                "max_absolute_error": float(np.max(np.abs(actual - expected))),
            })
            log(f"port {j} done wall={wall:.3f}s solve="
                f"{timing[0]['solve_seconds'] if timing else -1:.3f}s read="
                f"{timing[0]['read_seconds'] if timing else -1:.3f}s "
                f"rel={rel:.3e}")

        payload["peak_rss_mb"] = sampler.stop() / (1024.0 * 1024.0)
        payload["status"] = "ok"
        payload["stage_reached"] = "short_done"
        payload["timing"].update({
            "measured_ports": len(ports),
            "mean_wall_seconds": float(statistics.mean(
                x["wall_seconds"] for x in payload["port_timings"])),
            "mean_solve_seconds": float(statistics.mean(
                x["solve_seconds"] for x in payload["port_timings"])),
            "mean_read_seconds": float(statistics.mean(
                x["read_seconds"] for x in payload["port_timings"])),
            "total_measured_seconds": float(sum(
                x["wall_seconds"] for x in payload["port_timings"])),
        })

        if not skip_reuse:
            payload["stage_reached"] = "reuse_compile"
            r0 = 32 if size == 16 else 64
            block2 = W[r0:r0 + size, r0:r0 + size]
            t0 = time.perf_counter()
            circuit2 = compile_svd(block2)
            compile2 = time.perf_counter() - t0
            target2 = block2 / float(circuit2.recovery_scale)
            payload["stage_reached"] = "reuse_update"
            t0 = time.perf_counter()
            updates = update_svd(app, built, circuit2)
            update_seconds = time.perf_counter() - t0
            payload["stage_reached"] = "reuse_verify"
            verify_port = ports[len(ports) // 2]
            timing2 = []
            t0 = time.perf_counter()
            col2 = extract_forward(app, ona, built["inputs"], built["outputs"],
                                   ports=[verify_port], timings=timing2)
            verify_wall = time.perf_counter() - t0
            actual2 = col2[:, verify_port]
            expected2 = target2[:, verify_port]
            payload["reuse"] = {
                "block_origin": [r0, r0],
                "compile_seconds": compile2,
                "update_seconds": update_seconds,
                "updates_applied": updates,
                "verify_port": verify_port,
                "verify_wall_seconds": verify_wall,
                "verify_solve_seconds": timing2[0]["solve_seconds"] if timing2 else None,
                "verify_read_seconds": timing2[0]["read_seconds"] if timing2 else None,
                "relative_error": relative_error(actual2, expected2),
                "max_absolute_error": float(np.max(np.abs(actual2 - expected2))),
            }
            log(f"reuse done update={update_seconds:.3f}s "
                f"verify_port={verify_port} rel="
                f"{payload['reuse']['relative_error']:.3e}")

        payload["stage_reached"] = "estimate"
        port_mean = payload["timing"]["mean_wall_seconds"]
        n = size
        block_full = (payload["compile"]["seconds"] + payload["build"]["seconds"]
                      + n * port_mean)
        block_reuse = (payload["compile"]["seconds"]
                       + (payload["reuse"]["update_seconds"] if payload["reuse"] else 0.0)
                       + n * port_mean)
        blocks = (128 // size) * (896 // size)
        if payload["reuse"]:
            layer_rebuild = blocks * block_full
            layer_reuse = (blocks * payload["compile"]["seconds"]
                           + payload["build"]["seconds"]
                           + (blocks - 1) * payload["reuse"]["update_seconds"]
                           + blocks * n * port_mean)
        else:
            layer_rebuild = layer_reuse = blocks * block_full
        payload["estimate"] = {
            "blocks": int(blocks),
            "ports_per_block": int(n),
            "single_block_full_build_seconds": float(block_full),
            "single_block_reuse_seconds": float(block_reuse),
            "layer_rebuild_seconds": float(layer_rebuild),
            "layer_reuse_seconds": float(layer_reuse),
            "formula": {
                "block_full": "compile + build + N * mean_port_wall",
                "block_reuse": "compile + update + N * mean_port_wall",
                "layer_rebuild": "blocks * block_full",
                "layer_reuse": "blocks*compile + first_build + (blocks-1)*update + blocks*N*mean_port_wall",
            },
        }
        save_json(result_path, payload)
        log(f"saved {result_path}")
    except BaseException as exc:
        payload["status"] = "failed"
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["peak_rss_mb"] = sampler.stop() / (1024.0 * 1024.0)
        try:
            np.savez_compressed(
                h_path, H_real=H.real, H_imag=H.imag,
                measured=np.asarray(measured), size=size,
                block_origin=[0, 0], error=payload["error"],
            )
        except Exception:
            pass
        save_json(result_path, payload)
        log(f"FAILED at {payload['stage_reached']}: {payload['error']}")
        raise
    finally:
        sampler.stop()
        if app is not None:
            try:
                app.close()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, required=True, choices=[16, 64])
    parser.add_argument("--weights", type=Path,
                        default=ROOT / "progress/10_qwen_vproj/v_proj_layer0.npz")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "progress/10_qwen_vproj/benchmark")
    parser.add_argument("--ports", type=int, default=4)
    parser.add_argument("--skip-reuse", action="store_true")
    args = parser.parse_args()
    run_one(args.size, args.weights, args.out, port_count=args.ports,
            skip_reuse=args.skip_reuse)


if __name__ == "__main__":
    raise SystemExit(main())
