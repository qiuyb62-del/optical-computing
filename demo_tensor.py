"""Apply one four-channel optical circuit to a 2x3x4 complex tensor."""
import json

import numpy as np

from src.batch_optics import propagate_tensor
from src.svd_matmul import compile_svd
from src.svd_validation import comparison


def run_demo():
    rng = np.random.default_rng(9)
    weights = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    inputs = rng.normal(size=(2, 3, 4)) + 1j * rng.normal(size=(2, 3, 4))
    circuit = compile_svd(weights)
    optical = propagate_tensor(inputs, circuit, restore_scale=False)
    restored = circuit.recovery_scale * optical
    reference = np.einsum("ij,abj->abi", weights, inputs)
    restored_check = comparison(restored, reference)
    optical_check = comparison(optical, reference / circuit.recovery_scale)
    input_power = np.sum(np.abs(inputs) ** 2, axis=-1)
    output_power = np.sum(np.abs(optical) ** 2, axis=-1)
    passive = bool(np.all(output_power <= input_power * (1 + 1e-10)))
    return {
        "backend": "Python MZI propagation",
        "operation": "Y[a,b,i] = sum_j W[i,j] X[a,b,j]",
        "input_shape": list(inputs.shape),
        "weight_shape": list(weights.shape),
        "output_shape": list(restored.shape),
        "channel_axis": 2,
        "vectors_using_same_circuit": 6,
        "mzi_count": len(circuit.input_ops) + len(circuit.output_ops),
        "recovery_scale": float(circuit.recovery_scale),
        "restored_check": restored_check,
        "optical_check": optical_check,
        "passivity_passed": passive,
        "passed": restored_check["passed"] and optical_check["passed"] and passive,
    }


def main():
    result = run_demo()
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
