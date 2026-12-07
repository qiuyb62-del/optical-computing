import numpy as np
import pytest

from src.batch_optics import propagate_tensor
from src.nonideal import NonidealConfig, propagate_nonideal, realize_nonideal
from src.svd_matmul import compile_svd


@pytest.mark.parametrize("axis", [0, 1, 2, -1])
def test_tensor_axes_match_independent_contraction_without_mutating_input(axis):
    rng = np.random.default_rng(17)
    weights = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    base = rng.normal(size=(2, 3, 4)) + 1j * rng.normal(size=(2, 3, 4))
    fields = np.moveaxis(base, -1, axis)
    before = fields.copy()
    expected = np.moveaxis(np.einsum("ij,abj->abi", weights, base), -1, axis)
    actual = propagate_tensor(fields, compile_svd(weights), axis=axis)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
    np.testing.assert_array_equal(fields, before)


def test_tensor_reuses_one_nonideal_device_and_preserves_optical_scale():
    rng = np.random.default_rng(23)
    weights = rng.normal(size=(4, 4))
    device = realize_nonideal(compile_svd(weights),
                             NonidealConfig(phase_std_rad=0.01, loss_db_per_mzi=0.1),
                             seed=7)
    fields = rng.normal(size=(2, 3, 4)) + 1j * rng.normal(size=(2, 3, 4))
    expected = np.array([[propagate_nonideal(row, device, restore_scale=False)
                          for row in batch] for batch in fields])
    raw = propagate_tensor(fields, device, restore_scale=False)
    restored = propagate_tensor(fields, device)
    np.testing.assert_allclose(raw, expected, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(restored, device.recovery_scale * expected)


def test_tensor_vector_and_zero_matrix():
    circuit = compile_svd(np.zeros((4, 4)))
    output = propagate_tensor(np.arange(4), circuit)
    assert output.shape == (4,)
    np.testing.assert_array_equal(output, np.zeros(4))


@pytest.mark.parametrize("fields,axis", [
    (np.ones((2, 3)), -1), (np.ones((2, 4)), 2),
    (np.empty((0, 4)), -1), (np.array(1), -1),
    (np.ones(4), True), (np.ones(4), 0.5), (np.full(4, np.nan), -1),
])
def test_tensor_rejects_invalid_shape_axis_or_field(fields, axis):
    with pytest.raises(ValueError):
        propagate_tensor(fields, compile_svd(np.eye(4)), axis=axis)
