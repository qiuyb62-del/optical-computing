import json

import numpy as np
import pytest

from lumerical.live_digit import _resize_area, cached_forward, preprocess_canvas


def test_preprocess_rejects_blank_canvas():
    blank = np.full((280, 280), 255.0)
    with pytest.raises(ValueError, match="empty canvas"):
        preprocess_canvas(blank.ravel(), 280, 280)


def test_preprocess_centers_a_stroke_in_28x28():
    canvas = np.full((280, 280), 255.0)
    canvas[40:240, 130:155] = 0.0
    image, meta = preprocess_canvas(canvas.ravel(), 280, 280)
    assert image.shape == (28, 28)
    assert image.dtype == np.uint8
    assert image.max() == 255
    assert meta["source_width"] == 280
    assert meta["bbox"] == [130, 40, 155, 240]
    # MNIST ink is centered around pixel 14 (not the bounding-box center).
    assert image[10:18, 14].min() == 255
    assert image[:3].max() == 0
    assert image[-3:].max() == 0


def test_preprocess_rejects_wrong_pixel_count():
    with pytest.raises(ValueError, match="pixel count"):
        preprocess_canvas([0.0] * 10, 28, 28)


def test_resize_preserves_subpixel_stroke_coverage():
    # A fine checkerboard has half coverage in every 2x2 output footprint.
    image = (np.indices((8, 8)).sum(axis=0) % 2).astype(float)
    resized = _resize_area(image, 4, 4)
    np.testing.assert_allclose(resized, 0.5)


def test_preprocess_centers_ink_mass_and_ignores_canvas_translation():
    patch = np.full((100, 70), 255.0)
    patch[:30, :] = 0
    patch[:, 50:65] = 0
    first = np.full((220, 220), 255.0)
    second = first.copy()
    first[20:120, 30:100] = patch
    second[95:195, 110:180] = patch
    image, meta = preprocess_canvas(first.ravel(), 220, 220)
    moved, _ = preprocess_canvas(second.ravel(), 220, 220)
    np.testing.assert_array_equal(image, moved)
    rows, cols = np.indices(image.shape)
    center = np.array([(image * cols).sum(), (image * rows).sum()]) / image.sum()
    np.testing.assert_allclose(center, [14, 14], atol=0.51, rtol=0)
    assert meta['algorithm'] == 'area_resize_ink_centroid_v2'
    assert meta['centroid_before_xy'][1] < 12


def test_preprocess_accepts_narrow_valid_digit_stroke():
    canvas = np.full((28, 28), 255.0)
    canvas[4:24, 13:15] = 0
    image, _ = preprocess_canvas(canvas.ravel(), 28, 28)
    assert image.shape == (28, 28)
    assert np.count_nonzero(image) >= 20


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_preprocess_rejects_nonfinite_pixels(bad):
    with pytest.raises(ValueError, match='finite'):
        preprocess_canvas(np.full((28, 28), bad), 28, 28)


def test_cached_matrix_must_match_selected_frozen_weights(tmp_path):
    path = tmp_path / "cached.json"
    matrix = np.eye(16) / 2
    path.write_text(json.dumps({"H": {"real": matrix.tolist(),
                                     "imag": np.zeros_like(matrix).tolist()},
                                "recovery_scale": 2.0}), encoding="utf-8")
    x = np.arange(16)
    actual = cached_forward(x, path=path, weights={"W1": np.eye(16)})
    np.testing.assert_allclose(actual["restored"], x)
    with pytest.raises(ValueError, match="does not match"):
        cached_forward(x, path=path, weights={"W1": np.eye(16) * 3})


@pytest.mark.parametrize("scale", [float("nan"), float("inf"), 0.0])
def test_cached_matrix_rejects_invalid_recovery_scale(tmp_path, scale):
    path = tmp_path / "cached.json"
    path.write_text(json.dumps({"H": {"real": np.eye(16).tolist(),
                                     "imag": np.zeros((16, 16)).tolist()},
                                "recovery_scale": scale}), encoding="utf-8")
    with pytest.raises(ValueError, match="recovery scale"):
        cached_forward(np.ones(16), path=path)
