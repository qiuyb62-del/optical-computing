import json

import numpy as np
import pytest

from lumerical.live_digit import cached_forward, preprocess_canvas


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
    # centered: the stroke should occupy the middle rows/columns
    assert image[10:18, 13:15].min() == 255
    assert image[:3].max() == 0
    assert image[-3:].max() == 0


def test_preprocess_rejects_wrong_pixel_count():
    with pytest.raises(ValueError, match="pixel count"):
        preprocess_canvas([0.0] * 10, 28, 28)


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
