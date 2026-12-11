"""Tests for the 3-D FiLM model path in the I2I server.

Two real bugs are pinned here:

  * ``_run_patches`` used to unpack a 3-D weight block into three names
    (``wz_, wy_, wx_ = w3[...]``), which only works when the slab depth is
    exactly 3. Every 3-D model with ``patch_z != 3`` raised
    "too many values to unpack". All shipped models were 2D (``mode: slice``),
    so the path had never been exercised.
  * The FiLM conditioning vector must be computed once per VOLUME and forwarded
    unchanged to every patch; the ONNX graph takes it as a second input.

No fastapi / server imports, so this runs with the plain ML venv.
"""

from __future__ import annotations

import numpy as np
import pytest


class _FakeOnnxSession:
    """Records what it was fed and returns the CBCT channel unchanged."""

    def __init__(self):
        self.calls = []

    def run(self, _outputs, feed):
        self.calls.append({k: np.asarray(v).shape for k, v in feed.items()})
        self.last_feed = feed
        x = feed["input"]
        return [np.array(x[:, :1], dtype=np.float32)]


def _spatial(patch_z):
    return {"mode": "patches", "dim": 3,
            "patch_size": [patch_z, 32, 32], "overlap": 0.25}


@pytest.mark.parametrize("patch_z", [1, 3, 8, 16])
def test_run_patches_supports_any_slab_depth(patch_z):
    from latimsnap_i2i.model_loader import _run_patches

    vol = np.random.default_rng(0).uniform(-1, 1, (1, 1, 20, 40, 40)).astype(np.float32)
    sess = _FakeOnnxSession()
    out = _run_patches(sess, "input", vol, 1, lambda f: None, _spatial(patch_z))
    assert out.shape == vol.shape
    # Identity model + partition of unity => the volume comes back unchanged.
    assert np.allclose(out, vol, atol=1e-5)


def test_run_patches_forwards_the_same_cond_to_every_patch():
    from latimsnap_i2i.model_loader import _run_patches

    vol = np.random.default_rng(1).uniform(-1, 1, (1, 1, 16, 40, 40)).astype(np.float32)
    cond = np.arange(19, dtype=np.float32)[None, :]
    sess = _FakeOnnxSession()
    _run_patches(sess, "input", vol, 1, lambda f: None, _spatial(8), cond=cond,
                 cond_name="cond")
    assert sess.calls, "runner was never called"
    for shapes in sess.calls:
        assert "cond" in shapes and shapes["cond"] == (1, 19)
    assert np.array_equal(sess.last_feed["cond"], cond)


def test_volume_quantiles_match_nextrt():
    """The server's cond must be bit-faithful to training-time quantiles."""
    nextrt = pytest.importorskip("nextrt.data.dataset")
    from latimsnap_i2i.model_loader import _cbct_volume_quantiles

    rng = np.random.default_rng(3)
    vol = rng.uniform(-1.0, 0.4, (40, 64, 64)).astype(np.float32)
    a = _cbct_volume_quantiles(vol, 16, -0.975)
    b = nextrt.compute_cbct_quantiles(vol)
    assert a.shape == (16,)
    assert np.allclose(a, b, atol=1e-6)


def test_build_cond_is_19d_and_spacing_aware():
    from latimsnap_i2i.model_loader import _build_cond

    vol = np.random.default_rng(4).uniform(-1.0, 0.4, (20, 40, 40)).astype(np.float32)
    cfg = {"type": "cbct_volume_quantiles", "n_quantiles": 16,
           "body_threshold_norm": -0.975, "spacing_log": True}
    cond = _build_cond(vol, cfg, spacing=(1.0, 1.0, 3.0))
    assert cond is not None and cond.shape == (1, 19)
    assert np.allclose(cond[0, :3], np.log([1.0, 1.0, 3.0]), atol=1e-6)
    # No conditioning config -> None, so unconditioned models keep working.
    assert _build_cond(vol, {}) is None


def test_run_patches_puts_patch_z_on_axis_1():
    """`run()` hands both spatial paths the model-native (C, Z, Y, X).

    The two paths used to disagree: `_run_plane` sliced axis 4 ("axial") while
    `_run_patches` applied patch_size[0] to axis 1. For an anisotropic model
    (patch_z=8 on 3 mm slices) that put the 8-slice slab on the wrong axis and
    silently destroyed the output.
    """
    from latimsnap_i2i.model_loader import _run_patches

    class _ShapeRecorder:
        def __init__(self):
            self.shapes = []

        def run(self, _outputs, feed):
            self.shapes.append(np.asarray(feed["input"]).shape)
            return [np.array(feed["input"][:, :1], dtype=np.float32)]

    # (N, C, Z, Y, X) with Z deliberately the smallest axis.
    vol = np.random.default_rng(11).uniform(-1, 1, (1, 1, 20, 40, 40)).astype(np.float32)
    rec = _ShapeRecorder()
    out = _run_patches(rec, "input", vol, 1, lambda f: None,
                       {"mode": "patches", "dim": 3,
                        "patch_size": [8, 32, 32], "overlap": 0.25})
    assert out.shape == vol.shape
    assert rec.shapes, "runner was never called"
    for shp in rec.shapes:
        assert shp[1] == 1        # channels
        assert shp[2] == 8, f"patch_z must land on Z (axis 2), got {shp}"
        assert shp[3] == 32 and shp[4] == 32
    assert np.allclose(out, vol, atol=1e-5)
