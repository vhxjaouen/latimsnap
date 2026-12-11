"""The HTTP transfer path must hand the model a true (C, Z, Y, X) volume and
return the result in the client's (C, X, Y, Z) buffer order.

Regression test for a bug that shipped in the app bundle: ``server.py``
converted the ITK upload to the model layout with ``reshape`` + ``transpose``
and converted the result back with another ``reshape``. Those two conversions
happen to compose to the identity, so a pass-through model round-trips
perfectly -- but every real model received a *permuted* volume. The viewer then
showed the FOV repeated in a grid, because each returned axial slice was a
mixture of several input slices (a "bad matrix resize" artefact, no error).
"""

import base64
import gzip
import json

import numpy as np
import pytest
from starlette.testclient import TestClient

from latimsnap_i2i import server as server_mod


def _client(tmp_path):
    (tmp_path / "probe.json").write_text(json.dumps({
        "id": "probe",
        "name": "probe",
        "framework": "identity",
        "input_channels": 1,
        "output_channels": 1,
        "preprocessing": {"type": "identity"},
        "postprocessing": {"type": "identity"},
        "spatial": {"mode": "whole"},
        "output_dtype": "float32",
    }))
    return TestClient(server_mod.create_app(models_dir=str(tmp_path)))


def _upload_and_run(client, vol_xyz, spacing=(3.0, 1.0, 1.0)):
    from latimsnap_i2i.imgcodec import encode_raw

    # Legacy codec order (no "layout": "itk"): encode_raw()/decode_raw() are a
    # consistent pair, so this path keeps (C, X, Y, Z) with Z fastest.
    raw, meta = encode_raw(vol_xyz)
    meta.update({"spacing": list(spacing), "origin": [0.0, 0.0, 0.0]})
    return _upload_and_run_raw(client, raw, meta)


def _upload_and_run_raw(client, raw, meta):
    sid = client.get("/start_session").json()["session_id"]
    r = client.post("/upload_raw/%s" % sid,
                    files={"file": ("v.gz", gzip.compress(raw))},
                    data={"metadata": json.dumps(meta)})
    assert r.status_code == 200, r.text
    job = client.post("/run_transfer/%s" % sid, params={"model": "probe"}).json()["job_id"]

    pid = None
    for _ in range(600):
        p = client.get("/transfer_progress/%s" % sid, params={"job": job}).json()
        if p.get("status") in ("done", "error"):
            pid = p
            break
    assert pid is not None and pid.get("status") == "done", pid
    return client.get("/transfer_result/%s" % sid, params={"job": job}).json()


@pytest.fixture
def spy(monkeypatch):
    """Replace ModelRunner with a pass-through that records what it was given."""
    seen = []

    class SpyRunner:
        def __init__(self, spec):
            self.spec = spec

        def load(self):
            pass

        def run(self, vol, progress=lambda f: None, spatial_override=None, spacing=None):
            seen.append(np.array(vol, copy=True))
            return np.array(vol, copy=True)

    monkeypatch.setattr(server_mod, "ModelRunner", SpyRunner)
    return seen


def test_legacy_codec_layout_roundtrip(tmp_path, spy):
    """The non-ITK path (encode_raw/decode_raw) still round-trips as before."""
    from latimsnap_i2i.imgcodec import decode_raw

    # Distinct extents so that any axis mix-up changes the shape, and unique
    # values so that any mix-up changes the content.
    X, Y, Z = 40, 24, 16
    vol_xyz = np.arange(X * Y * Z, dtype=np.float32).reshape(1, X, Y, Z)

    d = _upload_and_run(_client(tmp_path), vol_xyz)

    # 1. The model saw the volume in (C, Z, Y, X), i.e. a real transpose.
    assert len(spy) == 1
    got = spy[0]
    assert got.shape == (1, Z, Y, X)
    assert np.array_equal(got, np.transpose(vol_xyz, (0, 3, 2, 1)))

    # 2. The result is declared (X, Y, Z) and holds the same data the client
    #    uploaded, so wrapping it in the source geometry aligns it.
    assert d["metadata"]["dimensions"] == [X, Y, Z]
    out = decode_raw(gzip.decompress(base64.b64decode(d["result"])), d["metadata"])
    assert out.shape == vol_xyz.shape
    assert np.array_equal(out, vol_xyz)


def test_itk_layout_buffer_is_x_fastest(tmp_path, monkeypatch):
    """LaTIM-SNAP uploads the raw ITK buffer (X fastest) and reads the result
    the same way. Both directions must be exact for a non-cubic volume.

    This is the case that was broken and shipped: the server decoded the ITK
    buffer as if Z were the fastest axis, so every model saw a permuted volume
    (visible as the FOV repeated in a grid) while `identity` still round-tripped
    -- the permutations compose to a no-op for a pass-through model.
    """
    from latimsnap_i2i import server as server_mod

    seen = []

    class SpyRunner:
        def __init__(self, spec):
            self.spec = spec

        def load(self):
            pass

        def run(self, vol, progress=lambda f: None, spatial_override=None, spacing=None):
            seen.append(np.array(vol, copy=True))
            return np.array(vol, copy=True)

    monkeypatch.setattr(server_mod, "ModelRunner", SpyRunner)

    # Non-cubic, distinct extents, unique values: any permutation is visible.
    X, Y, Z = 40, 24, 16
    vol_zyx = np.arange(Z * Y * X, dtype=np.float32).reshape(Z, Y, X)
    meta = {
        "dimensions": [X, Y, Z],           # ITK order
        "components_per_pixel": 1,
        "component_type": "float32",
        "spacing": [1.2, 1.2, 1.5],
        "layout": "itk",
    }
    d = _upload_and_run_raw(_client(tmp_path), vol_zyx.tobytes(), meta)

    # 1. The model got the volume ITK actually holds: (C, Z, Y, X).
    assert len(seen) == 1
    assert seen[0].shape == (1, Z, Y, X)
    assert np.array_equal(seen[0][0], vol_zyx)

    # 2. The result is an X-fastest buffer whose dims are [X, Y, Z].
    assert d["metadata"]["dimensions"] == [X, Y, Z]
    buf = gzip.decompress(base64.b64decode(d["result"]))
    assert len(buf) == Z * Y * X * 4
    assert np.array_equal(np.frombuffer(buf, np.float32).reshape(Z, Y, X), vol_zyx)


def test_job_failure_reason_reaches_the_client():
    """The GUI shows `message` from /transfer_progress, not `error`, so a failed
    job must copy the exception text into `message` (it used to stay "starting",
    i.e. the user saw "Transfer failed: starting" with no explanation)."""
    import time

    from latimsnap_i2i.jobs import JobManager

    jm = JobManager()
    job = jm.create("s", "m")

    def boom(_progress):
        raise RuntimeError("raw buffer size mismatch: got 10, expected 20")

    jm.submit(job, boom)
    for _ in range(200):
        snap = jm.snapshot(job.job_id)
        if snap["status"] in ("done", "error"):
            break
        time.sleep(0.01)
    snap = jm.snapshot(job.job_id)
    assert snap["status"] == "error"
    assert "raw buffer size mismatch" in snap["message"], snap
    assert "raw buffer size mismatch" in snap["error"]
