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

    sid = client.get("/start_session").json()["session_id"]
    raw, meta = encode_raw(vol_xyz)
    meta.update({"spacing": list(spacing), "origin": [0.0, 0.0, 0.0], "layout": "itk"})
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


def test_model_receives_z_y_x_and_result_is_x_fastest(tmp_path, spy):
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
