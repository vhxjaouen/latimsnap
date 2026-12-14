import numpy as np

import latimsnap_i2i.cli as cli
from latimsnap_i2i import model_loader


class _FakeRunner:
    providers = ["CPUExecutionProvider"]

    def __init__(self, spec):
        self.spec = spec

    def load(self):
        pass

    def run(self, vol, progress=None, spacing=None):
        return vol + 0.4


def _run(tmp_path, monkeypatch, extra=()):
    vol = np.linspace(-1000, 1000, 24, dtype=np.float32).reshape(2, 3, 4)
    captured = {}

    monkeypatch.setattr(cli, "read_volume", lambda path, tp=0: (vol, None, [1.0, 1.0, 1.0]))
    monkeypatch.setattr(cli, "write_volume",
                        lambda path, out, head, src: captured.setdefault("out", out))
    monkeypatch.setattr(model_loader, "ModelRunner", _FakeRunner)
    rc = cli.main(["-i", "in.nii.gz", "-o", "out.nii.gz", "-q", *extra])
    assert rc == 0
    return captured["out"]


def test_cli_rounds_to_whole_hu_by_default(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch)
    assert np.all(out == np.rint(out))


def test_cli_no_round_keeps_float(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, extra=("--no-round",))
    assert not np.all(out == np.rint(out))
    np.testing.assert_allclose(out, out.astype(np.float32))
