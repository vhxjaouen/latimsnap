"""End-to-end FastAPI integration tests for `framework: "nextrt_smore"` in `latimsnap_i2i`.

Verifies that:
  1. Model cards exported via `nextrt smore export --copy-weights` load cleanly
     into the FastAPI server and advertise `changes_geometry: True`, `axes_supported: False`.
  2. Uploading an anisotropic ITK-layout volume (with oblique direction matrix and
     non-zero origin) and running a `nextrt_smore` transfer returns an isotropic
     super-resolved ITK buffer whose updated `dimensions`, `spacing`, `origin`, and
     `direction` preserve the exact physical FOV center (< 1e-5 mm).
"""

import base64
import json
import time

import numpy as np
import pytest

nextrt_smore = pytest.importorskip("nextrt.smore")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from latimsnap_i2i import server as server_mod
from latimsnap_i2i.imgcodec import decode_raw_itk, gunzip_bytes, gzip_bytes
from latimsnap_i2i.smore_runner import _itk_metadata_to_affine


def _make_anisotropic_sphere_zyx(x=40, y=44, z=10):
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, z, dtype=np.float32),
        np.linspace(-1.0, 1.0, y, dtype=np.float32),
        np.linspace(-1.0, 1.0, x, dtype=np.float32),
        indexing="ij",
    )
    r = np.sqrt(xx**2 + yy**2 + zz**2)
    vol = (120.0 * (r < 0.72) + 80.0 * (r < 0.38)).astype(np.float32)
    return vol[None, ...]  # (1, Z, Y, X)


def _poll_until_done(client, sid, job_id, timeout=120.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        snap = client.get(f"/transfer_progress/{sid}?job={job_id}").json()
        if snap["status"] == "done":
            return snap
        if snap["status"] == "error":
            raise AssertionError(f"Transfer job failed: {snap}")
        time.sleep(0.05)
    raise TimeoutError("Transfer job timed out")


def test_nextrt_smore_pretrained_infer_and_geometry_roundtrip(tmp_path):
    import nibabel as nib
    import torch

    from nextrt.smore import (
        InferenceConfig,
        LossConfig,
        ModelConfig,
        PhysicsConfig,
        TrainConfig,
        run_pipeline,
    )
    from nextrt.smore.cli.export import main as export_smore_main

    # 1. Train a tiny 2-stage NAFNet SMORE model and export a LaTIM-SNAP model card
    gpu_id = 0 if torch.cuda.is_available() else -1
    train_vol_zyx = _make_anisotropic_sphere_zyx(x=48, y=48, z=12)
    train_xyz = train_vol_zyx[0].transpose(2, 1, 0)
    train_nii = tmp_path / "train_scan.nii.gz"
    nib.save(nib.Nifti1Image(train_xyz, np.diag([0.5, 0.5, 1.5, 1.0])), str(train_nii))

    wdir = tmp_path / "trained_weights"
    run_pipeline(
        in_fpath=train_nii,
        out_dir=tmp_path / "train_out",
        save_weight_dir=wdir,
        physics_cfg=PhysicsConfig(psf_mode="gaussian", dc_iters=1),
        model_cfg=ModelConfig(
            backbone="nafnet",
            pipeline="aa_sr",
            naf_width=16,
            naf_enc_blocks=(1, 1),
            naf_middle_blocks=1,
            naf_dec_blocks=(1, 1),
        ),
        loss_cfg=LossConfig(lambda_l1=1.0, lambda_l1_mssim=0.0, lambda_sobel=0.5, lambda_fft=0.0),
        train_cfg=TrainConfig(
            n_patches=16,
            batch_size=8,
            patch_size=32,
            n_iters=1,
            num_workers=0,
        ),
        infer_cfg=InferenceConfig(n_rots=2, batch_size=8),
        gpu_id=gpu_id,
        verbose=False,
    )

    models_dir = tmp_path / "models"
    export_smore_main([
        "--weight-dir", str(wdir),
        "--id", "smore_test_card",
        "--name", "SMORE Test Card",
        "--out-dir", str(models_dir),
        "--copy-weights",
        "--dc-iters", "2",
        "--n-rots", "2",
    ])

    # 2. Boot the FastAPI server with the exported model card
    client = TestClient(server_mod.create_app(models_dir=str(models_dir)))
    models_resp = client.get("/transfer_models").json()["models"]
    assert len(models_resp) == 1
    assert models_resp[0]["id"] == "smore_test_card"
    assert models_resp[0]["changes_geometry"] is True
    assert models_resp[0]["axes_supported"] is False

    # 3. Upload a DIFFERENT shape anisotropic scan (40x44x10, spacing 0.5x0.5x2.0)
    #    with an oblique 3D rotation matrix and non-zero origin
    theta = np.deg2rad(18.0)
    rot = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta),  np.cos(theta), 0.0],
        [0.0,            0.0,           1.0],
    ], dtype=np.float64)
    src_czyx = _make_anisotropic_sphere_zyx(x=40, y=44, z=10)
    in_meta = {
        "layout": "itk",
        "dimensions": [40, 44, 10],
        "spacing": [0.5, 0.5, 2.0],
        "origin": [-25.0, 12.5, -40.0],
        "direction": rot.reshape(-1).tolist(),
        "components_per_pixel": 1,
        "component_type": "float32",
    }

    sid = client.get("/start_session").json()["session_id"]
    payload = gzip_bytes(np.ascontiguousarray(src_czyx, dtype=np.float32).tobytes())
    up = client.post(
        f"/upload_raw/{sid}",
        files={"file": ("vol.raw.gz", payload, "application/gzip")},
        data={"metadata": json.dumps(in_meta)},
    )
    assert up.status_code == 200

    # 4. Run transfer & verify exact isotropic geometry + physical FOV center
    run_resp = client.post(f"/run_transfer/{sid}?model=smore_test_card")
    assert run_resp.status_code == 200
    job_id = run_resp.json()["job_id"]
    _poll_until_done(client, sid, job_id)

    res = client.get(f"/transfer_result/{sid}?job={job_id}").json()
    out_meta = res["metadata"]
    assert out_meta["dimensions"] == [40, 44, 40]
    np.testing.assert_allclose(out_meta["spacing"], [0.5, 0.5, 0.5], atol=1e-5)
    np.testing.assert_allclose(out_meta["direction"], in_meta["direction"], atol=1e-5)

    # Physical FOV center before and after SR must match exactly
    aff_in = _itk_metadata_to_affine(in_meta)
    aff_out = _itk_metadata_to_affine(out_meta)
    center_in = (aff_in @ np.array([(40 - 1) / 2.0, (44 - 1) / 2.0, (10 - 1) / 2.0, 1.0]))[:3]
    center_out = (aff_out @ np.array([(40 - 1) / 2.0, (44 - 1) / 2.0, (40 - 1) / 2.0, 1.0]))[:3]
    np.testing.assert_allclose(center_in, center_out, atol=1e-5)

    # Decoded ITK buffer matches dimensions=[40, 44, 40] and has finite float32 values
    raw_out = gunzip_bytes(base64.b64decode(res["result"]))
    arr_out = decode_raw_itk(raw_out, out_meta)
    assert arr_out.shape == (1, 40, 44, 40)
    assert np.isfinite(arr_out).all()
    assert float(arr_out.min()) >= 0.0
