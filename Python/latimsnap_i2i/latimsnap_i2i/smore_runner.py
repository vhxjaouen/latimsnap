"""NextRT-SMORE runner adapter for `latimsnap_i2i` (`framework: "nextrt_smore"`).

Supports both:
  - ``mode: "infer"``      -- zero-retraining inference (~5 s/scan) using saved
                              NextRT-SMORE weights (exported via ``nextrt smore export``).
  - ``mode: "self_train"`` -- patient-specific self-supervised training + SR
                              (~5 min on RTX 5090) directly on the loaded scan.

Unlike same-grid ONNX I2I models, SMORE outputs an isotropic high-resolution
volume with updated ``dimensions``, ``spacing``, ``origin``, and ``direction``
preserving the exact physical FOV center.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

log = logging.getLogger("latimsnap_i2i.smore")


def _itk_metadata_to_affine(metadata: Optional[Dict[str, Any]]) -> np.ndarray:
    """Build a 4x4 voxel-to-physical affine matrix from ITK metadata."""
    meta = metadata or {}
    spacing = np.asarray(meta.get("spacing") or [1.0, 1.0, 1.0], dtype=np.float64)[:3]
    origin = np.asarray(meta.get("origin") or [0.0, 0.0, 0.0], dtype=np.float64)[:3]
    dir_raw = meta.get("direction") or [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    direction = np.asarray(dir_raw, dtype=np.float64).reshape(3, 3)

    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] = direction @ np.diag(spacing)
    aff[:3, 3] = origin
    return aff


def _affine_to_itk_metadata(
    affine: np.ndarray,
    shape_xyz: Tuple[int, int, int],
    base_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract ITK dimensions/spacing/origin/direction from an updated 4x4 affine."""
    lin = np.asarray(affine[:3, :3], dtype=np.float64)
    spacing = np.linalg.norm(lin, axis=0)
    spacing_safe = np.where(spacing > 1e-12, spacing, 1.0)
    direction = lin / spacing_safe[None, :]
    origin = np.asarray(affine[:3, 3], dtype=np.float64)

    out = dict(base_metadata or {})
    out.update({
        "dimensions": [int(shape_xyz[0]), int(shape_xyz[1]), int(shape_xyz[2])],
        "spacing": [float(s) for s in spacing],
        "origin": [float(o) for o in origin],
        "direction": [float(v) for v in direction.reshape(-1)],
        "components_per_pixel": 1,
        "component_type": "float32",
    })
    return out


def resolve_weight_dir(spec) -> Optional[Path]:
    """Resolve `spec.model['weight_dir']` relative to the model card directory."""
    raw = (spec.model or {}).get("weight_dir")
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute() and spec.base_dir:
        p = Path(spec.base_dir) / p
    return p.resolve()


def validate_smore_spec(spec) -> None:
    """Validate that `nextrt.smore` is installed and weights exist when `mode == 'infer'`."""
    try:
        import nextrt.smore  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Model %r requires `nextrt-smore`, which is not installed in this Python venv. "
            "Install it with: uv pip install -e ~/GITHUB/nextrt/packages/nextrt-core "
            "-e ~/GITHUB/nextrt/packages/nextrt-smore" % spec.id
        ) from exc

    mode = str(spec.spec.get("mode", "infer")).lower()
    if mode == "infer":
        wdir = resolve_weight_dir(spec)
        if wdir is None or not (wdir / "SR_best_weights.pt").exists():
            raise FileNotFoundError(
                "nextrt_smore infer model %r missing SR_best_weights.pt in weight_dir=%r"
                % (spec.id, str(wdir))
            )


def run_nextrt_smore(
    spec,
    vol_czyx: np.ndarray,
    base_metadata: Optional[Dict[str, Any]],
    progress: Callable[[float, Optional[str]], None],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run NextRT-SMORE (`infer` or `self_train`) on a `(C, Z, Y, X)` volume.

    Returns:
        `(out_czyx, updated_itk_metadata)` where `out_czyx` has shape
        `(1, Z_hr, Y_hr, X_hr)` float32 and `updated_itk_metadata` carries the
        exact isotropic `dimensions`, `spacing`, `origin`, and `direction`.
    """
    import nibabel as nib
    import torch

    from nextrt.smore import (
        InferenceConfig,
        LossConfig,
        ModelConfig,
        PhysicsConfig,
        SinGANConfig,
        TrainConfig,
        run_inference,
        run_pipeline,
    )

    progress(0.05, "preparing NextRT-SMORE input")

    # Convert (C, Z, Y, X) -> 3D scalar (X, Y, Z) matching ITK dimensions=[X, Y, Z]
    vol_3d = np.asarray(vol_czyx[0], dtype=np.float32).transpose(2, 1, 0).copy()
    affine = _itk_metadata_to_affine(base_metadata)

    pre = spec.preprocess or {}
    post = spec.postprocess or {}
    spatial = spec.spatial or {}
    mode = str(spec.spec.get("mode", "infer")).lower()
    gpu_id = 0 if torch.cuda.is_available() else -1

    phys_cfg = PhysicsConfig(
        psf_mode=str(post.get("psf_mode", "gaussian" if mode == "infer" else "espreso")),
        dc_iters=int(post.get("dc_iters", 5)),
        clip_min=pre.get("clip_min"),
        clip_max=pre.get("clip_max"),
        clamp_floor=post.get("clamp_floor", 0.0),
        clamp_ceil=post.get("clamp_ceil"),
    )
    infer_cfg = InferenceConfig(
        n_rots=int(spatial.get("n_rots", 4)),
        batch_size=int(spatial.get("infer_batch_size", 4)),
    )

    with tempfile.TemporaryDirectory(prefix="latimsnap_smore_") as tmpdir:
        tmp = Path(tmpdir)
        in_nii_path = tmp / "input.nii.gz"
        nib.save(nib.Nifti1Image(vol_3d, affine), str(in_nii_path))

        if mode == "infer":
            wdir = resolve_weight_dir(spec)
            if wdir is None:
                raise ValueError("nextrt_smore infer mode requires model.weight_dir")
            progress(0.20, "running NextRT-SMORE inference")
            out_path, _ = run_inference(
                in_fpath=in_nii_path,
                weight_dir=wdir,
                out_fpath=tmp / "output_sr.nii.gz",
                physics_cfg=phys_cfg,
                infer_cfg=infer_cfg,
                gpu_id=gpu_id,
                verbose=False,
            )
        elif mode == "self_train":
            train_spec = spec.spec.get("training") or {}
            preset = str(train_spec.get("preset", "fast")).lower()
            if preset == "turbo":
                m_cfg = ModelConfig(
                    backbone="nafnet",
                    pipeline="single",
                    single_grid="hr",
                    naf_width=32,
                    naf_enc_blocks=(2, 2, 2),
                    naf_middle_blocks=2,
                    naf_dec_blocks=(2, 2, 2),
                )
                t_cfg = TrainConfig(
                    n_patches=int(train_spec.get("n_patches", 48000)),
                    n_subsequent_patches=int(train_spec.get("n_subsequent_patches", 32000)),
                    batch_size=int(train_spec.get("batch_size", 32)),
                    patch_size=int(train_spec.get("patch_size", 48)),
                    n_aug_rots=4,
                    learning_rate=6e-4,
                    n_iters=int(train_spec.get("n_iters", 3)),
                    num_workers=int(train_spec.get("num_workers", 4)),
                )
                l_cfg = LossConfig(
                    lambda_ngf=float(train_spec.get("lambda_ngf", 0.0)),
                    alpha_ngf=float(train_spec.get("alpha_ngf", 0.015)),
                )
                phys_cfg.espreso_steps = int(train_spec.get("espreso_steps", 800))
                infer_cfg.n_rots = int(spatial.get("n_rots", 4))
            elif preset == "eclare_nafnet":
                m_cfg = ModelConfig(
                    backbone="eclare_nafnet",
                    pipeline="single",
                    single_grid="lr",
                    naf_width=int(train_spec.get("naf_width", 48)),
                    naf_enc_blocks=(2,),
                    naf_middle_blocks=4,
                    naf_dec_blocks=(2,),
                )
                t_cfg = TrainConfig(
                    n_patches=int(train_spec.get("n_patches", 192000)),
                    batch_size=int(train_spec.get("batch_size", 64)),
                    patch_size=int(train_spec.get("patch_size", 16)),
                    n_aug_rots=2,
                    learning_rate=2e-3,
                    n_iters=1,
                    num_workers=int(train_spec.get("num_workers", 4)),
                )
                l_cfg = LossConfig(
                    lambda_l1=1.0,
                    lambda_sobel=0.5,
                    lambda_l1_mssim=0.0,
                    lambda_fft=0.0,
                )
                phys_cfg.espreso_steps = int(train_spec.get("espreso_steps", 800))
                infer_cfg.n_rots = int(spatial.get("n_rots", 2))
            elif preset == "eclare":
                m_cfg = ModelConfig(
                    backbone="eclare",
                    pipeline="single",
                    single_grid="lr",
                    wdsr_blocks=int(train_spec.get("wdsr_blocks", 16)),
                    wdsr_channels=int(train_spec.get("wdsr_channels", 256)),
                )
                t_cfg = TrainConfig(
                    n_patches=int(train_spec.get("n_patches", 256000)),
                    batch_size=int(train_spec.get("batch_size", 128)),
                    patch_size=int(train_spec.get("patch_size", 12)),
                    n_aug_rots=2,
                    learning_rate=3e-4,
                    n_iters=1,
                    num_workers=int(train_spec.get("num_workers", 4)),
                )
                l_cfg = LossConfig(
                    lambda_l1=1.0,
                    lambda_sobel=0.5,
                    lambda_l1_mssim=0.0,
                    lambda_fft=0.0,
                )
                phys_cfg.espreso_steps = int(train_spec.get("espreso_steps", 800))
                infer_cfg.n_rots = int(spatial.get("n_rots", 2))
            elif preset == "quality":
                m_cfg = ModelConfig(
                    backbone=str((spec.model or {}).get("backbone", "nafnet")),
                    pipeline=str((spec.model or {}).get("pipeline", "single")),
                    single_grid="hr",
                    naf_width=64,
                    naf_enc_blocks=(2, 2, 4, 6),
                    naf_middle_blocks=6,
                    naf_dec_blocks=(2, 2, 2, 2),
                )
                t_cfg = TrainConfig(
                    n_patches=int(train_spec.get("n_patches", 128000)),
                    n_subsequent_patches=int(train_spec.get("n_subsequent_patches", 96000)),
                    patch_size=int(train_spec.get("patch_size", 64)),
                    n_iters=int(train_spec.get("n_iters", 3)),
                    num_workers=int(train_spec.get("num_workers", 4)),
                )
                l_cfg = LossConfig(
                    lambda_ngf=float(train_spec.get("lambda_ngf", 0.0)),
                    alpha_ngf=float(train_spec.get("alpha_ngf", 0.015)),
                )
            else:  # "fast" default (~5 min, +3.15 dB, 1-stage HR NAFNet w=64, p=64, iSMORE x3)
                m_cfg = ModelConfig(
                    backbone=str((spec.model or {}).get("backbone", "nafnet")),
                    pipeline=str((spec.model or {}).get("pipeline", "single")),
                    single_grid="hr",
                    naf_width=64,
                    naf_enc_blocks=(2, 2, 4, 6),
                    naf_middle_blocks=6,
                    naf_dec_blocks=(2, 2, 2, 2),
                )
                t_cfg = TrainConfig(
                    n_patches=int(train_spec.get("n_patches", 64000)),
                    n_subsequent_patches=int(train_spec.get("n_subsequent_patches", 48000)),
                    patch_size=int(train_spec.get("patch_size", 64)),
                    n_iters=int(train_spec.get("n_iters", 3)),
                    num_workers=int(train_spec.get("num_workers", 4)),
                )
                l_cfg = LossConfig(
                    lambda_ngf=float(train_spec.get("lambda_ngf", 0.0)),
                    alpha_ngf=float(train_spec.get("alpha_ngf", 0.015)),
                )

            save_wdir = train_spec.get("save_weight_dir")
            progress(0.15, "self-training NextRT-SMORE on scan")
            out_path, _ = run_pipeline(
                in_fpath=in_nii_path,
                out_dir=tmp / "smore_run",
                physics_cfg=phys_cfg,
                model_cfg=m_cfg,
                loss_cfg=l_cfg,
                singan_cfg=SinGANConfig(enabled=False),
                train_cfg=t_cfg,
                infer_cfg=infer_cfg,
                save_weight_dir=save_wdir,
                gpu_id=gpu_id,
                verbose=False,
            )
        else:
            raise ValueError("unknown nextrt_smore mode %r (expected 'infer' or 'self_train')" % mode)

        progress(0.90, "packaging isotropic output")
        sr_nii = nib.load(str(out_path))
        sr_xyz = np.asarray(sr_nii.get_fdata(dtype=np.float32), dtype=np.float32)
        sr_aff = np.asarray(sr_nii.affine, dtype=np.float64)

    out_czyx = np.ascontiguousarray(sr_xyz.transpose(2, 1, 0)[None, ...], dtype=np.float32)
    out_meta = _affine_to_itk_metadata(sr_aff, sr_xyz.shape, base_metadata=base_metadata)
    progress(0.98, "done")
    return out_czyx, out_meta
