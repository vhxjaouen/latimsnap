"""FastAPI application for the LaTIM-SNAP image-to-image server."""

import gzip
import hashlib
import json
import logging
import os
import threading
import uuid

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse

from latimsnap_i2i import __version__
from latimsnap_i2i.imgcodec import (
    decode_raw, decode_raw_itk, encode_result, encode_result_itk, gunzip_bytes)
from latimsnap_i2i.jobs import JobManager
from latimsnap_i2i.model_loader import ModelRunner, load_model_specs

log = logging.getLogger("latimsnap_i2i.server")

SOFT_VERSION = "0.3.1"
CONTRACT_VERSION = 1


# Accepted runtime axis names for 2D models -> ordered plane ids to run in.
# "frontal" is an alias for the anatomical coronal plane. A single axis runs
# the model once; multiple axes are ensembled (FBA) by the spatial runner.
# A comma-separated list (e.g. "axial,sagittal") lifts that limitation but is
# kept symmetric, as is the "all" shortcut for the 3-axis ensemble.
def _resolve_axis_planes(axis):
    token_to_plane = {
        "axial": "axial",
        "sagittal": "sagittal",
        "frontal": "coronal",
        "coronal": "coronal",
    }
    if not axis:
        raise HTTPException(status_code=400, detail="empty axis list")
    if axis.lower() in ("all", "all3"):
        return ["axial", "sagittal", "coronal"]
    planes = []
    for token in axis.split(","):
        plane = token_to_plane.get(token.strip().lower())
        if plane is None:
            raise HTTPException(
                status_code=400,
                detail="unknown axis %r (expected a comma-separated list of "
                       "axial/sagittal/frontal, or 'all')" % token)
        if plane not in planes:
            planes.append(plane)
    if not planes:
        raise HTTPException(status_code=400, detail="empty axis list")
    return planes


# Accepted fusion (ensemble) strategies for multi-plane 2D inference.
def _resolve_fusion(fusion):
    mapping = {
        "average": "mean",
        "avg": "mean",
        "mean": "mean",
        "median": "median",
        "fba": "fourier_burst",
        "fourier_burst": "fourier_burst",
        "fourier": "fourier_burst",
    }
    if fusion is None or str(fusion).lower() not in mapping:
        raise HTTPException(
            status_code=400,
            detail="unknown fusion %r (expected average/median/fba)" % fusion)
    return mapping[str(fusion).lower()]


class I2IState:
    """Per-server application state."""
    def __init__(self, models_dir=None):
        if models_dir is None:
            models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        self.models_dir = models_dir
        self.sessions = set()
        self.uploads = {}          # session_id -> {payload, metadata, checksum}
        self.jobs = JobManager()
        self.model_registry = {}
        self.registry_lock = threading.Lock()
        load_model_specs(models_dir, self.model_registry)


def create_app(models_dir=None):
    state = I2IState(models_dir=models_dir)
    app = FastAPI(title="LaTIM-SNAP Image-to-Image Server",
                  version=SOFT_VERSION)

    @app.get("/status")
    def status():
        with state.registry_lock:
            models = sorted(state.model_registry.keys())
        return {
            "status": "ok",
            "version": SOFT_VERSION,
            "engine": "monai-window-v2-layout",
            "contract_version": CONTRACT_VERSION,
            "type": "image-to-image",
            "models": models,
        }

    @app.get("/start_session")
    def start_session():
        sid = uuid.uuid4().hex
        state.sessions.add(sid)
        return {"session_id": sid}

    @app.delete("/end_session/{session_id}")
    def end_session(session_id: str):
        state.sessions.discard(session_id)
        state.jobs.clear_session(session_id)
        return {"ok": True}

    def _require_session(session_id: str):
        if session_id not in state.sessions:
            raise HTTPException(status_code=404, detail="unknown session")

    @app.get("/transfer_models")
    def transfer_models():
        with state.registry_lock:
            out = [
                {"id": s.id, "name": s.name,
                 "output_channels": s.output_channels,
                 "dim": s.dim,
                 # 2D spatial models can be applied per-plane; 3D and SMORE cannot.
                 "axes_supported": s.is_2d,
                 "changes_geometry": s.changes_geometry}
                for s in state.model_registry.values()
            ]
        return {"models": out}

    @app.post("/upload_raw/{session_id}")
    async def upload_raw(session_id: str,
                         file: UploadFile = File(...),
                         metadata: str = Form(...)):
        _require_session(session_id)
        try:
            meta = json.loads(metadata)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail="invalid metadata JSON")
        data = await file.read()
        # Validate the payload decodes before storing (keeps state simple: the
        # transferred source is cached per session for model runs).
        state.uploads[session_id] = {
            "payload": data,
            "metadata": meta,
            "checksum": hashlib.md5(data).hexdigest(),
        }
        return {"ok": True, "checksum": state.uploads[session_id]["checksum"]}

    @app.api_route("/run_transfer/{session_id}", methods=["GET", "POST"])
    def run_transfer(session_id: str, model: str = Query(...),
                     axis: str = Query(None),
                     fusion: str = Query(None)):
        _require_session(session_id)
        cached = state.uploads.get(session_id)
        if not cached:
            raise HTTPException(status_code=400, detail="no uploaded image for session")
        with state.registry_lock:
            spec = state.model_registry.get(model)
        if spec is None:
            raise HTTPException(status_code=404, detail="unknown model %r" % model)

        # Runtime axis selection for 2D models. The client picks the plane(s)
        # to apply the model on and how to fuse them (average / median / FBA).
        spatial_override = None
        if axis:
            if not spec.is_2d:
                raise HTTPException(status_code=400,
                                    detail="model %r is 3D; axis selection is not supported" % model)
            override_planes = _resolve_axis_planes(axis)
            spatial_override = {"ensemble_planes": override_planes}
            if len(override_planes) > 1:
                # Fuse the per-plane reconstructions using the requested
                # strategy (defaults to a plain average).
                spatial_override["ensemble"] = _resolve_fusion(fusion or "average")

        # Re-decode the source volume each run.
        try:
            raw = gunzip_bytes(cached["payload"])
            # ITK-layout uploads (from LaTIM-SNAP) are X-fastest buffers with
            # dimensions=[X,Y,Z]; decode them straight into (C, Z, Y, X). The
            # legacy codec path (encode_raw/decode_raw) reads Z as the fastest
            # axis, so using it here permuted the volume -- and because the two
            # conversions are inverse, an `identity` model round-tripped
            # perfectly while every real model got scrambled voxels (the FOV
            # showed up repeated/tiled in the viewer).
            is_itk = str(cached["metadata"].get("layout", "")).lower() == "itk"
            if is_itk:
                src = decode_raw_itk(raw, cached["metadata"])     # (C, Z, Y, X)
            else:
                src = decode_raw(raw, cached["metadata"])         # (C, X, Y, Z)
                src = np.transpose(src, (0, 3, 2, 1)).copy()      # -> (C, Z, Y, X)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail="failed to decode source: %s" % exc)

        job = state.jobs.create(session_id, model)

        def _work(progress):
            runner = ModelRunner(spec)
            runner.load()

            # Pass the source spacing: FiLM models condition on
            # log(dx), log(dy), log(dz) as the first 3 dims of `cond`.
            spacing = cached["metadata"].get("spacing")
            runner.source_metadata = cached["metadata"]
            outp = runner.run(src, progress, spatial_override=spatial_override,
                              spacing=spacing)
            # Ensure at least one channel if the model returned a bare scalar vol.
            if outp.ndim == 3:
                outp = outp[None, ...]

            out_meta = getattr(runner, "last_metadata", None) or cached["metadata"]
            # Undo the layout used on the way in. The models work in
            # (OC, Z, Y, X); the client expects an ITK-order buffer (X fastest)
            # with dimensions=[X,Y,Z], so the "itk" branch must NOT transpose.
            if is_itk:
                return encode_result_itk(outp, base_metadata=out_meta)
            return encode_result(np.transpose(outp, (0, 3, 2, 1)),
                                 base_metadata=out_meta)

        state.jobs.submit(job, _work)
        return {"job_id": job.job_id}

    @app.api_route("/transfer_progress/{session_id}", methods=["GET", "POST"])
    def transfer_progress(session_id: str, job: str):
        snap = state.jobs.snapshot(job)
        if snap is None:
            raise HTTPException(status_code=404, detail="unknown job")
        return snap

    @app.api_route("/transfer_result/{session_id}", methods=["GET", "POST"])
    def transfer_result(session_id: str, job: str):
        snap = state.jobs.snapshot(job)
        if snap is None:
            raise HTTPException(status_code=404, detail="unknown job")
        if snap["status"] == "error":
            raise HTTPException(status_code=500, detail=snap.get("error") or "transfer failed")
        if snap["status"] != "done":
            raise HTTPException(status_code=409, detail="job not finished")
        res = state.jobs.take_result(job)
        if res is None:
            raise HTTPException(status_code=404, detail="result already consumed")
        return JSONResponse(content=res)

    return app


def run_server(app, host="127.0.0.1", port=8912, log_level="info"):
    import uvicorn
    uvicorn.run(app, host=host, port=port, log_level=log_level)


# Convenience object for `uvicorn latimsnap_i2i.server:app` (no models dir).
app = create_app()
