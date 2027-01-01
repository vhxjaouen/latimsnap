"""Generic model loader + runner for the image-to-image server.

The server is deliberately framework-agnostic. A "model spec" (JSON) describes
where the encoder lives and how input/output volumes should be pre/post
processed. Supported frameworks:

  * ONNX Runtime (``framework: "onnx"``) - most portable; no torch needed.
  * PyTorch     (``framework: "torch"``) - requires a ``module``/``class`` so
    the architecture can be instantiated, plus an optional weights file.

Volumes are handled as channel-first numpy arrays of shape (C, Z, Y, X).
"""

import importlib
import json
import logging
import os

import numpy as np

log = logging.getLogger("latimsnap_i2i.model")


# ---------------------------------------------------------------------------
# Preprocessing / postprocessing
# ---------------------------------------------------------------------------

def _apply_preprocess(name, cfg, vol):
    """vol is (C,Z,Y,X) float32. Returns (C,Z,Y,X) float32."""
    if name in (None, "identity", ""):
        return vol
    if name == "minmax":
        lo = float(cfg.get("min", 0.0))
        hi = float(cfg.get("max", 1.0))
        b_lo = float(cfg.get("b_min", -1.0))
        b_hi = float(cfg.get("b_max", 1.0))
        # Faithful to MONAI ScaleIntensityRanged(min,max -> b_min,b_max, clip=True).
        a = np.clip(vol, lo, hi)
        return ((a - lo) / max(hi - lo, 1e-8) * (b_hi - b_lo) + b_lo).astype(np.float32)
    if name == "percentile":
        plo = float(cfg.get("pmin", 0.5))
        phi = float(cfg.get("pmax", 99.5))
        flat = vol.reshape(vol.shape[0], -1)
        vmin = np.percentile(flat, plo, axis=1, keepdims=True).astype(np.float32)
        vmax = np.percentile(flat, phi, axis=1, keepdims=True).astype(np.float32)
        denom = np.maximum(vmax - vmin, 1e-8)
        out = (vol - vmin) / denom
        out = np.clip(out, 0.0, 1.0)
        return out.astype(np.float32)
    if name == "normalize":
        mean = float(cfg.get("mean", 0.0))
        std = float(cfg.get("std", 1.0))
        return ((vol - mean) / max(float(std), 1e-8)).astype(np.float32)
    raise ValueError("unknown preprocessing type %r" % name)


def _apply_postprocess(name, cfg, vol):
    if name in (None, "identity", ""):
        return vol
    if name == "clip":
        return np.clip(vol, float(cfg.get("min", 0.0)), float(cfg.get("max", 1.0)))
    if name == "denorm_minmax":
        lo = float(cfg.get("min", 0.0))
        hi = float(cfg.get("max", 1.0))
        # Faithful to MONAI's inverse ScaleIntensityRanged(..., clip=True):
        # map the model output from the normalized [-1,1] range back to
        # physical units [lo, hi].
        return ((np.clip(vol, -1.0, 1.0) + 1.0) / 2.0 * (hi - lo) + lo).astype(np.float32)
    raise ValueError("unknown postprocessing type %r" % name)


# ---------------------------------------------------------------------------
# Model spec
# ---------------------------------------------------------------------------

class ModelSpec:
    def __init__(self, spec):
        self.spec = spec
        self.id = spec["id"]
        self.name = spec.get("name", self.id)
        # Specs may be disabled (e.g. a known-bad checkpoint) so the server does
        # not advertise them; load_model_specs() skips these.
        self.enabled = bool(spec.get("enabled", True))
        self.framework = spec.get("framework", "onnx")
        self.input_channels = int(spec.get("input_channels", 1))
        self.output_channels = int(spec.get("output_channels", 1))
        self.preprocess = spec.get("preprocessing") or {"type": "identity"}
        self.postprocess = spec.get("postprocessing") or {"type": "identity"}
        self.spatial = spec.get("spatial") or {"mode": "whole"}
        self.output_dtype = spec.get("output_dtype", "float32")
        self.model = spec.get("model") or {}
        self.base_dir = os.path.dirname(os.path.abspath(spec.get("_path", "")))
        # Spatial dimensionality is deduced from the model file where possible
        # (ONNX input rank), falling back to the spec's declared "dim". The
        # declared dim lives under "spatial" (older specs used a top-level
        # "dim"). Note that "onnx" is optional and may not be installed, in
        # which case this fallback is what decides 2D (per-plane) vs 3D.
        self.dim = _infer_dim_from_model(self)
        if self.dim is None:
            self.dim = int(self.spatial.get("dim", spec.get("dim", 3)))
        self.changes_geometry = bool(
            self.spatial.get("changes_geometry", self.framework == "nextrt_smore")
        )
        # SMORE runs its own multi-angle 3D FBA along the auto-detected LR axis,
        # so single-plane axis selection in the UI does not apply to it.
        self.is_2d = False if self.framework == "nextrt_smore" else _dim_is_2d(self.dim)


def _resolve_path(spec, key):
    p = spec.model.get(key)
    if not p:
        return None
    if os.path.isabs(p):
        return p
    return os.path.join(spec.base_dir, p)


def _infer_dim_from_model(spec):
    """Infer the network's spatial dimensionality (2D or 3D) from the model file.

    For ONNX we parse the graph structure (cheap - no tensor data) and use the
    rank of the first spatial input tensor: a rank-4 ``(N, C, H, W)`` input is
    2D, a rank-5 ``(N, C, D, H, W)`` input is 3D. Returns 2, 3 or None when it
    cannot be determined.
    """
    if spec.framework != "onnx":
        return None
    path = _resolve_path(spec, "onnx_path") or _resolve_path(spec, "onnx_path_fp16")
    if not path or not os.path.exists(path):
        return None
    try:
        import onnx  # noqa: PLC0415
        model = onnx.load(path, load_external_data=False)
        for inp in model.graph.input:
            rank = len(inp.type.tensor_type.shape.dim)
            # A rank-2 input is the FiLM conditioning vector, not the image.
            if rank in (4, 5):
                return rank - 2
    except Exception:  # noqa: BLE001
        pass
    return None


def _dim_is_2d(dim):
    return dim == 2


# ---------------------------------------------------------------------------
# Framework runners
# ---------------------------------------------------------------------------

class OutOfMemoryError(RuntimeError):
    """Raised when an inference attempt exceeds the available VRAM/RAM."""


def _gpu_free_memory():
    """Best-effort free VRAM in bytes (None when nvidia-smi is unavailable)."""
    try:
        import subprocess
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=5).decode()
        return int(out.strip().splitlines()[0]) * 1024 * 1024
    except Exception:  # noqa: BLE001
        return None


# Strings onnxruntime/CUDA/cuDNN use when an allocation fails. The BFC arena one
# is the most common on a busy GPU and does NOT contain "out of memory":
#   "Available memory of 62208 is smaller than requested bytes of 134217728"
_OOM_MARKERS = (
    "out of memory", "cuda failure", "cudnn_status_alloc_failed", "cublas_status_alloc_failed",
    "failed to allocate", "could not allocate", "bad_alloc", "oom",
    "bfc_arena", "available memory of", "smaller than requested",
    "insufficient memory", "cuda_error_out_of_memory",
)


def _is_oom(exc):
    """True for the assorted "no memory left" errors onnxruntime can raise."""
    msg = str(exc).lower()
    return any(s in msg for s in _OOM_MARKERS)


def _load_onnx(spec):
    import onnxruntime as ort
    fp32_path = _resolve_path(spec, "onnx_path")
    fp16_path = _resolve_path(spec, "onnx_path_fp16")
    has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    want_fp16 = (
        has_cuda
        and fp16_path is not None
        and os.path.exists(fp16_path)
        and os.environ.get("NEXTRT_DISABLE_FP16", "0") != "1"
    )
    model_path = fp16_path if want_fp16 else fp32_path
    if not model_path or not os.path.exists(model_path):
        raise FileNotFoundError("onnx_path not found: %r" % model_path)
    # Use CPUExecutionProvider by default (AI engines may use others).
    sess_options = ort.SessionOptions()
    sess_options.log_severity_level = 3
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Prefer GPU when available. TensorRT is intentionally not listed (it needs
    # a separate install and would otherwise print init errors and fall back).
    if has_cuda:
        # Lean CUDA memory use: the 3-D model allocates multi-GB activations for
        # an 8x256x256 slab, and on a shared GPU (e.g. a 16 GB A4000 with other
        # jobs) the default settings are the difference between working and
        # "CUDA failure: out of memory".
        #   * kSameAsRequested: grow the arena by exactly what is asked instead
        #     of rounding up to the next power of two;
        #   * HEURISTIC: skip cuDNN's exhaustive algorithm search, which
        #     allocates large scratch buffers for every candidate kernel.
        cu_opts = {
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "do_copy_in_default_stream": "1",
        }
        limit = os.environ.get("NEXTRT_GPU_MEM_LIMIT")
        if limit:                     # testing hook: bytes for the ORT arena
            cu_opts["gpu_mem_limit"] = str(int(limit))
        providers = [("CUDAExecutionProvider", cu_opts), "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    log.info("onnx inference model=%s  providers requested: %s",
             os.path.basename(model_path), providers)
    sess = ort.InferenceSession(
        model_path, sess_options=sess_options, providers=providers)
    # Report what was ACTUALLY selected. onnxruntime silently falls back to CPU
    # when the CUDA provider fails to load (e.g. libcublasLt missing), which is
    # ~100x slower for a full volume. If we tried loading an FP16 graph and fell
    # back to CPU, reload the FP32 graph so CPU doesn't emulate FP16 slowly.
    active = sess.get_providers()
    if want_fp16 and (not active or active[0] != "CUDAExecutionProvider") and fp32_path and os.path.exists(fp32_path):
        log.warning("CUDA provider unavailable for FP16 model; falling back to FP32 %s on CPU",
                    os.path.basename(fp32_path))
        sess = ort.InferenceSession(
            fp32_path, sess_options=sess_options, providers=["CPUExecutionProvider"])
        active = sess.get_providers()
    if active and active[0] == "CUDAExecutionProvider":
        free = _gpu_free_memory()
        log.info("onnx providers active: %s (%s)%s", active,
                 "FP16" if want_fp16 else "FP32",
                 "" if free is None else "  (GPU free memory: %.1f GB)" % (free / 1e9))
    else:
        log.warning(
            "onnx providers active: %s -- CUDA is NOT in use, inference will be "
            "much slower. Install onnxruntime-gpu and the nvidia cu* wheels in "
            "this venv (LaTIM-SNAP: 'Set up Python packages ...'), and make sure "
            "the process sees the venv's site-packages/nvidia/*/lib on "
            "LD_LIBRARY_PATH.", active)
    return sess, sess.get_inputs()[0].name


def _load_torch(spec, progress):
    import sys  # noqa: PLC0415
    import torch  # noqa: PLC0415
    module_name = spec.model.get("module")
    class_name = spec.model.get("class")
    if not module_name or not class_name:
        raise ValueError("torch framework requires model.module and model.class")

    # Make the model's directory importable so vendored sibling modules
    # (e.g. ``vjnetworks``) resolve next to the declared module.
    if spec.base_dir and spec.base_dir not in sys.path:
        sys.path.insert(0, spec.base_dir)

    mod = importlib.import_module(module_name)
    cls = getattr(mod, class_name)
    kwargs = spec.model.get("kwargs") or {}
    net = cls(**kwargs)
    net.eval()

    weights = _resolve_path(spec, "weights")
    if weights:
        if not os.path.exists(weights):
            raise FileNotFoundError("weights not found: %r" % weights)
        state = torch.load(weights, map_location="cpu")
        if isinstance(state, dict) and "model" in state:
            log.info("checkpoint top-level keys: %s", list(state.keys()))
            state = state["model"]
        elif isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict) and any(k.startswith("module.") for k in state):
            log.info("stripping 'module.' prefix (DDP checkpoint)")
            state = {k[len("module."):]: v for k, v in state.items()}

        # Verbose diagnostics: surface a checkpoint/architecture mismatch
        # (surfaces in the LaTIM-SNAP server log / dialog).
        if isinstance(state, dict):
            model_keys = set(net.state_dict().keys())
            missing = sorted(model_keys - set(state.keys()))
            unexpected = sorted(set(state.keys()) - model_keys)
            if missing:
                log.warning("missing keys (%d), e.g. %s", len(missing), missing[:6])
            if unexpected:
                log.warning("unexpected keys (%d), e.g. %s", len(unexpected), unexpected[:6])
        net.load_state_dict(state, strict=True)

    def _run(x):
        # x: (1, C, [H, W] | Z, Y, X) torch
        with torch.no_grad():
            return net(x)

    return _run, None



# ---------------------------------------------------------------------------
# FiLM conditioning for 3-D universal models
# ---------------------------------------------------------------------------

def _cbct_volume_quantiles(vol_norm, n_quantiles=16, body_threshold_norm=-0.975):
    """Whole-volume CBCT body intensity quantiles in normalized [-1, 1] space.

    Bit-faithful port of ``nextrt.data.dataset.compute_cbct_quantiles`` so the
    server feeds the model exactly the conditioning it was trained with: stride
    the flattened volume to <=400k samples, keep voxels above air
    (-0.975 == -950 HU for [-1000, 3000]), then the 2%..98% quantiles.
    Uses ONLY the input CBCT -- no mask, no CT, no patient-specific fitting.
    """
    import numpy as np

    arr = np.clip(np.asarray(vol_norm, dtype=np.float32), -1.0, 1.0)
    flat = arr.ravel()
    step = max(1, flat.size // 400_000)
    sub = flat[::step]
    body = sub[sub > float(body_threshold_norm)]
    if body.size < 100:
        body = sub
    probs = np.linspace(0.02, 0.98, int(n_quantiles))
    return np.quantile(body, probs).astype(np.float32)


_V2_REGIONS = ("AB", "TH", "HN", "BRAIN", "PELVIS", "UNKNOWN")
_V2_REGION_ALIASES = {
    "ab": "AB", "abdomen": "AB", "abdominal": "AB",
    "th": "TH", "thorax": "TH", "thoracic": "TH", "chest": "TH", "lung": "TH",
    "hn": "HN", "head and neck": "HN", "head-and-neck": "HN", "head_and_neck": "HN",
    "brain": "BRAIN", "head": "BRAIN",
    "pelvis": "PELVIS", "pelvic": "PELVIS",
    "unknown": "UNKNOWN", "": "UNKNOWN",
}


def _v2_region_one_hot(region):
    key = _V2_REGION_ALIASES.get(str(region or "").strip().lower(), "UNKNOWN")
    vec = np.zeros((len(_V2_REGIONS),), dtype=np.float32)
    vec[_V2_REGIONS.index(key)] = 1.0
    return vec


def _auto_body_mask(vol_hu, thresh_hu=-750.0):
    """Fast, zero-dependency CBCT-only dilated body mask (Z, Y, X) float32 in {0, 1}.

    Uses a 2x XY-downsampled grid on clinical volumes (Y, X >= 128) for <100 ms
    CPU speed, seals thin chest-wall gaps with 2D closing, fills interior air/lung
    cavities via exact 2D exterior flood-fill (pure NumPy -- works even when scipy
    is absent from minimal LaTIM-SNAP venvs), keeps the largest 3D component when
    scipy is present, and dilates by ~4-6 px for a safe body margin.
    """
    bw = np.asarray(vol_hu, dtype=np.float32) > float(thresh_hu)
    if not bw.any():
        return np.ones(bw.shape, dtype=np.float32)
    Z, Y, X = bw.shape
    ds = (Y >= 128 and X >= 128)
    sub = bw[:, ::2, ::2].copy() if ds else bw.copy()

    def _dil2d(a, iters):
        o = a
        for _ in range(iters):
            p = np.pad(o, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=False)
            o = p[:, 1:-1, 1:-1] | p[:, :-2, 1:-1] | p[:, 2:, 1:-1] | p[:, 1:-1, :-2] | p[:, 1:-1, 2:]
        return o

    def _ero2d(a, iters):
        o = a
        for _ in range(iters):
            p = np.pad(o, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=True)
            o = p[:, 1:-1, 1:-1] & p[:, :-2, 1:-1] & p[:, 2:, 1:-1] & p[:, 1:-1, :-2] & p[:, 1:-1, 2:]
        return o

    # Close thin chest-wall / skin gaps before hole filling so lungs stay inside.
    if ds:
        sub = _ero2d(_dil2d(sub, 2), 2)

    try:
        from scipy.ndimage import binary_dilation, binary_fill_holes, label
        lbl, n = label(sub)
        if n > 0:
            counts = np.bincount(lbl.ravel())
            counts[0] = 0
            sub = (lbl == int(counts.argmax()))
        for z in range(sub.shape[0]):
            if sub[z].any():
                sub[z] = binary_fill_holes(sub[z])
        sub = binary_dilation(sub, iterations=(2 if ds else 3))
    except Exception:  # noqa: BLE001
        # Pure-NumPy exact 2D axial hole fill via border-seeded exterior flood-fill.
        air = ~sub
        ext = np.zeros_like(air)
        ext[:, 0, :] = air[:, 0, :]
        ext[:, -1, :] = air[:, -1, :]
        ext[:, :, 0] = air[:, :, 0]
        ext[:, :, -1] = air[:, :, -1]
        for _ in range(max(sub.shape[1], sub.shape[2])):
            p = np.pad(ext, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=False)
            nxt = (ext | p[:, :-2, 1:-1] | p[:, 2:, 1:-1] | p[:, 1:-1, :-2] | p[:, 1:-1, 2:]) & air
            if np.array_equal(nxt, ext):
                break
            ext = nxt
        sub = ~ext
        for _ in range(2 if ds else 3):
            p = np.pad(sub, 1, mode="constant", constant_values=False)
            sub = (p[1:-1, 1:-1, 1:-1] | p[:-2, 1:-1, 1:-1] | p[2:, 1:-1, 1:-1]
                   | p[1:-1, :-2, 1:-1] | p[1:-1, 2:, 1:-1]
                   | p[1:-1, 1:-1, :-2] | p[1:-1, 1:-1, 2:])

    if ds:
        sub = np.repeat(np.repeat(sub, 2, axis=1), 2, axis=2)[:, :Y, :X]
    return sub.astype(np.float32)


def _body_bbox_coords(mask_zyx, shape_zyx):
    """Normalized relative coordinates (3, Z, Y, X) in [-1, 1] w.r.t. body bbox."""
    Z, Y, X = int(shape_zyx[0]), int(shape_zyx[1]), int(shape_zyx[2])
    if mask_zyx is not None and np.any(mask_zyx > 0.5):
        zz = np.where(mask_zyx.any(axis=(1, 2)))[0]
        yy = np.where(mask_zyx.any(axis=(0, 2)))[0]
        xx = np.where(mask_zyx.any(axis=(0, 1)))[0]
        z0, z1, y0, y1, x0, x1 = int(zz[0]), int(zz[-1]), int(yy[0]), int(yy[-1]), int(xx[0]), int(xx[-1])
    else:
        z0, z1, y0, y1, x0, x1 = 0, max(Z - 1, 1), 0, max(Y - 1, 1), 0, max(X - 1, 1)

    def _ax(n, lo, hi):
        span = max(float(hi - lo), 1.0)
        c = 0.5 * (lo + hi)
        return np.clip((np.arange(n, dtype=np.float32) - c) / (0.5 * span), -1.5, 1.5).astype(np.float32)

    coords = np.empty((3, Z, Y, X), dtype=np.float32)
    coords[0] = _ax(Z, z0, z1)[:, None, None]
    coords[1] = _ax(Y, y0, y1)[None, :, None]
    coords[2] = _ax(X, x0, x1)[None, None, :]
    return coords


def _cbct_masked_quantiles(vol_norm, mask_zyx, n_quantiles=16):
    arr = np.clip(np.asarray(vol_norm, dtype=np.float32), -1.0, 1.0)
    flat = arr.ravel()
    mflat = (np.asarray(mask_zyx) > 0.5).ravel()
    step = max(1, flat.size // 400_000)
    sub = flat[::step]
    body = sub[mflat[::step]]
    if body.size < 100:
        body = sub[sub > -0.975]
    if body.size < 100:
        body = sub
    probs = np.linspace(0.02, 0.98, int(n_quantiles))
    return np.quantile(body, probs).astype(np.float32)


def _soft_window_norm(x_norm, soft_hu=(-200.0, 300.0), full_hu=(-1024.0, 3000.0)):
    f_lo, f_hi = float(full_hu[0]), float(full_hu[1])
    s_lo, s_hi = float(soft_hu[0]), float(soft_hu[1])
    f_span = max(f_hi - f_lo, 1e-6)
    u_lo = 2.0 * (s_lo - f_lo) / f_span - 1.0
    u_hi = 2.0 * (s_hi - f_lo) / f_span - 1.0
    return np.clip((x_norm - u_lo) / max(u_hi - u_lo, 1e-6) * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)


def _build_cond(vol_norm, cond_cfg, spacing=None, mask_zyx=None, region=None):
    """Assemble the (1, D) conditioning tensor described by a spec's `conditioning`."""
    import numpy as np

    if not cond_cfg:
        return None
    kind = cond_cfg.get("type")
    if kind == "cbct_v2_implicit":
        n_q = int(cond_cfg.get("n_quantiles", 16))
        q = (_cbct_masked_quantiles(vol_norm, mask_zyx, n_q)
             if mask_zyx is not None else _cbct_volume_quantiles(vol_norm, n_q, -0.975))
        sp = spacing[:3] if spacing else (1.0, 1.0, 3.0)
        logsp = np.log(np.clip(np.asarray(sp, dtype=np.float32), 0.2, 10.0))
        reg = region if region is not None else cond_cfg.get("default_region", "UNKNOWN")
        oh = _v2_region_one_hot(reg)
        return np.concatenate([logsp, q, oh]).astype(np.float32)[None, :]
    if kind != "cbct_volume_quantiles":
        raise ValueError("unknown conditioning type %r" % kind)
    n_q = int(cond_cfg.get("n_quantiles", 16))
    thresh = float(cond_cfg.get("body_threshold_norm", -0.975))
    q = _cbct_volume_quantiles(vol_norm, n_q, thresh)
    if cond_cfg.get("spacing_log", True):
        sp = spacing[:3] if spacing else (1.0, 1.0, 3.0)
        logsp = np.log(np.clip(np.asarray(sp, dtype=np.float32), 0.1, 20.0))
        vec = np.concatenate([logsp, q]).astype(np.float32)
    else:
        vec = q.astype(np.float32)
    return vec[None, :]

# ---------------------------------------------------------------------------
# Spatial execution (whole-volume vs patches)
# ---------------------------------------------------------------------------

def _run_inference(runner, input_name, vol, output_channels, progress,
                   spatial, cond=None, cond_name=None,
                   coords=None, coords_name=None, mask_vol=None):
    """vol: (1, C, Z, Y, X) float32. Returns (1, OC, Z, Y, X).

    ``cond`` is an optional (1, D) conditioning vector for FiLM models. It is
    computed ONCE per volume by the caller from the whole normalized image and
    forwarded unchanged to every patch, because the model was trained with
    whole-volume statistics (see ``_cbct_volume_quantiles``).
    ``coords`` is an optional (1, 3, Z, Y, X) relative body-bbox coordinate
    volume for v2 implicit-head models, sliced per patch alongside ``vol``.
    ``mask_vol`` is an optional (1, 1, Z, Y, X) body mask so 3-D tiling can
    skip completely empty air slabs.
    """
    mode = spatial.get("mode", "whole")
    if mode == "slice":
        return _run_slice(runner, input_name, vol, output_channels,
                          progress, spatial)
    if mode == "whole":
        progress(0.35)
        out = _run_once(runner, input_name, vol, output_channels,
                        cond=cond, cond_name=cond_name,
                        coords=coords, coords_name=coords_name)
        progress(0.85)
        return out

    if mode == "patches":
        return _run_patches(runner, input_name, vol, output_channels,
                            progress, spatial, cond=cond, cond_name=cond_name,
                            coords=coords, coords_name=coords_name,
                            mask_vol=mask_vol)

    raise ValueError("unknown spatial mode %r" % mode)


def _run_once(runner, input_name, vol, output_channels,
              cond=None, cond_name=None, coords=None, coords_name=None):
    if input_name is None:  # torch runner
        if coords is not None:
            return runner(vol, cond, coords)
        return runner(vol, cond) if cond is not None else runner(vol)
    # onnx runner
    feed = {input_name: vol}
    if cond is not None and cond_name:
        feed[cond_name] = cond
    if coords is not None and coords_name:
        feed[coords_name] = coords
    out = runner.run(None, feed)
    return np.asarray(out[0])


def _patch_candidates(spatial):
    """Patch sizes to try, largest first (None for non 3-D-patch models)."""
    if spatial.get("mode") != "patches":
        return [None]
    p = list(spatial.get("patch_size", [8, 256, 256]))
    pz, py, px = int(p[0]), int(p[1]), int(p[2])
    out = []
    z = pz
    while z >= 2:
        out.append([z, py, px])
        z //= 2
    if py > 256 or px > 256:
        # Also allow stepping down XY from 384 -> 256 on tight GPUs
        for z_fb in (min(pz, 8), 4, 2):
            out.append([z_fb, 256, 256])
    if pz < 8:                       # card already asks for a thin slab
        out.insert(0, [pz, py, px])
    uniq = []
    for c in out:
        if c not in uniq:
            uniq.append(c)
    return uniq


def _run_patches(runner, input_name, vol, output_channels, progress, spatial,
                 cond=None, cond_name=None, coords=None, coords_name=None,
                 mask_vol=None):
    import numpy as np
    c, z, y, x = vol.shape[1:]
    pz, py, px = spatial.get("patch_size", [min(z, 64), min(y, 64), min(x, 64)])
    overlap = float(spatial.get("overlap", 0.25))

    # Blending weights, matched EXACTLY to nextrt.validate.predict_volume_3d:
    #   * in-plane : Gaussian, sigma = patch * sigma_scale (0.125), the 2-D map
    #                normalised by its max and floored at 1e-3 (MONAI-style);
    #   * through-plane: Gaussian with sigma = (patch_z - 1) / 4 in slice units
    #                (== the 0.5 sigma used in normalised [-1,1] coordinates),
    #                NOT floored.
    sigma_scale = float(spatial.get("sigma_scale", 0.125))
    sigma_scale_z = float(spatial.get("sigma_scale_z", 0.0))

    def _g1d(pl, sigma):
        if pl <= 1:
            return np.ones((pl,), dtype=np.float32)
        grid = np.arange(pl, dtype=np.float32) - (pl - 1) / 2.0
        g = np.exp(-0.5 * (grid / max(sigma, 1e-6)) ** 2).astype(np.float32)
        return g / g.max()

    sz = (sigma_scale_z * pz) if sigma_scale_z > 0 else max((pz - 1) / 4.0, 1e-3)
    wz = _g1d(pz, sz)                                    # through-plane, unfloored
    w_xy = np.clip(np.outer(_g1d(py, py * sigma_scale),
                            _g1d(px, px * sigma_scale)).astype(np.float32),
                   1e-3, None)                           # in-plane, floored
    # Precompute 3-D blending kernel ONCE outside the tile loop.
    w3_chunk = (wz[:, None, None] * w_xy[None, :, :]).astype(np.float32)[None, None]

    pad_z, pad_y, pad_x = max(0, pz - z), max(0, py - y), max(0, px - x)
    if pad_z or pad_y or pad_x:
        vol = np.pad(vol, ((0, 0), (0, 0), (0, pad_z), (0, pad_y), (0, pad_x)),
                     mode="edge")
        if coords is not None:
            coords = np.pad(coords, ((0, 0), (0, 0), (0, pad_z), (0, pad_y), (0, pad_x)),
                            mode="edge")
        if mask_vol is not None:
            mask_vol = np.pad(mask_vol, ((0, 0), (0, 0), (0, pad_z), (0, pad_y), (0, pad_x)),
                              mode="constant", constant_values=0.0)
        _, _, z, y, x = vol.shape
    try:
        acc = np.zeros((1, output_channels, z, y, x), dtype=np.float32)
        wsum = np.zeros((1, 1, z, y, x), dtype=np.float32)
    except MemoryError:
        raise OutOfMemoryError(
            "not enough RAM for the 3-D model on a %d x %d x %d volume: it needs "
            "%.1f GB of working buffers (%.1f GB each). Use the 2.5-D model "
            "(--model 2.5d), which runs one slice at a time, or a machine with "
            "more memory." % (z, y, x, 2.0 * z * y * x * 4 / 1e9,
                              z * y * x * 4 / 1e9))

    def _starts(length, patch, overlap_):
        if length <= patch:
            return [0]
        stride = max(1, int(round(patch * (1.0 - overlap_))))
        out = list(range(0, length - patch, stride))
        if not out or out[-1] != length - patch:
            out.append(length - patch)
        return out

    starts = [(zz, yy, xx) for zz in _starts(z, pz, overlap)
              for yy in _starts(y, py, overlap) for xx in _starts(x, px, overlap)]
    if mask_vol is not None:
        starts = [
            (zz, yy, xx) for (zz, yy, xx) in starts
            if mask_vol[:, :, zz:zz + pz, yy:yy + py, xx:xx + px].max() > 0.5
        ]

    total = max(len(starts), 1)
    batch_slabs = max(1, int(spatial.get("batch_size", 1)))
    idx = 0
    while idx < len(starts):
        sub = starts[idx:idx + batch_slabs]
        if len(sub) == 1:
            zz, yy, xx = sub[0]
            patch = np.ascontiguousarray(vol[:, :, zz:zz + pz, yy:yy + py, xx:xx + px])
            co_patch = (np.ascontiguousarray(coords[:, :, zz:zz + pz, yy:yy + py, xx:xx + px])
                        if coords is not None else None)
            c_in = cond
        else:
            patch = np.ascontiguousarray(np.concatenate(
                [vol[:, :, zz:zz + pz, yy:yy + py, xx:xx + px] for (zz, yy, xx) in sub],
                axis=0))
            co_patch = (np.ascontiguousarray(np.concatenate(
                [coords[:, :, zz:zz + pz, yy:yy + py, xx:xx + px] for (zz, yy, xx) in sub],
                axis=0)) if coords is not None else None)
            c_in = np.repeat(cond, len(sub), axis=0) if cond is not None else None
        try:
            out = _run_once(runner, input_name, patch, output_channels,
                            cond=c_in, cond_name=cond_name,
                            coords=co_patch, coords_name=coords_name)
        except MemoryError:
            if batch_slabs > 1:
                batch_slabs = 1
                continue
            raise OutOfMemoryError(
                "not enough memory for one 3-D slab (%d x %d x %d) - the GPU/RAM "
                "is too small for this model (patch %s). Use the 2.5-D model "
                "(--model 2.5d) instead." % (pz, py, px, list(spatial.get("patch_size", []))))
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if _is_oom(exc):
                if batch_slabs > 1:
                    batch_slabs = 1
                    continue
                raise OutOfMemoryError(
                    "inference ran out of memory on a %d x %d x %d slab (3-D model, "
                    "patch %s): %s\nUse the 2.5-D model (--model 2.5d), which needs "
                    "far less memory, or a GPU with more VRAM."
                    % (pz, py, px, list(spatial.get("patch_size", [])), msg))
            raise
        for k, (zz, yy, xx) in enumerate(sub):
            acc[:, :, zz:zz + pz, yy:yy + py, xx:xx + px] += (
                out[k:k + 1, :, :pz, :py, :px] * w3_chunk)
            wsum[:, :, zz:zz + pz, yy:yy + py, xx:xx + px] += w3_chunk
        idx += len(sub)
        progress(0.35 + 0.5 * idx / total)
    empty = wsum <= 0.0
    np.maximum(wsum, 1e-8, out=wsum)      # in place: no third full volume
    res = np.divide(acc, wsum, out=acc)   # in place
    if mask_vol is not None and np.any(empty):
        res[np.broadcast_to(empty, res.shape)] = -1.0
    oz, oy, ox = res.shape[2] - pad_z, res.shape[3] - pad_y, res.shape[4] - pad_x
    return res[:, :, :oz, :oy, :ox]


# ---------------------------------------------------------------------------
# 2D models applied per-slice to a 3D volume (spatial.mode == "slice")
# ---------------------------------------------------------------------------

def _invoke(runner, input_name, batched_np):
    """Run a batched ``(N, C, ph, pw)`` tensor and return ``(N, OC, ph, pw)``."""
    if input_name is None:  # torch runner
        import torch  # noqa: PLC0415
        out = runner(torch.from_numpy(np.ascontiguousarray(batched_np, np.float32)))
        return np.asarray(out.detach().cpu().numpy(), dtype=np.float32)
    # onnx runner
    return np.asarray(runner.run(None, {input_name: batched_np})[0], dtype=np.float32)


def _gauss2d(ph, pw, sigma_scale=0.5):
    """MONAI-style gaussian importance map.

    ``sigma = size * sigma_scale`` per axis and the map is clamped to a small
    positive floor (>=1e-3) so overlapping windows always get non-zero weight
    (faithful to monai.compute_importance_map).
    """
    if ph <= 1 or pw <= 1:
        return np.ones((ph, pw), dtype=np.float32)

    def g(n):
        x = np.arange(-(n - 1) / 2.0, (n - 1) / 2.0 + 1, dtype=np.float32)
        sig = n * sigma_scale
        return np.exp(x * x / (-2.0 * sig * sig))

    w = np.outer(g(ph), g(pw)).astype(np.float32)
    mn = max(float(w.min()), 1e-3)
    return np.clip(w, mn, None)


def _monai_starts(image_size, patch_size, scan_interval):
    """Window start indices exactly as MONAI's dense_patch_slices.

    The last window is pulled back so it ends at the image edge (no overshoot,
    hence no padding/replication needed).
    """
    starts = []
    for dim in range(len(image_size)):
        n = 1 if scan_interval[dim] == 0 else int(np.ceil(image_size[dim] / scan_interval[dim]))
        if scan_interval[dim] != 0:
            sd = next((k for k in range(n)
                       if k * scan_interval[dim] + patch_size[dim] >= image_size[dim]), None)
            n = (sd + 1) if sd is not None else 1
        ds = []
        for idx in range(n):
            s = idx * scan_interval[dim]
            s -= max(s + patch_size[dim] - image_size[dim], 0)
            ds.append(s)
        starts.append(ds)
    return starts


def _in_plane_axes(planes):
    """Spatial axes (Z/Y/X => 0/1/2 of the (Z,Y,X) spatial tuple) windowed
    in-plane per plane."""
    # Anatomical meaning, with the volume's spatial tuple read as (Z, Y, X):
    #   axial    -> constant-Z slices, in-plane (Y, X)
    #   coronal  -> constant-Y slices, in-plane (Z, X)
    #   sagittal -> constant-X slices, in-plane (Z, Y)
    # This used to read "axial: slices over X; in-plane (Z, Y)", i.e. the axial
    # plane was actually a sagittal-ish slab. That also padded the wrong axis
    # (`_pad_slices_to_patch` grew Z to the 2-D patch size) and disagreed with
    # every other axis use in this file, which assumes (C, Z, Y, X).
    by_plane = {
        "axial": {1, 2},     # slices over Z; in-plane (Y, X)
        "coronal": {0, 2},   # slices over Y; in-plane (Z, X)
        "sagittal": {0, 1},  # slices over X; in-plane (Z, Y)
    }
    axes = set()
    for p in planes:
        axes |= by_plane.get(p, set())
    return axes


def _pad_slices_to_patch(vol, spatial, spec, planes):
    """Pad the trailing edge of any windowed (in-plane) axis < the 2D patch.

    A per-slice (2D) model needs every in-plane axis to be at least patch size
    for the sliding window to fit. The volume is (C, Z, Y, X); only the axes
    that are windowed for the active plane(s) are padded (the slice axis is
    left untouched), filling the appended background slab with the model's
    background value (e.g. -1000 HU for CT). Returns the padded volume and a
    ``(z, y, x)`` crop tuple (0 = no padding on that axis).
    """
    ph, pw = spatial.get("patch_size", [256, 256])[:2]
    need = int(max(ph, pw))
    dims = list(vol.shape[1:])          # [Z, Y, X]
    pads = [0, 0, 0]
    for ax in _in_plane_axes(planes):   # ax in {0,1,2} -> spatial index
        if dims[ax] < need:
            pads[ax] = need - dims[ax]
    if not any(pads):
        return vol, (0, 0, 0)
    # Background fill = the preprocessing floor (e.g. -1000 HU for CT, 0 for
    # MR). Overridable per-model via spatial.pad_value.
    bg = float(spatial.get("pad_value", spec.preprocess.get("min", 0.0)))
    # vol is (C, Z, Y, X): spatial axis i <-> array axis 1+i
    padded = np.pad(vol, ((0, 0),
                          (0, pads[0]), (0, pads[1]), (0, pads[2])),
                    mode="constant", constant_values=bg)
    return np.asarray(padded, dtype=np.float32), tuple(pads)


def _sw2d(runner, input_name, im, output_channels, ph, pw, overlap, sigma_scale=0.5):
    """2D sliding-window inference, MONAI-compatible.

    Window starts match MONAI's dense_patch_slices (last window snug to the
    edge, windows always fit inside the image - no replicate padding). All
    windows of the slice run in one batched call for GPU speed.

    The effective window size is ``min(patch, image)`` per axis so planes whose
    extent is smaller than the patch (e.g. the 88-slice dimension in sagittal /
    coronal views of a 310x309x88 volume) run with a single full-image window.

    ``im``: (1, C, H, W). Returns (1, OC, H, W).
    """
    h, w = im.shape[2], im.shape[3]
    he, we = min(ph, h), min(pw, w)   # effective window size per axis
    acc = np.zeros((1, output_channels, h, w), dtype=np.float32)
    wgt = np.zeros((1, 1, h, w), dtype=np.float32)

    w2 = _gauss2d(ph, pw, sigma_scale)[None, None]
    step_h = max(1, int(he * (1.0 - overlap)))
    step_w = max(1, int(we * (1.0 - overlap)))
    starts_h = _monai_starts([h], [he], [step_h])[0]
    starts_w = _monai_starts([w], [we], [step_w])[0]

    windows = []
    coords = []
    for yy in starts_h:
        eh = min(yy + he, h)
        wh = eh - yy
        for xx in starts_w:
            ew = min(xx + we, w)
            ww = ew - xx
            # Window is always padded to the effective patch size; the model
            # sees a consistent (he, we) shape with trailing edge cut short.
            patch = np.zeros((im.shape[0], im.shape[1], he, we), dtype=np.float32)
            patch[:, :, :wh, :ww] = im[:, :, yy:eh, xx:ew]
            windows.append(patch)
            coords.append((yy, xx, wh, ww))  # (start_y, start_x, ext_y, ext_x)

    if windows:
        batched = np.concatenate(windows, axis=0)   # (N, C, he, we)
        outs = _invoke(runner, input_name, batched)  # (N, OC, he, we)
        for n, (yy, xx, wh, ww) in enumerate(coords):
            w2w = w2[:, :, :wh, :ww]
            acc[:, :, yy:yy + wh, xx:xx + ww] += outs[n, :, :wh, :ww][None] * w2w
            wgt[:, :, yy:yy + wh, xx:xx + ww] += w2w
    return acc / np.maximum(1e-8, wgt)


def _run_plane(runner, input_name, vol, output, output_channels, spatial, plane,
               progress, pstart, pend):
    """Fill ``output`` (1, OC, Z, Y, X) by running the 2D/2.5D model per slice."""
    ph, pw = spatial.get("patch_size", [256, 256])[:2]
    overlap = float(spatial.get("overlap", 0.0))
    sigma_scale = float(spatial.get("sigma_scale", 0.5))
    stack = int(spatial.get("stack_slices", 1) or 1)
    half = stack // 2
    if stack > 1 and plane != "axial":
        raise ValueError("stack_slices=%d is only supported with plane='axial' "
                         "(the 2.5D model was trained on axial stacks)" % stack)
    if plane == "axial":
        n, h, w = vol.shape[2], vol.shape[3], vol.shape[4]
        he, we = min(ph, h), min(pw, w)
        w2 = _gauss2d(ph, pw, sigma_scale)[None, None]
        step_h = max(1, int(he * (1.0 - overlap)))
        step_w = max(1, int(we * (1.0 - overlap)))
        starts_h = _monai_starts([h], [he], [step_h])[0]
        starts_w = _monai_starts([w], [we], [step_w])[0]
        grid = []
        wgt = np.zeros((1, 1, h, w), dtype=np.float32)
        for yy in starts_h:
            eh = min(yy + he, h); wh = eh - yy
            for xx in starts_w:
                ew = min(xx + we, w); ww = ew - xx
                grid.append((yy, xx, wh, ww))
                wgt[:, :, yy:yy + wh, xx:xx + ww] += w2[:, :, :wh, :ww]
        np.maximum(wgt, 1e-8, out=wgt)

        # Batch tiles across slices (default 16 tiles/call) to saturate GPU,
        # falling back smoothly on OOM. Bit-exact vs per-slice _sw2d.
        batch_tiles = max(1, int(spatial.get("batch_size", 16)))
        all_tiles = [(z_i, yy, xx, wh, ww) for z_i in range(n) for (yy, xx, wh, ww) in grid]
        acc = np.zeros((n, output_channels, h, w), dtype=np.float32)
        total = max(len(all_tiles), 1)
        pos = 0
        while pos < len(all_tiles):
            sub = all_tiles[pos:pos + batch_tiles]
            patches = []
            for (z_i, yy, xx, wh, ww) in sub:
                if stack > 1:
                    z_idx = np.clip(np.arange(z_i - half, z_i + half + 1), 0, n - 1)
                    sl = np.take(vol[0, :, :, yy:yy + wh, xx:xx + ww], z_idx, axis=1)
                    sl = sl.transpose(1, 0, 2, 3).reshape(-1, wh, ww)
                else:
                    sl = vol[0, :, z_i, yy:yy + wh, xx:xx + ww]
                if wh == he and ww == we:
                    patches.append(sl)
                else:
                    buf = np.zeros((sl.shape[0], he, we), dtype=np.float32)
                    buf[:, :wh, :ww] = sl
                    patches.append(buf)
            batched = np.ascontiguousarray(np.stack(patches, axis=0), dtype=np.float32)
            try:
                outs = _invoke(runner, input_name, batched)
            except Exception as exc:  # noqa: BLE001
                if _is_oom(exc) and batch_tiles > 1:
                    batch_tiles = max(1, batch_tiles // 2)
                    log.warning("2D/2.5D OOM; retrying with batch_size=%d", batch_tiles)
                    continue
                raise
            for k, (z_i, yy, xx, wh, ww) in enumerate(sub):
                acc[z_i, :, yy:yy + wh, xx:xx + ww] += outs[k, :, :wh, :ww] * w2[0, :, :wh, :ww]
            pos += len(sub)
            progress(pstart + (pend - pstart) * pos / total)
        output[0] = (acc / wgt[0]).transpose(1, 0, 2, 3)  # (OC, Z, Y, X)
    elif plane == "coronal":
        n = vol.shape[3]                      # Y
        for i in range(n):
            out = _sw2d(runner, input_name, vol[:, :, :, i, :], output_channels, ph, pw, overlap, sigma_scale)
            output[:, :, :, i, :] = out
            progress(pstart + (pend - pstart) * (i + 1) / n)
    elif plane == "sagittal":
        n = vol.shape[4]                      # X
        for i in range(n):
            out = _sw2d(runner, input_name, vol[:, :, :, :, i], output_channels, ph, pw, overlap, sigma_scale)
            output[:, :, :, :, i] = out
            progress(pstart + (pend - pstart) * (i + 1) / n)
    else:
        raise ValueError("unknown plane %r" % plane)


def _run_slice(runner, input_name, vol, output_channels, progress, spatial):
    """Apply a 2D model to a 3D volume, optionally ensembling multiple planes."""
    planes = spatial.get("ensemble_planes") or [spatial.get("plane", "axial")]
    n_planes = len(planes)
    results = []
    for k, plane in enumerate(planes):
        out = np.zeros((1, output_channels) + vol.shape[2:], dtype=np.float32)
        p0 = 0.15 + k * (0.7 / n_planes)
        p1 = p0 + 0.7 / n_planes
        _run_plane(runner, input_name, vol, out, output_channels, spatial, plane,
                   progress, p0, p1)
        results.append(out)

    if n_planes == 1:
        return results[0]

    # Ensemble multiple plane reconstructions. Each result is (1, OC, Z, Y, X).
    mode = spatial.get("ensemble", "mean")
    if mode in ("mean", "average", "avg"):
        return np.mean(results, axis=0)          # (1, OC, Z, Y, X)
    if mode == "median":
        return np.median(results, axis=0)        # (1, OC, Z, Y, X)
    if mode in ("fourier_burst", "fba", "fourier"):
        fba = _fourier_burst(results, float(spatial.get("ensemble_p", 5.0)))
        return fba[None]                         # _fourier_burst -> (OC,Z,Y,X)
    raise ValueError("unknown ensemble mode %r" % mode)


def _fourier_burst(planes, p):
    """Fourier Burst Accumulation (FBA) over aligned plane reconstructions.

    ``planes`` is a list of ``(1, OC, Z, Y, X)`` float32 volumes, one per plane
    (axial/sagittal/coronal). For every spatial frequency the accumulated
    phase-magnitude is averaged with a power-law weight proportional to the
    magnitude. Implemented fully on the CPU in float32 with contiguous
    ``complex64`` FFTs so arbitrarily large volumes stay memory-bounded.

    Returns an ``(OC, Z, Y, X)`` float32 volume.
    """
    # Stack to (n, 1, OC, Z, Y, X) - batch dims preserved as leading axes.
    stacked = np.stack([np.ascontiguousarray(v, dtype=np.float32) for v in planes])
    n = stacked.shape[0]
    vs = []
    for k in range(n):
        vs.append(np.fft.rfftn(stacked[k], axes=(2, 3, 4)).astype(np.complex64))
    del stacked

    p = float(p)
    power = [np.abs(c).astype(np.float32) ** p for c in vs]
    denom = np.maximum(np.sum(power, axis=0), 1e-20)

    out_hat = np.zeros_like(vs[0])
    for pw, c in zip(power, vs):
        out_hat += pw * (c / denom)
    del power, vs, denom

    spatial_shape = planes[0].shape[2:]
    return np.fft.irfftn(out_hat, s=spatial_shape,
                         axes=(2, 3, 4)).astype(np.float32)[0]


# ---------------------------------------------------------------------------
# Top-level runner
# ---------------------------------------------------------------------------

class ModelRunner:
    """Holds one loaded model + spec; run() performs a full transfer."""

    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self._runner = None
        self._input_name = "input"
        self.source_metadata = None
        self.last_metadata = None

    def load(self):
        if self.spec.framework == "identity":
            # Built-in no-op for contract smoke tests and as a reference.
            self._runner = lambda x: x
            self._input_name = None
        elif self.spec.framework == "onnx":
            self._runner, self._input_name = _load_onnx(self.spec)
        elif self.spec.framework == "torch":
            self._runner, self._input_name = _load_torch(self.spec, lambda f: None)
        elif self.spec.framework == "nextrt_smore":
            from latimsnap_i2i.smore_runner import validate_smore_spec

            validate_smore_spec(self.spec)
            self._runner = "nextrt_smore"
            self._input_name = None
        else:
            raise ValueError("unsupported framework %r" % self.spec.framework)

    @property
    def providers(self):
        """Execution providers of the loaded ONNX session (None for identity)."""
        if self.spec.framework != "onnx" or self._runner is None:
            return None
        try:
            return list(self._runner.get_providers())
        except AttributeError:
            return None

    def run(self, vol, progress=lambda f: None, spatial_override=None,
            spacing=None, metadata=None, mask=None, region=None):
        """vol: (C, Z, Y, X) float32 -- the models' native (MONAI) layout.
        Returns (OC, Z, Y, X) float32. `server.py` transposes to/from its own
        (C, X, Y, Z) convention once, at the call site.

        ``spatial_override`` optionally overrides entries of the spec's
        ``spatial`` block at runtime (e.g. to select which plane(s) a 2D model
        is applied to and how they are ensembled).
        """
        spec = self.spec
        self.last_metadata = None
        if spec.framework == "nextrt_smore":
            from latimsnap_i2i.smore_runner import run_nextrt_smore

            def _prog(frac, msg=None):
                try:
                    progress(frac, msg)
                except TypeError:
                    progress(frac)

            out, out_meta = run_nextrt_smore(
                spec, vol, metadata if metadata is not None else self.source_metadata, _prog
            )
            self.last_metadata = out_meta
            return out

        progress(0.05)
        vol = vol.astype(np.float32)

        spatial = dict(spec.spatial)
        if spatial_override:
            spatial.update(spatial_override)

        # For 2D models, plane-crossing dims smaller than the 2D patch (e.g. the
        # 88-slice axis in sagittal/coronal views) must be padded up to patch
        # size so the sliding window always fits. Fill with the model's
        # background value (e.g. -1000 HU for CT), then crop back afterwards.
        planes = spatial.get("ensemble_planes") or [spatial.get("plane", "axial")]
        crop = (0, 0, 0)
        if spatial.get("mode") == "slice":
            vol, crop = _pad_slices_to_patch(vol, spatial, spec, planes)

        vol_raw_hu = vol[0] if vol.ndim == 4 else vol
        vol = _apply_preprocess(spec.preprocess.get("type"), spec.preprocess, vol)
        progress(0.12)

        cond_cfg = spec.spec.get("conditioning") or {}
        coords = None
        coords_name = None
        v2_mask = None
        if cond_cfg.get("type") == "cbct_v2_implicit":
            # Universal v2 3D NAFNet-LSKA + RegionImplicitHead:
            # 3-channel masked input [cbct_global, cbct_softwin, body_mask]
            # + 25-D cond + normalized body-bbox relative coordinates.
            if mask is not None:
                v2_mask = (np.asarray(mask, dtype=np.float32) > 0.5).astype(np.float32)
            else:
                v2_mask = _auto_body_mask(vol_raw_hu, float(cond_cfg.get("auto_mask_thresh_hu", -500.0)))
            src_m = np.where(v2_mask > 0.5, np.clip(vol[0], -1.0, 1.0), -1.0).astype(np.float32)
            full_hu = (float(spec.preprocess.get("min", -1024.0)),
                       float(spec.preprocess.get("max", 3000.0)))
            soft_hu = tuple(cond_cfg.get("soft_window_hu", (-200.0, 300.0)))
            soft_m = np.where(v2_mask > 0.5, _soft_window_norm(src_m, soft_hu, full_hu), -1.0).astype(np.float32)
            inp = np.stack([src_m, soft_m, v2_mask], axis=0)[None, ...]   # (1, 3, Z, Y, X)
            cond = _build_cond(src_m, cond_cfg, spacing=spacing, mask_zyx=v2_mask, region=region)
            cond_name = cond_cfg.get("input_name", "cond")
            coords = _body_bbox_coords(v2_mask, src_m.shape)[None, ...]   # (1, 3, Z, Y, X)
            coords_name = cond_cfg.get("coords_name", "coords")
        else:
            inp = vol[None, ...]  # (1, C, Z, Y, X)
            # FiLM conditioning: built ONCE per volume from the whole normalized
            # image (not per patch), then forwarded unchanged to every patch call.
            cond = _build_cond(vol, cond_cfg, spacing=spacing)
            cond_name = cond_cfg.get("input_name", "cond") if cond is not None else None
        # Optional foreground body-bbox cropping for 3-D masked models: skips
        # huge empty air margins around the patient (often collapsing 2x2 XY
        # tiling down to a single 1x1 full-body slab = 2-4x speedup with zero
        # quality loss; coords & cond were already computed on the full volume).
        fg_box = None
        inp_run, coords_run, mask_run = inp, coords, (v2_mask[None, None] if v2_mask is not None else None)
        if (v2_mask is not None
                and spatial.get("mode") == "patches"
                and spatial.get("crop_foreground", True)
                and np.any(v2_mask > 0.5)):
            Z_f, Y_f, X_f = v2_mask.shape
            zz = np.where(v2_mask.any(axis=(1, 2)))[0]
            yy = np.where(v2_mask.any(axis=(0, 2)))[0]
            xx = np.where(v2_mask.any(axis=(0, 1)))[0]
            mz = int(spatial.get("crop_margin_z", 4))
            mxy = int(spatial.get("crop_margin_xy", 16))
            z0, z1 = max(0, int(zz[0]) - mz), min(Z_f, int(zz[-1]) + 1 + mz)
            y0, y1 = max(0, int(yy[0]) - mxy), min(Y_f, int(yy[-1]) + 1 + mxy)
            x0, x1 = max(0, int(xx[0]) - mxy), min(X_f, int(xx[-1]) + 1 + mxy)
            if (z1 - z0) < Z_f or (y1 - y0) < Y_f or (x1 - x0) < X_f:
                fg_box = (z0, z1, y0, y1, x0, x1)
                inp_run = inp[:, :, z0:z1, y0:y1, x0:x1]
                coords_run = coords[:, :, z0:z1, y0:y1, x0:x1] if coords is not None else None
                mask_run = mask_run[:, :, z0:z1, y0:y1, x0:x1]

        # 3-D models: if the slab does not fit in VRAM, retry with a thinner
        # slab (16 -> 8 -> 4 -> 2 slices) instead of failing. When `adaptive_xy`
        # is enabled (dynamic ONNX spatial axes), try a single tight multiple-of-16
        # full-body XY slab first (e.g. 16x320x432 instead of 2x2 tiles of 16x384x384
        # = 2-3.6x faster and zero XY seams!), falling back to the fixed ladder on OOM.
        cands = _patch_candidates(spatial)
        if (spatial.get("mode") == "patches"
                and spatial.get("adaptive_xy", False)
                and cands and cands[0] is not None):
            max_xy = int(spatial.get("max_adaptive_xy", 512))
            align = int(spatial.get("xy_align", 16))
            pz0 = int(cands[0][0])
            cy, cx = int(inp_run.shape[3]), int(inp_run.shape[4])
            py_dyn = max(align, ((cy + align - 1) // align) * align)
            px_dyn = max(align, ((cx + align - 1) // align) * align)
            if py_dyn <= max_xy and px_dyn <= max_xy:
                dyn = [pz0, py_dyn, px_dyn]
                if dyn != cands[0]:
                    cands = [dyn] + [c for c in cands if c != dyn]
        out = None
        for i, cand in enumerate(cands):
            sp = spatial if cand is None else dict(spatial, patch_size=cand)
            try:
                out = _run_inference(self._runner, self._input_name, inp_run,
                                     spec.output_channels, progress, sp,
                                     cond=cond, cond_name=cond_name,
                                     coords=coords_run, coords_name=coords_name,
                                     mask_vol=mask_run)
                break
            except OutOfMemoryError as exc:  # noqa: PERF203
                if i == len(cands) - 1:
                    raise
                log.warning("out of memory for patch_size=%s (%s); retrying with %s",
                            sp.get("patch_size"), exc, cands[i + 1])
                progress(0.10)
        if out is None:      # pragma: no cover - the loop always assigns or raises
            raise RuntimeError("inference produced no output")
        if fg_box is not None:
            z0, z1, y0, y1, x0, x1 = fg_box
            full_out = np.full((1, spec.output_channels) + v2_mask.shape, -1.0, dtype=np.float32)
            full_out[:, :, z0:z1, y0:y1, x0:x1] = out
            out = full_out
        out = np.asarray(out[0])  # (OC, Z, Y, X)
        out = _apply_postprocess(spec.postprocess.get("type"), spec.postprocess, out)
        out = np.asarray(out, dtype=np.float32)
        if v2_mask is not None:
            floor_hu = float(spec.postprocess.get("min", -1024.0))
            out = np.where(v2_mask[None] > 0.5, out, floor_hu).astype(np.float32)

        # Undo the padding (drop the appended background slab).
        if any(crop):
            out = out[:, :vol.shape[1] - crop[0],
                         :vol.shape[2] - crop[1],
                         :vol.shape[3] - crop[2]]
        progress(0.95)
        return out


def load_model_specs(models_dir, model_registry):
    """Load all model specs from a directory; update the registry dict."""
    if not models_dir:
        return model_registry
    if not os.path.isdir(models_dir):
        log.error("models dir not found: %s", models_dir)
        return model_registry
    for fname in sorted(os.listdir(models_dir)):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(models_dir, fname)
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            data["_path"] = path
            spec = ModelSpec(data)
            if not spec.enabled:
                log.info("skipping disabled model spec %s (id=%s)", path, spec.id)
                continue
            model_registry[spec.id] = spec
        except Exception as exc:  # noqa: BLE001
            log.error("failed to load model spec %s: %s", path, exc)
    return model_registry
