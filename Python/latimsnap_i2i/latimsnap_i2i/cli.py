"""`nextrt-cbct` -- full-volume CBCT->CT inference with the models that ship
inside LaTIM-SNAP (no server, no GUI).

    nextrt-cbct --model 3d -i cbct.nii.gz -o ct.nii.gz

The models are the same ONNX files and the same `latimsnap_i2i` runner the app
uses, so the output is bit-identical to a GUI transfer. NIfTI (.nii/.nii.gz) is
read/written natively; other formats need SimpleITK or nibabel in the venv.
"""

from __future__ import annotations

import argparse
import gzip
import os
import struct
import sys

import numpy as np

# 2d / 2.5d / 3d -> the model ids shipped in models/
ALIASES = {
    "2d": "cbct2ct_rrdb",
    "2.5d": "cbct2ct_2d59",
    "25d": "cbct2ct_2d59",
    "3d": "cbct2ct_univ_v2_3d_imp",
    "3d-v2": "cbct2ct_univ_v2_3d_imp",
    "v2": "cbct2ct_univ_v2_3d_imp",
    "3d-v1": "cbct2ct_univ_lska_film",
}

DEFAULT_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


# --------------------------------------------------------------------------- IO
def _read_nifti(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        blob = f.read()
    head = blob[:348]
    if struct.unpack("<i", head[0:4])[0] != 348:
        raise ValueError("not a NIfTI-1 file: %s" % path)
    dim = struct.unpack("<8h", head[40:56])
    datatype = struct.unpack("<h", head[70:72])[0]
    pixdim = struct.unpack("<8f", head[76:108])
    off = int(struct.unpack("<f", head[108:112])[0])
    slope, inter = struct.unpack("<2f", head[112:120])
    npdt = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 512: np.uint16,
            256: np.int8, 768: np.uint32}.get(datatype)
    if npdt is None:
        raise ValueError("unsupported NIfTI datatype %d (float32/int16/uint16 supported)" % datatype)
    ndim = int(dim[0])
    shape = tuple(int(d) for d in dim[1:1 + ndim])          # (X, Y, Z[, T])
    n = int(np.prod(shape))
    data = np.frombuffer(blob, dtype=npdt, count=n, offset=off).astype(np.float32)
    if slope not in (0.0, 1.0):
        data = data * slope + inter
    vol = data.reshape(shape[::-1])                          # (Z, Y, X[, T])
    spacing = [float(pixdim[i]) for i in (1, 2, 3)]
    return vol, head, spacing


def _write_nifti(path, vol_zyx, head):
    h = bytearray(head)
    struct.pack_into("<8h", h, 40, 3, vol_zyx.shape[2], vol_zyx.shape[1], vol_zyx.shape[0],
                     1, 1, 1, 1)
    struct.pack_into("<h", h, 70, 16)                        # float32
    struct.pack_into("<h", h, 72, 32)
    struct.pack_into("<f", h, 108, 352.0)                    # vox_offset
    struct.pack_into("<2f", h, 112, 1.0, 0.0)                # scl_slope/inter
    struct.pack_into("<2f", h, 124, 0.0, 0.0)                # cal_max/min
    h[344:348] = b"n+1\x00"
    payload = bytes(h) + b"\x00\x00\x00\x00" + np.ascontiguousarray(vol_zyx, "<f4").tobytes()
    with (gzip.open(path, "wb") if path.endswith(".gz") else open(path, "wb")) as f:
        f.write(payload)


def _read_sitk(path):
    import SimpleITK as sitk                                   # optional
    img = sitk.ReadImage(path)
    a = sitk.GetArrayFromImage(img)                            # (Z, Y, X)
    return np.ascontiguousarray(a, np.float32), None, list(map(float, img.GetSpacing()))


def _write_sitk(path, vol_zyx, src_path):
    import SimpleITK as sitk                                   # optional
    img = sitk.ReadImage(src_path)
    out = sitk.GetImageFromArray(np.ascontiguousarray(vol_zyx, np.float32))
    out.CopyInformation(img)
    sitk.WriteImage(out, path)


def read_volume(path, timepoint=0):
    """Return (vol_zyx float32, header-or-None, spacing ITK [dx,dy,dz])."""
    if path.endswith((".nii", ".nii.gz")):
        vol, head, spacing = _read_nifti(path)
        if vol.ndim == 4:
            if timepoint >= vol.shape[3]:
                raise SystemExit("nextrt-cbct: --timepoint %d out of range (T=%d)"
                                 % (timepoint, vol.shape[3]))
            vol = np.ascontiguousarray(vol[..., timepoint])
        return vol, head, spacing
    try:
        return _read_sitk(path)
    except ImportError:
        raise SystemExit("nextrt-cbct: %s needs SimpleITK in the venv "
                         "(pip install SimpleITK) or use .nii.gz" % path)


def write_volume(path, vol_zyx, head, src_path):
    if path.endswith((".nii", ".nii.gz")) and head is not None:
        _write_nifti(path, vol_zyx, head)
    else:
        _write_sitk(path, vol_zyx, src_path)


# ------------------------------------------------------------------------ model
def pick_model(models_dir, name, registry=None):
    from latimsnap_i2i.model_loader import load_model_specs

    reg = registry if registry is not None else {}
    if not reg:
        load_model_specs(models_dir, reg)
    if not reg:
        raise SystemExit("nextrt-cbct: no model cards found in %s" % models_dir)
    mid = ALIASES.get(name.lower(), name)
    if mid not in reg and name.lower() == "3d" and "cbct2ct_univ_lska_film" in reg:
        mid = "cbct2ct_univ_lska_film"
    if mid not in reg:
        raise SystemExit("nextrt-cbct: unknown model %r. Available: %s"
                         % (name, ", ".join(sorted(reg))))
    return reg[mid], reg


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="nextrt-cbct",
        description="CBCT -> CT denoising, full volume, with the models shipped in LaTIM-SNAP.")
    p.add_argument("-m", "--model", default="3d",
                   help="2d (VJ016), 2.5d (9-slice), 3d (universal v2, default), 3d-v1; or a model id")
    p.add_argument("-i", "--input", help="input image (.nii.gz native, others need SimpleITK)")
    p.add_argument("-o", "--output", help="output image (same format as the input by extension)")
    p.add_argument("--mask", default="", help="optional body mask volume for v2 models (auto-detected if omitted)")
    p.add_argument("--region", default="", help="optional anatomy region (ab|th|hn|brain|pelvis|unknown)")
    p.add_argument("--models-dir", default=DEFAULT_MODELS_DIR, help="folder with <id>.json + <id>.onnx")
    p.add_argument("--timepoint", type=int, default=0, help="4-D input: which volume to use (default 0)")
    p.add_argument("--no-round", action="store_true",
                   help="write unrounded float32 HU (default: round to 1 HU, "
                        "which compresses to ~8 MB instead of ~109 MB for a 512^2x204 volume)")
    p.add_argument("--list", action="store_true", help="list the available models and exit")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress output")
    args = p.parse_args(argv)

    if args.list:
        from latimsnap_i2i.model_loader import load_model_specs
        reg = {}
        load_model_specs(args.models_dir, reg)
        for mid in sorted(reg):
            s = reg[mid]
            alias = next((k for k, v in ALIASES.items() if v == mid), "")
            print("%-24s %-8s %-10s %s" % (mid, alias, "2-D" if s.is_2d else "3-D", s.name))
        return 0

    if not args.input or not args.output:
        p.error("--input and --output are required (or use --list)")

    spec, reg = pick_model(args.models_dir, args.model)
    vol, head, spacing = read_volume(args.input, args.timepoint)
    if vol.ndim != 3:
        raise SystemExit("nextrt-cbct: expected a 3-D volume, got shape %s" % (vol.shape,))
    Z, Y, X = vol.shape
    if not args.quiet:
        print("model  : %s  (%s, %s)" % (spec.id, "2-D" if spec.is_2d else "3-D", spec.name),
              file=sys.stderr)
        print("input  : %s  (Z,Y,X)=%s  spacing=%s  %.0f..%.0f HU"
              % (args.input, (Z, Y, X), [round(s, 3) for s in spacing],
                 float(np.nanmin(vol)), float(np.nanmax(vol))), file=sys.stderr)

    from latimsnap_i2i.model_loader import ModelRunner

    runner = ModelRunner(spec)
    runner.load()
    if not args.quiet:
        prov = runner.providers
        if prov:
            gpu = prov and prov[0] == "CUDAExecutionProvider"
            print("device : %s%s" % ("GPU (CUDA)" if gpu else "CPU",
                                     "" if gpu else " -- install onnxruntime-gpu + the "
                                     "nvidia cu* wheels in this venv for GPU inference"),
                  file=sys.stderr)

    last = [-1]

    def progress(f):
        if args.quiet:
            return
        pct = int(round(f * 100))
        if pct >= last[0] + 10 or pct == 100:
            last[0] = pct
            print("  %3d%%" % pct, file=sys.stderr, flush=True)

    run_kw = {"progress": progress, "spacing": spacing}
    if args.mask:
        mask_vol, _, _ = read_volume(args.mask, args.timepoint)
        run_kw["mask"] = mask_vol
    if args.region:
        run_kw["region"] = args.region
    out = runner.run(vol[None].astype(np.float32), **run_kw)
    out = out[0] if out.ndim == 4 else out
    if not args.no_round:
        # Whole-HU output (the source CT/CBCT is integer-valued and the model
        # emits continuous float32, which gzip cannot compress: 109 MB vs 8 MB).
        out = np.rint(out)
    write_volume(args.output, out, head, args.input)
    if not args.quiet:
        print("output : %s  %.0f..%.0f HU" % (args.output, float(out.min()), float(out.max())),
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
