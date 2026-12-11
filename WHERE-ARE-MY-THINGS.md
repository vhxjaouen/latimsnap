# Where are my things?

Everything lives in this repo (`~/GITHUB/latimsnap`). Paths below are relative to
it unless absolute. Nothing here is tracked by git (venv, models, bundles are
git-ignored), so switching branches never moves or deletes them.

## The app (LaTIM-SNAP GUI)

| What | Where |
|---|---|
| Self-contained bundle (run this) | `LaTIM-SNAP-current.tar.gz` (repo root) / `pcloud:TEMP/LaTIM-SNAP-current.tar.gz` |
| Run it (after extracting) | `./snap-4.6.0/LaTIM-SNAP.sh`  ← **use the `.sh` launcher, not the bare binary** |
| Raw build (dev only, needs the container) | `build/LaTIM-SNAP` |

```bash
# extract + run (one-off)
mkdir -p ~/latimsnap-run && tar xzf LaTIM-SNAP-current.tar.gz -C ~/latimsnap-run
~/latimsnap-run/snap-4.6.0/LaTIM-SNAP.sh -g /path/to/scan.nii.gz
```
On a Wayland/NVIDIA box the launcher uses software GL (`SNAP_GL_HARDWARE=1`
forces the native driver; best on an Xorg session).

## The servers (deep learning)

Two independent servers, both default to port **8912**:

- **Image-to-Image** = the CBCT→CT denoisers (`latimsnap_i2i`)  ← *the denoisers*
- **Segmentation** = nnInteractive paintbrush (`itksnap_dls`)

| What | Where |
|---|---|
| Python venv (all deps: torch, onnxruntime-gpu, latimsnap_i2i, cbctdenoise…) | `.venv/` |
| Server launcher (sets CUDA `LD_LIBRARY_PATH`) | `bin/i2i-server` |
| One-command wrapper | `./run-i2i-server.sh` |
| **Models** used by the I2I server (3: VJ016 2-D, 2.5D-9, universal 3-D) | `Python/latimsnap_i2i/latimsnap_i2i/models/` |
| Models (2nd copy, research package) | `Submodules/cbctdenoise/specs/` |
| **Offsite backup of the weights** (the `.onnx` are git-ignored!) | `pcloud:models/NextRT/cbct_to_ct/` — restore ALL with `rclone copy pcloud:models/NextRT/cbct_to_ct Python/latimsnap_i2i/latimsnap_i2i/models`, or ONE with `rclone copyto pcloud:models/NextRT/cbct_to_ct/<id>.onnx Python/latimsnap_i2i/latimsnap_i2i/models/<id>.onnx` |
| **Public download of the models** (cards + `.onnx`) | <https://e.pcloud.link/publink/show?code=kZ45K07ZI9z4Fsqh7tRwl0HstK98A8OuBPajXdhCkmrfH4b7zaOz> |
| **Original VJ016 training checkpoint** (`.h5`) | `pcloud:models/NextRT/cbct_to_ct/checkpoints/` (one file, `e0007_37.95dB_MAE_38.8`) |
| **`.pt` checkpoints of the 2.5D and 3-D models** (source of the deployable ONNX) | `pcloud:models/NextRT/cbct_to_ct/torch/` |
| User guide | `docs/I2I_USERGUIDE.md` (also in the app: **Help ▸ Deep-Learning Servers (I2I) Guide**) |

### Start the server

**From the app (simplest):** Deep Learning panel → **Local server** →
choose **Task** (Image-to-Image / Segmentation) → **Start local server**.
(First time: **Set up Python packages ...** to create/refresh the venv.)

**From the shell:**
```bash
cd ~/GITHUB/latimsnap
./run-i2i-server.sh                 # or: ./bin/i2i-server
```
Check it: `curl http://127.0.0.1:8912/status` → `"engine":"monai-window-v2-layout"`,
and `curl http://127.0.0.1:8912/transfer_models` → the model list.

### Use it
In LaTIM-SNAP: **Tools ▸ Image-to-Image…** → pick a model → **Run**.
The result is added as a new "transferred" overlay layer.

## Build environment

| What | Where |
|---|---|
| Base image recipe (Qt 6.9.3 + VTK 9.5.2 + ITK 5.4.0) | `Utilities/Docker/latimsnap-base/Dockerfile` |
| Build it / tag it | `docker build -t latimsnap-base:6.9.3 Utilities/Docker/latimsnap-base && docker tag latimsnap-base:6.9.3 ghcr.io/vhxjaouen/latimsnap-base:latest` |
| Repackage the bundle | `docker run --rm -v "$PWD":/workspaces/latimsnap -w /workspaces/latimsnap latimsnap-base:6.9.3 bash scripts/bundle_linux.sh` |
| Upload the bundle | `rclone copy LaTIM-SNAP-current.tar.gz pcloud:TEMP` |

Compiling is only possible inside that Docker image; the raw host has no toolchain.
