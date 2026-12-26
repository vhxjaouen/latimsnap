# LaTIM-SNAP Deep-Learning Servers — User Guide

LaTIM-SNAP ships two "deep-learning server" features that call Python machine
learning models over HTTP:

1. **Interactive Segmentation server** (`itksnap_dls`, wraps nnInteractive) —
   used by the paintbrush in its deep-learning "smart mode".
2. **Image-to-Image (I2I) server** (`latimsnap_i2i`, plugs in any ONNX/torch
   model) — e.g. *CBCT → CT denoising*. Produces a **new image** added as an
   overlay. Run from **Tools → Image-to-Image…**.

Both share the same server setup/connection machinery and the same mental
model: **the C++ client is "dumb" — it sends raw image data to a Python
server and interprets what the server returns. All the cleverness
(preprocessing, inference, postprocessing) lives server-side, configured by a
small JSON "model card".**

```
 [LaTIM-SNAP client: your desktop]          [Python server: where the model runs]
 ─────────────────────────────────          ─────────────────────────────────────
  choose image + model
  start_session →                           (server keeps a session)
  upload_raw: gzip(raw float voxels)  ───►  gunzip → float volume
    + metadata (spacing/origin/direction)   apply spec.preprocessing
        (no scaling here)                   run model (GPU)
  transfer_result: gzip(raw float)  ◄───    apply spec.postprocessing
    + metadata (same geometry)              gzip raw result
  added as new overlay                       |
  (segmentation: merged into the label layer instead)
```

---

## 1. Concepts

### 1.1 It is a client–server architecture

- **Client** = LaTIM-SNAP itself. It never runs PyTorch/ONNX.
- **Server** = a Python process that either
  - is **spawned locally** by LaTIM-SNAP as a subprocess (venv Python), or
  - runs on a **remote machine** (e.g. a GPU box) that LaTIM-SNAP connects to
    over the network (directly or through an SSH tunnel).
- **Where preprocessing & inference happen = wherever the server runs.**
  The client only rounds-trips raw voxel data and geometry metadata.

### 1.2 Task types

A configured server has a **Task Type** (set in the server editor):

| Task Type | Server module | What it returns | Where you see it |
|---|---|---|---|
| Segmentation (nnInteractive) | `itksnap_dls` | a label map | merged into the segmentation layer via the paintbrush |
| Image-to-Image | `latimsnap_i2i` | a new image | new overlay, from **Tools → Image-to-Image…** |

### 1.3 The model card (only for I2I)

I2I servers read JSON **model specs** from a `--models-dir` (default: the
`models/` folder inside the installed `latimsnap_i2i` package). A spec
declares *everything* the server needs — no Python to write for a new model:

```jsonc
{
  "id": "cbct2ct_rrdb",
  "name": "CBCT -> CT denoising (RRDB VJ016)",
  "framework": "onnx",                 // onnx | torch | identity
  "model": { "onnx_path": "cbct2ct.onnx" },
  "input_channels": 1, "output_channels": 1,
  "preprocessing":  { "type": "minmax", "min": -1000, "max": 3000 },
  "postprocessing": { "type": "denorm_minmax", "min": -1000, "max": 3000 },
  "spatial": {
    "mode": "slice", "dim": 2, "patch_size": [256,256], "overlap": 0.66,
    "plane": "axial", "padding": "replicate",
    "ensemble_planes": ["axial"], "ensemble": "none", "ensemble_p": 5.0
  },
  "output_dtype": "float32"
}
```

Because of this, **preprocessing is a spec setting, not app code**: change
`preprocessing.type` (identity | minmax | percentile | normalize) or
`postprocessing.type` (identity | clip | denorm_minmax) and the served model
behaves differently — no rebuild of LaTIM-SNAP.

---

## 2. Environment: one Python venv for everything

Everything below assumes a Python 3.12 virtual environment built with `uv`
(see `Submodules/cbctdenoise/docs/dls-venv.md` for the full, reproducible
recipe):

```bash
uv venv .venv --python 3.12
uv pip install --python .venv torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU box
uv pip install --python .venv -r Submodules/cbctdenoise/requirements-serving.txt
uv pip install --python .venv -e Python/latimsnap_i2i
uv pip install --python .venv -e Submodules/cbctdenoise[serving]
# OPTIONAL segmentation server:
uv pip install --python .venv "itksnap-dls>=0.0.6"
# OPTIONAL GPU inference (I2I). CPU onnxruntime = slow for full volumes:
uv pip install --python .venv onnxruntime-gpu        # match CUDA to your box
```

Point LaTIM-SNAP at it: **Preferences → Deep Learning → New/Edit server →
venv path** → `.venv`. Connect.

When LaTIM-SNAP launches the I2I server itself it prepends its own
`share/latimsnap-i2i` to `PYTHONPATH`, so the *shipped* server code always wins
over whatever copy the venv happens to contain (the venv may be older than the
app). Only the dependencies (`onnxruntime`, `fastapi`, …) come from the venv.

---

## 3. Interactive Segmentation server (paintbrush)

1. Set up the venv (above) + `itksnap-dls`.
2. Preferences → Deep Learning → add a server, **Task Type = Segmentation
   (nnInteractive)**, set the venv path, run **Configure Packages** (the
   editor installs `itksnap-dls` and runs its `--setup-only`).
3. Connect (status should flip to Connected).
4. Select the **Paintbrush**, and in the paintbrush panel switch its smart
   mode to deep learning.
5. Click/brush on the image → each interaction is sent to the server, which
   replies with an updated segmentation that is **merged into the active
   label layer** (paint as foreground/background using the current drawing
   label).

The server subprocess output appears in the **Deep Learning panel's log**
widget — watch it when things misbehave.

---

## 4. Image-to-Image server (Tools → Image-to-Image…)

### 4.1 Add the server
1. Preferences → Deep Learning → **New…**, **Task Type = Image-to-Image**,
   set the venv path, connect.
2. Make the CBCT→CT models visible. The bundle already ships all three
   (`share/latimsnap-i2i/latimsnap_i2i/models/`); the weights are also published
   for download here:

   <https://e.pcloud.link/publink/show?code=kZ45K07ZI9z4Fsqh7tRwl0HstK98A8OuBPajXdhCkmrfH4b7zaOz>

   The I2I server lists models from its `--models-dir` (default: the package's
   `models/`), so you can also:
   - copy `<id>.json` + `<id>.onnx` into
     `<venv>/lib/pythonX.Y/site-packages/latimsnap_i2i/models/`, **or**
   - launch with `python -m latimsnap_i2i --models-dir <path>`
     (see §5/§6 for how the server is started).
3. Reconnect → `Tools → Image-to-Image…` lists **three models**:
   `cbct2ct_rrdb` (VJ016 2-D), `cbct2ct_2d59` (2.5-D, 9-slice) and
   `cbct2ct_univ_lska_film` (universal 3-D).

### 4.2 Export your weights once (research `.h5` → ONNX)
```bash
.venv/bin/cbctdenoise-export \
  --checkpoint LaTIM-weights/2025-NECSR_RRDB_VJ016_...MAE_27.9.h5 \
  --out Submodules/cbctdenoise/specs/cbct2ct.onnx
.venv/bin/cbctdenoise-verify Submodules/cbctdenoise/specs/cbct2ct.onnx
```
The exporter prints the checkpoint structure, **auto-infers the architecture**
(num_rrdb, dense layers, growth, features), and fails loudly if a `.h5` does
not match an RRDB generator.

### 4.3 Run a transfer
1. `Tools → Image-to-Image…`.
2. Choose the **source image** (main image or an overlay) and the **model**.
3. **Run** → a progress bar tracks the server-side job.
4. On completion, the result is added as a **new overlay** (“transferred”) in
   the same space/geometry as the source — denormalized back to physical units
   (e.g. HU). Save it from the layer context menu.

### 4.4 Command line (batch / scripting, no GUI)

The bundle ships `nextrt-cbct`, which runs the same models with the same runner:

```bash
./snap-4.6.0/nextrt-cbct --list
./snap-4.6.0/nextrt-cbct --model 2d   -i cbct.nii.gz -o ct_2d.nii.gz
./snap-4.6.0/nextrt-cbct --model 2.5d -i cbct.nii.gz -o ct_2.5d.nii.gz
./snap-4.6.0/nextrt-cbct --model 3d   -i cbct.nii.gz -o ct_3d.nii.gz
```

It uses the venv created by **Set up Python packages …** (searched at the app's
default location; override with `NEXTRT_VENV=/path/to/venv`), preserves the
input's geometry and writes `float32` HU rounded to 1 HU (`--no-round` for
unrounded float32). `.nii`/`.nii.gz` natively, other
formats with `SimpleITK` installed. `--timepoint N` selects a volume in a 4-D
input. It prints `device : GPU (CUDA)` or explicitly says it fell back to CPU.

**On a standalone server host** (no app installed, see §5.1) the same script
ships with the package and finds `~/i2i_venv`:

```bash
~/latimsnap-i2i/nextrt-cbct --list
~/latimsnap-i2i/nextrt-cbct --model 3d -i cbct.nii.gz -o ct.nii.gz
for f in scans/*.nii.gz; do
  ~/latimsnap-i2i/nextrt-cbct -q --model 3d -i "$f" -o "ct/$(basename "$f")"
done
```

Same models and same `ModelRunner` as the server, so the output matches a GUI
transfer to ~0.01–0.04 HU (float-ordering noise) — useful for batches and smoke tests without a GUI.

---

## 5. Local vs remote: where things run

**Which machine runs inference is whichever machine runs the server process.**
The client only uploads a volume and downloads a result, so a laptop with no GPU
is a first-class client. This is the normal configuration:

```
laptop                                   GPU host
LaTIM-SNAP  ──── ssh -L 8912 ────────►   latimsnap-i2i (CUDA), 127.0.0.1:8912
            URL http://127.0.0.1:8912
```

### 5.1 Standalone server on the GPU host (once)

The app is not needed there. `share/latimsnap-i2i` from the extracted bundle
already contains the server package **and** the three models:

```bash
scp -r LaTIM-SNAP-current/snap-4.6.0/share/latimsnap-i2i   gpu-host:~/latimsnap-i2i
```

```bash
# on the GPU host
python3 -m venv ~/i2i_venv && ~/i2i_venv/bin/pip install -U pip
~/i2i_venv/bin/pip install fastapi uvicorn pydantic python-multipart numpy onnxruntime-gpu \
    nvidia-curand nvidia-cublas nvidia-cudnn-cu13 nvidia-cufft nvidia-cusolver \
    nvidia-cusparse nvidia-cuda-runtime nvidia-nvjitlink nvidia-cusparselt-cu13
# CPU-only: ... numpy onnxruntime
```

(`python3 -m venv` failing with "ensurepip is not available" → `sudo apt install
python3-venv`. Port busy → pick another and use it in `ssh -L` and in the URL.)

Run it with `LD_LIBRARY_PATH` pointing at the venv's CUDA wheels (a wrapper keeps
`python3.X` out of the unit file):

```bash
cat > ~/i2i-run.sh <<'EOF'
#!/usr/bin/env bash
V="$HOME/i2i_venv"
export PYTHONPATH="$HOME/latimsnap-i2i${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$(ls -d "$V"/lib/python*/site-packages/nvidia/*/lib | tr '\n' ':')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$V/bin/python" -m latimsnap_i2i "$@"
EOF
chmod +x ~/i2i-run.sh
~/i2i-run.sh --host 127.0.0.1 --port 8912
```

As a service (`~/.config/systemd/user/latimsnap-i2i.service`):

```ini
[Unit]
Description=LaTIM-SNAP image-to-image (CBCT->CT) inference server
After=network-online.target

[Service]
ExecStart=%h/i2i-run.sh --host 127.0.0.1 --port 8912
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now latimsnap-i2i
loginctl enable-linger "$USER"
```

Check it:

```bash
curl -s 127.0.0.1:8912/status
journalctl --user -u latimsnap-i2i | grep -i "providers active"   # CUDA or CPU?
```

### 5.2 On the laptop

```bash
ssh -N -L 8912:127.0.0.1:8912 user@gpu-host        # keep open (or: ssh -fN …)
```

Register the forwarded endpoint once: *Preferences → Deep Learning → New…*:
Task = **Image-to-Image**, Connection = **Network connection to GPU server**,
Host `127.0.0.1`, Port `8912` (no SSH tunnel — the `ssh -N` forward above is
the tunnel). Then *Tools → Image-to-Image* opens the right-dock page; its
status line shows the active server, and **Run** transfers to it. Server
selection, start/stop and setup all live in Preferences → Deep Learning.

### 5.3 Alternatively, let the app open the tunnel

*Preferences → Deep Learning → New…*: Task = **Image-to-Image**, Connection =
**Network connection to GPU server**, Host `127.0.0.1`, Port `8912`,
✔ *Connect using secure shell (SSH) tunnel*, username + key. The entry then
shows in the Image-to-Image dock page's status line as `[remote, SSH]`;
**Reconnect** in the Deep Learning panel re-opens a dropped tunnel.

### 5.4 Rules and failure modes

- The server has **no authentication and no TLS**: keep it on `127.0.0.1` and use
  SSH forwarding (or bind a VPN/tailnet address deliberately, never a public one).
- `Server: cannot reach http://…` → tunnel closed or wrong port; verify `curl`
  on the laptop through the tunnel.
- Journal says `CUDA is NOT in use` → `onnxruntime-gpu` + `nvidia-*` wheels
  missing, or launched without the wrapper above (it still works, ~100× slower).
- `Transfer failed: …` is the server's real exception — the journal has the
  traceback. `out of memory … retrying with [4, 256, 256]` is the automatic
  slab fallback on a busy GPU (≈7 HU difference); if it fails at 2 slices, use
  the 2.5-D model.
- First transfer also uploads the volume (69 MB for a 384×384×117 CBCT); the
  model itself runs entirely on the GPU host.

## 6. Appendix: endpoints & troubleshooting

### 6.1 HTTP contract (both servers)
- `GET /status` — health + version (+ `models` list for I2I).
- `GET /start_session`, `POST /upload_raw/{sid}` (multipart gzip-raw + JSON
  metadata), and per-task endpoints
  (`process_*_interaction/{sid}` for segmentation; `run_transfer/{sid}`,
  `transfer_progress/{sid}`, `transfer_result/{sid}` for I2I).

### 6.2 Troubleshooting
- **“No models” / empty model list in Image-to-Image** → the I2I server's
  `--models-dir` doesn't contain valid specs (or `cbct2ct.onnx` is missing).
  Confirm `curl /transfer_models`.
- **Server won't connect** → wrong venv/python path, server not running,
  wrong port, or tunnel not established. Read `Error contacting server: …`
  shown in the Deep Learning panel.
- **Weight/architecture mismatch during export/serve** → the verbose server
  log prints missing/unexpected keys. A `.h5` built for a different generator
  (e.g. ResNet vs RRDB) fails loudly — pick the checkpoint that matches the
  architecture.
- **Transfers slow** → CPU onnxruntime. Install `onnxruntime-gpu` where the
  server runs.
- **Result looks wrong / not in MU** → check `spec.json` `preprocessing` /
  `postprocessing` ranges match the model's training normalization.
- **The result is scrambled: the FOV shows up repeated in a grid / tiled
  discs** → the server that answered is not the one shipped with your
  LaTIM-SNAP. This is what a wrong axis order looks like (the model is fed
  transposed voxels, so each returned slice is a mixture of several input
  slices); it is silent, no error is raised. A venv is created once and reused
  across app versions, so it can hold an older `latimsnap-i2i`. When
  LaTIM-SNAP starts the local server it now puts the bundled
  `share/latimsnap-i2i` first on `PYTHONPATH`, so the shipped code always wins;
  if you started the server yourself, reinstall it:
  `pip install --force-reinstall --no-deps <appdir>/share/latimsnap-i2i`.

### 6.3 FAQ
- **Is GPU inference done?** Yes — by the server process, when it has
  `onnxruntime-gpu` (CUDA provider is preferred automatically). Export and
  verify are separate CPU utilities.
- **Why is the result an HU overlay?** The spec denormalizes the model output
  back to physical units, and the client wraps it in the source geometry.
- **Can I serve remotely?** Yes — see §5. Use an SSH tunnel; there is no
  server-side authentication.
- **Do I need to rebuild LaTIM-SNAP to try another model/normalization?** No —
  it's all in the model card (`spec.json`).