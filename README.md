# LaTIM-SNAP

**LaTIM-SNAP is a fork of [ITK-SNAP](https://www.itksnap.org), developed by
Vincent Jaouen — researcher at [LaTIM](https://latim.univ-brest.fr) (Inserm
UMR 1101), IMT Atlantique, Brest, France.**

It keeps everything ITK-SNAP does — manual and semi-automatic segmentation,
registration, 3-D visualization — and adds deep-learning **image-to-image**
capability, in particular **CBCT → CT denoising**, with a model server that
runs the network on a GPU (local or remote), a command-line tool for batches,
and an AI assistant panel. The app itself needs no GPU: it can drive a server
on another machine over SSH.

Released under the **GNU General Public License**, like the original software.
We are grateful to Paul A. Yushkevich and the PICSL team at the University of
Pennsylvania for ITK-SNAP, of which this is a community fork. Full attribution
is on the Credits page of the About dialog.

| | |
|---|---|
| **Download (Linux x86-64)** | **<https://e.pcloud.link/publink/show?code=XZlWl07ZyVXnz7kDgqVS9d5c703FKJwJ9VLOAnENbiuJWpDM5xpL>** (304 MB, `LaTIM-SNAP-4.6-current.tar.gz`) |
| **Models** | <https://e.pcloud.link/publink/show?code=kZ45K07ZI9z4Fsqh7tRwl0HstK98A8OuBPajXdhCkmrfH4b7zaOz> |
| **Source + release mirror** | <https://e.pcloud.link/publink/show?code=kZqWl07Ze9w2lLdXiJzxSEh7Kgs6nfG4fnQQgYBmHrEnF2AGDL3Y> (git tree incl. `.git`, plus `release/` with the tarball and models) |
| **Version** | 4.6.0 (on top of ITK-SNAP 4.6.0) |
| **What this fork adds** | CBCT→CT denoising (3 shipped models), remote GPU inference, `nextrt-cbct` batch CLI, AI assistant panel, greedy deformable registration |
| **Requires** | Linux x86-64 for the app; an NVIDIA GPU (or CPU) only on the machine running the inference server |
| **In-app help** | *Help ▸ Deep-Learning Servers (I2I) Guide* |
| **Upstream** | <https://github.com/pyushkevich/itksnap> (ITK-SNAP 4.6.0) |

### Quick start

```bash
tar xzf LaTIM-SNAP-4.6-current.tar.gz
./snap-4.6.0/LaTIM-SNAP.sh                        # the app (no Python needed)
# CBCT -> CT, one shot, no GUI:
./snap-4.6.0/nextrt-cbct --model 3d -i cbct.nii.gz -o ct.nii.gz
```

Inference runs on a GPU **server** — on this machine (*Tools ▸ Image-to-Image… ▸
Set up …*, one click) or on a GPU host you can `ssh` to (§5, the common case).

### Contents

- [1. Get the app](#1-get-the-app) · [2. Install the inference server](#2-install-the-inference-server) · [3. Models](#3-models)
- [4. Command line `nextrt-cbct`](#4-command-line-no-gui-no-server)
- **[5. Server on a GPU host, app on your laptop — the common setup](#5-the-common-setup-server-on-a-gpu-host-app-on-your-laptop)**
- [6. Run a transfer](#6-run-a-transfer) · [7. Troubleshooting](#7-troubleshooting)
- **[8. Build from source (Docker) and package a release](#8-build-from-source-docker--and-packaging-a-release)**
- ITK-SNAP user documentation (welcome, citations, support) — below §8

## CBCT → CT denoising (Image-to-Image) — deploying on a new computer

LaTIM-SNAP performs **CBCT → CT** conversion/denoising — and any other
image-to-image ONNX model — through a small Python **inference server** it talks
to over HTTP. The app stays "dumb": it uploads the raw volume, the **server**
runs the model (ideally on a GPU), and the result comes back and is added as a
**new overlay layer** in the source geometry. All preprocessing, inference and
postprocessing live server-side, described by a small JSON **model card** — so
trying a new model or normalization needs **no rebuild**.

> **Quick start (single machine with an NVIDIA GPU):** run the app, open
> **Tools ▸ Image-to-Image…**, click **Set up ...** once, then **Start I2I
> server**, pick a model and press **Run**.

### 1. Get the app

Extract the self-contained Linux bundle (`LaTIM-SNAP-current.tar.gz`, e.g. from
`pcloud:TEMP/`) and launch it — no toolchain required, Qt/VTK/ITK are bundled:

```bash
tar xzf LaTIM-SNAP-current.tar.gz
./snap-4.6.0/LaTIM-SNAP.sh -g /path/to/scan.nii.gz   # use the .sh launcher
```

On a Wayland/NVIDIA host the launcher uses software GL by default; set
`SNAP_GL_HARDWARE=1` under an Xorg session for the native driver.

### 2. Install the inference server

> **Is the GPU on another machine?** That is the normal setup — skip this section
> and use §5 instead: the app stays on your laptop, the server runs on the GPU
> host, and one `ssh -L` line connects them.

**Recommended — from the app.** The Image-to-Image dialog owns its own server:

1. **Tools ▸ Image-to-Image…**
2. **Set up ...** — creates/reuses a Python venv
   (`~/.local/share/LaTIM-SNAP/LaTIM-SNAP/dls_venv` on Linux) and installs the
   server package **bundled in the app** (`share/latimsnap-i2i`) plus
   **`onnxruntime-gpu`** and the CUDA 13 runtime wheels. These `nvidia-*` wheels
   are required for GPU: `onnxruntime-gpu` alone does **not** ship the CUDA
   libraries, and without them inference falls back to CPU — a full volume then
   takes minutes. The server log states which providers are active and warns
   loudly when CUDA is not in use.
3. **Start I2I server** — the status line shows `running on 127.0.0.1:<port>`.

The Deep Learning panel (**Local server → Set up Python packages ...**) does the
same and also handles the nnInteractive segmentation server (Task =
*Segmentation (nnInteractive)*).

**Headless / manual.** To run the server yourself on a GPU box:

```bash
python3 -m venv .venv && .venv/bin/pip install -U pip
.venv/bin/pip install "Python/latimsnap_i2i" onnxruntime-gpu \
  nvidia-curand nvidia-cublas nvidia-cudnn-cu13 nvidia-cufft nvidia-cusolver \
  nvidia-cusparse nvidia-cuda-runtime nvidia-nvjitlink nvidia-cusparselt-cu13
./run-i2i-server.sh --port 8912      # wraps bin/i2i-server; sets CUDA LD_LIBRARY_PATH
```

`run-i2i-server.sh` / `bin/i2i-server` export `LD_LIBRARY_PATH` pointing at the
venv's `nvidia/*/lib` so onnxruntime finds CUDA with no system toolkit.

### 3. Models

The server lists models from its `--models-dir` (default: the installed
`latimsnap_i2i/models/`). A model is a pair: `<id>.json` (the card) +
`<id>.onnx` (the weights). Add your own by dropping a pair in that folder, or
start the server with `--models-dir /path/to/specs`. A card can be hidden with
`"enabled": false`.

The shipped set is **three models** (plus an `identity` contract smoke test):

| id | size | `spatial` | 2025 val MAE |
|---|---|---|---|
| `cbct2ct_rrdb` | 11.5 MB | `mode: slice`, 2-D | VJ016 baseline |
| **`cbct2ct_2d59`** | 53.3 MB | `mode: slice`, `stack_slices: 9` | **43.55 HU** |
| **`cbct2ct_univ_lska_film`** | 58.7 MB | `mode: patches`, 3-D, FiLM | **44.28 HU** (2023: 90.01) |

`cbct2ct_2d59` is a 2.5D model: it sees 9 adjacent axial slices as channels. The
server builds that stack itself from the card's `stack_slices` — nothing to
configure.

`cbct2ct_univ_lska_film` is the universal model (NAFNet-LSKA + physical FiLM)
trained across SynthRAD2025 + SynthRAD2023: **44.28 HU** on the 2025 30-volume
split and **90.01 HU** on 2023 (BRAIN 54.6 / PELVIS 59.0). It conditions on the
scan: the server derives `cond` (19 dims = `log(dx,dy,dz)` + 16 whole-volume
CBCT body quantiles) **once per volume** from the input itself — no calibration
curves, no scanner IDs. It is the slowest model (~2× the 2-D ones) because it
runs `8×256×256` slabs.

**Download the weights** (cards + `.onnx`, no account needed):

<https://e.pcloud.link/publink/show?code=kZ45K07ZI9z4Fsqh7tRwl0HstK98A8OuBPajXdhCkmrfH4b7zaOz>

The shipped bundle already contains all of them. The `.onnx` weights are **not
tracked by git** (only the JSON cards are), so an offsite copy also lives at
`pcloud:models/NextRT/cbct_to_ct/` (~340 MB: 3 cards, 3 `.onnx`, `torch/` with
the two `.pt` sources of the 2.5-D/3-D exports, and the single VJ016 `.h5` whose
score matches the shipped card):

```bash
rclone copy pcloud:models/NextRT/cbct_to_ct Python/latimsnap_i2i/latimsnap_i2i/models   # all
rclone copyto pcloud:models/NextRT/cbct_to_ct/cbct2ct_univ_lska_film.onnx \
  Python/latimsnap_i2i/latimsnap_i2i/models/cbct2ct_univ_lska_film.onnx                 # one
curl -s http://127.0.0.1:8912/transfer_models     # what the server actually serves
```

### 4. Command line (no GUI, no server)

The bundle ships `nextrt-cbct`, which runs the same models with the same runner:

```bash
./snap-4.6.0/nextrt-cbct --list
./snap-4.6.0/nextrt-cbct --model 3d   -i cbct.nii.gz -o ct.nii.gz     # universal 3-D
./snap-4.6.0/nextrt-cbct --model 2.5d -i cbct.nii.gz -o ct.nii.gz     # 9-slice
./snap-4.6.0/nextrt-cbct --model 2d   -i cbct.nii.gz -o ct.nii.gz     # VJ016
```

`--model 2d|2.5d|3d` maps to `cbct2ct_rrdb`, `cbct2ct_2d59`,
`cbct2ct_univ_lska_film` (a model id works too). **On a standalone GPU host**
(§5) there is no app, so run the copy that came with the server package:

```bash
~/latimsnap-i2i/nextrt-cbct --model 3d -i cbct.nii.gz -o ct.nii.gz
```

It looks for the venv in `~/i2i_venv` (the name §5.1 uses); otherwise point it
there explicitly: `NEXTRT_VENV=~/my_venv ~/latimsnap-i2i/nextrt-cbct …`. It uses the venv created by
*Set up Python packages …* on its own (`NEXTRT_VENV=/path/to/venv` overrides),
prints `device : GPU (CUDA)` or a warning if it fell back to CPU, keeps the
input geometry and writes `float32` HU rounded to 1 HU (pass `--no-round` for
unrounded float32; rounded files compress to ~8 MB instead of ~109 MB).
`.nii`/`.nii.gz` are handled natively; other formats need `SimpleITK` in the
venv. `--timepoint N` picks a volume from a 4-D input.

### 5. The common setup: server on a GPU host, app on your laptop

A laptop has no inference capacity — and doesn't need any. The server runs on a
GPU host you can `ssh` to; the app stays a client. Everything below is the
supported deployment: **the server is HTTP, unauthenticated and single-user**, so
it stays on `127.0.0.1` on the GPU host and you reach it through SSH.

```
laptop                                   GPU host
┌───────────────────────┐   ssh -L 8912  ┌─────────────────────────┐
│ LaTIM-SNAP            │ ─────────────► │ latimsnap-i2i (CUDA)    │
│ URL http://127.0.0.1:8912 │   tunnel    │ 3 models, 127.0.0.1:8912│
└───────────────────────┘                └─────────────────────────┘
```

#### 5.1 Install the standalone server on the GPU host (once)

No checkout, no app, no GUI is needed there. The tarball's
`share/latimsnap-i2i` folder already contains the server package **and the three
models**:

```bash
# from the laptop, with the tarball extracted
scp -r LaTIM-SNAP-current/snap-4.6.0/share/latimsnap-i2i   gpu-host:~/latimsnap-i2i
```

On the GPU host:

```bash
python3 -m venv ~/i2i_venv
~/i2i_venv/bin/pip install -U pip

# GPU host (recommended): onnxruntime-gpu does NOT ship the CUDA libraries,
# so the nvidia wheels are needed too, else it silently runs on CPU.
~/i2i_venv/bin/pip install fastapi uvicorn pydantic python-multipart numpy onnxruntime-gpu \
    nvidia-curand nvidia-cublas nvidia-cudnn-cu13 nvidia-cufft nvidia-cusolver \
    nvidia-cusparse nvidia-cuda-runtime nvidia-nvjitlink nvidia-cusparselt-cu13

# CPU-only host instead:
# ~/i2i_venv/bin/pip install fastapi uvicorn pydantic python-multipart numpy onnxruntime
```

If `python3 -m venv` fails with "ensurepip is not available":
`sudo apt install python3-venv`. Port 8912 already taken? Pick another and use
it consistently in the `ssh -L` line and in the app's URL field.

Sizes: ~1.5–2 GB of wheels for the GPU variant, ~150 MB CPU-only. If you prefer
a real install instead of the folder-on-`PYTHONPATH` used below:
`~/i2i_venv/bin/pip install ~/latimsnap-i2i` (same files, importable anywhere).

#### 5.2 Start it and keep it running

onnxruntime has to see the CUDA libraries that pip puts inside the venv, so use
a tiny wrapper (it also keeps the Python version out of the unit file):

```bash
cat > ~/i2i-run.sh <<'EOF'
#!/usr/bin/env bash
V="$HOME/i2i_venv"
export PYTHONPATH="$HOME/latimsnap-i2i${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$(ls -d "$V"/lib/python*/site-packages/nvidia/*/lib | tr '\n' ':')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$V/bin/python" -m latimsnap_i2i "$@"
EOF
chmod +x ~/i2i-run.sh
~/i2i-run.sh --host 127.0.0.1 --port 8912      # try it in the foreground first
```

As a service that survives logout and reboots:

```ini
# ~/.config/systemd/user/latimsnap-i2i.service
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
loginctl enable-linger "$USER"          # keep it running without a login session
```

Verify (three commands, all on the GPU host):

```bash
curl -s 127.0.0.1:8912/status                                  # 4 ids: 3 models + identity
journalctl --user -u latimsnap-i2i | grep -i "providers active"
#   onnx providers active: ['CUDAExecutionProvider', 'CPUExecutionProvider'] (GPU free memory: 24.3 GB)
nvidia-smi --query-compute-apps=pid,used_memory --format=csv    # the service holds VRAM
```

If the providers line says `['CPUExecutionProvider']` it *still works*, just
~100× slower — install `onnxruntime-gpu` + the `nvidia-*` wheels, and start it
through `~/i2i-run.sh` so `LD_LIBRARY_PATH` is set.

#### 5.3 On the laptop: one terminal, one dialog

```bash
ssh -N -L 8912:127.0.0.1:8912 user@gpu-host      # keep it open ("ssh -fN …" to background it)
curl -s http://127.0.0.1:8912/status            # sanity check, from the laptop
```

In LaTIM-SNAP, **Tools ▸ Image-to-Image…**:

1. **URL** → `http://127.0.0.1:8912`
2. **Test** → the status line becomes
   `Server: http://127.0.0.1:8912 - 4 models (cbct2ct_rrdb, cbct2ct_2d59, cbct2ct_univ_lska_film, identity)`
   (or it names the network error — that is the whole point of the button)
3. pick a model → **Run**

The URL field is what `Run` talks to: it overrides any server entry, needs no
"connection type", and is remembered for next time. The local Start / Stop /
Set up buttons hide while it is set. Different port, a `socat`/`autossh`
forward, a Tailscale address — anything you can `curl` works.

#### 5.4 Batch on the GPU host, without the app (`nextrt-cbct`)

The same folder ships a CLI, so a GPU host can denoise a folder of scans with no
GUI and no HTTP:

```bash
~/latimsnap-i2i/nextrt-cbct --list
~/latimsnap-i2i/nextrt-cbct --model 3d   -i cbct.nii.gz -o ct.nii.gz
~/latimsnap-i2i/nextrt-cbct --model 2.5d -i cbct.nii.gz -o ct2.nii.gz
~/latimsnap-i2i/nextrt-cbct --model 2d   -i cbct.nii.gz -o ct1.nii.gz
```

It uses the same models and the same `ModelRunner` as the server (the output
matches a GUI transfer to ~0.01–0.04 HU, i.e. float-ordering noise), prints
`device : GPU (CUDA)` or says it fell back to CPU, keeps the
input geometry and writes `float32` HU rounded to 1 HU (`--no-round` for
unrounded float32). The venv is found at `~/i2i_venv`
(override with `NEXTRT_VENV=…`). Loop it for a cohort:

```bash
for f in scans/*.nii.gz; do
  ~/latimsnap-i2i/nextrt-cbct -q --model 3d -i "$f" -o "ct/$(basename "$f")"
done
```

#### 5.5 Letting the app open the tunnel itself (optional)

Same thing, without the `ssh -L` terminal: *Preferences ▸ Deep Learning ▸ New…*
→ Task Type **Image-to-Image**, Connection Type **Network connection to GPU
server**, Hostname `127.0.0.1`, Port `8912`, ✔ **Connect using secure shell (SSH)
tunnel**, your username + private key. It then appears in the dialog's **Server**
combo (`[remote, SSH]`) and the URL field shows the tunnel address once it is up.
`Servers ...` edits it; **Reconnect** in the Deep Learning panel re-opens the
tunnel if it dropped.

#### 5.6 If it does not work

| symptom | cause / fix |
|---|---|
| `Server: cannot reach http://…` | tunnel not open, or wrong port — check `curl` **on the laptop** through the tunnel |
| Test works, list shows 0 models | the server was started without its `models/` folder (cwd/`--models-dir`) |
| journal says `CUDA is NOT in use` | `onnxruntime-gpu` + `nvidia-*` missing, or started without `~/i2i-run.sh` |
| `Server: …` fine, `Run` says `Transfer failed: …` | that text is the server's real exception; `journalctl --user -u latimsnap-i2i -n 50` has the traceback |
| `out of memory … retrying with [4, 256, 256]` | normal fallback on a busy/small GPU (≈7 HU difference); if it then fails, use `cbct2ct_2d59` |
| first transfer takes a while | it uploads the volume (69 MB for a 384×384×117 CBCT) over the link; inference is remote |
| after updating the server | re-`scp` the folder, `systemctl --user restart latimsnap-i2i` |

⚠️ Do not bind this server to a public interface (`--host 0.0.0.0`): there is no
authentication and no TLS. On a trusted VPN/tailnet you *may* bind to that
interface — but SSH forwarding is the supported route.

### 6. Run a transfer

**Tools ▸ Image-to-Image…** → pick **Source image** and **Model** → **Run**.
**Run talks to the URL shown in the dialog's Server group** (§5.3) — press
**Test** there first if the server is not local; it lists the models it found or
names the error. For
the 2D slice models you can also choose the **Applying axis**
(axial/sagittal/frontal) and a **Fusion** strategy (average/median/Fourier
burst) when more than one plane is selected. Progress is polled from the server;
on completion the result is added as a new overlay **named after the model**, in
the source geometry, denormalized back to physical units (e.g. HU). Save it from
the layer context menu.

### 7. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| Empty model list | server not running, or `--models-dir` has no valid `.json`+`.onnx`; check `curl /transfer_models` |
| "Starting the local … server" then nothing | press **Run** again once the status shows *running* |
| Window hangs / takes minutes | CPU inference — the server log then says `onnx providers active: ['CPUExecutionProvider'] … CUDA is NOT in use`. Install `onnxruntime-gpu` + the `nvidia-*` wheels where the server runs |
| Result looks tiled / the FOV is repeated in a grid | a LaTIM-SNAP **before 2026-12-11** (ITK/axis wire-format bug) or a stale server process: use the current bundle and restart the server (Stop → Run) |
| Result looks identical to the input | you ran the `identity` smoke-test card |
| 3-D model fails / is slow on a smaller GPU | it now retries with thinner slabs (8→4→2 slices) when VRAM is short — output differs by a few HU from the 8-slice result and is slower; the 2.5-D model needs far less memory at nearly the same quality |
| Connection refused | wrong host/port, server not started, or firewall |
| Wrong intensities | the card's `preprocessing`/`postprocessing` ranges don't match training |
| SSH connect fails | check key path/username; the client needs outbound SSH |

Full details: **`docs/I2I_USERGUIDE.md`** (also **Help ▸ Deep-Learning Servers
(I2I) Guide** in the app) and `WHERE-ARE-MY-THINGS.md`.

### 8. Build from source (Docker) — and package a release

The tarball in §1 is for users. This section is for changing the code.

#### 8.1 You cannot build it natively

ITK-SNAP 4.6.0 requires **Qt ≥ 6.9.3**; Ubuntu 24.04 ships 6.4.2. So the
toolchain is a container image: Ubuntu 24.04 + **Qt 6.9.3** (aqtinstall) +
**VTK 9.5.2 built against that same Qt** (building VTK against the distro Qt
gives the classic "undefined symbol" at link/run time) + **ITK 5.4.0**
(`SYSTEM_VTK`). Recipe: `Utilities/Docker/latimsnap-base/Dockerfile`. Image:
`ghcr.io/vhxjaouen/latimsnap-base:latest` (local tag `latimsnap-base:6.9.3`).

Two images:

| image | contents | use |
|---|---|---|
| `latimsnap-base:6.9.3` | toolchain only | building, packaging |
| repo-root `Dockerfile` | base + `numpy/monai/torchvision/scikit-image+nibabel` | devcontainer / VS Code |

#### 8.2 Everyday loop (incremental, ~1 min for one file)

```bash
git clone https://github.com/vhxjaouen/latimsnap && cd latimsnap
git submodule update --init --recursive          # c3d, greedy, digestible
docker run --rm -v "$PWD":/workspaces/latimsnap -w /workspaces/latimsnap \
    latimsnap-base:6.9.3 bash -lc \
    'cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel'
```

From scratch this is ~8 minutes (`[832/832]`…); afterwards ninja recompiles only
what changed. The binary ends up in `build/LaTIM-SNAP` — **but it only runs
inside the image** (`RUNPATH` = `/opt/Qt/current/lib:/usr/local/lib`). To run it
on your desktop, package the bundle (§8.4), whose binary is relinked with
`RUNPATH=$ORIGIN/lib`. Quick check inside the container:

```bash
docker run --rm -e QT_QPA_PLATFORM=offscreen -e LIBGL_ALWAYS_SOFTWARE=1 \
    -v "$PWD":/workspaces/latimsnap -w /workspaces/latimsnap \
    latimsnap-base:6.9.3 bash -lc './build/LaTIM-SNAP -h | head'
# "ITK-SnAP Command Line Usage: ..." (there is no --version option)
```

#### 8.3 Rebuilding the toolchain (only when Qt/VTK/ITK change)

```bash
cd Utilities/Docker/latimsnap-base
docker build -t latimsnap-base:6.9.3 .
docker tag  latimsnap-base:6.9.3 ghcr.io/vhxjaouen/latimsnap-base:latest
docker push ghcr.io/vhxjaouen/latimsnap-base:latest     # CI (.github/workflows/deploy.yml) pulls this
```

Two non-obvious things that recipe already does, and that will bite you if you
write your own: `git config --system --add safe.directory '*'` (the bind-mounted
tree otherwise fails git's "dubious ownership" check, which breaks the CMake
version probe and the build), and installing the Qt **runtime** libs
(`libglib2.0-0`, …) that `lrelease` and the app need but the `-dev` packages
don't pull.

#### 8.4 Package a bundle

```bash
docker run --rm -v "$PWD":/workspaces/latimsnap -w /workspaces/latimsnap \
    -e SKIP_BUILD=1 latimsnap-base:6.9.3 bash scripts/bundle_linux.sh
# → LaTIM-SNAP-current.tar.gz  (~300 MB)
rclone copyto LaTIM-SNAP-current.tar.gz pcloud:TEMP/LaTIM-SNAP-current.tar.gz
```

`SKIP_BUILD=0` (default) configures+builds first; `BUILD_DIR=build2` keeps a
second tree. What the script does, in order: `cmake --install` into
`build/bundle` → `linuxdeployqt -no-strip -bundle-non-qt-libs` (strips/bundles
Qt+VTK+ITK, rewrites RPATH to `$ORIGIN`) → copies `Python/latimsnap_i2i` and
`Submodules/cbctdenoise` into `share/` (the models ride inside
`share/latimsnap-i2i/latimsnap_i2i/models`) → symlinks `nextrt-cbct` next to the
binary → `tar czf`.

#### 8.5 What to run when you change X

| you changed | run |
|---|---|
| a `.cxx` / `.ui` / `.h` | §8.2, then §8.4 if you want a tarball |
| only `Python/latimsnap_i2i/**` | **nothing to compile**: restart the server (`systemctl --user restart latimsnap-i2i`, or your own `python -m latimsnap_i2i`); just re-run §8.4 to ship it |
| models | put `<id>.json` + `<id>.onnx` in `Python/latimsnap_i2i/latimsnap_i2i/models/`, restart, re-tag the bundle, and copy to `pcloud:models/NextRT/cbct_to_ct/` |
| `Utilities/Docker/latimsnap-base/Dockerfile` | §8.3 first, then §8.4 |

#### 8.6 Tests

```bash
# Logic tests (pass headless) - inside the container, from a build dir
ctest -I 1,38 --output-on-failure
# Python server tests (fine on CPU)
PYTHONPATH=Python/latimsnap_i2i .venv/bin/python -m pytest Python/latimsnap_i2i/tests -q
```

Known state: **GUI tests do not run headless** in this environment (they stall
under `xvfb-run`; a single GUI test also exceeded a 4-minute cap) — Logic tests
are the gate. `test_imgcodec::test_roundtrip_multicomponent` fails on a pristine
tree too (pre-existing, unrelated).

#### 8.7 Build gotchas that cost real time

- **Every new Qt widget file must be registered in three lists** in
  `CMakeLists.txt`: the `.cxx` list (~line 685), the `.h` list (~795) and the
  `.ui` list (~924). Miss one and it breaks silently (undefined symbol at link,
  or an empty dialog at runtime).
- `#include "ui_*.h"` files are generated by `uic` — never hand-edit them;
  rebuild via CMake.
- Network code (AI assistant, I2I client) needs **`Qt6::Network`** in
  `CMake/standalone.cmake` (~114/131).
- The `c3d`/`greedy`/`digestible` submodules must be checked out
  (`git submodule update --init --recursive`).
- Long build stuck on `git describe`? That is the dubious-ownership issue from
  §8.3.
- `using namespace dls_utility;` inside a TU that also includes ITK/VTK helpers
  can make `gzipDeflate`/`EncodeImage` ambiguous — that exact merge break lives
  in `GUI/Model/DeepLearningSegmentationModel.cxx`; use qualified calls.

#### 8.8 Where things live

`WHERE-ARE-MY-THINGS.md` (paths, pcloud backups, restore commands) and
`AGENTS.md` (invariants an agent must not break: the ITK wire format, the
`(C, Z, Y, X)` model layout, the three CMake lists).

### Welcome!

Thank you for your interest in LaTIM-SNAP! By using this program you are joining
an ever growing community of users from research labs around the world.
LaTIM-SNAP is an open-source software application made possible by the
committment of dedicated developers, who often make contributions on a
volunteer basis. Original development of LaTIM-SNAP was supported by the U.S.
National Library of Medicine through PO 467-MZ-202446-1. Subsequent
development of LaTIM-SNAP version 2.0 has been supported by the U.S. National
Institute of Biomedical Imaging and BioEngineering and the NIH Blueprint for
Neuroscience through grant 1 R03 EB008200-01. Development of LaTIM-SNAP versions
3.0 - 3.6 has been supported by the NIH grant 1R01 EB014346. 

LaTIM-SNAP is the result of over 20 years of work by many researchers, software
engineers and students. Please visit the [Credits page](http:/itksnap.org/credits.php) 
to learn about the team that made LaTIM-SNAP possible!

### Please remember to cite LaTIM-SNAP

Citations in published work is the best way for us to gauge LaTIM-SNAP impact.
As of the Summer of 2024, LaTIM-SNAP has been cited by [over 8000 papers](https://goo.gl/YoM9EK). 
If you use LaTIM-SNAP for a publication, please cite the paper below.

* Paul A. Yushkevich, Joseph Piven, Heather Cody Hazlett, Rachel Gimpel Smith,
  Sean Ho, James C. Gee, and Guido Gerig. User-guided 3D active contour
  segmentation of anatomical structures: Significantly improved efficiency and
  reliability. Neuroimage. 2006 Jul 1; 31(3):1116-28. 

### Getting Started 

LaTIM-SNAP was designed for ease of use. There are several resources to get
started with it. 

*   If you downloaded LaTIM-SNAP as a binary executable from
    [itksnap.org](http://www.itksnap.org/download/snap), you can get started
    by reading the [online tutorials](http://www.itksnap.org/pmwiki/pmwiki.php?n=Documentation.HomePage).
*   If you downloaded LaTIM-SNAP source code, please follow these [online
    instructions](http://www.itksnap.org/pmwiki/pmwiki.php?n=Documentation.BuildingLaTIM-SNAP)
    to compile and build LaTIM-SNAP.
*   You will need a 3D image to use this software. Images with which LaTIM-SNAP
    is known to work are found on the [LaTIM-SNAP download page](http://www.itksnap.org/download/snap)
*   There are also materials (images, exercises, video) from training courses
    available on the [documentation page](http://www.itksnap.org/pmwiki/pmwiki.php?n=Documentation.SNAP3). 

### Asking Questions

If you have a question about LaTIM-SNAP, here are the places where you may find an answer. Keep in mind that since LaTIM-SNAP in not a commercial product, it may take some time for an answer to arrive.

*   If you have an question about how to use SNAP or why it's not doing what
    it should, post in on the [LaTIM-SNAP Users' List](http://www.itksnap.org/pmwiki/pmwiki.php?n=MailingLists).
*   If you have a technical question or a questing related to ITK, join the 
    [ITK Users' Mailing List](http://www.itk.org/HTML/MailingLists.htm) and
    post your question there.

### Get Involved!

Your participation as a user, developer or sponsor is essential to ensuring a
bright future for LaTIM-SNAP. There are many ways in which you can contribute to
the stability and quality of this program:

*   By participating in the [LaTIM-SNAP User and Developer Mailing Lists](http://www.itksnap.org/pmwiki/pmwiki.php?n=MailingLists).
*   By reporting bugs and suggesting enhancements using the [Bug Tracker](http://www.itksnap.org/pmwiki/pmwiki.php?n=Main.BugTracker).
*   By joining the LaTIM-SNAP Development Team on [SourceForge.net](http://sourceforge.net/projects/itk-snap) and contributing source code.

### For Developers

*   [Contributing Guidelines](CONTRIBUTING.md) — how to report bugs and submit pull requests.
*   [Developer Guide](Documentation/Developer/DeveloperGuide.md) — building from source, running
    the tests, and a tour of the architecture.
*   [Governance](GOVERNANCE.md) — how the project is run and who maintains it.
*   [Code of Conduct](CODE_OF_CONDUCT.md) — expectations for participation in the community.

