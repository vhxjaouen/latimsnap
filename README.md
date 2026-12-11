LaTIM-SNAP README
-----------------

**LaTIM-SNAP is a fork of ITK-SNAP.** This distribution is a community fork
of the original ITK-SNAP software (https://itksnap.org), released under the
same GNU General Public License. We are grateful to Paul A. Yushkevich and the
PICSL team at the University of Pennsylvania for creating the original
software. This fork extends ITK-SNAP with additional experimental features
(e.g. the AI assistant panel, greedy deformable registration, and CBCT → CT
deep-learning denoising). Please see the Credits page in the About dialog for
full attribution.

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
`cbct2ct_univ_lska_film` (a model id works too). It uses the venv created by
*Set up Python packages …* on its own (`NEXTRT_VENV=/path/to/venv` overrides),
prints `device : GPU (CUDA)` or a warning if it fell back to CPU, keeps the
input geometry and writes `float32` HU. `.nii`/`.nii.gz` are handled natively;
other formats need `SimpleITK` in the venv. `--timepoint N` picks a volume from a
4-D input.

### 5. Remote access — run inference on another (GPU) machine

**Simplest: type the URL.** The I2I dialog's Server group has a **URL** field
and a **Test** button. With a forward open —

```bash
ssh -N -L 8912:127.0.0.1:8912 user@gpu-host     # on the laptop
```

— put `http://127.0.0.1:8912` in **URL**, press **Test** (the status line then
lists the models it found), then **Run**. No server entry, no editor, no
"connection type" to get wrong: whatever is in that field is what Run talks to.

Server entries still exist for the built-in SSH tunnel (below). Remote inference
needs no local install: a laptop with no GPU can point at a beefy box. Configure it once in the server editor (**Deep Learning →
New.../Edit...**, **Connection Type = Network connection to GPU server**), then
pick it in **Tools ▸ Image-to-Image… → Server** — the combo lists every
Image-to-Image entry with `[this computer]` / `[remote]` / `[remote, SSH]`, and
the local-only buttons (Start / Stop / Set up) disappear for a remote entry, so
**Run** goes straight to the GPU host. **Servers ...** in that group opens the
editor (add/edit/replace the target) without leaving the dialog.

Details: choose **Connection Type = Network connection to GPU server**. ⚠️ **The server has no
authentication** — never expose it publicly. Use an SSH tunnel unless you are on
a trusted network/VPN.

**SSH tunnel (recommended).** On the GPU machine install and start the server on
loopback:

```bash
./run-i2i-server.sh --port 8912      # binds 127.0.0.1 only
```

Then in the editor fill **Hostname** (e.g. `localhost`), **Port `8912`**, tick
**Connect using secure shell (SSH) tunnel**, and set **SSH Username** +
**SSH Private Key**. The app opens the tunnel and forwards requests; nothing is
exposed.

**Direct (trusted network / VPN only).** Bind a reachable interface and open the
firewall:

```bash
./run-i2i-server.sh --host 0.0.0.0 --port 8912
curl http://<gpu-host>:8912/status   # {"status":"ok","type":"image-to-image",...}
```

In the editor set **Server URL**/**Port** to the GPU host and leave the tunnel
off. Use **Reconnect** on the Deep Learning panel to (re)establish the
connection — the panel's *Local server* section is only for a server on this
computer.

### 6. Run a transfer

**Tools ▸ Image-to-Image…** → pick **Source image** and **Model** → **Run**. For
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

