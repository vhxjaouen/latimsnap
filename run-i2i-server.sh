#!/usr/bin/env bash
#
# Start the LaTIM-SNAP Image-to-Image (CBCT -> CT denoiser) server.
#
#   ./run-i2i-server.sh                 # serves on 127.0.0.1:8912
#   ./run-i2i-server.sh --port 9000
#   ./run-i2i-server.sh --models-dir Python/latimsnap_i2i/latimsnap_i2i/models
#
# Then in LaTIM-SNAP: Tools > Image-to-Image ...  (server = localhost:8912).
# The app can also start this server for you (Deep Learning panel > Local server).
#
# This wraps bin/i2i-server, which sets LD_LIBRARY_PATH to the venv's bundled
# NVIDIA CUDA libraries so onnxruntime can use the GPU.
#
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -x "$here/.venv/bin/python" ]; then
  echo "!! No Python venv at $here/.venv" >&2
  echo "   Create one as described in docs/I2I_USERGUIDE.md, or use the app's" >&2
  echo "   'Set up Python packages ...' button (Deep Learning panel)." >&2
  exit 1
fi

exec "$here/bin/i2i-server" "$@"
