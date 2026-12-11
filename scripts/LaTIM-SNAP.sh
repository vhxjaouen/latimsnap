#!/bin/sh
# Launcher installed into the LaTIM-SNAP bundle (see scripts/bundle_linux.sh).
#
# Why it exists
# -------------
# Qt 6.9 (used by the ITK-SNAP 4.6.0 re-base) renders the widget backing store
# through an RHI (OpenGL) context. On some systems - notably XWayland with the
# proprietary NVIDIA driver - Qt cannot create that context through the NVIDIA
# GLX vendor, which appears to the user as a BLACK window, with:
#     QRhiGles2: Failed to create temporary context
#     Failed to create QRhi for QBackingStoreRhiSupport
#
# Forcing the Mesa/llvmpipe software GL path avoids this and works everywhere.
# The 2D slice views are unaffected; only the 3D view is slower.
#
# Override with:  SNAP_GL_HARDWARE=1 ./LaTIM-SNAP.sh
# (use that on a real Xorg session, or a machine where the 3D view works).
set -e
here=$(dirname "$(readlink -f "$0")")

# Run the server code that ships WITH this bundle, not whatever latimsnap_i2i
# copy the Python venv happens to contain. A venv is created once by
# "Set up Python packages ..." and reused across app versions, so it can hold
# an older server; an older server mis-converts the ITK <-> model axis order,
# which is silent but renders the result as a grid of repeated FOV discs.
# Only `latimsnap_i2i` is shadowed - dependencies still come from the venv.
if [ -d "$here/share/latimsnap-i2i" ]; then
    export PYTHONPATH="$here/share/latimsnap-i2i${PYTHONPATH:+:$PYTHONPATH}"
fi

if [ "${SNAP_GL_HARDWARE:-0}" != "1" ]; then
    export __GLX_VENDOR_LIBRARY_NAME=mesa
    export LIBGL_ALWAYS_SOFTWARE=1
    export GALLIUM_DRIVER=llvmpipe
fi

exec "$here/LaTIM-SNAP" "$@"
