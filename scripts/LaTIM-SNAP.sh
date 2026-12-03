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

if [ "${SNAP_GL_HARDWARE:-0}" != "1" ]; then
    export __GLX_VENDOR_LIBRARY_NAME=mesa
    export LIBGL_ALWAYS_SOFTWARE=1
    export GALLIUM_DRIVER=llvmpipe
fi

exec "$here/LaTIM-SNAP" "$@"
