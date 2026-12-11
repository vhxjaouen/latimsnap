#!/usr/bin/env bash
#
# Package a self-contained LaTIM-SNAP Linux bundle into
#   LaTIM-SNAP-current.tar.gz
# (binary + Qt/ITK/VTK libraries + plugins + the vendored Python DL-server
# packages), runnable on a Linux x86-64 host WITHOUT the build image.
#
# This mirrors the "Package self-contained bundle" step of
# .github/workflows/deploy.yml and must be run INSIDE the base image
# (latimsnap-base), because it needs the Qt/VTK/ITK toolchain and linuxdeployqt.
#
# Typical use from the host:
#   docker run --rm -v "$PWD":/workspaces/latimsnap -w /workspaces/latimsnap \
#     latimsnap-base:6.9.3 bash scripts/bundle_linux.sh
#
# Env:
#   BUILD_DIR   build dir (default: build) - configured & built here
#   SKIP_BUILD  1 to reuse an existing $BUILD_DIR (default: 0)
#
set -euo pipefail

cd "$(dirname "$0")/.."
REPO="$PWD"
BUILD_DIR="${BUILD_DIR:-build}"
SKIP_BUILD="${SKIP_BUILD:-0}"

# --- Derive the SNAP version from CMakeLists.txt (avoid hardcoding) ---------
SNAP_MAJOR=$(sed -n 's/^SET(SNAP_VERSION_MAJOR[[:space:]]\+\([0-9]\+\)).*/\1/p' CMakeLists.txt)
SNAP_MINOR=$(sed -n 's/^SET(SNAP_VERSION_MINOR[[:space:]]\+\([0-9]\+\)).*/\1/p' CMakeLists.txt)
SNAP_PATCH=$(sed -n 's/^SET(SNAP_VERSION_PATCH[[:space:]]\+\([0-9]\+\)).*/\1/p' CMakeLists.txt)
SNAP_FULL="${SNAP_MAJOR}.${SNAP_MINOR}.${SNAP_PATCH}"
echo ">> packaging LaTIM-SNAP ${SNAP_FULL} (build dir: ${BUILD_DIR})"

# --- 1. Configure + build ---------------------------------------------------
if [ "${SKIP_BUILD}" != "1" ]; then
  cmake -S . -B "${BUILD_DIR}" -G Ninja -DCMAKE_BUILD_TYPE=Release
  cmake --build "${BUILD_DIR}" --parallel
fi

BUNDLE_ROOT="${REPO}/${BUILD_DIR}/bundle"
SNAP_SHARE="${BUNDLE_ROOT}/usr/local/lib/snap-${SNAP_FULL}"
SNAP_EXE="${SNAP_SHARE}/LaTIM-SNAP"

# --- 2. Install into the bundle tree ---------------------------------------
rm -rf "${BUNDLE_ROOT}"
DESTDIR="${BUNDLE_ROOT}" cmake --install "${BUILD_DIR}"
[ -x "${SNAP_EXE}" ] || { echo "!! expected binary at ${SNAP_EXE}"; exit 1; }

# --- 3. Ship the vendored Python DL-server packages ------------------------
mkdir -p "${SNAP_SHARE}/share/latimsnap-i2i"
cp -r Python/latimsnap_i2i/. "${SNAP_SHARE}/share/latimsnap-i2i/"
cp -r Submodules/cbctdenoise  "${SNAP_SHARE}/share/cbctdenoise"

# Command-line inference next to the binary: ./snap-X.Y.Z/nextrt-cbct --model 3d -i in -o out
# (a symlink; the real script lives in share/latimsnap-i2i/ and finds the venv itself).
chmod +x "${SNAP_SHARE}/share/latimsnap-i2i/nextrt-cbct"
ln -sf share/latimsnap-i2i/nextrt-cbct "${SNAP_SHARE}/nextrt-cbct"

# Ship the user guide so Help > "Deep-Learning Servers (I2I) Guide" works offline
# (the app looks for it under share/latimsnap-i2i/docs/).
mkdir -p "${SNAP_SHARE}/share/latimsnap-i2i/docs"
cp -f docs/*.md "${SNAP_SHARE}/share/latimsnap-i2i/docs/" 2>/dev/null || true

# The I2I server loads model cards from share/latimsnap-i2i/.../models, so the
# exported .onnx under the research package's specs/ would be a second copy of
# ~270 MB; drop it. Also strip python caches. (Keeps the bundle ~430 MB instead
# of ~675 MB.)
rm -f "${SNAP_SHARE}/share/cbctdenoise/specs/"*.onnx
rm -rf "${SNAP_SHARE}/share/cbctdenoise/.pytest_cache" \
       "${SNAP_SHARE}/share/latimsnap-i2i/.pytest_cache" \
       "${SNAP_SHARE}/share/latimsnap-i2i/build" \
       "${SNAP_SHARE}/share/cbctdenoise/build" \
       "${SNAP_SHARE}/share/latimsnap-i2i/"*.egg-info \
       "${SNAP_SHARE}/share/cbctdenoise/"*.egg-info
find "${SNAP_SHARE}" -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true

# --- 4. linuxdeployqt (bundle Qt + non-Qt libs, patch RPATH to $ORIGIN) ----
QMAKE="${QMAKE:-$(command -v qmake6 || true)}"
if [ -z "${QMAKE}" ] && [ -x /opt/Qt/current/bin/qmake6 ]; then
  QMAKE=/opt/Qt/current/bin/qmake6
fi
[ -n "${QMAKE}" ] || { echo "!! qmake6 not found; set QMAKE="; exit 1; }
echo ">> using qmake: ${QMAKE}"

if [ ! -d "${REPO}/squashfs-root" ]; then
  if [ ! -f "${REPO}/linuxdeployqt" ]; then
    wget -c -nv \
      https://github.com/probonopd/linuxdeployqt/releases/download/continuous/linuxdeployqt-continuous-x86_64.AppImage \
      -O "${REPO}/linuxdeployqt"
    chmod a+x "${REPO}/linuxdeployqt"
  fi
  ( cd "${REPO}" && ./linuxdeployqt --appimage-extract >/dev/null )
fi

"${REPO}/squashfs-root/AppRun" "${SNAP_EXE}" \
  "-qmake=${QMAKE}" \
  -bundle-non-qt-libs \
  -unsupported-allow-new-glibc

# --- 4b. Host-stack libraries that must NOT be bundled ---------------------
# linuxdeployqt copies these from the build container. The app then loads the
# bundled copy but the *host's* glvnd/X stack, and the versions mismatch:
#   * libxkbcommon* - bundled 1.6 (Ubuntu 24.04) vs newer host -> SEGV in
#     libxkbcommon when QXcbConnection initialises the keyboard.
#   * libxcb-glx    - mismatched with the host's libGLX -> GL context creation
#     fails ("QRhiGles2: Failed to create temporary context") -> black window.
# Rely on the host's copies (present on any desktop).
for l in libxkbcommon.so.0 libxkbcommon-x11.so.0 libxcb-glx.so.0; do
  rm -f "${SNAP_SHARE}/lib/${l}"
done

# --- 4c. Launcher (see scripts/LaTIM-SNAP.sh for why) ----------------------
install -m 0755 "${REPO}/scripts/LaTIM-SNAP.sh" "${SNAP_SHARE}/LaTIM-SNAP.sh"

# --- 4d. Wayland platform plugins ------------------------------------------
# linuxdeployqt only bundles libqxcb, so on a Wayland session Qt falls back to
# XWayland (xcb). The native Wayland path uses EGL and is the one that gives
# hardware GL on Wayland + NVIDIA. Ship the Wayland plugins (their libwayland
# deps come from the host).
QP=/opt/Qt/current/plugins
if [ -d "${QP}/platforms" ]; then
  cp -f "${QP}/platforms/libqwayland-egl.so" \
        "${QP}/platforms/libqwayland-generic.so" \
        "${SNAP_SHARE}/plugins/platforms/" 2>/dev/null || true
  for d in wayland-shell-integration wayland-decoration-client \
           wayland-graphics-integration-client; do
    [ -d "${QP}/${d}" ] && cp -r "${QP}/${d}" "${SNAP_SHARE}/plugins/" 2>/dev/null || true
  done
  # Qt's Wayland client libraries (the plugins link these; the host's would be
  # a different Qt version).
  cp -f /opt/Qt/current/lib/libQt6Wayland*.so.6 "${SNAP_SHARE}/lib/" 2>/dev/null || true
fi

# --- 5. Tar it --------------------------------------------------------------
OUT="${REPO}/LaTIM-SNAP-current.tar.gz"
rm -f "${OUT}"
tar -czf "${OUT}" -C "${BUNDLE_ROOT}/usr/local/lib" "snap-${SNAP_FULL}"
echo ">> wrote ${OUT} ($(du -h "${OUT}" | cut -f1))"
echo ">> extract and run:  tar xzf LaTIM-SNAP-current.tar.gz && ./snap-${SNAP_FULL}/LaTIM-SNAP"
