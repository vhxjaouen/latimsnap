# LaTIM-SNAP build base image
#
# Provides the full toolchain needed to build LaTIM-SNAP (the ITK-SNAP 4.6.0
# fork): Qt 6.9.3, VTK 9.5.2 and ITK 5.4.0, plus the X11/OpenGL/SSH/CURL
# runtime and development packages.
#
# ITK-SNAP 4.6.0 requires Qt >= 6.9.3 (CMake/standalone.cmake). Ubuntu 24.04
# only ships Qt 6.4.2, so Qt is installed from the official binaries via
# aqtinstall. VTK is built from source against that Qt so its Qt integration is
# ABI-consistent (the system VTK, if any, would be built against Qt 6.4).
#
# Build:
#   docker build -t latimsnap-base:6.9.3 .
#   docker tag latimsnap-base:6.9.3 ghcr.io/vhxjaouen/latimsnap-base:latest
#
# This image is what the app Dockerfile (repo root) and .github/workflows/
# deploy.yml build on top of.

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV QTVER=6.9.3

# ---------------------------------------------------------------------------
# 1. System dependencies
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        ninja-build \
        wget \
        pkg-config \
        ca-certificates \
        python3 \
        python3-pip \
        python3-dev \
        libcurl4-openssl-dev \
        libssl-dev \
        zlib1g-dev \
        libgl1-mesa-dev \
        libglu1-mesa-dev \
        libxt-dev \
        libxrender-dev \
        libxcursor-dev \
        libxft-dev \
        libxinerama-dev \
        libxrandr-dev \
        libxkbcommon-dev \
        libxkbcommon-x11-dev \
        libvulkan-dev \
        libssh-dev \
        libsqlite3-dev \
        libexpat1-dev \
        libxcb1 \
        libxcb-cursor0 \
        libxcb-keysyms1 \
        libxcb-image0 \
        libxcb-icccm4 \
        libxcb-render-util0 \
        libxcb-xinerama0 \
        libxcb-randr0 \
        libxcb-shape0 \
        libxcb-xfixes0 \
        libxcb-sync1 \
        libxcb-shm0 \
        libxcb-util1 \
        libfontconfig1-dev \
        libfreetype6-dev \
        libdbus-1-dev \
        libegl1 \
        libglx-mesa0 \
        libopengl0 \
        xvfb \
        x11-utils \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# 2. Qt 6.9.3 (official binaries; the desktop bundle ships qtbase,
#    qtdeclarative (Qml) and qttools (Linguist) which the app needs)
# ---------------------------------------------------------------------------
RUN pip3 install --break-system-packages --no-cache-dir aqtinstall \
    && aqt install-qt linux desktop "${QTVER}" linux_gcc_64 \
         -m qtimageformats -O /opt/Qt \
    && ln -sfn "/opt/Qt/${QTVER}/gcc_64" /opt/Qt/current \
    && test -d /opt/Qt/current/lib/cmake/Qt6Widgets \
    && test -d /opt/Qt/current/lib/cmake/Qt6Qml \
    && test -d /opt/Qt/current/lib/cmake/Qt6LinguistTools

ENV QT_ROOT=/opt/Qt/current
ENV CMAKE_PREFIX_PATH=/opt/Qt/current/lib/cmake
ENV LD_LIBRARY_PATH=/opt/Qt/current/lib

# ---------------------------------------------------------------------------
# 3. VTK 9.5.2 (built against Qt 6.9.3)
# ---------------------------------------------------------------------------
RUN git clone --depth 1 --branch v9.5.2 https://github.com/Kitware/VTK.git /opt/vtk-src \
    && cmake -S /opt/vtk-src -B /opt/vtk-build -G Ninja \
         -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_INSTALL_PREFIX=/usr/local \
         -DCMAKE_PREFIX_PATH="${QT_ROOT}/lib/cmake" \
         -DVTK_GROUP_ENABLE_Qt=YES \
         -DVTK_MODULE_ENABLE_VTK_GUISupportQt=YES \
         -DVTK_MODULE_ENABLE_VTK_RenderingQt=YES \
         -DVTK_MODULE_ENABLE_VTK_ViewsQt=YES \
         -DVTK_MODULE_ENABLE_VTK_GUISupportQtQuick=NO \
         -DVTK_MODULE_ENABLE_VTK_RenderingExternal=YES \
         -DVTK_QT_VERSION=6 \
         -DBUILD_TESTING=OFF \
         -DBUILD_EXAMPLES=OFF \
    && cmake --build /opt/vtk-build --parallel \
    && cmake --install /opt/vtk-build \
    && rm -rf /opt/vtk-src /opt/vtk-build

ENV VTK_DIR=/usr/local/lib/cmake/vtk-9.5

# ---------------------------------------------------------------------------
# 4. ITK 5.4.0 (using the system VTK above)
# ---------------------------------------------------------------------------
RUN git clone --depth 1 --branch v5.4.0 https://github.com/InsightSoftwareConsortium/ITK.git /opt/itk-src \
    && cmake -S /opt/itk-src -B /opt/itk-build -G Ninja \
         -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_INSTALL_PREFIX=/usr/local \
         -DITK_USE_SYSTEM_VTK=ON \
         -DVTK_DIR=/usr/local/lib/cmake/vtk-9.5 \
         -DModule_ITKReview=ON \
         -DModule_MorphologicalContourInterpolation=ON \
         -DITK_LEGACY_REMOVE=OFF \
         -DBUILD_TESTING=OFF \
         -DBUILD_EXAMPLES=OFF \
    && cmake --build /opt/itk-build --parallel \
    && cmake --install /opt/itk-build \
    && rm -rf /opt/itk-src /opt/itk-build

ENV ITK_DIR=/usr/local/lib/cmake/ITK-5.4
ENV CXXFLAGS="-fpermissive"

# The source tree is bind-mounted from the host and owned by a different uid,
# which recent git refuses to read ("dubious ownership"); that breaks the
# CMake git-version probe. Trust all directories inside the container.
RUN git config --system --add safe.directory '*'

# Qt runtime shared-library dependencies for the official Qt binaries
# (lrelease/lupdate/uic/rcc and the app itself). Kept as a separate layer so
# changing it does not rebuild the VTK/ITK layers above.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libdouble-conversion3 \
        libpcre2-16-0 \
        libb2-1 \
        libmd4c0 \
        libharfbuzz0b \
        libgraphite2-3 \
        libpng16-16 \
        libjpeg-turbo8 \
        libbrotli1 \
        libzstd1 \
        libgl1-mesa-dri \
    && rm -rf /var/lib/apt/lists/*

# Packaging tools for the linuxdeployqt bundle step (scripts/bundle_linux.sh,
# .github/workflows/deploy.yml).
RUN apt-get update && apt-get install -y --no-install-recommends \
        patchelf \
        desktop-file-utils \
        file \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspaces/latimsnap
