#!/usr/bin/env bash
# Builds GlowJob for Linux on this machine's architecture (x86_64 or aarch64):
#   dist/linux/glowjob_<ver>_<arch>.deb, glowjob-<ver>-1.<arch>.rpm, glowjob-<ver>-1-<arch>.pkg.tar.zst (Arch),
#   GlowJob-<ver>-<arch>.AppImage (any distribution) and glowjob-<ver>-linux-<arch>.tar.gz
# Needs: python3 (3.10+, with tkinter), git, curl, unzip; on aarch64 also cmake, g++, libvulkan-dev and glslang-tools (Real-ESRGAN is
# built from source there - its project publishes x86_64 Linux builds only). Run from anywhere:
#   bash packaging/linux/build_linux.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
ARCH="$(uname -m)"                      # x86_64 | aarch64
case "$ARCH" in
  x86_64)  NFPM_ARCH=amd64 ;;
  aarch64) NFPM_ARCH=arm64 ;;
  *) echo "unsupported architecture: $ARCH" >&2; exit 1 ;;
esac
VERSION="1.3.$(git rev-list --count HEAD)"
B="$ROOT/build/linux"
OUT="$ROOT/dist/linux"
mkdir -p "$B" "$OUT"
echo "== GlowJob for Linux $VERSION ($ARCH)"

git submodule update --init --quiet
[ -f theme/tk/glowjob_ttk/__init__.py ] || { echo "theme/ is empty: git submodule update --init" >&2; exit 1; }

# ---------------------------------------------------------------- Python environment
PY="${PYTHON:-python3}"
if [ ! -x "$B/venv/bin/python" ]; then "$PY" -m venv "$B/venv"; fi
VPY="$B/venv/bin/python"
"$VPY" -m pip install -q --upgrade pip
"$VPY" -m pip install -q onnxruntime numpy pillow regex psutil certifi pyinstaller
"$VPY" -c "import tkinter" || { echo "python without tkinter (install python3-tk)" >&2; exit 1; }

# ---------------------------------------------------------------- Real-ESRGAN ncnn Vulkan (MIT)
ESR="$B/realesrgan"
if [ ! -x "$ESR/realesrgan-ncnn-vulkan" ]; then
  rm -rf "$ESR" "$B/esr-zip"; mkdir -p "$ESR" "$B/esr-zip"
  curl -fsSL -o "$B/esr.zip" \
    https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip
  unzip -q "$B/esr.zip" -d "$B/esr-zip"
  cp -r "$B/esr-zip/models" "$ESR/models"
  if [ "$ARCH" = x86_64 ]; then
    cp "$B/esr-zip/realesrgan-ncnn-vulkan" "$ESR/"
  else   # aarch64: build the same program from source
    rm -rf "$B/esr-src"
    # its submodules (ncnn, libwebp) are listed with ssh addresses: fetch them over https
    git -c url."https://github.com/".insteadOf="git@github.com:" clone -q --recursive --depth 1 \
      https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan.git "$B/esr-src"
    cmake -S "$B/esr-src/src" -B "$B/esr-src/build" -DCMAKE_BUILD_TYPE=Release > /dev/null
    cmake --build "$B/esr-src/build" -j"$(nproc)" > /dev/null
    cp "$B/esr-src/build/realesrgan-ncnn-vulkan" "$ESR/"
  fi
  chmod +x "$ESR/realesrgan-ncnn-vulkan"
fi

# ---------------------------------------------------------------- the app (PyInstaller, one folder)
printf '%s' "$VERSION" > "$B/version.txt"
"$VPY" -m PyInstaller gui.py --name glowjob --noconfirm --clean --windowed \
  --distpath "$B/dist" --workpath "$B/pyinstaller" --specpath "$B" \
  --collect-all onnxruntime \
  --paths "$ROOT/theme/tk" --hidden-import glowjob_ttk.rounding --hidden-import PIL._tkinter_finder \
  --add-data "$ROOT/theme/tk/glowjob_ttk/tcl:glowjob_ttk/tcl" --add-data "$ROOT/theme/NOTICE:glowjob_ttk" \
  --add-data "$ROOT/glowjob.png:." --add-data "$ROOT/LICENSE:." --add-data "$ROOT/NOTICE:." \
  --add-data "$ROOT/packaging/licenses:packaging/licenses" --add-data "$B/version.txt:." \
  --add-data "$ESR:tools/realesrgan" \
  --exclude-module torch --exclude-module diffusers --exclude-module transformers --exclude-module safetensors \
  --exclude-module onnx --exclude-module matplotlib --exclude-module pytest --log-level WARN
APP="$B/dist/glowjob"
chmod +x "$APP/_internal/tools/realesrgan/realesrgan-ncnn-vulkan"

# ---------------------------------------------------------------- staged system layout
S="$B/stage"
rm -rf "$S"
mkdir -p "$S/opt" "$S/usr/share/applications" "$S/usr/share/licenses/glowjob"
cp -r "$APP" "$S/opt/glowjob"
cp packaging/linux/glowjob.desktop "$S/usr/share/applications/"
for n in 256 512; do
  mkdir -p "$S/usr/share/icons/hicolor/${n}x${n}/apps"
  "$VPY" -c "from PIL import Image; Image.open('glowjob.png').resize(($n, $n), Image.LANCZOS).save('$S/usr/share/icons/hicolor/${n}x${n}/apps/glowjob.png')"
done
cp LICENSE NOTICE "$S/usr/share/licenses/glowjob/"

# ---------------------------------------------------------------- .deb, .rpm, Arch (nfpm)
NFPM="$B/nfpm"
if [ ! -x "$NFPM" ]; then
  curl -fsSL "https://github.com/goreleaser/nfpm/releases/download/v2.48.0/nfpm_2.48.0_Linux_${ARCH/aarch64/arm64}.tar.gz" \
    | tar -xz -C "$B" nfpm
fi
# nfpm doesn't expand variables in file paths: fill in ${VERSION}, ${NFPM_ARCH} and ${STAGE} here
sed -e "s|\${VERSION}|$VERSION|g" -e "s|\${NFPM_ARCH}|$NFPM_ARCH|g" -e "s|\${STAGE}|$S|g" \
  packaging/linux/nfpm.yaml > "$B/nfpm.yaml"
for p in deb rpm archlinux; do "$NFPM" package -f "$B/nfpm.yaml" -p "$p" -t "$OUT/"; done

# ---------------------------------------------------------------- AppImage
AD="$B/GlowJob.AppDir"
rm -rf "$AD"
mkdir -p "$AD"
cp -r "$APP" "$AD/glowjob"
cp packaging/linux/glowjob.desktop "$AD/"
cp "$S/usr/share/icons/hicolor/256x256/apps/glowjob.png" "$AD/glowjob.png"
cat > "$AD/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/glowjob/glowjob" "$@"
EOF
chmod +x "$AD/AppRun"
AIT="$B/appimagetool"
if [ ! -x "$AIT" ]; then
  curl -fsSL -o "$AIT" \
    "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-${ARCH}.AppImage"
  chmod +x "$AIT"
fi
APPIMAGE_EXTRACT_AND_RUN=1 ARCH="$ARCH" "$AIT" --no-appstream "$AD" "$OUT/GlowJob-$VERSION-$ARCH.AppImage" > /dev/null

# ---------------------------------------------------------------- tarball
tar -C "$B/dist" -czf "$OUT/glowjob-$VERSION-linux-$ARCH.tar.gz" glowjob

echo "== done:"
ls -la "$OUT"
