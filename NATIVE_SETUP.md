# Build and check the Villa CPU reader

Use this page for the [native replay](NATIVE.md). The last step runs a small, offline test of both Villa drivers. **No CT download, checkpoint, GPU or training stack is needed for that test.** Setup itself needs source and package downloads unless you already have local copies.

## Machine and dependencies

We tested x86-64 Ubuntu 26.04.1, glibc 2.43, GCC/G++ 15.2, CMake 4.2.3, Ninja 1.13.2, pkg-config 2.5.1, uv 0.12.23 and standard CPython 3.14.8. [This Villa revision](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/pyproject.toml) specifies Python 3.14. Use a build with Python headers and the standard GIL. The CPU wheels below target Linux x86-64. Leave several GB free for sources, packages and the build.

You need Git, a C++20 compiler, CMake 3.22 or newer for this direct build, Ninja, pkg-config and [uv](https://docs.astral.sh/uv/). On Ubuntu, check for these development packages before building.

```text
libboost-dev libconcurrentqueue-dev nlohmann-json3-dev
libcurl4-openssl-dev libsqlite3-dev zlib1g-dev
libblosc-dev libblosc2-dev libzstd-dev liblz4-dev
libtiff-dev libpng-dev libjpeg-dev
```

The [native build](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/cmake/NativeReader.cmake) needs both Blosc libraries, Blosc2 ≥2.13, libcurl ≥7.65, SQLite ≥3.24 and a discoverable concurrentqueue CMake package. We used staged Ubuntu development packages, including Boost 1.90, concurrentqueue 1.0.4, Blosc 1.21.5, Blosc2 2.23 and libtiff 4.7. If using a private prefix, make its headers, shared libraries, CMake configs and pkg-config files visible before configuration.

## Prepare a clean workspace

Run the blocks in one Bash shell from this research repository. Each installation uses a new temporary directory. The [43 package pins](requirements-native.txt) include the core data tools, PyTorch 2.12.1 CPU and torchvision 0.27.1 CPU. They cover this inference workflow only. We tested an offline install from locally cached distributions. The commands below select the matching public package indexes.

```bash
set -euo pipefail
PROJECT="$PWD"
LAB="$(mktemp -d)"
VILLA="$LAB/villa"
TEST="$LAB/patched"
BINDINGS="$LAB/bindings"
VILLA_PY="$LAB/env/bin/python"
echo "Keep this directory for the replay: $LAB"

uv venv --python 3.14.8 "$LAB/env"
grep -E '^(torch|torchvision)==' requirements-native.txt > "$LAB/cpu.txt"
grep -vE '^(torch|torchvision)==' requirements-native.txt > "$LAB/rest.txt"
uv pip install --python "$VILLA_PY" --no-deps --index-url https://download.pytorch.org/whl/cpu -r "$LAB/cpu.txt"
uv pip install --python "$VILLA_PY" --no-deps --index-url https://pypi.org/simple -r "$LAB/rest.txt"
uv pip check --python "$VILLA_PY"
```

## Pin source and build once

The [Villa source list](results/native/villa-source.sha256) checks the 202 Python package files and metadata used for the replay. CMake uses a separate local checkout of [vc-delta3d v0.3.2](https://github.com/ScrollPrize/vc-delta3d/tree/427248122a088bad7d5b1209ea55c311de3378bb). Use Linux line endings. If you already have clean copies of both pinned revisions, set the paths accordingly and omit the clone and fetch commands.

```bash
PIN=54e1f07ad8097953035351f4b1db834ee1d59c99
DELTA="$LAB/vc-delta3d"
export GIT_LFS_SKIP_SMUDGE=1
git clone --no-checkout --filter=blob:none --depth=1 https://github.com/ScrollPrize/villa.git "$VILLA"
git -C "$VILLA" fetch --depth=1 --filter=blob:none origin "$PIN"
git -C "$VILLA" sparse-checkout set vesuvius vc_reader
git -C "$VILLA" checkout --detach "$PIN"
git clone --depth=1 --branch v0.3.2 https://github.com/ScrollPrize/vc-delta3d.git "$DELTA"
test "$(git -C "$VILLA" rev-parse HEAD)" = "$PIN"
test "$(git -C "$DELTA" rev-parse HEAD)" = 427248122a088bad7d5b1209ea55c311de3378bb
(cd "$VILLA" && sha256sum --strict --quiet --check "$PROJECT/results/native/villa-source.sha256")

pkg-config --exists blosc 'blosc2 >= 2.13' libzstd liblz4
cmake -S "$VILLA/vc_reader" -B "$LAB/build" -G Ninja \
  -DVC_READER_ENABLE_CUDA=OFF -DVC_READER_BUILD_PYTHON=ON \
  -DVC_READER_BUILD_C_API=OFF -DPython_EXECUTABLE="$VILLA_PY" \
  -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG' -DCMAKE_C_FLAGS_RELEASE='-O1 -DNDEBUG' \
  -DFETCHCONTENT_SOURCE_DIR_VC_DELTA3D="$DELTA" -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DCMAKE_INSTALL_PREFIX="$BINDINGS" -DCMAKE_INSTALL_LIBDIR=lib
nice -n 19 cmake --build "$LAB/build" -j2 --target _reader _views _catalog _transforms _thinning
mkdir -p "$BINDINGS"
cp -R "$VILLA/vc_reader/src/vc_reader" "$BINDINGS/"
cmake --install "$LAB/build"
```

## Compare the two drivers offline

Only the Python driver changes. Apply the [XY patch](VILLA_XY.md) to a second copy. The two sources share one native build. Keep `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` for the replay and use only the privately converted checkpoint described in [NATIVE.md](NATIVE.md). The pinned upstream loader explicitly requests unrestricted loading by default.

```bash
PATCH="$PROJECT/results/w029/villa-xy.patch"
echo "f1e88c5e01587b6cab4d05394587d4fde1836f867f7c9744caf0db24de68ef54  $PATCH" | sha256sum --check
mkdir "$TEST"
cp -R "$VILLA/vesuvius" "$TEST/"
git -C "$TEST" apply --no-index --check "$PATCH"
git -C "$TEST" apply --no-index "$PATCH"

export LD_LIBRARY_PATH="$BINDINGS/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
use_villa() { export PYTHONPATH="$1/vesuvius/src:$BINDINGS:$PROJECT"; }

use_villa "$VILLA"
"$VILLA_PY" villa_doctor.py --strict --expect stock
use_villa "$TEST"
"$VILLA_PY" villa_doctor.py --strict --expect patched
```

Both commands should print **PASS**. Each checks the driver digest, model configuration, layout and parameter sharing, then runs eight CPU evaluations on two overlapping synthetic windows. It checks the native Zarr read, cropped output coordinates, layer order and tiled LZW TIFF. The network uses initialized parameters. A pass says nothing about learned weights or accuracy.

Use `use_villa "$VILLA"` for the original command or `use_villa "$TEST"` for the patched one. Start a new Python process after each switch. For missing shared libraries, inspect `ldd "$BINDINGS"/vc_reader/_reader*.so`. If the loader reports an unknown driver, check the active source tree and line endings. The preflight accepts only the two documented versions.
