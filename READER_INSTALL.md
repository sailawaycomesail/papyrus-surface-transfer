# Install Villa’s CPU reader for the historical render example

Already have a working `vc_reader`? [Open the historical render](OPEN_PAIR.md). For a new installation, this route builds only Villa’s reader and its compression dependency. The example needs no PyTorch, GPU, training repository or CT volume.

A fresh sparse checkout used 2.64 MiB of Villa Git packs on our test host. With Python and the native prerequisites already present, the wheel built in 4 minutes 38 seconds. The largest process reached about 3.5 GiB of resident memory. Allow extra headroom for both compiler jobs. Your timings and memory use will vary.

## Before you build

We tested x86-64 Ubuntu 26.04.1, system development libraries in a private prefix, GCC 15.2, Git 2.53, CMake 4.2.3, Ninja 1.13.2, uv 0.12.23 and standard CPython 3.14.8 with headers. Use a current Git with partial clone and sparse checkout, a C++20 compiler, **CMake 3.28 or newer**, Ninja, pkg-config and [uv](https://docs.astral.sh/uv/). Villa’s [Python build](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/pyproject.toml) requires a newer CMake than the direct native build.

On Ubuntu the native prerequisites include the following development packages. A Python environment alone does not supply them.

```text
libboost-dev libconcurrentqueue-dev nlohmann-json3-dev
libcurl4-openssl-dev libsqlite3-dev zlib1g-dev libblosc-dev
libblosc2-dev libzstd-dev liblz4-dev libtiff-dev libpng-dev libjpeg-dev
```

See [Villa’s library checks](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/cmake/NativeReader.cmake). Both Blosc libraries are required, with Blosc2 at least 2.13. If using a custom prefix, expose its includes, shared libraries, CMake packages and pkg-config files before building. Keep the shared libraries visible when running the example too.

## Fetch the two source revisions

Start in the extracted example folder with `historical_reader.py`. Run all blocks in the same Bash shell. For a persistent installation, use a new directory you intend to keep in place of `mktemp -d`. Use a path without spaces.

```bash
set -euo pipefail
PROJECT="$PWD"
test -f "$PROJECT/historical_reader.py"
pkg-config --exists blosc 'blosc2 >= 2.13' libzstd liblz4
LAB="$(mktemp -d)"
echo "$LAB"
cd "$LAB"
export GIT_LFS_SKIP_SMUDGE=1
PIN=54e1f07ad8097953035351f4b1db834ee1d59c99
git init -q villa
git -C villa remote add origin https://github.com/ScrollPrize/villa.git
git -C villa sparse-checkout set --no-cone '/vc_reader/*' \
  '!/vc_reader/benchmarks/' '!/vc_reader/docs/' '!/vc_reader/tests/'
git -C villa fetch --no-tags --filter=blob:none --depth=1 origin "$PIN"
git -C villa checkout -q --detach "$PIN"
test "$(git -C villa rev-parse HEAD)" = "$PIN"
git clone --depth=1 --branch v0.3.2 https://github.com/ScrollPrize/vc-delta3d.git delta
test "$(git -C delta rev-parse HEAD)" = 427248122a088bad7d5b1209ea55c311de3378bb
```

## Build and verify

The build uses two parallel jobs. Set `CMAKE_BUILD_PARALLEL_LEVEL=1` for a lower memory budget. The first two uv commands may download Python and packages. The native build uses only the local files.

```bash
uv venv --python 3.14.8 venv
PY="$LAB/venv/bin/python"
uv pip install --python "$PY" numpy==2.5.5 nanobind==3.1.0 scikit-build-core==1.2.1
export CMAKE_BUILD_PARALLEL_LEVEL=2 CMAKE_GENERATOR=Ninja
export SKBUILD_CMAKE_ARGS="-DVC_READER_ENABLE_CUDA=OFF;-DVC_READER_BUILD_C_API=OFF;-DFETCHCONTENT_SOURCE_DIR_VC_DELTA3D=$LAB/delta;-DFETCHCONTENT_FULLY_DISCONNECTED=ON;-DCMAKE_INSTALL_LIBDIR=lib;-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG;-DCMAKE_C_FLAGS_RELEASE=-O1 -DNDEBUG"
nice -n 19 uv pip install --offline --no-build-isolation --python "$PY" ./villa/vc_reader
uv pip check --python "$PY"
"$PY" -I -B -c 'from vc_reader import Catalog; from vc_reader.reader import open_node; import vc_reader as v; print(v.__file__)'
unset SKBUILD_CMAKE_ARGS CMAKE_BUILD_PARALLEL_LEVEL CMAKE_GENERATOR
cd "$PROJECT"
```

Expect a module path inside the new environment. Use `"$PY"` for subsequent commands so a different installation cannot mask the result. If compilation stops on a missing library, check the native prerequisites and the first CMake diagnostic. If the import fails on a shared object, check the runtime library search path for the same prefix.

## Try one pair

Use a new `trial` directory. This command downloads 20,247 bytes of public descriptors and checks the local reader. The resulting store contains only headers. Keep it separate from actual research data.

```bash
"$PY" historical_reader.py --cache trial --segment 20250919125754 --fetch --open
```

Expect the historical PHerc0009B render, with 25,360 rows, 20,520 columns and 109 layers. The implicit lookup reports `NotFoundError` and the replacement reports `ValueError` in the pinned build. Both are comparison results. Look for `Historical opened` with supervision and validation masks and zero tile reads. For an offline repeat, omit `--fetch`. Matching shapes and a successful open cannot establish pixel alignment. [Interpret the result and use your own catalog](OPEN_PAIR.md).

[Villa](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader) and [vc-delta3d](https://github.com/ScrollPrize/vc-delta3d/tree/427248122a088bad7d5b1209ea55c311de3378bb) retain their respective licenses. This guide was prepared and tested with OpenAI Codex. See [data credits and terms](DATA.md) and the [code license](LICENSE).
