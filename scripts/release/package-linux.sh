#!/bin/bash
# Build InferSSD into one archive for Linux x64: the engine, its probes and a Python of its own with
# the framework, in a directory that runs wherever it is unpacked. The CPU code is built for AVX2
# rather than the build machine's CPU.
#
# Usage: scripts/release/package-linux.sh vulkan|cuda [OUTPUT_DIR]      (default: dist)
#
# Vulkan needs the loader's headers, SPIR-V headers and glslc; CUDA needs the toolkit in CUDA_PATH
# (default /usr/local/cuda). INFERSSD_JOBS sets the build parallelism, CUDA_ARCHITECTURES the GPU
# architectures (default: every one the toolkit builds, ggml-cuda's own list).
set -euo pipefail

PYTHON_VERSION=3.12.16
PYTHON_RELEASE=20261026
PYTHON_SHA256=ce4f6d0a6cfdb3bed6e44c2f9affd85943c76a42e25ad3a259002f31d6fb8a20
PYTHON_URL="https://github.com/astral-sh/python-build-standalone/releases/download/$PYTHON_RELEASE/cpython-$PYTHON_VERSION%2B$PYTHON_RELEASE-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"

die() { printf 'package-linux: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s):$(uname -m)" = Linux:x86_64 ] || die 'run this on Linux x64'
backend=${1:-}
case "$backend" in vulkan | cuda) ;; *) die 'name the GPU backend: vulkan or cuda' ;; esac
root=$(cd -P "$(dirname "$0")/../.." && pwd)
out=${2:-"$root/dist"}
case "$out" in /*) ;; *) out="$PWD/$out" ;; esac
jobs=${INFERSSD_JOBS:-$(nproc)}
suffix="linux-x64-$backend"
[ "$(git -C "$root" rev-parse --is-shallow-repository)" = false ] ||
    die 'the build number is the commit count: clone with the history (not --depth)'
stage=$(mktemp -d "${TMPDIR:-/tmp}/inferssd-package.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT

build=${INFERSSD_BUILD_DIR:-"$root/build-package-linux-$backend"}
# Each binary finds its libraries beside it. DT_RPATH, unlike DT_RUNPATH, also covers the libraries
# those libraries load (cuBLAS loads cuBLASLt).
linker='-Wl,--disable-new-dtags'
configure=(-DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON
    -DGGML_BMI2=ON -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN')
targets=(inferssd-server inferssd-cpuprobe inferssd-ssdprobe)
if [ "$backend" = cuda ]; then
    cuda=${CUDA_PATH:-/usr/local/cuda}
    [ -x "$cuda/bin/nvcc" ] || die "no CUDA toolkit in $cuda"
    # The build machine has no GPU driver: link against the toolkit's stub, which ships as libcuda.so
    # under the name libcuda.so.1 the libraries load. The CUDA library names the runtime and cuBLAS, which the
    # linker of each program looks for too; the toolkit may be outside its default places.
    mkdir "$stage/driver"
    ln -s "$cuda/lib64/stubs/libcuda.so" "$stage/driver/libcuda.so.1"
    linker="$linker -Wl,-rpath-link,$stage/driver:$cuda/lib64"
    [ -z "${CUDA_ARCHITECTURES:-}" ] || configure+=("-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHITECTURES")
    targets+=(inferssd-memprobe)
fi
cmake --preset "linux-$backend" -S "$root" -B "$build" "${configure[@]}" \
    "-DCMAKE_EXE_LINKER_FLAGS=$linker" "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--disable-new-dtags"
cmake --build "$build" --parallel "$jobs" --target "${targets[@]}"

package="$stage/package"
mkdir -p "$package/bin" "$package/licenses"
cp -P "$build"/bin/*.so* "$package/bin/"
if [ "$backend" = cuda ]; then
    # The runtime and cuBLAS, which NVIDIA lets applications ship; libcuda comes with the driver.
    for library in libcudart libcublas libcublasLt; do
        file=$(ls "$cuda/lib64/$library".so.[0-9]* | head -1)
        name=$(objdump -p "$file" | awk '/SONAME/ {print $2}')
        cp -L "$file" "$package/bin/$name"
    done
    export LD_LIBRARY_PATH="$stage/driver:$package/bin"
    for license in "$cuda/LICENSE" "$cuda/EULA.txt"; do
        [ ! -f "$license" ] || cp "$license" "$package/licenses/$(basename "$license" .txt)-CUDA.txt"
    done
fi

curl -fsSL --retry 3 -o "$stage/python.tar.gz" "$PYTHON_URL"
printf '%s  %s\n' "$PYTHON_SHA256" "$stage/python.tar.gz" | sha256sum -c - >/dev/null ||
    die 'the Python download does not match its checksum'
tar -xzf "$stage/python.tar.gz" -C "$package"
python="$package/python/bin/python3"
pip() { "$python" -m pip --disable-pip-version-check --no-cache-dir "$@"; }
ls "$package/python/bin" >"$stage/python-bin"
pip install --no-warn-script-location --only-binary=:all: --require-hashes \
    -r "$root/scripts/release/package-linux-requirements.txt"
pip install --no-warn-script-location --no-deps --no-build-isolation --no-index "$root/framework"
pip uninstall -y -q setuptools pip
# pip's commands name this staging directory in their first line; bin/inferssd replaces them.
for command in "$package"/python/bin/*; do
    grep -qxF "$(basename "$command")" "$stage/python-bin" || rm -f "$command"
done
lib="$package/python/lib"
stdlib="$lib/python${PYTHON_VERSION%.*}"
rm -rf "$package/python/include" "$package/python/share" "$lib/pkgconfig" \
    "$lib"/libtcl* "$lib"/libtk* "$lib"/tcl* "$lib"/tk* "$lib"/itcl* "$lib"/thread* \
    "$stdlib"/config-* "$stdlib/ensurepip" "$stdlib/idlelib" "$stdlib/tkinter" \
    "$stdlib/turtledemo" "$stdlib/turtle.py" "$stdlib/lib2to3" "$stdlib/pydoc_data" \
    "$stdlib"/lib-dynload/_tkinter.* \
    "$package"/python/bin/*-config "$package"/python/bin/idle* "$package"/python/bin/2to3* \
    "$package"/python/bin/pydoc* "$package"/python/bin/pip*

"$python" "$root/scripts/dev/engine-resources.py" --build "$build" --output "$stage/engine-resources.json"
# The descriptor with every path relative to it and the files it names copied beside it, and the
# package's name.
"$python" -I - "$stage/engine-resources.json" "$package" "$stage/name" "$suffix" <<'PY'
import json
import os
import shutil
import sys
from pathlib import Path

from inferssd.version import label

source, package, named = map(Path, sys.argv[1:4])
suffix = sys.argv[4]
data = json.loads(source.read_text(encoding="utf-8"))
if os.environ.get("GITHUB_ACTIONS") == "true":
    # CI checks out an exact commit; the branch it ran for names it, as on Windows.
    data["branch"] = os.environ.get("GITHUB_HEAD_REF") or os.environ.get("GITHUB_REF_NAME") or data["branch"]


def place(path, folder):
    path = Path(path)
    target = package / folder / path.name
    if not target.exists():
        shutil.copy2(path, target)
    return folder + "/" + path.name


data["binary"] = place(data["binary"], "bin")
data["probes"] = {name: place(path, "bin") for name, path in data["probes"].items()}
(package / "engine-resources.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
if not label(data.get("build"), data.get("date"), data.get("revision")) or not data.get("version"):
    sys.exit("package-linux: the build has no version, build number, day and commit")
named.write_text(f"inferssd-{data['version']}-{suffix}\n", encoding="utf-8")
PY
name=$(cat "$stage/name")
cp "$root/LICENSE" "$root/NOTICE" "$package/licenses/"
cp "$root/engine/LICENSE" "$package/licenses/LICENSE-llama.cpp"
cp "$root"/engine/licenses/* "$package/licenses/"

cat >"$package/bin/inferssd" <<'EOF'
#!/bin/sh
# The inferssd command, on this package's own Python, wherever the package is.
root=$(cd -P "$(dirname "$0")/.." && pwd)
export INFERSSD_RESOURCES="${INFERSSD_RESOURCES:-$root/engine-resources.json}"
exec "$root/python/bin/python3" -I -c '
import sys
sys.argv[0] = "inferssd"
from inferssd.cli import main
sys.exit(main())
' "$@"
EOF
cat >"$package/activate" <<'EOF'
#!/bin/sh
# Make this unpacked package the installed engine, as scripts/install.sh does for a source build:
# point INFERSSD_HOME/current at it and write the inferssd command into INFERSSD_BIN_DIR.
set -eu
root=$(cd -P "$(dirname "$0")" && pwd)
home=${INFERSSD_HOME:-"$HOME/.local/share/inferssd"}
bin_dir=${INFERSSD_BIN_DIR:-"$HOME/.local/bin"}
case "$home:$bin_dir" in
    /*:/*) ;;
    *) echo 'inferssd: INFERSSD_HOME and INFERSSD_BIN_DIR must be absolute paths.' >&2; exit 1 ;;
esac
"$root/bin/inferssd" cli --help >/dev/null
"$root/bin/inferssd" serve --help >/dev/null
mkdir -p "$home" "$bin_dir"
exec "$root/python/bin/python3" -I - "$root" "$home" "$bin_dir" <<'PY'
import os
import shlex
import sys
import tempfile
from pathlib import Path

release, home, bindir = map(Path, sys.argv[1:])
wrapper = "#!/bin/sh\n"
wrapper += "export INFERSSD_HOME=${INFERSSD_HOME:-" + shlex.quote(str(home)) + "}\n"
wrapper += "export INFERSSD_RESOURCES=${INFERSSD_RESOURCES:-" + shlex.quote(str(release / "engine-resources.json")) + "}\n"
wrapper += "exec " + shlex.quote(str(release / "bin/inferssd")) + ' "$@"\n'
with tempfile.NamedTemporaryFile(mode="w", dir=bindir, prefix=".inferssd-", delete=False) as stream:
    stream.write(wrapper)
    temporary = Path(stream.name)
try:
    temporary.chmod(0o755)
    link = home / (".current-" + os.urandom(4).hex())
    link.symlink_to(release, target_is_directory=True)
    os.replace(link, home / "current")
    os.replace(temporary, bindir / "inferssd")
finally:
    temporary.unlink(missing_ok=True)
print("Installed: " + str(bindir / "inferssd"))
PY
EOF
chmod 755 "$package/bin/inferssd" "$package/activate"

# The package must answer before it is archived, and load nothing from the build directory.
"$package/bin/inferssd" --version --json >"$stage/version.json"
"$package/bin/inferssd" serve --help >/dev/null
if ldd "$package/bin/inferssd-server" | grep -E "not found|$build"; then
    die 'the server does not find its libraries in the package'
fi

mv "$package" "$stage/$name"
python="$stage/$name/python/bin/python3"
mkdir -p "$out"
tar -C "$stage" -czf "$out/$name.tar.gz" "$name"
"$python" -I - "$stage/version.json" "$out/$name.tar.gz" "$backend" >"$out/$name.json" <<'PY'
import hashlib
import json
import platform
import sys
from pathlib import Path

version, archive, backend = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), sys.argv[3]
with archive.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
fields = ("version", "tag", "build", "revision", "date", "branch", "label")
print(json.dumps({
    "schema": "inferssd-package 1",
    "name": archive.name[: -len(".tar.gz")],
    **{key: version[key] for key in fields},
    "platform": "linux-x64",
    "backend": backend,
    "minimum_cpu": "avx2",
    "minimum_glibc": platform.libc_ver()[1],
    "file": archive.name,
    "size": archive.stat().st_size,
    "sha256": digest,
}, indent=2))
PY
printf 'Packaged %s (%s)\n' "$out/$name.tar.gz" "$(du -h "$out/$name.tar.gz" | cut -f1)"
