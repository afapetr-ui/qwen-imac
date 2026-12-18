#!/bin/bash
# Offline source build. A new, isolated work directory is created on each run.
set -euo pipefail
cd "$(dirname "$0")"
base="$(pwd -P)"
src="$base/engine/b13171.tar.gz"
if [[ ! -f "$src" ]]; then
    echo "Нужна версия с исходниками и файлом engine/b13171.tar.gz." >&2
    exit 1
fi
command -v cmake >/dev/null || { echo "Нужен CMake 3.22 или новее." >&2; exit 1; }
test "$(uname -m)" = x86_64 && test "$(uname -s)" = Darwin || exit 1
printf '%s  %s\n' '6d0d668d61d3fd223a78890ed6685cd412f3c118df8092ec5f45b9fea9c11759' "$src" | shasum -a 256 -c -
work="$(mktemp -d "$base/.build.XXXXXXXX")"
echo "Рабочая папка: $work"
mkdir -p "$work/source" "$base/bin"
tar -xzf "$src" -C "$work/source" --strip-components 1
cp -R "$base/engine/overlay/." "$work/source/"
cp "$base/engine/compile.sh" "$work/compile.sh"
if [[ "${1:-}" == "--prepare" ]]; then exit 0; fi
/bin/bash "$work/compile.sh" 4
/bin/bash "$base/engine/install.sh" "$work/build/bin/llama-server" "$base/bin/llama-server"
