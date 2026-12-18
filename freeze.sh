#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base="$(pwd -P)"
test -x "$base/bin/llama-server"
work="$(mktemp -d "$base/.freezer.XXXXXXXX")"
python3 -m PyInstaller --onefile --console --target-arch x86_64 --noupx --name qwen-imac \
    --specpath "$work" --workpath "$work/build" --distpath "$work/dist" "$base/run.py"
if [[ -e "$base/qwen-imac" ]]; then
    cp -p "$base/qwen-imac" "$work/previous"
    echo "Предыдущий файл сохранён в $work/previous"
fi
cp "$work/dist/qwen-imac" "$base/qwen-imac"
codesign --verify --strict "$base/qwen-imac"
"$base/qwen-imac" --help
