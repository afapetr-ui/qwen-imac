#!/bin/bash
set -euo pipefail
src="$1"
dest="$2"
temp="$(mktemp "$(dirname "$dest")/.engine.XXXXXXXX")"
cp "$src" "$temp"
chmod 755 "$temp"
/usr/bin/strip -S -x "$temp"
if /usr/bin/otool -L "$temp" | tail -n +2 | awk '{print $1}' | grep -Ev '^/(System/Library/|usr/lib/)' ; then
    echo "Обнаружена зависимость вне системы" >&2
    exit 1
fi
/usr/bin/codesign --force --sign - --identifier org.qwen-imac.local-server "$temp"
/usr/bin/codesign --verify --strict "$temp"
"$temp" --version
if [[ -e "$dest" ]]; then
    backup="$(mktemp "$(dirname "$dest")/.previous.XXXXXXXX")"
    cp -p "$dest" "$backup"
    echo "Предыдущая сборка: $backup"
fi
mv "$temp" "$dest"
