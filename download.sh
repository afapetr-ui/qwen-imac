#!/bin/bash
# Optional. Never called at ordinary startup. Existing GGUF files are not replaced.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
url="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q2_K_XL"
if [[ -L models ]]; then echo "Папка models не должна быть ссылкой."; exit 1; fi
mkdir -p models
cd models
for part in 1 2; do
    name="Qwen4-35B-A3B-UD-Q2_K_XL-0000$part-of-00002.gguf"
    if [[ $part = 1 ]]; then
        expected=f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406
        size=16161538144
    else
        expected=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
        size=11520258240
    fi
    echo "Часть $part из 2"
    tmp="$name.part"
    if [[ -L "$tmp" || -L "$name" ]]; then echo "Нужны обычные файлы."; exit 1; fi
    if [[ -e "$name" ]]; then
        printf '%s  %s\n' "$expected" "$name" | shasum -a 256 -c -
        continue
    fi
    if [[ -e "$tmp" && ( ! -f "$tmp" || "$(stat -f %l "$tmp")" != 1 ) ]]; then exit 1; fi
    if [[ ! -e "$tmp" || "$(stat -f %z "$tmp")" -lt "$size" ]]; then
        curl --fail --location --proto '=https' --proto-redir '=https' --retry 3 \
            --continue-at - --output "$tmp" "$url/$name"
    fi
    if ! printf '%s  %s\n' "$expected" "$tmp" | shasum -a 256 -c -; then
        echo "Контрольная сумма не совпала. Сохраните файл .part под другим именем и запустите загрузку заново."
        exit 1
    fi
    mv -n "$tmp" "$name"
    if [[ -e "$tmp" ]]; then echo "Файл назначения уже существует."; exit 1; fi
done
echo "Обе части получены."
