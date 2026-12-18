#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export LC_CTYPE=UTF-8
umask 077
if [[ -x ./qwen-imac ]]; then
    runner=(./qwen-imac)
elif [[ -f run.py && -x bin/llama-server ]] && command -v python3 >/dev/null; then
    runner=(python3 -B run.py)
else
    echo "Нужен архив для Mac с Intel или локальная сборка из исходников."
    exit 1
fi
echo "Qwen4 · Mac с Intel"
echo "1  Задать свой вопрос в чате"
echo "2  Один вопрос про расписание"
echo "3  Проверка на 20 вопросах"
echo "4  Скачать две части модели с Hugging Face (27,7 ГБ)"
echo "5  Проверить файлы модели и запуск движка"
echo "0  Выход"
read -r -p "Ваш выбор [1] " action
opt=()
case "$action" in
    ""|1) opt+=(--chat) ;;
    2) opt+=(--quick) ;;
    3) opt+=(--mode compact) ;;
    4) /bin/bash download.sh; opt+=(--verify) ;;
    5) opt+=(--verify) ;;
    0) exit 0 ;;
    *) echo "Нужно ввести число от 0 до 5."; exit 1 ;;
esac
model_dir="$PWD/models"
if [[ ! -f "$model_dir/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf" ]]; then
    echo "Если у вас есть оба файла, вставьте путь к папке без кавычек."
    echo "Иначе нажмите Enter и при следующем запуске выберите 4."
    read -r -p "Папка с GGUF " model_dir
    if [[ -z "$model_dir" ]]; then exit 0; fi
fi
exec "${runner[@]}" --model "$model_dir" "${opt[@]}"
