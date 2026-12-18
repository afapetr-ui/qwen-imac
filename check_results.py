"""Пересчёт шести серий по CSV. Запускать на Python 3.9+ без зависимостей."""
import csv
import re
from decimal import Decimal
from pathlib import Path
from statistics import mean

GROUPS = {"A": ("A1", "A2"), "B": ("B1", "B2", "B3", "B4")}
TURNS = set(range(1, 21))
FIELDS = ("run turn elapsed_turn_s new_prompt_tokens output_tokens prompt_ms "
          "decode_ms run_ready_s run_end_s source_matches answer_matches").split()


def read_runs(stream):
    reader = csv.DictReader(stream, strict=True)
    if reader.fieldnames != FIELDS:
        raise ValueError("неожиданные столбцы")
    runs = {name: {} for names in GROUPS.values() for name in names}
    for raw in reader:
        where = f"строка {reader.line_num}"
        name = raw["run"]
        if name not in runs or None in raw:
            raise ValueError(f"{where} — запуск или лишнее поле")
        row = {}
        for field in FIELDS[1:]:
            value = raw[field] or ""
            if field.endswith(("_s", "_ms")):
                if not re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", value):
                    raise ValueError(f"{where} — {field}")
                row[field] = Decimal(value)
            else:
                if not re.fullmatch(r"[0-9]+", value):
                    raise ValueError(f"{where} — {field}")
                row[field] = int(value)
        turn = row["turn"]
        if turn not in TURNS or turn in runs[name]:
            raise ValueError(f"{where} — неверный или повторный номер вопроса")
        if row["source_matches"] != 1 or row["answer_matches"] != 1:
            raise ValueError(f"{name}, вопрос {turn} — нет совпадения входа или ответа")
        if min(row["elapsed_turn_s"], row["new_prompt_tokens"], row["output_tokens"]) <= 0:
            raise ValueError(f"{where} — нулевая длительность или число токенов")
        runs[name][turn] = row
    for name, rows in runs.items():
        if rows.keys() != TURNS:
            raise ValueError(f"{name} — пропущены вопросы {sorted(TURNS - rows.keys())}")
        for field in ("run_ready_s", "run_end_s"):
            if len({row[field] for row in rows.values()}) != 1:
                raise ValueError(f"{name} — разные значения {field}")
        # У длительности каждого ответа точность 1 мс. Между ответами есть паузы.
        elapsed = sum(row["elapsed_turn_s"] for row in rows.values())
        if rows[1]["run_ready_s"] + elapsed > rows[1]["run_end_s"] + Decimal("0.011"):
            raise ValueError(f"{name} — итоговое время меньше суммы этапов")
    return runs


def totals(rows):
    # run_end_s уже включает запуск. В каждой строке повторяется одна и та же отметка.
    return {
        "total": rows[1]["run_end_s"],
        "input": sum(r["new_prompt_tokens"] for r in rows.values()),
        "output": sum(r["output_tokens"] for r in rows.values()),
        "prompt": sum(r["prompt_ms"] for r in rows.values()) / 1000,
        "decode": sum(r["decode_ms"] for r in rows.values()) / 1000,
        "third": rows[3]["elapsed_turn_s"],
        "third_prompt": rows[3]["prompt_ms"] / 1000,
    }


def fmt(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def report(runs):
    data = {name: totals(rows) for name, rows in runs.items()}
    averages = {}
    for group, names in GROUPS.items():
        samples = [data[name] for name in names]
        for key in ("input", "output"):
            if len({s[key] for s in samples}) != 1:
                raise ValueError(f"{group} — разные суммы токенов в запусках ({key})")
        averages[group] = {key: mean(s[key] for s in samples) for key in samples[0]}
    if len({d["output"] for d in data.values()}) != 1:
        raise ValueError("разные суммы выходных токенов в A и B")
    print("Сверены номера и флаги совпадений в CSV. Исходных текстов в таблице нет.")
    print("Запуск | ответов | вход | выход | ввод, с | генерация, с | всего, с")
    for name, s in data.items():
        print(f"{name:6} | {len(runs[name]):7} | {s['input']:4} | {s['output']:5} |"
              f" {fmt(s['prompt']):>7} | {fmt(s['decode']):>12} | {fmt(s['total']):>8}")
    for group, s in averages.items():
        minutes, seconds = divmod(round(s["total"]), 60)
        print(f"{group} в среднем — {fmt(s['total'], 5)} с ({minutes} мин {seconds:02} с). "
              f"Вопрос 3 — {fmt(s['third'], 2)} с, из них ввод {fmt(s['third_prompt'], 2)} с.")
    a, b = averages["A"], averages["B"]
    saved = a["total"] - b["total"]
    prompt_saved = a["prompt"] - b["prompt"]
    print(f"Отношение средних A/B — {fmt(a['total'] / b['total'], 4)}.")
    print(f"Экономия — {fmt(saved, 5)} с, из них на обработке входа {fmt(prompt_saved, 5)} с.")
    if saved > 0:
        print(f"Доля обработки входа в экономии — {fmt(100 * prompt_saved / saved, 1)} %.")


if __name__ == "__main__":
    try:
        with Path(__file__).with_name("results.csv").open(encoding="utf-8", newline="") as file:
            report(read_runs(file))
    except (OSError, ValueError, csv.Error) as error:
        raise SystemExit(f"Проверка не пройдена. {error}") from error
