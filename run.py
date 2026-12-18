"""Qwen4 на Intel Mac. Локальная сборка с пятью или восемью экспертами."""
import argparse
import http.client
import json
import sys
import machine
import prefetch
import rawfocus
import re
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager

from example import Archive, SYSTEM, dialogue, prepare


class LocalHTTP(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.host)


def query(address, payload=None):
    client = LocalHTTP(address, timeout=2 if payload is None else 600)
    try:
        headers = {"Host": "localhost", "Content-Type": "application/json"}
        if payload is None:
            client.request("GET", "/health", headers=headers)
        else:
            client.request("POST", "/v1/chat/completions",
                           json.dumps(payload, ensure_ascii=False).encode(), headers)
        response = client.getresponse()
        data = response.read()
        if response.status != 200:
            if payload is None and response.status == 503:
                return False
            raise RuntimeError(f"HTTP {response.status}: {data[:500].decode(errors='replace')}")
        return json.loads(data)
    finally:
        client.close()


def engine_settings(args, address, pins):
    cmd = [str(args.server), "-m", str(args.model), "--alias", "qwen-local",
           "--host", address, "--offline", "--device", "none", "-ngl", "0",
           "--no-mmproj", "--fit", "off", "-c", "4096", "-b", "384", "-ub", "384",
           "-np", "1", "-t", "4", "-tb", str(args.batch_threads),
           "--cache-ram", "0", "--no-warmup", "--no-agent", "--no-ui-mcp-proxy",
           "--no-ui", "--no-slots", "--reasoning", "off", "--reasoning-budget", "0",
           "--load-mode", "mmap", "--lazy-mode", "on", "--poll", "0",
           "--poll-batch", "0", "--threads-http", "2", "--ctx-checkpoints", "0",
           "-lv", "4", "--jinja", "--chat-template-file", str(machine.BASE / "brief.jinja")]
    env = dict(HOME=str(Path.home()), PATH="/usr/bin:/bin", TMPDIR=str(Path(address).parent),
               LC_CTYPE="UTF-8", VECLIB_MAXIMUM_THREADS="4", HF_HUB_OFFLINE="1",
               PA_ACTIVE="1", PA_CAP="1", PA_QWEN8="1", QWEN_PIN_1=pins[0], QWEN_PIN_2=pins[1])
    if args.profile == "fast":
        cmd.extend(["--override-kv", "qwen4exp.expert_used_count=int:5"])
        env["PA83_MASS"] = "8"
    return cmd, env


def engine_checks(log, fast):
    expected = ["pa_window: 121 lazy ranges retained", "pa_window: enabled on CPU",
                "pa_cap: 120 expert tensors validated", "pa83 route: active=" + ("5" if fast else "8")]
    if fast:
        expected.append("pa83 graph: active=5 denominator=8")
    missing = [s for s in expected if s not in log]
    if missing or "pa_cap: safety stop" in log:
        raise RuntimeError("Движок не подтвердил профиль. " + ", ".join(missing))
    return {"experts": 5 if fast else 8, "tensors": 120, "lazy_ranges": 121,
            "slices4": "slices=4" in log}


@contextmanager
def server(args):
    machine.platform_check()
    if not Path(args.server).is_file():
        raise RuntimeError("Отсутствует bin/llama-server. Установите готовую сборку или запустите build.sh.")
    with machine.exclusive(), tempfile.TemporaryDirectory(prefix="qw-", dir="/tmp") as directory:
        then = time.monotonic()
        pins = machine.checked_model(args.model)
        address = directory + "/q.sock"
        cmd, env = engine_settings(args, address, pins)
        args.validation_s = round(time.monotonic()-then, 3)
        print("Обе части проверены. Запускаю Qwen…", file=sys.stderr, flush=True)
        if machine.file_pins(args.model) != pins:
            raise RuntimeError("Файлы модели изменились после проверки.")
        with tempfile.TemporaryFile(dir=directory) as log:
            proc = guard = None
            start = time.monotonic()
            reader = prefetch.start(args.model)
            try:
                proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=log, cwd=directory)
                guard = machine.Guard(proc)
                while time.monotonic() - start < 300:
                    if proc.poll() is not None:
                        raise RuntimeError(f"Движок остановлен. Код {proc.returncode}.")
                    try:
                        if Path(address).exists() and query(address):
                            break
                    except (OSError, http.client.HTTPException):
                        pass
                    time.sleep(0.12)
                else:
                    raise TimeoutError("Сервер не ответил за 300 секунд")
                yield address, start
            finally:
                reader_info = reader.finish()
                peak = guard.finish() if guard is not None else 0
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                if guard is not None and guard.reason:
                    raise RuntimeError(guard.reason)
            log.seek(0)
            report = engine_checks(log.read().decode(errors="replace"), args.profile == "fast")
            if machine.file_pins(args.model) != pins:
                raise RuntimeError("После запуска изменились параметры файлов модели.")
            args.metrics = dict(report, validation_s=args.validation_s, peak_rss_mib=peak,
                                prefetch_mib=reader_info["read_mib"], prefetch_status=reader_info["reason"])


def standalone(history, question, compact):
    """Keep the full wording and day when a lookup has no dialogue history."""
    info = history.append({"role": "user", "content": question})
    messages = history.messages if compact else history.source
    payload = {"messages": [m.copy() for m in messages]}
    if (compact and info["mode"] == "row" and question.endswith("Только цифра.")
            and re.search(r"\bзал\s+\d\s*[,;]", messages[-1]["content"], re.I)):
        payload["grammar"] = "root ::= [0-9]"
    return payload


def run(args):
    cases = dialogue()
    if args.quick:
        cases = cases[2:3]
    history = rawfocus.Archive() if args.quick else Archive()
    history.append({"role": "system", "content": SYSTEM})
    records = []
    with server(args) as (addr, start):
        ready = time.monotonic() - start
        for step, (question, expected) in enumerate(cases, 1):
            t0 = time.monotonic()
            make_request = standalone if args.quick else prepare
            payload = make_request(history, question, args.mode == "compact")
            payload.update(model="qwen-local", max_tokens=26, temperature=0, seed=42,
                           stream=False, cache_prompt=not args.quick)
            data = query(addr, payload)
            end = time.monotonic()
            choice = data["choices"][0]
            answer = choice["message"]["content"]
            history.append({"role": "assistant", "content": answer})
            timing = data["timings"]
            ok = (answer.strip() == expected and choice["finish_reason"] == "stop"
                  and not data.get("truncated", False))
            row = dict(step=step, answer=answer.strip(), expected=expected, ok=ok,
                       new_tokens=timing["prompt_n"], out_tokens=timing["predicted_n"],
                       prompt_ms=timing["prompt_ms"], decode_ms=timing["predicted_ms"],
                       elapsed_s=round(end - t0, 4))
            records.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    summary = dict(mode=args.mode, quick=args.quick, batch_threads=args.batch_threads,
                   matches=sum(r["ok"] for r in records), questions=len(cases),
                   new_tokens=sum(r["new_tokens"] for r in records),
                   out_tokens=sum(r["out_tokens"] for r in records),
                   prompt_s=round(sum(r["prompt_ms"] for r in records) / 1000, 4),
                   startup_s=round(ready, 4), total_s=round(end - start, 4))
    summary.update(getattr(args, "metrics", {}))
    print(json.dumps(summary), flush=True)
    return 0 if summary["matches"] == len(cases) else 1


def interactive(args):
    """Ordinary questions keep the complete text. Do not force benchmark grammar."""
    turns = []
    with server(args) as (addr, _):
        print("Qwen готова. /clear начинает новый разговор, /exit завершает сеанс.")
        while True:
            try:
                q = input("Вы › ").strip()
            except EOFError:
                break
            if q == "/exit":
                break
            if q == "/clear":
                turns.clear()
                continue
            if not q:
                continue
            msg = {"role":"user", "content":q}
            result = query(addr, dict(model="qwen-local", messages=turns+[msg], temperature=0,
                                      seed=42, max_tokens=256, stream=False, cache_prompt=True))
            choice = result["choices"][0]
            answer = choice["message"]["content"]
            print("Qwen ›", answer.strip())
            if choice["finish_reason"] != "stop" or result.get("truncated"):
                print("Достигнут лимит. Уточните вопрос или начните новый диалог командой /clear.")
            turns.extend((msg, {"role":"assistant", "content":answer}))
    return 0


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, default=machine.BASE/"models"/prefetch.SHARDS[0][0],
                     help="Первая часть GGUF либо папка с двумя частями")
    cli.add_argument("--mode", choices=["full", "compact"], default="compact")
    cli.add_argument("--profile", choices=["fast", "eight"], default="fast")
    cli.add_argument("--batch-threads", type=int, default=6, choices=(4, 6))
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true", help="Один вопрос о седьмой группе")
    group.add_argument("--chat", action="store_true", help="Личный диалог с полным текстом")
    group.add_argument("--verify", action="store_true", help="Проверить комплект без запуска модели")
    args = cli.parse_args()
    args.server = str(machine.SERVER)
    args.model = args.model.expanduser().absolute()
    if args.model.is_dir():
        args.model /= prefetch.SHARDS[0][0]
    if args.verify:
        machine.platform_check()
        with machine.exclusive():
            machine.checked_model(args.model, force=True)
            subprocess.run([args.server, "--version"], check=True)
        print("Проверены CPU, обе части модели и запуск движка.")
        return 0
    return interactive(args) if args.chat else run(args)


if __name__ == "__main__":
    import signal
    def stop(*_):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, http.client.HTTPException) as exc:
        raise SystemExit(f"Остановка. {exc}") from exc
