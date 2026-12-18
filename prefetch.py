"""Optional read-ahead for the two specific Qwen4 UD-Q2_K_XL shards on Intel Macs.

Call start(first_shard) only after verifying BOTH SHA-256 sums in the launcher.
No hashes are recomputed here. The release runner owns that check. No file is
modified or evicted. Failure disables read-ahead, not inference.
"""
import os
from pathlib import Path
import re
import stat
import subprocess
import threading
import time

MIB = 1 << 20
SHARDS = (
    ("Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf", 16161538144),
    ("Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf", 11520258240),
)
# Half-open byte ranges of mandatory dense weights in the first shard.
# The runtime reads routed experts and input embeddings on demand.
RANGES = ((0, 359859296), (13630637152, 14971503712), (15458295904, 15875473504))
CHUNK = 4 * MIB
INTERVAL = 256 * MIB


def _stamp(st, size):
    if not stat.S_ISREG(st.st_mode) or st.st_size != size:
        raise ValueError("incompatible shard")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _pair(model):
    if model.name != SHARDS[0][0]:
        raise ValueError("unexpected first shard")
    return tuple(_stamp(model.with_name(name).lstat(), size) for name, size in SHARDS)


def _output(*cmd):
    return subprocess.check_output(cmd, text=True, timeout=2, stderr=subprocess.DEVNULL)


def _snapshot():
    vm = _output("/usr/bin/vm_stat")
    page_size = int(re.search(r"page size of (\d+)", vm).group(1))
    pages = {k: int(v) for k, v in re.findall(r"^([^:\n]+):\s+(\d+)\.", vm, re.M)}
    pressure = int(_output("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"))

    def mib(key):
        return round(pages[key] * page_size / MIB, 2)

    # These categories overlap. The estimate is not a free-memory counter.
    free = mib("Pages free")
    estimate = free + 0.5 * min(mib("Pages inactive"), mib("File-backed pages"))
    return pressure, pages["Swapouts"], free, estimate


class _Reader:
    def __init__(self):
        self.cancel = threading.Event()
        self.stats = {"read_mib": 0, "reason": "normal demand paging", "duration_s": 0}
        self.thread = None

    def finish(self):
        """Stop once the last answer is received. Safe to repeat in finally."""
        self.cancel.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                return dict(self.stats, reason="stop requested")
        return self.stats.copy()

    def _run(self, model, pair):
        started = time.monotonic()
        try:
            pressure, swapouts, free, estimate = _snapshot()
            self.stats.update(free0_mib=free, estimate_mib=estimate)
            if self.cancel.is_set() or pressure != 1 or estimate < 6144:
                return
            remaining = int(estimate - 4096) * MIB
            buf = memoryview(bytearray(CHUNK))
            count = 0
            check_at = INTERVAL
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(model, flags), "rb", buffering=0) as src:
                def unchanged():
                    return (_stamp(os.fstat(src.fileno()), SHARDS[0][1]) == pair[0]
                            and _pair(model) == pair)

                if not unchanged():
                    self.stats["reason"] = "shards changed"
                    return
                for begin, end in RANGES:
                    src.seek(begin)
                    offset = begin
                    while offset < end:
                        if self.cancel.is_set():
                            self.stats["reason"] = "server stopped"
                            return
                        if count >= check_at:
                            pressure, now_swapouts, _, available = _snapshot()
                            if pressure != 1 or available < 4096 or now_swapouts > swapouts:
                                self.stats["reason"] = "memory guard"
                                return
                            if not unchanged():
                                self.stats["reason"] = "shards changed"
                                return
                            check_at += INTERVAL
                            continue
                        if remaining <= 0:
                            self.stats["reason"] = "read budget"
                            return
                        n = src.readinto(buf[:min(CHUNK, end - offset, remaining)])
                        if not n:
                            raise OSError("unexpected EOF")
                        count += n
                        offset += n
                        remaining -= n
                        self.stats["read_mib"] = round(count / MIB, 2)
                self.stats["reason"] = "completed" if unchanged() else "shards changed"
        except Exception as exc:
            self.stats["reason"] = "normal demand paging: " + type(exc).__name__
        finally:
            self.stats["duration_s"] = round(time.monotonic() - started, 3)


def start(model: Path):
    """Start best-effort read-ahead immediately before launching the server."""
    reader = _Reader()
    try:
        if os.name != "posix" or (os.uname().sysname, os.uname().machine) != ("Darwin", "x86_64"):
            reader.stats["reason"] = "unsupported platform"
            return reader
        path = Path(model).absolute()
        pair = _pair(path)
        thread = threading.Thread(target=reader._run, args=(path, pair), daemon=True)
        thread.start()
        reader.thread = thread
    except Exception as exc:
        reader.stats["reason"] = "normal demand paging: " + type(exc).__name__
    return reader
