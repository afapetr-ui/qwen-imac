"""Device check, exact read-only GGUF pair and one local session at a time."""
import contextlib
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import stat
import subprocess
import sys
import tempfile
import threading
import time

from prefetch import SHARDS

DIGESTS = (
    "f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406",
    "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
)
BASE = (Path(sys.executable) if getattr(sys, "frozen", False) else Path(__file__)).resolve().parent
SERVER = BASE / "bin" / "llama-server"


def sysctl(key):
    return subprocess.check_output(["/usr/sbin/sysctl", "-n", key], text=True, timeout=4).strip()


def platform_check():
    if sys.version_info < (3, 9):
        raise RuntimeError("Нужен Python 3.9 или новее.")
    if sys.platform != "darwin" or platform.machine() != "x86_64":
        raise RuntimeError("Эта сборка предназначена для macOS на процессоре Intel.")
    if int(platform.mac_ver()[0].split(".")[0]) < 15 or os.sysconf("SC_PAGE_SIZE") != 4096:
        raise RuntimeError("Требуется macOS 15 или новее и страницы памяти по 4 КиБ.")
    flags = set((sysctl("machdep.cpu.features") + " " + sysctl("machdep.cpu.leaf7_features")).upper().split())
    missing = {"AVX2", "F16C", "FMA", "SSE4.2"} - flags
    if missing or "INTEL" not in sysctl("machdep.cpu.brand_string").upper():
        raise RuntimeError("Проверьте процессор Intel и поддержку AVX2, F16C, FMA, SSE4.2.")
    if sysctl("kern.memorystatus_vm_pressure_level") != "1":
        raise RuntimeError("Сейчас не хватает свободной памяти. Завершите другие тяжёлые задачи.")


def identity(st, size):
    if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid()
            or stat.S_IMODE(st.st_mode) != 0o600 or st.st_nlink != 1):
        raise ValueError("Обе части GGUF должны быть обычными файлами пользователя без ссылок, с правами 600.")
    if st.st_size != size:
        raise ValueError(f"Размер части GGUF не совпал. Ожидалось {size} байт.")
    return ":".join(str(n) for n in
                    (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))


def file_pins(model):
    if model.name != SHARDS[0][0]:
        raise ValueError("Укажите первую часть модели " + SHARDS[0][0])
    return tuple(identity(model.with_name(name).lstat(), size) for name, size in SHARDS)


def checked_model(model, force=False):
    """Reuse a previous full digest check only while both private files stay identical."""
    directory = Path.home() / "Library" / "Caches" / "qwen-imac-verified"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError("Папка кеша контрольных сумм должна быть личной.")
    receipt = directory / "pair-v1.sha256"
    pins = file_pins(model)
    record = "\n".join((*DIGESTS, *pins)) + "\n"
    if not force:
        try:
            st = receipt.lstat()
            if (stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid() and st.st_nlink == 1
                    and st.st_mode & 0o077 == 0 and st.st_size == len(record)
                    and receipt.read_text(encoding="ascii") == record):
                print("Веса не менялись со времени проверки SHA-256.", file=sys.stderr)
                return pins
        except (OSError, UnicodeError):
            pass
    if verify(model) != pins:
        raise RuntimeError("Файлы изменились во время проверки.")
    with tempfile.NamedTemporaryFile(dir=directory, mode="w", delete=False, encoding="ascii") as f:
        f.write(record)
    os.replace(f.name, receipt)
    return pins


def verify(model):
    pins = file_pins(model)
    for idx, ((name, size), expected) in enumerate(zip(SHARDS, DIGESTS)):
        print(f"Проверяю SHA-256, часть {idx+1} из 2…", file=sys.stderr, flush=True)
        path = model.with_name(name)
        flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
        with os.fdopen(os.open(path, flags), "rb", buffering=0) as f:
            if identity(os.fstat(f.fileno()), size) != pins[idx]:
                raise RuntimeError("Файл модели заменён перед открытием.")
            if sys.platform == "darwin":
                fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(4 * 2**20), b""):
                digest.update(chunk)
            if identity(os.fstat(f.fileno()), size) != pins[idx] or file_pins(model) != pins:
                raise RuntimeError("Файлы изменились во время проверки.")
            if digest.hexdigest() != expected:
                raise ValueError(f"У части {idx+1} другая контрольная сумма. Запуск отменён.")
    return pins


@contextlib.contextmanager
def exclusive():
    # macOS supplies a per-user temporary directory. Never lock the GGUF itself here.
    lock_dir = Path(os.confstr("CS_DARWIN_USER_TEMP_DIR") if "CS_DARWIN_USER_TEMP_DIR" in os.confstr_names
                    else tempfile.gettempdir()) / f"qwen-imac-{os.getuid()}"
    lock_dir.mkdir(mode=0o700, exist_ok=True)
    info = lock_dir.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) & 0o077):
        raise RuntimeError("Каталог блокировки должен быть личным.")
    fd = os.open(lock_dir / "session.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Другой сеанс Qwen уже запущен.") from exc
        yield
    finally:
        os.close(fd)


class Guard:
    """Monitor only the child started by this session."""
    def __init__(self, proc):
        self.child = proc
        self.stop = threading.Event()
        self.peak = 0
        self.reason = ""
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def watch(self):
        try:
            get_usage = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
            usage = (ctypes.c_uint64 * 48)()
            check = 0
            while not self.stop.wait(0.1) and self.child.poll() is None:
                if not get_usage(self.child.pid, 4, ctypes.byref(usage)):
                    self.peak = max(self.peak, usage[8] / 2**20)
                    if self.peak > 3830:
                        self.reason = "Процесс модели превысил порог 3830 МиБ RSS."
                        break
                if time.monotonic() >= check:
                    if sysctl("kern.memorystatus_vm_pressure_level") != "1":
                        self.reason = "Система сообщила о нехватке памяти."
                        break
                    check = time.monotonic() + 3
        except Exception:
            self.reason = "Не удалось измерить память процесса."
        if self.reason and self.child.poll() is None:
            self.child.terminate()

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=5)
        return round(self.peak, 2)
