"""No real model, memory counters or OS commands are used."""
from pathlib import Path
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import prefetch as pf


class ReadAheadTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.first = Path(folder.name) / "first.gguf"
        self.second = Path(folder.name) / "second.gguf"
        self.first.write_bytes(b"A" * 65536)
        self.second.write_bytes(b"B" * 16)
        self.ready = (1, 0, 5000, 7000)
        self.platform = self.mock(pf.os, "uname", create=True,
                                  return_value=SimpleNamespace(sysname="Darwin", machine="x86_64"))
        self.snapshot = self.mock(pf, "_snapshot", return_value=self.ready)
        self.mock(pf, "SHARDS", ((self.first.name, 65536), (self.second.name, 16)))
        self.mock(pf, "RANGES", ((0, 16384), (32768, 49152)))
        self.mock(pf, "CHUNK", 4096)
        self.mock(pf, "INTERVAL", 16384)

    def mock(self, obj, attr, *args, **kwargs):
        p = patch.object(obj, attr, *args, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def read(self):
        reader = pf.start(self.first)
        if reader.thread:
            reader.thread.join(2)
            self.assertFalse(reader.thread.is_alive())
        status = reader.finish()
        self.assertEqual(status, reader.finish())
        return status

    def test_complete(self):
        status = self.read()
        self.assertEqual(status["reason"], "completed")
        self.assertEqual(status["read_mib"], round(32768 / pf.MIB, 2))
        self.assertEqual(self.first.read_bytes(), b"A" * 65536)
        self.assertEqual(self.second.read_bytes(), b"B" * 16)

    def test_low_memory(self):
        for state in [(1, 0, 100, 6143), (2, 0, 9000, 10000)]:
            self.snapshot.return_value = state
            self.assertEqual(self.read()["read_mib"], 0)

    def test_stop_during_read(self):
        for state in [(1, 1, 5000, 7000), (1, 0, 3000, 4095), (2, 0, 5000, 7000)]:
            self.snapshot.side_effect = [self.ready, state]
            status = self.read()
            self.assertEqual(status["reason"], "memory guard")
            self.assertEqual(status["read_mib"], round(16384 / pf.MIB, 2))

    def test_shards_changed(self):
        def drift():
            self.second.write_bytes(b"C" * 16)
            os.utime(self.second, (9000, 9000))
            return self.ready
        self.snapshot.side_effect = drift
        self.assertEqual(self.read()["reason"], "shards changed")

    def test_skip_mismatched_pair(self):
        self.assertEqual(pf.start(self.second).finish()["read_mib"], 0)
        self.second.write_bytes(b"wrong length")
        self.assertEqual(self.read()["read_mib"], 0)
        self.snapshot.assert_not_called()

    def test_bad_metrics(self):
        self.snapshot.side_effect = ValueError("not available")
        status = self.read()
        self.assertEqual(status["read_mib"], 0)
        self.assertNotIn("not available", status["reason"])

    def test_other_platform(self):
        self.platform.return_value = SimpleNamespace(sysname="Darwin", machine="arm64")
        self.assertEqual(self.read()["reason"], "unsupported platform")
        self.snapshot.assert_not_called()


class CountersTest(unittest.TestCase):
    def test_snapshot(self):
        sample = ("Mach Virtual Memory Statistics: (page size of 4096 bytes)\n"
                  "Pages free: 1048576.\nPages inactive: 2097152.\n"
                  "File-backed pages: 1048576.\nSwapouts: 76.\n")
        with patch.object(pf, "_output", side_effect=[sample, "1\n"]):
            self.assertEqual(pf._snapshot(), (1, 76, 4096, 6144))

    def test_real_ranges(self):
        self.assertEqual(round(sum(b - a for a, b in pf.RANGES) / pf.MIB, 2), 2019.79)
        self.assertTrue(all(0 <= a < b <= pf.SHARDS[0][1] for a, b in pf.RANGES))


if __name__ == "__main__":
    unittest.main()
