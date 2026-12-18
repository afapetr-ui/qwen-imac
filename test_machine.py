"""Everything here uses tiny test files. No model is loaded."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import unittest
import os

import machine
import run


class LaunchTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.model = self.folder/"a"
        self.second = self.folder/"b"
        self.model.write_bytes(b"left")
        self.second.write_bytes(b"right")
        for path in (self.model, self.second):
            path.chmod(0o600)
        for p in (patch.object(machine, "SHARDS", (("a", 4), ("b", 5))),
                  patch.object(machine, "DIGESTS", tuple(hashlib.sha256(b).hexdigest() for b in (b"left", b"right"))),
                  patch.object(Path, "home", return_value=self.folder)):
            p.start()
            self.addCleanup(p.stop)

    def test_first_use_and_repeat(self):
        stamps = machine.checked_model(self.model)
        with patch.object(machine, "verify", side_effect=AssertionError):
            self.assertEqual(machine.checked_model(self.model), stamps)

    def test_changed_second(self):
        machine.checked_model(self.model)
        self.second.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            machine.checked_model(self.model)

    def test_different_inode(self):
        pins = machine.checked_model(self.model)
        replacement = self.folder/"another"
        replacement.write_bytes(b"left")
        replacement.chmod(0o600)
        os.replace(replacement, self.model)
        self.assertNotEqual(machine.checked_model(self.model), pins)

    def test_reject_modes(self):
        self.second.chmod(0o644)
        with self.assertRaises(ValueError):
            machine.file_pins(self.model)

    def test_reject_link(self):
        self.second.rename(self.folder/"actual")
        self.second.symlink_to("actual")
        with self.assertRaises(ValueError):
            machine.file_pins(self.model)

    def test_profiles(self):
        args = SimpleNamespace(profile="fast", server=machine.SERVER, model=self.model, batch_threads=6)
        for profile in ["fast", "eight"]:
            args.profile = profile
            cmd, env = run.engine_settings(args, "/local/q.sock", ("first", "second"))
            self.assertEqual(cmd[cmd.index("--host")+1], "/local/q.sock")
            self.assertEqual(env["QWEN_PIN_2"], "second")
            self.assertEqual("qwen4exp.expert_used_count=int:5" in cmd, profile=="fast")
            self.assertEqual(env.get("PA83_MASS"), "8" if profile=="fast" else None)
            self.assertIn("--offline", cmd)
            self.assertIn("--no-agent", cmd)

    def test_empty_log(self):
        with self.assertRaises(RuntimeError):
            run.engine_checks("", True)


if __name__ == "__main__":
    unittest.main()
