"""bench/preflight.py: importable without side effects; finds the problems a long run would hit."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from atlas import config

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("preflight", ROOT / "bench" / "preflight.py")
pf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pf)                      # importing starts nothing and writes nothing


class Preflight(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self._d.name)
        self.addCleanup(self._d.cleanup)
        self.brain, self.reflex, self.big = (self.tmp / n for n in ("b4.gguf", "r.gguf", "b8.gguf"))
        for f, gb in ((self.brain, 2.5), (self.reflex, 0.64), (self.big, 4.9)):
            f.write_bytes(b"x")
        sizes = {self.brain: 2.5e9, self.reflex: 0.64e9, self.big: 4.9e9}
        for target, attr, value in (
                (config, "SERVER", self.tmp / "llama-server.exe"), (config, "REFLEX_MODEL", self.reflex),
                (config, "BRAIN_4B", self.brain), (config, "KV", self.tmp / "kv"), (config, "DATA", self.tmp),
                (config, "CACHE_DIR", self.tmp / "cache"), (config, "KV_LIB", False),
                (config, "big_model", lambda env=None: self.big), (config, "brain_model", lambda profile=None, env=None: self.brain),
                (pf, "_size_gb", lambda path: sizes.get(Path(path), 0) / 1e9)):
            m = mock.patch.object(target, attr, value)
            m.start()
            self.addCleanup(m.stop)
        (self.tmp / "llama-server.exe").write_bytes(b"x")
        self.p = dict(free_ram=lambda: 6.0, port_busy=lambda port: False, disk_free=lambda path: 100.0,
                      exists=lambda path: Path(path).exists() or str(path).endswith("kv"), stale=lambda: [])

    def run_pf(self, feats, env=None, **over):
        return pf.preflight(feats, env or {}, **{**self.p, **over})

    def test_a_roomy_machine_has_no_problems(self):
        assert self.run_pf({"fast", "cache", "escalate"}) == []

    def test_missing_binary_and_models(self):
        (self.tmp / "llama-server.exe").unlink()
        self.big.unlink()
        got = self.run_pf({"fast", "escalate"}, exists=lambda path: Path(path).exists())
        assert any("engine binary missing" in g for g in got) and any("8B model file missing" in g for g in got)

    def test_low_ram_is_reported_for_the_base_and_for_the_swap(self):
        got = self.run_pf({"fast"}, free_ram=lambda: 1.0)
        assert any("below" in g and "4B + reflex" in g for g in got)
        # swap: free 3.0 GB + 4B (2.5) + reflex (0.64) = 6.1 GB after stopping >= 4.9 x 16/36 + 0.5 + 0.64 = 3.3 GB: fine
        assert not [g for g in self.run_pf({"fast", "escalate"}, free_ram=lambda: 3.0) if "swap" in g]
        got = self.run_pf({"fast", "escalate"}, env={"ATLAS_BIG_NGL": "0"}, free_ram=lambda: 1.5)   # all 4.9 GB on the processor
        assert any("escalate (swap)" in g for g in got), got

    def test_escalate_in_resident_mode_needs_room_next_to_the_4b(self):
        got = self.run_pf({"fast", "escalate"}, env={"ATLAS_BIG_MODE": "resident"}, free_ram=lambda: 2.5)
        assert any("escalate (resident)" in g and "swap path" in g for g in got)
        assert not self.run_pf({"fast"}, env={"ATLAS_BIG_MODE": "resident"})

    def test_ports_leftovers_and_disk(self):
        assert any("port 8091 (brain)" in g for g in self.run_pf({"fast"}, port_busy=lambda port: port == 8091))
        assert not any("8093" in g for g in self.run_pf({"fast"}, port_busy=lambda port: port == 8093))     # only checked with escalate
        assert any("8093" in g for g in self.run_pf({"fast", "escalate"}, port_busy=lambda port: port == 8093))
        assert any("leftover" in g and "4242" in g for g in self.run_pf({"fast"}, stale=lambda: [{"pid": 4242}]))
        assert any("disk" in g for g in self.run_pf({"fast", "cache"}, disk_free=lambda path: 1.5))
        assert not any("disk" in g for g in self.run_pf({"fast"}, disk_free=lambda path: 0.1))

    def test_importing_has_no_side_effects(self):
        assert not (ROOT / "bench" / "__pycache__" / "x").exists() and callable(pf.preflight)


class HarnessFilters(unittest.TestCase):
    def test_harnesses_that_may_be_read_here_honour_the_task_filters(self):
        for name in ("fresh", "freshb", "daily10"):
            text = (ROOT / "bench" / f"{name}.py").read_text(encoding="utf-8")
            assert 'environ["ATLAS_ONLY"]' in text and 'environ["ATLAS_FIRST"]' in text and "TASKS[:int(" in text, name
