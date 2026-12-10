"""bench/plain_qwen.py (experiment 1a, plain Qwen baseline): prompt, parsing, path safety, truncation, continuation, result rows.
Everything runs against a fake engine; no model is started and no bench script is run."""
import importlib.util
import json
import tempfile
import types
import unittest
from pathlib import Path

from atlas.engine import Completion, ContextOverflow

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("plain_qwen", ROOT / "bench" / "plain_qwen.py")
pq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pq)                       # importing starts nothing

# the fields bench/score_freshc.py reads from a row
SCORE_FIELDS = ("id", "ok", "strict", "n_passed", "n_checks", "seconds", "verified", "not_verified")


class FakeEngine:
    def __init__(self, replies, ctx=None, per_char=0.25):
        self.replies, self.ctx, self.per_char = list(replies), ctx, per_char
        self.prompts, self.args = [], ["-c", "8192"]

    def slot_ctx(self):
        return self.ctx

    def count_tokens(self, prompt):
        return int(len(prompt) * self.per_char)

    def complete(self, prompt, n_predict=512, schema=None):
        self.prompts.append((prompt, n_predict))
        r = self.replies.pop(0)
        if isinstance(r, Completion):
            return r
        return Completion(r, 10, len(r) // 4, 0.1, {}, "eos", False, 10, n_predict)


def comp(text, hit=False, truncated=False, n=100):
    return Completion(text, 10, n if hit else 5, 0.1, {}, "limit" if hit else "eos", truncated, 10, n)


FILES = [("notes.md", "Price is 49 euro.\n"), ("code_spec.md", "Return the sum.\n")]


class Prompt(unittest.TestCase):
    def test_contains_request_and_every_file_in_full(self):
        p = pq.build_prompt(FILES, "write the post please")
        self.assertIn("write the post please", p)
        for name, text in FILES:
            self.assertIn(f"----- file: {name} -----", p)
            self.assertIn(text, p)
        self.assertIn("=== FILE: <relative path> ===", p)
        self.assertIn("=== ANSWER ===", p)
        self.assertIn("<think>\n\n</think>", p)              # chat format with thinking off
        self.assertLess(p.index("notes.md"), p.index("write the post please"))   # files first: shared cached beginning

    def test_fit_keeps_everything_when_it_fits(self):
        e = FakeEngine([], ctx=8192)
        prompt, frac, note = pq.fit_prompt(e, FILES, "req", 2048)
        self.assertEqual((frac, note), (1.0, ""))
        self.assertEqual(prompt, pq.build_prompt(FILES, "req"))

    def test_truncation_cuts_every_file_by_the_same_share_and_says_so(self):
        big = [("a.md", "A" * 20000), ("b.md", "B" * 10000)]
        e = FakeEngine([], ctx=8192)
        prompt, frac, note = pq.fit_prompt(e, big, "req", 2048)
        self.assertLess(frac, 1.0)
        self.assertGreater(frac, 0.0)
        self.assertIn("cut to", note)
        self.assertLessEqual(e.count_tokens(prompt), 8192 - 16 - 2048)
        self.assertAlmostEqual(prompt.count("A") / 2, prompt.count("B"), delta=2)     # same share of each
        self.assertIn(pq.CUT_MARK.strip(), prompt)
        # the next-larger step would not have fit (the biggest share that fits is used)
        nxt = round(frac + 0.05, 2)
        if nxt <= 1.0:
            self.assertGreater(e.count_tokens(pq.build_prompt(big, "req", nxt)), 8192 - 16 - 2048)

    def test_request_alone_too_big_is_an_overflow(self):
        e = FakeEngine([], ctx=300)
        with self.assertRaises(ContextOverflow):
            pq.fit_prompt(e, FILES, "x" * 5000, 100)


class Parsing(unittest.TestCase):
    def test_files_and_answer(self):
        r = "=== FILE: out/a.md ===\nHello\nWorld\n=== END FILE ===\n=== FILE: code/x.py ===\ndef f():\n    return 1\n=== END FILE ===\n=== ANSWER ===\nDone.\nTwo lines."
        files, answer, notes = pq.parse_reply(r)
        self.assertEqual(files, {"out/a.md": "Hello\nWorld\n", "code/x.py": "def f():\n    return 1\n"})
        self.assertEqual(answer, "Done.\nTwo lines.")
        self.assertEqual(notes, [])

    def test_missing_end_stops_at_next_block_or_end_of_reply(self):
        files, _, notes = pq.parse_reply("=== FILE: a.md ===\nfirst\n=== FILE: b.md ===\nsecond")
        self.assertEqual(files, {"a.md": "first\n", "b.md": "second\n"})
        self.assertEqual(sum("no END FILE" in n for n in notes), 2)

    def test_wrapper_code_fence_removed_inner_fences_kept(self):
        r = "=== FILE: m.py ===\n```python\nx = 1\n```\n=== END FILE ===\n=== FILE: d.md ===\nText\n```bash\nls\n```\nMore\n=== END FILE ==="
        files, _, _ = pq.parse_reply(r)
        self.assertEqual(files["m.py"], "x = 1\n")
        self.assertEqual(files["d.md"], "Text\n```bash\nls\n```\nMore\n")

    def test_markdown_wrapper_with_inner_fences(self):
        r = "=== FILE: d.md ===\n```markdown\n# T\n```py\nx\n```\nend\n```\n=== END FILE ==="
        self.assertEqual(pq.parse_reply(r)[0]["d.md"], "# T\n```py\nx\n```\nend\n")

    def test_document_that_starts_and_ends_with_code_blocks_is_kept(self):
        body = "```py\na\n```\ntext\n```py\nb\n```"
        self.assertEqual(pq.parse_reply(f"=== FILE: d.md ===\n{body}\n=== END FILE ===")[0]["d.md"], body + "\n")

    def test_duplicate_path_last_wins(self):
        files, _, notes = pq.parse_reply("=== FILE: a.md ===\none\n=== END FILE ===\n=== FILE: a.md ===\ntwo\n=== END FILE ===")
        self.assertEqual(files, {"a.md": "two\n"})
        self.assertTrue(any("twice" in n for n in notes))

    def test_no_markers_whole_reply_is_the_answer(self):
        files, answer, notes = pq.parse_reply("Sure, here you go.")
        self.assertEqual((files, answer), ({}, "Sure, here you go."))
        self.assertTrue(notes)

    def test_preamble_ignored_and_header_variants(self):
        files, _, _ = pq.parse_reply("Okay!\n=== file: `out/a.md` ===\nx\n=== end file ===")
        self.assertEqual(files, {"out/a.md": "x\n"})

    def test_equals_signs_inside_content_are_content(self):
        files, _, _ = pq.parse_reply("=== FILE: a.md ===\nTitle\n=====\nbody\n=== END FILE ===")
        self.assertEqual(files["a.md"], "Title\n=====\nbody\n")


class PathSafety(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._d.cleanup)
        self.ws = Path(self._d.name) / "ws"
        self.ws.mkdir()

    def test_bad_paths_rejected(self):
        for bad in ("../x.md", "a/../../x.md", "/etc/x", "C:/x.md", "C:\\x.md", "..\\x", "", "a//b", "dir/", "a\x00b"):
            self.assertIsNone(pq.safe_path(self.ws, bad), bad)

    def test_good_paths(self):
        self.assertEqual(pq.safe_path(self.ws, "out/a.md"), self.ws / "out" / "a.md")
        self.assertEqual(pq.safe_path(self.ws, "./out\\a.md"), self.ws / "out" / "a.md")

    def test_write_files_writes_inside_and_reports_rejected(self):
        written, notes = pq.write_files(self.ws, {"out/a.md": "A\n", "../evil.md": "E\n", "/abs.md": "E\n"})
        self.assertEqual(written, ["out/a.md"])
        self.assertEqual((self.ws / "out" / "a.md").read_text(encoding="utf-8"), "A\n")
        self.assertFalse((self.ws.parent / "evil.md").exists())
        self.assertEqual(len(notes), 2)


class Continuation(unittest.TestCase):
    def test_complete_reply_one_call(self):
        e = FakeEngine([comp("=== ANSWER ===\nok")])
        text, read, wrote, calls, notes = pq.ask(e, "p", 100)
        self.assertEqual((calls, len(e.prompts), notes), (1, 1, []))

    def test_cut_off_not_looping_is_continued_once(self):
        e = FakeEngine([comp("=== FILE: a.md ===\nstart ", hit=True), comp("end\n=== END FILE ===")])
        text, read, wrote, calls, notes = pq.ask(e, "PROMPT", 100)
        self.assertEqual(calls, 2)
        self.assertEqual(e.prompts[1][0], "PROMPT=== FILE: a.md ===\nstart ")      # carries on from where it stopped
        self.assertTrue(text.endswith("end\n=== END FILE ==="))
        self.assertEqual(wrote, 100 + 5)
        self.assertTrue(notes)

    def test_never_more_than_one_continuation(self):
        e = FakeEngine([comp("a b c d e f", hit=True), comp("g h i", hit=True), comp("never")])
        self.assertEqual(pq.ask(e, "p", 100)[3], 2)
        self.assertEqual(len(e.prompts), 2)

    def test_looping_reply_is_not_continued(self):
        e = FakeEngine([comp("intro\n" + "same line again\n" * 30, hit=True)])
        text, _, _, calls, notes = pq.ask(e, "p", 100)
        self.assertEqual((calls, len(e.prompts)), (1, 1))
        self.assertTrue(any("loop" in n for n in notes))

    def test_window_cut_not_continued(self):
        e = FakeEngine([comp("some words", hit=True, truncated=True)])
        self.assertEqual(pq.ask(e, "p", 100)[3], 1)

    def test_continuation_failure_keeps_first_part(self):
        class Boom(FakeEngine):
            def complete(self, prompt, n_predict=512, schema=None):
                if self.prompts:
                    raise ContextOverflow(8000, 100, 8192)
                return super().complete(prompt, n_predict)
        e = Boom([comp("first part", hit=True)])
        text, _, _, calls, notes = pq.ask(e, "p", 100)
        self.assertEqual((text, calls), ("first part", 1))
        self.assertTrue(any("skipped" in n for n in notes))


class FakeChecks:
    """A stand-in for <set>_checks.py."""
    FILE_TASKS = {"T1": lambda ws: [] if (Path(ws) / "out" / "a.md").exists() else ["a.md missing"]}

    @staticmethod
    def score(tid, ws):
        ok = (Path(ws) / "out" / "a.md").exists()
        return {"pass": ok, "n_checks": 3, "n_passed": 3 if ok else 1, "why": [] if ok else ["a.md missing"]}

    @staticmethod
    def loose(tid, ws):
        return (Path(ws) / "out" / "a.md").exists()


class Rows(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._d.cleanup)
        self.ws = Path(self._d.name)

    def run_one(self, replies, set_name="freshc1", mod=FakeChecks, ctx=8192, tid="T1"):
        e = FakeEngine(replies, ctx=ctx)
        return e, pq.run_task(e, set_name, mod, self.ws, FILES, tid, "content", "write it", 100)

    def test_row_has_the_fields_score_freshc_reads_and_the_atlas_row_format(self):
        _, row = self.run_one(["=== FILE: out/a.md ===\nHi\n=== END FILE ==="])
        for k in SCORE_FIELDS + ("category", "calls", "ai_read", "ai_wrote", "strict_why", "answer", "gate", "check"):
            self.assertIn(k, row)
        self.assertTrue(row["strict"])
        self.assertIs(row["ok"], True)                       # plain Qwen never says "not verified"
        self.assertIsNone(row["verified"])
        self.assertEqual((row["n_checks"], row["n_passed"], row["calls"]), (3, 3, 1))
        self.assertEqual(row["files_written"], ["out/a.md"])
        self.assertFalse(row["truncated"])
        json.dumps(row)                                      # serialisable
        self.assertEqual((self.ws / "out" / "a.md").read_text(encoding="utf-8"), "Hi\n")

    def test_failing_task_is_a_strict_fail_not_an_error(self):
        _, row = self.run_one(["I cannot do that."])
        self.assertFalse(row["strict"])
        self.assertIs(row["ok"], True)
        self.assertEqual((row["n_checks"], row["n_passed"]), (3, 1))
        self.assertEqual(row["strict_why"], ["a.md missing"])

    def test_engine_error_gives_error_row_and_is_still_scored(self):
        class Dead(FakeEngine):
            def complete(self, *a, **k):
                raise RuntimeError("engine died")
        row = pq.run_task(Dead([], ctx=8192), "freshc1", FakeChecks, self.ws, FILES, "T1", "c", "r", 100)
        self.assertEqual(row["gate"], "error")
        self.assertIs(row["ok"], False)
        self.assertIn("engine died", row["error"])
        self.assertFalse(row["strict"])

    def test_truncation_recorded_in_row(self):
        big = [("a.md", "A" * 40000)]
        e = FakeEngine(["=== ANSWER ===\nx"], ctx=8192)
        row = pq.run_task(e, "freshc1", FakeChecks, self.ws, big, "T1", "c", "r", 100)
        self.assertIs(row["truncated"], True)
        self.assertLess(row["kept_share"], 1.0)
        self.assertTrue(any("cut to" in n for n in row["notes"]))

    def test_fresh_style_set_uses_file_tasks_and_unknown_task_has_a_reason(self):
        mod = types.SimpleNamespace(FILE_TASKS=FakeChecks.FILE_TASKS)
        _, row = self.run_one(["=== FILE: out/a.md ===\nx\n=== END FILE ==="], set_name="fresh", mod=mod)
        self.assertTrue(row["strict"])
        self.assertNotIn("n_checks", row)                    # the fresh/freshb/daily10 harnesses record none either
        _, row = self.run_one(["x"], set_name="daily10", mod=mod, tid="T4a")
        self.assertFalse(row["strict"])
        self.assertIn("no tools", row["strict_why"][0])

    def test_crashing_checker_never_hides_a_result(self):
        mod = types.SimpleNamespace(score=lambda t, w: 1 / 0)
        _, row = self.run_one(["x"], mod=mod)
        self.assertFalse(row["strict"])
        self.assertIn("checker crashed", row["strict_why"][0])

    def test_summary_shape(self):
        _, row = self.run_one(["=== FILE: out/a.md ===\nHi\n=== END FILE ==="])
        s = pq.summary("x-plain", [row], 1, {"seconds": 1}, {"plain": True})
        self.assertEqual((s["strict_passed"], s["n_checks"], s["n_passed"], s["tasks_run"]), (1, 3, 3, 1))
        self.assertEqual(s["rows"], [row])
        self.assertTrue(s["plain"])


class Loading(unittest.TestCase):
    def test_load_tasks_reads_the_literal_without_running_the_harness(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            Path(d, "demo.py").write_text(
                "import sys\nraise SystemExit('must never run')\n"
                "TASKS = [('A1', 'coding', 'do x', lambda: True), ('A2', 'content', 'do y', lambda: open('nope'))]\n", encoding="utf-8")
            self.assertEqual(pq.load_tasks("demo", Path(d)), [("A1", "coding", "do x"), ("A2", "content", "do y")])

    def test_real_harnesses_yield_tasks(self):
        counts = {s: len(pq.load_tasks(s)) for s in pq.SETS}
        self.assertTrue(all(n >= 10 for n in counts.values()), counts)
        for s in pq.SETS:
            for tid, cat, req in pq.load_tasks(s):
                self.assertTrue(tid and cat and len(req) > 10)

    def test_every_set_has_inputs_and_a_checker_file(self):
        for s, mod in pq.SETS.items():
            self.assertTrue((ROOT / "bench" / f"{mod}.py").exists(), mod)
            self.assertTrue(any(pq.read_inputs(ROOT / "bench" / s / "inputs")), s)

    def test_select_tasks(self):
        t = [("a", "", ""), ("b", "", ""), ("c", "", "")]
        self.assertEqual(pq.select_tasks(t, {"b", "c"}, "1"), [("b", "", "")])
        self.assertEqual(len(pq.select_tasks(t, None, None)), 3)


class EngineArgs(unittest.TestCase):
    def test_one_slot_larger_window_and_layers_rederived(self):
        env = {"ATLAS_ENGINE_PROFILE": "4b-card,kv8,diet", "ATLAS_DRAFT": "off", "ATLAS_K": "1"}
        a = pq.plain_engine_args(8192, env)
        self.assertEqual(a[a.index("-c") + 1], "8192")
        self.assertEqual(a[a.index("-np") + 1], "1")
        self.assertIn("q8_0", a)
        self.assertNotIn("-md", a)
        from atlas import config
        self.assertEqual(a[a.index("-ngl") + 1], str(config.card_layers("4b", 8192, 8)))

    def test_explicit_layers_are_respected(self):
        env = {"ATLAS_ENGINE_PROFILE": "4b-card,kv8,diet", "ATLAS_DRAFT": "off", "ATLAS_K": "1", "ATLAS_BRAIN_NGL": "30"}
        a = pq.plain_engine_args(8192, env)
        self.assertEqual(a[a.index("-ngl") + 1], "30")


if __name__ == "__main__":
    unittest.main()
