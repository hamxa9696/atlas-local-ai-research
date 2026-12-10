"""Pure-function tests for the fact-fix Kaggle job. Nothing here starts a model or touches a GPU; stdlib only."""
import importlib.util
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ['ATLAS_NO_RUN'] = '1'
_spec = importlib.util.spec_from_file_location('kaggle_factfix', ROOT / 'kaggle' / 'colab' / 'kaggle_factfix.py')
ff = importlib.util.module_from_spec(_spec)
sys.modules['kaggle_factfix'] = ff
_spec.loader.exec_module(ff)
sys.path.insert(0, str(ROOT / 'kaggle' / 'colab'))
import build_oneline  # noqa: E402

PRICE = dict(key='price', label='price', type='money', num='29', cur='EUR', text='EUR 29 per user per month')
BIG = dict(key='price', label='price', type='money', num='1200', cur='EUR', text='EUR 1,200 per year')
DEADLINE = dict(key='deadline', label='deadline', type='date', d=14, m=3, y=None, text='14 March')
DEADLINE_Y = dict(key='deadline', label='deadline', type='date', d=14, m=3, y=2026, text='14 March 2026')
CITY = dict(key='location', label='location', type='phrase', phrase='Frankfurt', text='Frankfurt')
WHO = dict(key='contact', label='contact person', type='phrase', phrase='Dana Ortiz', text='Dana Ortiz')
USERS = dict(key='users', label='count', type='count', num='6', noun='users', text='6 users')
DISC = dict(key='discount', label='discount', type='percent', num='15', text='15% discount')
RULES = dict(min_words=20, max_words=80, start='Hi Sam,', end='Best regards,\nLena')

ORIGINAL = ('Hi Sam,\nThanks for your note. We can set up the pilot for 6 users. The kickoff happens in Frankfurt. '
            'Please reply by 14 March so we can book the team. Dana Ortiz will be your contact. We look forward to working with you.\n'
            'Best regards,\nLena')
MISSING = PRICE
OTHERS = [USERS, CITY, DEADLINE, WHO]
ORIG_NOPRICE = ORIGINAL


class FactMatch(unittest.TestCase):
    def test_money_formats(self):
        for t in ('It costs EUR 29 per user.', 'It costs \u20ac29 per user.', 'It costs 29 euros.', 'it costs eur29', 'Only 29 EUR a month', 'EUR 29.00', 'eur  29'):
            self.assertTrue(ff.fact_present(PRICE, t), t)

    def test_money_wrong(self):
        for t in ('EUR 290', 'EUR 2.9', 'EUR 29.5', 'USD 29', 'It costs 29 per user.', 'EUR 129', 'EUR 28'):
            self.assertFalse(ff.fact_present(PRICE, t), t)

    def test_thousands(self):
        for t in ('EUR 1,200 per year', 'EUR 1200', '1.200 euros', '\u20ac1,200'):
            self.assertTrue(ff.fact_present(BIG, t), t)
        self.assertFalse(ff.fact_present(BIG, 'EUR 12,000'))
        self.assertFalse(ff.fact_present(BIG, 'EUR 1,20'))

    def test_dates(self):
        for t in ('by 14 March', 'by March 14', 'by 14th March', 'by March 14th', 'by 14 mar.', 'by the 14th of March', 'BY 14 MARCH 2026'):
            self.assertTrue(ff.fact_present(DEADLINE, t), t)
        for t in ('2026-03-14', '14/03/2026', '14.03.2026', '14 March 2026', 'March 14, 2026'):
            self.assertTrue(ff.fact_present(DEADLINE_Y, t), t)
        for t in ('by 15 March', 'by 14 April', 'by 114 March', 'by 4 March', 'on the 14th'):
            self.assertFalse(ff.fact_present(DEADLINE, t), t)
        self.assertFalse(ff.fact_present(DEADLINE_Y, '2026-04-14'))
        self.assertFalse(ff.fact_present(DEADLINE_Y, '2027-03-14'))

    def test_phrase_case_space(self):
        self.assertTrue(ff.fact_present(CITY, 'meet in  FRANKFURT today'))
        self.assertTrue(ff.fact_present(WHO, 'ask dana\n ortiz'))
        self.assertFalse(ff.fact_present(WHO, 'ask Dana Ortega'))
        self.assertFalse(ff.fact_present(CITY, 'Frankfurter sausages'))

    def test_count_percent(self):
        self.assertTrue(ff.fact_present(USERS, 'a pilot with 6 users'))
        self.assertTrue(ff.fact_present(USERS, 'for 6 active user accounts'))
        self.assertFalse(ff.fact_present(USERS, 'a pilot with 16 users'))
        self.assertFalse(ff.fact_present(USERS, 'a pilot with 6 sites'))
        self.assertTrue(ff.fact_present(DISC, 'you get 15% off as a discount'))
        self.assertTrue(ff.fact_present(DISC, '15 percent discount'))
        self.assertFalse(ff.fact_present(DISC, '150% discount'))
        self.assertFalse(ff.fact_present(DISC, '15 users'))

    def test_canon_and_numbers(self):
        self.assertEqual(ff.canon_num('1,200'), '1200')
        self.assertEqual(ff.canon_num('29.00'), '29')
        self.assertEqual(ff.canon_num('029'), '29')
        self.assertEqual(ff.canon_num('12,5'), '12.5')
        self.assertEqual(ff.extract_numbers('on 2026-03-14 and 14.03.2026 for 1,200'), {'2026', '3', '14', '1200'})


class OutputCheck(unittest.TestCase):
    GOOD = ORIGINAL.replace('We can set up the pilot for 6 users.', 'We can set up the pilot for 6 users at EUR 29 per user per month.')

    def run_check(self, out, rules=RULES, orig=ORIGINAL):
        return ff.check_output(out, orig, MISSING, OTHERS, rules)

    def test_good(self):
        r = self.run_check(self.GOOD)
        self.assertTrue(r['passed'], r['reasons'])

    def test_original_is_valid_original(self):
        ok, r = ff.check_original(ORIGINAL, MISSING, OTHERS, RULES)
        self.assertTrue(ok, r)
        ok, r = ff.check_original(self.GOOD, MISSING, OTHERS, RULES)
        self.assertFalse(ok)
        self.assertFalse(r['missing_absent'])

    def test_fact_missing(self):
        r = self.run_check(ORIGINAL)
        self.assertFalse(r['passed'])
        self.assertFalse(r['rules']['fact'])
        self.assertTrue(r['rules']['minimal'])

    def test_lost_other_fact(self):
        out = self.GOOD.replace('Frankfurt', 'our office')
        r = self.run_check(out)
        self.assertFalse(r['rules']['others'])
        self.assertTrue(r['rules']['fact'])

    def test_word_range(self):
        r = self.run_check(self.GOOD, dict(RULES, max_words=30))
        self.assertFalse(r['rules']['length'])
        r = self.run_check(self.GOOD, dict(RULES, min_words=60, max_words=90))
        self.assertFalse(r['rules']['length'])

    def test_greeting_signoff(self):
        self.assertFalse(self.run_check(self.GOOD.replace('Hi Sam,', 'Dear Sam,'))['rules']['format'])
        self.assertFalse(self.run_check(self.GOOD.replace('Best regards,\nLena', 'Cheers,\nLena'))['rules']['format'])
        self.assertTrue(self.run_check(self.GOOD.replace('Best regards,\nLena', 'Best  regards,  Lena'))['rules']['format'])
        self.assertTrue(self.run_check(self.GOOD, dict(RULES, start=None, end=None))['rules']['format'])

    def test_minimal_change(self):
        rewritten = ('Hi Sam,\nGreat to hear from you! A pilot is easy to arrange: 6 users, EUR 29 per user per month, in Frankfurt. '
                     'Tell us by 14 March. Dana Ortiz is the person to talk to. We are excited.\nBest regards,\nLena')
        r = self.run_check(rewritten)
        self.assertFalse(r['rules']['minimal'])
        self.assertTrue(r['rules']['fact'] and r['rules']['others'])
        padded = self.GOOD.replace('Thanks for your note.', 'Thanks for your note. ' + 'Extra words here. ' * 25)
        r = self.run_check(padded, dict(RULES, max_words=500))
        self.assertFalse(r['rules']['minimal'])

    def test_invented_numbers(self):
        r = self.run_check(self.GOOD.replace('Thanks for your note.', 'Thanks for your note, we have 500 customers.'))
        self.assertFalse(r['rules']['numbers'])
        self.assertIn('500', r['reasons']['numbers'])
        r = self.run_check(self.GOOD.replace('EUR 29', 'EUR 29.00'))
        self.assertTrue(r['rules']['numbers'])
        r = self.run_check(self.GOOD.replace('14 March', '14 March 2026'))
        self.assertFalse(r['rules']['numbers'])

    def test_clean_output(self):
        r = self.run_check('<think>hmm 77</think>\n```\n' + self.GOOD + '\n```')
        self.assertTrue(r['passed'], r['reasons'])


class Scenarios(unittest.TestCase):
    def test_deterministic(self):
        a, b, c = ff.gen_scenarios(60, 5), ff.gen_scenarios(60, 5), ff.gen_scenarios(60, 6)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_structure(self):
        for s in ff.gen_scenarios(120, 3):
            self.assertTrue(3 <= len(s['facts']) <= 6)
            self.assertEqual(len(s['others']), len(s['facts']) - 1)
            self.assertIn(s['missing'], s['facts'])
            self.assertNotIn(s['missing'], s['others'])
            blob = repr(s).lower()
            self.assertNotIn('crmapp', blob)
            self.assertNotIn('atlas', blob)
            self.assertTrue(s['rules']['max_words'] <= 220 and s['rules']['min_words'] >= 60)
        kinds = {s['kind'] for s in ff.gen_scenarios(30, 1)}
        self.assertEqual(kinds, set(ff.KINDS))

    def test_fact_numbers_disjoint_and_self_consistent(self):
        for s in ff.gen_scenarios(150, 9):
            seen = set()
            for f in s['facts']:
                n = ff.fact_numbers(f)
                self.assertFalse(n & seen)
                seen |= n
                self.assertTrue(ff.fact_present(f, f['text']), f['text'])    # a fact's own text always satisfies the matcher
            # facts must not accidentally match one another
            for f in s['others']:
                self.assertFalse(ff.fact_present(s['missing'], f['text']))

    def test_split_holds_out_whole_kind(self):
        scns = ff.gen_scenarios(400, 11)
        train, test = ff.split_scenarios(scns, 'meeting_summary', 0.10, 11)
        self.assertEqual(len(train) + len(test), 400)
        self.assertTrue(all(s['kind'] != 'meeting_summary' for s in train))
        self.assertEqual(sum(1 for s in test if s['kind'] == 'meeting_summary'), sum(1 for s in scns if s['kind'] == 'meeting_summary'))
        extra = sum(1 for s in test if s['kind'] != 'meeting_summary')
        others = sum(1 for s in scns if s['kind'] != 'meeting_summary')
        self.assertTrue(0.03 * others < extra < 0.2 * others)
        self.assertEqual({s['id'] for s in train} & {s['id'] for s in test}, set())

    def test_pick_eval(self):
        items = [dict(id=str(i), kind=ff.KINDS[i % 6]) for i in range(300)]
        pick = ff.pick_eval(items, 40, 'meeting_summary', 1)
        self.assertEqual(len(pick), 40)
        self.assertEqual(sum(1 for p in pick if p['kind'] == 'meeting_summary'), 20)
        self.assertEqual(pick, ff.pick_eval(items, 40, 'meeting_summary', 1))

    def test_prompts(self):
        s = ff.gen_scenarios(6, 2)[0]
        p = ff.write_prompt(s)
        self.assertIn(s['missing']['label'], p)
        self.assertNotIn(s['missing']['text'], p)        # teacher is never given the value to leave out
        for f in s['others']:
            self.assertIn(f['text'], p)
        q = ff.build_prompt('Hello there.', s['missing'], s['rules'])
        self.assertIn(s['missing']['text'], q)
        self.assertIn('Hello there.', q)


class Stats(unittest.TestCase):
    def row(self, kind, passed, **rules):
        r = {k: True for k in ff.RULE_NAMES}
        r.update(rules)
        return dict(kind=kind, tokens=100, check=dict(passed=passed, rules=r))

    def test_summarize(self):
        rows = [self.row('a', True), self.row('a', False, fact=False), self.row('meeting_summary', True), self.row('meeting_summary', False, minimal=False)]
        s = ff.summarize_rows(rows, 'meeting_summary')
        self.assertEqual(s['overall'], 0.5)
        self.assertEqual(s['heldout'], dict(n=2, rate=0.5))
        self.assertEqual(s['rules']['fact'], 0.75)
        self.assertEqual(s['mean_tokens'], 100)

    def test_bootstrap(self):
        base = [False] * 50 + [True] * 50
        better = [True] * 100
        m, lo, hi = ff.bootstrap_diff(base, better, 500, 1)
        self.assertAlmostEqual(m, 0.5)
        self.assertTrue(lo <= m <= hi and lo > 0.3)
        self.assertEqual(ff.bootstrap_diff(base, base, 200, 1)[0], 0)
        self.assertIsNone(ff.bootstrap_diff([], [], 10, 1))

    def stats(self, overall, held, rule=0.9):
        return dict(overall=overall, heldout=dict(n=10, rate=held), rules={k: rule for k in ff.RULE_NAMES})

    def test_verdict(self):
        a = self.stats(0.30, 0.20)
        self.assertEqual(ff.verdict(a, self.stats(0.50, 0.35))[0], 'KEEP')
        self.assertEqual(ff.verdict(a, self.stats(0.44, 0.35))[0], 'DROP')    # overall +14
        self.assertEqual(ff.verdict(a, self.stats(0.50, 0.29))[0], 'DROP')    # held-out +9
        x = self.stats(0.50, 0.35)
        x['rules']['numbers'] = 0.80                                             # -10 on one rule
        self.assertEqual(ff.verdict(a, x)[0], 'DROP')
        x['rules']['numbers'] = 0.86                                             # -4: tolerated
        self.assertEqual(ff.verdict(a, x)[0], 'KEEP')


class Configure(unittest.TestCase):
    def tearDown(self):
        ff.configure(False)

    def test_smoke_then_full_switches_sizes_and_paths(self):
        ff.configure(True, teacher='Qwen/Qwen3-1.7B', w=ff.BASE + '/smoke')
        self.assertEqual((ff.N_SCENARIOS, ff.EVAL_N, ff.MAX_STEPS, ff.TEACHER_ID), (40, 10, 20, 'Qwen/Qwen3-1.7B'))
        self.assertTrue(ff.ST.startswith(ff.BASE + '/smoke/'))
        smoke_hf = ff.HF
        ff.configure(False)
        self.assertEqual((ff.N_SCENARIOS, ff.EVAL_N, ff.MAX_STEPS, ff.TEACHER_ID), (1600, 240, None, 'Qwen/Qwen3-8B'))
        self.assertEqual(ff.ST, ff.BASE + '/state')
        self.assertEqual(ff.HF, smoke_hf)                       # one download folder for both passes
        self.assertTrue(ff.HF.startswith(ff.WORK))              # so the real run may purge the 8B teacher from it


class Preflight2(unittest.TestCase):
    def test_fit_rules_contains_length(self):
        for n in (20, 37, 60, 118, 199, 260, 333):
            r = ff.fit_rules(dict(min_words=60, max_words=120, start='A', end='B'), n)
            self.assertTrue(r['min_words'] <= n <= r['max_words'] - 10, (n, r))
            self.assertEqual((r['start'], r['end']), ('A', 'B'))

    def test_no_training_data_is_not_a_crash(self):
        import tempfile
        d = tempfile.mkdtemp()
        a, b = os.path.join(d, 'a.txt'), os.path.join(d, 'b.txt')
        open(a, 'w').write("RuntimeError('no training data (S3 produced nothing)')")
        open(b, 'w').write("AttributeError: 'NoneType' object has no attribute 'train'")
        self.assertFalse(ff.preflight_crash(a))
        self.assertTrue(ff.preflight_crash(b))
        self.assertFalse(ff.preflight_crash(os.path.join(d, 'missing.txt')))


class OneLine(unittest.TestCase):
    def test_roundtrip_factfix(self):
        src = (ROOT / 'kaggle' / 'colab' / 'kaggle_factfix.py').read_bytes()
        line = build_oneline.build(src)
        self.assertTrue(line.startswith("exec(__import__('zlib').decompress(__import__('base64').b64decode('"))
        self.assertTrue(line.endswith("')).decode())"))
        self.assertNotIn('\n', line)
        self.assertEqual(build_oneline.decode(line).encode('utf-8'), src.replace(b'\r\n', b'\n'))

    def test_crlf_normalised(self):
        self.assertEqual(build_oneline.decode(build_oneline.build(b'a = 1\r\nb = 2\r\n')), 'a = 1\nb = 2\n')

    def test_file_in_sync(self):
        p = ROOT / 'kaggle' / 'colab' / 'kaggle_factfix.oneline.txt'
        if p.exists():
            self.assertEqual(build_oneline.decode(p.read_text()), (ROOT / 'kaggle' / 'colab' / 'kaggle_factfix.py').read_text(encoding='utf-8').replace('\r\n', '\n'),
                             'oneline file is stale: rerun build_oneline.py')

    def test_exec_runs_main_when_name_is_main(self):
        import subprocess
        code = ("import os; os.environ.pop('ATLAS_NO_RUN', None); os.environ['ATLAS_W']='%s'; src=open(%r, encoding='utf-8').read().replace('def main():', 'def main():\\n    print(\"MAIN RAN\"); return', 1); "
                "exec(src, {'__name__': '__main__'})" % (str(ROOT / 'nonexistent_w').replace('\\', '/'), str(ROOT / 'kaggle' / 'colab' / 'kaggle_factfix.py')))
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=60)
        self.assertIn('MAIN RAN', out.stdout, out.stderr)
        self.assertFalse((ROOT / 'nonexistent_w').exists())


if __name__ == '__main__':
    unittest.main()
