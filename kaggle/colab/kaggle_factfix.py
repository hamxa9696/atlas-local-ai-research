# Atlas Kaggle job: FACT-FIX experiment. Can a small LoRA add-on teach a model to put ONE missing fact back into a finished text?
# Plain English: Atlas's fact checker notices when an email/post/brief/summary lacks a required fact, but asking the 4B model to
# rewrite the whole text usually fails to restore it. Here a bigger "teacher" (Qwen3-8B) writes ~1600 invented business texts, one
# fact is deliberately left out of each, and the teacher then writes the repaired version. A plain code checker (no AI) accepts only
# repairs that contain the fact, keep all other facts, obey the length/greeting/sign-off rules, change little, and invent no numbers.
# Accepted pairs train small LoRA add-ons for Qwen3-0.6B and Qwen3-4B. On unseen test cases (including one whole text kind never
# trained on) we compare: A = 4B plain, B = 0.6B plain, C = 0.6B + LoRA, D = 4B + LoRA. Verdict rule: KEEP an adapter if it beats A by
# >= 15 points overall AND >= 10 points on the held-out kind AND no single rule gets worse by > 5 points; otherwise DROP.
# One cell, resumable: each stage writes /kaggle/working/state/<stage>.json and is skipped if it exists; errors go to
# state/<stage>.error.txt and later independent stages still run. Summary lines: "ATLAS FACTFIX <stage>: ...".
# By default the job first does a tiny smoke pass (40 scenarios, Qwen3-1.7B teacher, 20 training steps) in /kaggle/working/smoke and
# starts the real run only if S0-S6 of it had no errors (ATLAS_PREFLIGHT=0 skips it; ATLAS_SMOKE=1 runs only a smoke pass).
import os, sys, json, time, math, re, shutil, subprocess, traceback, random

# ---------------------------------------------------------------- caps and sizes (everything tunable lives here)
def configure(smoke, teacher=None, w=None):
    """Set every size/cap/path for a full run or a tiny smoke run (main() first runs a smoke pass, then the real one)."""
    global SMOKE, N_SCENARIOS, EVAL_N, TEACHER_ID, GEN_BS, EVAL_BS, S2_MAX_SEC, S3_MAX_SEC, S4_MAX_SEC, S5_MAX_SEC, S6_MAX_SEC
    global MAX_STEPS, W, ST, WORK, OUT, LOGS, HF, DATA, CKPT, EVD, LLAMA
    SMOKE = bool(smoke)
    N_SCENARIOS = 40 if SMOKE else 1600
    EVAL_N = 10 if SMOKE else 240         # test examples used in S6
    TEACHER_ID = teacher or os.environ.get('ATLAS_TEACHER', 'Qwen/Qwen3-8B')
    GEN_BS = 6 if SMOKE else 32           # teacher batch size
    EVAL_BS = 5 if SMOKE else 16          # evaluation batch size
    # time caps in seconds (each stage stops cleanly and keeps what it has when its cap is hit)
    S2_MAX_SEC = 240 if SMOKE else 50 * 60
    S3_MAX_SEC = 240 if SMOKE else 70 * 60
    S4_MAX_SEC = 240 if SMOKE else 30 * 60
    S5_MAX_SEC = 240 if SMOKE else 80 * 60
    S6_MAX_SEC = 300 if SMOKE else 45 * 60
    MAX_STEPS = 20 if SMOKE else None
    W = w or os.environ.get('ATLAS_W', BASE)
    ST, WORK, OUT = W + '/state', W + '/work', W + '/out'
    LOGS, DATA, CKPT, EVD = WORK + '/logs', WORK + '/data', WORK + '/ckpt', WORK + '/eval'
    # model downloads always go to the REAL run's work/hf (huggingface_hub reads HF_HOME once, at import)
    HF = os.environ.get('ATLAS_HF', BASE + '/work/hf')
    LLAMA = WORK + '/llama.cpp'


BASE = os.environ.get('ATLAS_W', '/kaggle/working')
PREFLIGHT = os.environ.get('ATLAS_PREFLIGHT', '1') != '0'   # tiny smoke pass (small teacher) before the real run
SMOKE_TEACHER = 'Qwen/Qwen3-1.7B'
SEED = 1234
HELDOUT_KIND = 'meeting_summary'      # this whole kind goes to the test set only
TEST_FRAC = 0.10                      # plus this share of the other kinds
ID_SMALL, ID_BIG = 'Qwen/Qwen3-0.6B', 'Qwen/Qwen3-4B'
S2_MAX_NEW, S3_MAX_NEW, EVAL_MAX_NEW = 400, 450, 400
S3_SAMPLES = 2                        # rejection sampling: up to 2 tries per input, first passing one is kept
TEMP, TOP_P = 0.7, 0.9
MIN_TRAIN = 600                       # fewer usable training examples than this is reported as a warning
S7_MAX_SEC = 900
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
LR, EPOCHS = 2e-4, 2
TRAIN_BS, TRAIN_ACCUM, MAXLEN = 2, 8, 1024
BOOT_N = 2000
# Rough GPU-time estimate (Kaggle T4 x2): smoke pass ~30 min, then downloads ~15 min, S2 <=50, S3 <=70, S4 <=30, S5 <=80, S6 <=45,
# S7 <=15 -> hard ceiling ~5.5 h, typical ~3.5-4 h.
configure(os.environ.get('ATLAS_SMOKE'))
LLAMA_TAG, LLAMA_URL = 'b12977', 'https://github.com/ggml-org/llama.cpp'
STAGES = []
_C = {}

# ---------------------------------------------------------------- word lists (all invented; no real firms)
KINDS = ('client_email', 'social_post', 'internal_brief', 'meeting_summary', 'product_announcement', 'follow_up_email')
KIND_DESC = {
    'client_email': 'a reply email to a client', 'social_post': 'a LinkedIn post', 'internal_brief': 'a short internal brief for colleagues',
    'meeting_summary': 'a summary of a team meeting', 'product_announcement': 'a product announcement',
    'follow_up_email': 'a follow-up email after a call'}
FIRST = ['Dana', 'Lena', 'Marco', 'Priya', 'Tomas', 'Aiko', 'Sofia', 'Jonas', 'Mira', 'Omar', 'Elena', 'Kofi', 'Hanna', 'Luca', 'Nadia',
         'Ravi', 'Ingrid', 'Felix', 'Amara', 'Piotr', 'Clara', 'Yusuf', 'Greta', 'Mateo', 'Selin', 'Anders', 'Zoe', 'Idris', 'Petra', 'Nico']
LAST = ['Ortiz', 'Brandt', 'Keller', 'Novak', 'Haddad', 'Lindqvist', 'Moreau', 'Okafor', 'Varga', 'Santos', 'Weber', 'Tanaka', 'Rossi',
        'Duarte', 'Hoffmann', 'Petrov', 'Mbeki', 'Larsen', 'Costa', 'Bauer', 'Ivanova', 'Nakamura', 'Fischer', 'Alvarez', 'Berg',
        'Kovacs', 'Demir', 'Roth', 'Silva', 'Engel']
CITIES = ['Frankfurt', 'Lisbon', 'Rotterdam', 'Vienna', 'Lyon', 'Gdansk', 'Porto', 'Bologna', 'Leeds', 'Malmo', 'Zurich', 'Antwerp',
          'Valencia', 'Cork', 'Graz', 'Utrecht', 'Brno', 'Turin', 'Bergen', 'Ghent', 'Seville', 'Dresden', 'Aarhus', 'Split', 'Basel']
CO_A = ['Quor', 'Velt', 'Brin', 'Mako', 'Tarn', 'Ostra', 'Pyra', 'Nexo', 'Zyl', 'Korv', 'Dray', 'Fenn', 'Halv', 'Jorv', 'Kesk', 'Marn',
        'Orlo', 'Plex', 'Rask', 'Sova', 'Trel', 'Ulma', 'Vask', 'Wend', 'Yorv']
CO_B = ['vane', 'dex', 'lith', 'mora', 'tek', 'wick', 'nova', 'bray', 'ton', 'stad', 'fold', 'gate', 'ley', 'micro', 'sen']
CO_T = ['Labs', 'Works', 'Partners', 'Systems', 'Group', 'Studio', 'Solutions']
PROD_B = ['Planner', 'Desk', 'Tracker', 'Hub', 'Flow', 'Scheduler', 'Ledger', 'Board']
CURS = ['EUR', 'USD', 'GBP']
PRICES = [19, 29, 39, 49, 59, 79, 99, 129, 149, 199, 249, 299, 450, 1200, 2400]
UNITS = ['per user per month', 'per seat per month', 'per year', 'per project', 'one-off']
COUNT_NOUNS = ['users', 'seats', 'teams', 'sites', 'licences']
PERCENTS = [5, 10, 12, 15, 20, 25, 30]
MONTHS = ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november', 'december']
GREETS, SIGNOFFS = ['Hi', 'Dear', 'Hello'], ['Best regards,', 'Kind regards,', 'Warm regards,', 'Thanks,']
TAGS = ['Launch', 'TeamNews', 'Milestone', 'Growth', 'Update', 'BehindTheScenes', 'NewRelease', 'CustomerStories']
RANGES = [(60, 120), (70, 140), (90, 170), (110, 200), (130, 220)]
LABELS = {'price': 'price', 'deadline': 'deadline', 'event_date': 'event date', 'location': 'location', 'contact': 'contact person',
          'users': 'count', 'discount': 'discount', 'reference': 'reference code'}
KIND_KEYS = {
    'client_email': ['price', 'deadline', 'contact', 'users', 'discount', 'reference', 'location'],
    'social_post': ['event_date', 'location', 'price', 'discount', 'contact', 'users'],
    'internal_brief': ['deadline', 'contact', 'users', 'reference', 'location', 'event_date', 'price'],
    'meeting_summary': ['event_date', 'deadline', 'contact', 'users', 'location', 'price', 'reference'],
    'product_announcement': ['price', 'event_date', 'discount', 'users', 'location', 'contact', 'reference'],
    'follow_up_email': ['deadline', 'event_date', 'contact', 'price', 'reference', 'location', 'users']}
TOPICS = {
    'client_email': ['{client} asked about rolling out {product} to more of their staff', '{client} wants to know how {product} handles their reporting',
                     '{client} raised questions about contract terms for {product}', '{client} is comparing options and asked for a clear offer for {product}'],
    'social_post': ['{company} is sharing news about {product}', '{company} wants to invite customers to try {product}',
                    '{company} celebrates a team milestone connected to {product}', '{company} announces a new way to use {product}'],
    'internal_brief': ['the team needs to prepare the next phase of {product}', 'colleagues need the key points for the upcoming {product} rollout',
                       'sales and support need to be aligned on {product}', 'a new customer onboarding process for {product} is starting'],
    'meeting_summary': ['the weekly planning meeting about {product}', 'a review meeting about the {product} rollout',
                        'a kickoff meeting with the {product} project team', 'a meeting about customer feedback on {product}'],
    'product_announcement': ['{company} releases a new version of {product}', '{company} opens early access to {product}',
                             '{company} launches {product} for small teams', '{company} adds a big feature to {product}'],
    'follow_up_email': ['you spoke with {client} yesterday about {product}', 'you met {client} at a workshop about {product}',
                        'you had a demo call with {client} about {product}', 'you promised {client} a written summary about {product}']}

# ---------------------------------------------------------------- pure functions: normalising and finding facts
_NUM_RE = re.compile(r'[1-9]\d{0,2}(?:[.,]\d{3})+(?:[.,]\d+)?(?!\d)|\d+(?:[.,]\d+)?')
_DATE_NUM_RE = re.compile(r'(?<!\d)(\d{1,4})[./-](\d{1,2})[./-](\d{1,4})(?!\d)')


def norm_ws(s):
    return ' '.join(str(s).split())


def canon_num(tok):
    """'1,200' -> '1200', '29.00' -> '29', '029' -> '29', '12,5' -> '12.5'."""
    t = tok
    if re.fullmatch(r'[1-9]\d{0,2}(?:[.,]\d{3})+', t):
        t = re.sub(r'[.,]', '', t)
    elif re.fullmatch(r'[1-9]\d{0,2}(?:[.,]\d{3})+[.,]\d+', t):
        t = re.sub(r'[.,](?=\d{3}(?:[.,]|$))', '', t)
        t = t.replace(',', '.')
    else:
        t = t.replace(',', '.')
    if '.' in t:
        a, b = t.split('.', 1)
        b = b.rstrip('0')
        return (a.lstrip('0') or '0') + ('.' + b if b else '')
    return t.lstrip('0') or '0'


def extract_numbers(text):
    """Set of canonical numbers in text. Date-like 14.03.2026 / 2026-03-14 are split into their parts."""
    found = set()

    def _d(m):
        for g in m.groups():
            found.add(canon_num(g))
        return ' '
    rest = _DATE_NUM_RE.sub(_d, text)
    for m in _NUM_RE.finditer(rest):
        found.add(canon_num(m.group(0)))
    return found


def norm_money_text(text):
    t = text.lower().replace('€', ' eur ').replace('£', ' gbp ').replace('$', ' usd ')
    t = re.sub(r'\beuros?\b', 'eur', t)
    t = re.sub(r'\bdollars?\b', 'usd', t)
    t = re.sub(r'\b(?:pounds?|sterling)\b', 'gbp', t)
    return t


def _num_hits(text):
    """(canonical number, start, end) for each number token in text (dates are not special-cased here)."""
    return [(canon_num(m.group(0)), m.start(), m.end()) for m in _NUM_RE.finditer(text)]


def date_present(fact, text):
    t = text.lower()
    d, m, y = fact['d'], fact['m'], fact.get('y')
    mon = MONTHS[m - 1]
    names = '(?:%s|%s\\.?)' % (mon, mon[:3])
    pats = [r'(?<!\d)0?%d(?:st|nd|rd|th)?\s+(?:of\s+)?%s(?![a-z])' % (d, names),
            r'(?<![a-z])%s\s+0?%d(?:st|nd|rd|th)?(?!\d)' % (names, d)]
    if y:
        pats.append(r'(?<!\d)%d-0?%d-0?%d(?!\d)' % (y, m, d))
        pats.append(r'(?<!\d)0?%d[./-]0?%d[./-]%d(?!\d)' % (d, m, y))
    return any(re.search(p, t) for p in pats)


def fact_present(fact, text):
    """Is the key value of this fact in text? Case, spacing, thousands separators, currency symbols and date formats are normalised."""
    ty = fact['type']
    if ty == 'phrase':
        p = norm_ws(fact['phrase']).lower()
        return re.search(r'(?<!\w)' + re.escape(p) + r'(?!\w)', norm_ws(text).lower()) is not None
    if ty == 'date':
        return date_present(fact, text)
    if ty == 'money':
        t = norm_money_text(text)
        cur = fact['cur'].lower()
        for n, s, e in _num_hits(t):
            if n != canon_num(fact['num']):
                continue
            if re.search(r'\b%s\s*$' % cur, t[:s]) or re.match(r'\s*%s\b' % cur, t[e:]):
                return True
        return False
    t = text.lower()
    if ty == 'percent':
        for n, s, e in _num_hits(t):
            if n == canon_num(fact['num']) and re.match(r'\s*(?:%|percent\b|per cent\b)', t[e:]):
                return True
        return False
    if ty == 'count':
        stem = fact['noun'].lower().rstrip('s')
        for n, s, e in _num_hits(t):
            if n == canon_num(fact['num']) and re.match(r'\W*(?:\w+\W+){0,2}?' + re.escape(stem), t[e:e + 40]):
                return True
        return False
    raise ValueError('unknown fact type %r' % ty)


def fact_numbers(fact):
    """Numbers that a text may legitimately contain because of this fact."""
    ty = fact['type']
    if ty == 'date':
        s = {canon_num(str(fact['d'])), canon_num(str(fact['m']))}
        if fact.get('y'):
            s.add(canon_num(str(fact['y'])))
        return s
    if ty == 'phrase':
        return extract_numbers(fact['phrase'])
    return {canon_num(fact['num'])}


def count_words(text):
    return len(text.split())


def clean_output(text):
    """Strip think blocks, code fences and surrounding whitespace from a model answer."""
    t = re.sub(r'<think>.*?</think>', '', text or '', flags=re.S)
    t = t.replace('<think>', '').replace('</think>', '').strip()
    t = re.sub(r'^```[a-zA-Z]*\s*\n', '', t)
    t = re.sub(r'\n```\s*$', '', t)
    return t.strip()


def split_sentences(text):
    out = []
    for line in text.replace('\r', '').split('\n'):
        for s in re.split(r'(?<=[.!?])\s+', line):
            s = norm_ws(s)
            if s:
                out.append(s)
    return out


def rules_numbers(rules):
    return {canon_num(str(rules['min_words'])), canon_num(str(rules['max_words']))} | extract_numbers((rules.get('start') or '') + ' ' + (rules.get('end') or ''))


def check_format(text, rules):
    """Greeting / sign-off rules. Returns (ok, reason)."""
    t = norm_ws(text)
    st, en = rules.get('start'), rules.get('end')
    if st and not t.lower().startswith(norm_ws(st).lower()):
        return False, 'does not start with %r' % norm_ws(st)
    if en and not t.lower().endswith(norm_ws(en).lower()):
        return False, 'does not end with %r' % norm_ws(en)
    return True, 'ok'


def check_original(text, missing, others, rules):
    """Is this a valid 'finished text with exactly one fact missing'? Returns (ok, reasons dict)."""
    r = {}
    r['missing_absent'] = not fact_present(missing, text)
    r['others_present'] = all(fact_present(f, text) for f in others)
    n = count_words(text)
    r['length'] = rules['min_words'] <= n <= rules['max_words'] - 10
    r['format'] = check_format(text, rules)[0]
    return all(r.values()), r


def fit_rules(rules, n):
    """Word window that a valid original of n words satisfies (n inside [min, max-10]); used when the teacher missed the asked length."""
    lo = max(20, (n - 20) // 10 * 10)
    return dict(rules, min_words=lo, max_words=max(lo + 60, (n + 30) // 10 * 10 + 10))


def check_output(output, original, missing, others, rules):
    """The code check. Rules: fact, others, length, format, minimal, numbers. Returns dict(passed, rules, reasons, words)."""
    out = clean_output(output)
    res, why = {}, {}
    ok = fact_present(missing, out)
    res['fact'], why['fact'] = ok, 'fact present' if ok else 'missing fact %r not found' % missing['text']
    lost = [f['text'] for f in others if not fact_present(f, out)]
    res['others'], why['others'] = not lost, 'all other facts present' if not lost else 'lost facts: %s' % lost
    n = count_words(out)
    res['length'] = rules['min_words'] <= n <= rules['max_words']
    why['length'] = '%d words (allowed %d-%d)' % (n, rules['min_words'], rules['max_words'])
    res['format'], why['format'] = check_format(out, rules)
    osent, nsent = split_sentences(original), set(split_sentences(out))
    kept = sum(1 for s in osent if s in nsent)
    frac = kept / len(osent) if osent else 1.0
    grow = n - count_words(original)
    res['minimal'] = frac >= 0.6 and grow <= 60
    why['minimal'] = '%d/%d original sentences unchanged (%.0f%%), %+d words' % (kept, len(osent), 100 * frac, grow)
    allowed = extract_numbers(original) | fact_numbers(missing) | extract_numbers(missing['text']) | rules_numbers(rules)
    for f in others:
        allowed |= fact_numbers(f)
    bad = sorted(extract_numbers(out) - allowed)
    res['numbers'], why['numbers'] = not bad, 'no invented numbers' if not bad else 'invented numbers: %s' % bad
    return dict(passed=all(res.values()), rules=res, reasons=why, words=n)


RULE_NAMES = ('fact', 'others', 'length', 'format', 'minimal', 'numbers')

# ---------------------------------------------------------------- pure functions: scenarios and prompts


def make_fact(key, rng):
    lab = LABELS[key]
    if key == 'price':
        amt, cur = rng.choice(PRICES), rng.choice(CURS)
        return dict(key=key, label=lab, type='money', num=str(amt), cur=cur, text='%s %s %s' % (cur, '{:,}'.format(amt), rng.choice(UNITS)))
    if key in ('deadline', 'event_date'):
        d, m = rng.randint(1, 28), rng.randint(1, 12)
        y = rng.choice([2026, 2027]) if rng.random() < 0.3 else None
        txt = '%d %s' % (d, MONTHS[m - 1].capitalize()) + (' %d' % y if y else '')
        return dict(key=key, label=lab, type='date', d=d, m=m, y=y, text=txt)
    if key == 'location':
        c = rng.choice(CITIES)
        return dict(key=key, label=lab, type='phrase', phrase=c, text=c)
    if key == 'contact':
        nm = '%s %s' % (rng.choice(FIRST), rng.choice(LAST))
        return dict(key=key, label=lab, type='phrase', phrase=nm, text=nm)
    if key == 'users':
        n, noun = rng.randint(3, 48), rng.choice(COUNT_NOUNS)
        return dict(key=key, label=lab, type='count', num=str(n), noun=noun, text='%d %s' % (n, noun))
    if key == 'discount':
        n = rng.choice(PERCENTS)
        return dict(key=key, label=lab, type='percent', num=str(n), text='%d%% discount' % n)
    if key == 'reference':
        code = '%s%s-%d' % (rng.choice('KMRTWXZ'), rng.choice('ABDHLPQ'), rng.randint(1000, 9999))
        return dict(key=key, label=lab, type='phrase', phrase=code, text=code)
    raise ValueError(key)


def _disjoint(facts):
    seen = set()
    for f in facts:
        s = fact_numbers(f)
        if s & seen:
            return False
        seen |= s
    return True


def gen_scenarios(n, seed):
    """n random scenarios, deterministic for a given seed. Kinds rotate so every kind is equally common."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        kind = KINDS[i % len(KINDS)]
        for _ in range(200):
            keys = rng.sample(KIND_KEYS[kind], rng.randint(3, 6))
            facts = [make_fact(k, rng) for k in keys]
            names = [f['phrase'] for f in facts if f['type'] == 'phrase']
            if _disjoint(facts) and len(set(names)) == len(names):
                break
        taken = {f['phrase'] for f in facts if f['type'] == 'phrase'}
        while True:
            sender, recipient = rng.choice(FIRST), rng.choice(FIRST)
            sender_full = '%s %s' % (sender, rng.choice(LAST))
            if sender != recipient and sender_full not in taken and recipient not in ' '.join(taken):
                break
        company = '%s%s %s' % (rng.choice(CO_A), rng.choice(CO_B), rng.choice(CO_T))
        client = '%s%s %s' % (rng.choice(CO_A), rng.choice(CO_B), rng.choice(CO_T))
        product = '%s%s %s' % (rng.choice(CO_A), rng.choice(CO_B), rng.choice(PROD_B))
        topic = rng.choice(TOPICS[kind]).format(company=company, client=client, product=product)
        lo, hi = rng.choice(RANGES)
        start = end = None
        if kind in ('client_email', 'follow_up_email'):
            start, end = '%s %s,' % (rng.choice(GREETS), recipient), '%s\n%s' % (rng.choice(SIGNOFFS), sender)
        elif kind == 'social_post':
            end = '#' + rng.choice(TAGS)
        elif kind == 'internal_brief':
            start, end = 'INTERNAL BRIEF', 'Owner: %s' % sender_full
        elif kind == 'meeting_summary':
            start, end = 'Meeting summary', 'Notes by %s' % sender_full
        else:
            start, end = 'Introducing %s' % product, '- The %s team' % company.split()[0]
        mi = rng.randrange(len(facts))
        out.append(dict(id='s%04d' % i, kind=kind, facts=facts, missing=facts[mi], others=[f for j, f in enumerate(facts) if j != mi],
                        company=company, client=client, product=product, sender=sender, sender_full=sender_full, recipient=recipient,
                        topic=topic, rules=dict(min_words=lo, max_words=hi, start=start, end=end)))
    return out


def split_scenarios(scns, heldout_kind, frac, seed):
    """(train, test). ALL scenarios of heldout_kind go to test, plus ~frac of the other kinds."""
    rng = random.Random(seed + 7)
    train, test = [], []
    for s in scns:
        if s['kind'] == heldout_kind or rng.random() < frac:
            test.append(dict(s, split='test'))
        else:
            train.append(dict(s, split='train'))
    return train, test


def pick_eval(items, n, heldout_kind, seed):
    """n eval items: about half from the held-out kind (if available), the rest from seen kinds. Deterministic."""
    rng = random.Random(seed + 11)
    held = [i for i in items if i['kind'] == heldout_kind]
    seen = [i for i in items if i['kind'] != heldout_kind]
    rng.shuffle(held)
    rng.shuffle(seen)
    nh = min(len(held), n // 2)
    ns = min(len(seen), n - nh)
    nh = min(len(held), n - ns)
    return held[:nh] + seen[:ns]


def rules_lines(rules):
    L = ['Keep the text between %d and %d words.' % (rules['min_words'], rules['max_words'])]
    if rules.get('start'):
        L.append('Start with exactly: "%s"' % rules['start'])
    if rules.get('end'):
        L.append('End with exactly: "%s"' % rules['end'])
    L.append('Keep every other fact that is already in the text.')
    return L


def build_prompt(original, missing, rules):
    """The task prompt. IDENTICAL for teacher repairs, training and evaluation."""
    return ('Insert the missing fact into the finished text below. Work it in naturally, change as little as possible and keep every '
            'other sentence word for word.\n\nMissing fact: %s: %s\n\nRules:\n%s\n\nTEXT:\n%s\n\n'
            'Return only the full revised text, nothing else.' % (missing['label'], missing['text'], '\n'.join('- ' + x for x in rules_lines(rules)), original))


def write_prompt(s):
    r = s['rules']
    target = (r['min_words'] + r['max_words']) // 2 - 5
    lines = ['- %s: %s' % (f['label'], f['text']) for f in s['others']]
    who = 'Write it as %s' % s['sender_full']
    if s['kind'] in ('client_email', 'follow_up_email'):
        who += ', addressed to %s' % s['recipient']
    return ('Write %s for %s. Situation: %s. %s.\n\nInclude these facts, each one exactly as written (names, numbers, dates and prices unchanged):\n%s\n\n'
            'Do NOT mention the %s in any way; leave it out completely.\n\nRules:\n%s\n- Aim for about %d words.\n\nOutput only the finished text, no commentary.'
            % (KIND_DESC[s['kind']], s['company'], s['topic'], who, '\n'.join(lines), s['missing']['label'],
               '\n'.join('- ' + x for x in rules_lines(r)[:-1]), target))


def summarize_rows(rows, heldout_kind):
    """rows: dicts with kind, tokens, check (from check_output). Returns pass rates overall / held-out / seen / per rule."""
    n = len(rows)

    def rate(rs):
        return (sum(1 for r in rs if r['check']['passed']) / len(rs)) if rs else None
    held = [r for r in rows if r['kind'] == heldout_kind]
    seen = [r for r in rows if r['kind'] != heldout_kind]
    rules = {k: (sum(1 for r in rows if r['check']['rules'][k]) / n if n else None) for k in RULE_NAMES}
    return dict(n=n, overall=rate(rows), heldout=dict(n=len(held), rate=rate(held)), seen=dict(n=len(seen), rate=rate(seen)), rules=rules,
                mean_tokens=(sum(r.get('tokens', 0) for r in rows) / n) if n else None)


def bootstrap_diff(base, other, n_boot=2000, seed=0):
    """Paired bootstrap of mean(other) - mean(base) over booleans. Returns (mean, lo95, hi95) or None."""
    n = len(base)
    if n == 0 or n != len(other):
        return None
    diffs = [int(bool(o)) - int(bool(b)) for b, o in zip(base, other)]
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (sum(diffs) / n, boots[int(0.025 * n_boot)], boots[min(n_boot - 1, int(0.975 * n_boot))])


def verdict(stats_a, stats_x):
    """KEEP if X beats A by >=15 pts overall AND >=10 pts on held-out kind AND no rule gets worse by >5 pts. Returns (word, reasons)."""
    why = []
    if stats_a['overall'] is None or stats_x['overall'] is None:
        return 'DROP', ['no results']
    d_all = 100 * (stats_x['overall'] - stats_a['overall'])
    ha, hx = stats_a['heldout']['rate'], stats_x['heldout']['rate']
    d_held = None if ha is None or hx is None else 100 * (hx - ha)
    worst = min((100 * (stats_x['rules'][k] - stats_a['rules'][k]), k) for k in RULE_NAMES)
    ok1, ok2, ok3 = d_all >= 15 - 1e-9, d_held is not None and d_held >= 10 - 1e-9, worst[0] >= -5 - 1e-9
    why.append('overall %+.1f pts (need >= +15): %s' % (d_all, 'ok' if ok1 else 'NO'))
    why.append('held-out kind %s (need >= +10): %s' % ('n/a' if d_held is None else '%+.1f pts' % d_held, 'ok' if ok2 else 'NO'))
    why.append('worst rule "%s" %+.1f pts (must not be below -5): %s' % (worst[1], worst[0], 'ok' if ok3 else 'NO'))
    return ('KEEP' if ok1 and ok2 and ok3 else 'DROP'), why


# ---------------------------------------------------------------- plumbing (no heavy imports)
def setup_dirs():
    for d in (ST, WORK, OUT, LOGS, HF, DATA, CKPT, EVD):
        os.makedirs(d, exist_ok=True)
    os.environ['HF_HOME'] = HF                      # model downloads live under work/ so they can be deleted
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')


def say(stage, msg):
    line = 'ATLAS FACTFIX %s: %s' % (stage, msg)
    print(line, flush=True)
    try:
        with open(ST + '/summary.txt', 'a') as f:
            f.write(line + '\n')
    except OSError:
        pass


def jdump(o, p):
    with open(p, 'w') as f:
        json.dump(o, f, indent=1, default=str)


def jload(name):
    with open('%s/%s.json' % (ST, name)) as f:
        return json.load(f)


def jl_read(p):
    if not os.path.exists(p):
        return []
    with open(p, encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


def jl_write(p, rows, mode='w'):
    with open(p, mode, encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def stage(name):
    def deco(fn):
        STAGES.append((name, fn))
        return fn
    return deco


def sh(cmd, log, cwd=None, timeout=3600, env=None):
    cmd = [str(c) for c in cmd]
    lp = '%s/%s.log' % (LOGS, log)
    with open(lp, 'w') as f:
        p = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, env=env)
    return p.returncode, open(lp, errors='replace').read()


def free_gpu():
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except BaseException:
        pass


# ---------------------------------------------------------------- GPU helpers (heavy imports only inside)
def render_chat(tok, user):
    """Chat template, non-thinking mode. Same for teacher, training and eval."""
    try:
        return tok.apply_chat_template([{'role': 'user', 'content': user}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template([{'role': 'user', 'content': user}], tokenize=False, add_generation_prompt=True)


def get_tok(model_id):
    k = 'tok:' + model_id
    if k not in _C:
        from transformers import AutoTokenizer
        t = AutoTokenizer.from_pretrained(model_id)
        t.padding_side = 'left'
        if t.pad_token is None:
            t.pad_token = t.eos_token
        _C[k] = t
    return _C[k]


def load_causal(model_id, device_map='auto', quant4=False, dtype=None, max_memory=None):
    import torch
    from transformers import AutoModelForCausalLM
    dt = dtype or torch.float16
    kw = dict(device_map=device_map)
    if max_memory:
        kw['max_memory'] = max_memory
    if quant4:
        from transformers import BitsAndBytesConfig
        kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.float16)
    try:
        m = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt, **kw)       # transformers 5.x name
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dt, **kw)  # older name
    return m


def _gen_batch(model, tok, prompts, max_new, sample):
    import torch
    from transformers import GenerationConfig
    enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False)
    dev = next(model.parameters()).device
    enc = {k: v.to(dev) for k, v in enc.items()}
    eos = sorted({i for i in (tok.convert_tokens_to_ids('<|im_end|>'), tok.eos_token_id) if i is not None and i >= 0})
    kw = dict(max_new_tokens=max_new, do_sample=bool(sample), pad_token_id=tok.pad_token_id, eos_token_id=eos)
    if sample:
        kw.update(temperature=TEMP, top_p=TOP_P, top_k=50)
    try:
        with torch.no_grad():
            out = model.generate(**enc, generation_config=GenerationConfig(**kw))
    except torch.cuda.OutOfMemoryError:
        free_gpu()
        if len(prompts) == 1:
            raise
        h = len(prompts) // 2
        a, na = _gen_batch(model, tok, prompts[:h], max_new, sample)
        b, nb = _gen_batch(model, tok, prompts[h:], max_new, sample)
        return a + b, na + nb
    gen = out[:, enc['input_ids'].shape[1]:]
    ntok = (gen != tok.pad_token_id).sum(dim=1).tolist()
    return tok.batch_decode(gen, skip_special_tokens=True), ntok


def generate_texts(model, tok, prompts, max_new, sample, bs, deadline, cb, label=''):
    """Generate for prompts in order, batch by batch; stops at the deadline. cb(start_index, texts, ntokens) after each batch."""
    t0, done = time.time(), 0
    for i in range(0, len(prompts), bs):
        if time.time() > deadline:
            print('ATLAS FACTFIX %s: time cap reached after %d/%d prompts' % (label, done, len(prompts)), flush=True)
            break
        texts, ntok = _gen_batch(model, tok, prompts[i:i + bs], max_new, sample)
        cb(i, texts, ntok)
        done += len(texts)
        print('  [%s] %d/%d prompts, %.0fs' % (label, done, len(prompts), time.time() - t0), flush=True)
    return done


def get_teacher():
    if 'teacher' not in _C:
        tok = get_tok(TEACHER_ID)
        model = load_causal(TEACHER_ID, device_map='auto', max_memory={0: '9GiB', 1: '12GiB'} if _ngpu() > 1 else None)
        model.eval()
        _C['teacher'] = (model, tok)
    return _C['teacher']


def _ngpu():
    import torch
    return torch.cuda.device_count()


def release_teacher(purge):
    _C.pop('teacher', None)
    free_gpu()
    if purge:
        d = '%s/hub/models--%s' % (HF, TEACHER_ID.replace('/', '--'))
        if os.path.abspath(d).startswith(os.path.abspath(WORK)) and os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)          # regenerable teacher download; frees ~16 GB of the 19 GB disk


# ---------------------------------------------------------------- stages
@stage('S0')
def s0():
    import importlib, importlib.util
    import torch
    info = dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.cuda.is_available(), ngpu=torch.cuda.device_count(), smoke=SMOKE)
    assert info['cuda'], 'no GPU: choose GPU T4 x2 in the notebook settings'
    info['gpus'] = [dict(name=torch.cuda.get_device_properties(i).name, mem_gb=round(torch.cuda.get_device_properties(i).total_memory / 2 ** 30, 1))
                    for i in range(info['ngpu'])]
    info['disk_free_gb'] = round(shutil.disk_usage(W).free / 2 ** 30, 1)
    missing = [p for p in ('peft', 'bitsandbytes', 'accelerate') if importlib.util.find_spec(p) is None]
    info['pip_installed'] = missing
    if missing:
        rc, txt = sh([sys.executable, '-m', 'pip', 'install', '-q'] + missing, 'pip_s0', timeout=900)
        importlib.invalidate_caches()
        assert rc == 0, 'pip install failed: ' + txt[-500:]
    import transformers, peft, accelerate  # noqa
    info['transformers'], info['peft'], info['accelerate'] = transformers.__version__, peft.__version__, accelerate.__version__
    try:
        import bitsandbytes
        info['bitsandbytes'] = bitsandbytes.__version__
    except BaseException as e:
        info['bitsandbytes'] = 'IMPORT FAILED %r' % e
    rc, txt = sh(['nvidia-smi'], 'nvidia_smi', timeout=60)
    info['summary'] = 'GPUs=%s torch=%s transformers=%s peft=%s bnb=%s disk_free=%sGB installed=%s' % (
        [g['name'] + ' ' + str(g['mem_gb']) + 'GB' for g in info['gpus']], info['torch'], info['transformers'], info['peft'],
        info['bitsandbytes'], info['disk_free_gb'], missing)
    return info


@stage('S1')
def s1():
    scns = gen_scenarios(N_SCENARIOS, SEED)
    train, test = split_scenarios(scns, HELDOUT_KIND, TEST_FRAC, SEED)
    jl_write(DATA + '/scenarios.jsonl', train + test)
    by_kind = {k: sum(1 for s in scns if s['kind'] == k) for k in KINDS}
    assert all(s['kind'] != HELDOUT_KIND for s in train)
    return dict(n=len(scns), train=len(train), test=len(test), per_kind=by_kind, heldout_kind=HELDOUT_KIND,
                summary='%d scenarios: train %d, test %d (whole kind %r held out)' % (len(scns), len(train), len(test), HELDOUT_KIND))


@stage('S2')
def s2():
    scns = jl_read(DATA + '/scenarios.jsonl')
    order = [s for s in scns if s['split'] == 'test'] + [s for s in scns if s['split'] == 'train']     # test cases first: they matter most
    raw_p = DATA + '/s2_raw.jsonl'
    done = {r['id'] for r in jl_read(raw_p)}
    todo = [s for s in order if s['id'] not in done]
    if todo:
        model, tok = get_teacher()
        prompts = [render_chat(tok, write_prompt(s)) for s in todo]

        def cb(i, texts, ntok):
            jl_write(raw_p, [dict(id=todo[i + j]['id'], raw=t) for j, t in enumerate(texts)], 'a')
        generate_texts(model, tok, prompts, S2_MAX_NEW, True, GEN_BS, time.time() + S2_MAX_SEC, cb, 'S2')
    raw = {r['id']: r['raw'] for r in jl_read(raw_p)}
    valid, fails = [], {}
    for s in order:
        if s['id'] not in raw:
            continue
        txt = clean_output(raw[s['id']])
        ok, r = check_original(txt, s['missing'], s['others'], s['rules'])
        if not ok and not r['length'] and all(v for k, v in r.items() if k != 'length'):
            s = dict(s, rules=fit_rules(s['rules'], count_words(txt)))      # good text, wrong length: move the word window to it
            ok, r = check_original(txt, s['missing'], s['others'], s['rules'])
        if ok:
            valid.append(dict(id=s['id'], kind=s['kind'], split=s['split'], original=txt, missing=s['missing'], others=s['others'], rules=s['rules']))
        else:
            for k, v in r.items():
                if not v:
                    fails[k] = fails.get(k, 0) + 1
    jl_write(DATA + '/s2_valid.jsonl', valid)
    nt = sum(1 for v in valid if v['split'] == 'test')
    return dict(scenarios=len(order), generated=len(raw), valid=len(valid), valid_train=len(valid) - nt, valid_test=nt, fail_reasons=fails,
                summary='teacher texts: %d generated, %d valid (%d train, %d test); rejected by rule: %s' % (len(raw), len(valid), len(valid) - nt, nt, fails))


@stage('S3')
def s3():
    items = [i for i in jl_read(DATA + '/s2_valid.jsonl') if i['split'] == 'train']
    att_p = DATA + '/s3_attempts.jsonl'
    deadline = time.time() + S3_MAX_SEC
    model = tok = None
    for attempt in range(1, S3_SAMPLES + 1):
        atts = jl_read(att_p)
        passed = {a['id'] for a in atts if a['passed']}
        have = {a['id'] for a in atts if a['attempt'] == attempt}
        had_prev = {a['id'] for a in atts if a['attempt'] == attempt - 1} if attempt > 1 else {i['id'] for i in items}
        todo = [i for i in items if i['id'] not in passed and i['id'] not in have and i['id'] in had_prev]
        if not todo:
            continue
        if model is None:
            model, tok = get_teacher()
        prompts = [render_chat(tok, build_prompt(i['original'], i['missing'], i['rules'])) for i in todo]

        def cb(k, texts, ntok, todo=todo, attempt=attempt):
            rows = []
            for j, t in enumerate(texts):
                it = todo[k + j]
                c = check_output(t, it['original'], it['missing'], it['others'], it['rules'])
                rows.append(dict(id=it['id'], attempt=attempt, text=clean_output(t), passed=c['passed'], rules=c['rules']))
            jl_write(att_p, rows, 'a')
        generate_texts(model, tok, prompts, S3_MAX_NEW, True, GEN_BS, deadline, cb, 'S3 try %d' % attempt)
    atts = jl_read(att_p)
    by = {i['id']: i for i in items}
    first_pass, train, per_rule_fail = {}, [], {}
    for a in atts:
        if a['passed'] and a['id'] not in first_pass:
            first_pass[a['id']] = a
        if not a['passed']:
            for k, v in a['rules'].items():
                if not v:
                    per_rule_fail[k] = per_rule_fail.get(k, 0) + 1
    for iid, a in first_pass.items():
        it = by[iid]
        train.append(dict(id=iid, kind=it['kind'], attempt=a['attempt'], prompt=build_prompt(it['original'], it['missing'], it['rules']), answer=a['text']))
    jl_write(DATA + '/s3_train.jsonl', train)
    n1 = sum(1 for a in atts if a['attempt'] == 1)
    p1 = sum(1 for a in atts if a['attempt'] == 1 and a['passed'])
    r = dict(inputs=len(items), attempted=len({a['id'] for a in atts}), first_try_pass=p1, first_try_rate=(p1 / n1 if n1 else None), kept=len(train),
             kept_rate=(len(train) / len(items) if items else None), failed_rules_count=per_rule_fail, too_few=len(train) < MIN_TRAIN)
    r['summary'] = 'teacher repairs: %d inputs, first-try pass %s/%s, kept %d (%.0f%%)%s' % (
        len(items), p1, n1, len(train), 100 * r['kept_rate'] if items else 0, '  WARNING: only %d training examples (< %d)' % (len(train), MIN_TRAIN) if r['too_few'] else '')
    return r


def _train(name, model_id, quant4, max_sec, out_name):
    import torch
    from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training
    data = jl_read(DATA + '/s3_train.jsonl')
    if not data:
        raise RuntimeError('no training data (S3 produced nothing)')
    tok = get_tok(model_id)
    exs = []
    for d in data:
        p = tok(render_chat(tok, d['prompt']), add_special_tokens=False)['input_ids']
        a = tok(d['answer'] + '<|im_end|>', add_special_tokens=False)['input_ids']
        if len(p) + len(a) <= MAXLEN:
            exs.append((p + a, [-100] * len(p) + a))
    ck = '%s/%s' % (CKPT, name)
    os.makedirs(ck, exist_ok=True)
    prog = json.load(open(ck + '/progress.json')) if os.path.exists(ck + '/progress.json') else dict(epochs_done=0, steps=0, losses=[])
    base = load_causal(model_id, device_map={'': 0}, quant4=quant4, dtype=(torch.float16 if quant4 else torch.float32))
    if quant4:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False})
    cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, target_modules=LORA_TARGETS, task_type='CAUSAL_LM')
    if prog['epochs_done'] > 0 and os.path.isdir('%s/epoch%d' % (ck, prog['epochs_done'])):
        model = PeftModel.from_pretrained(base, '%s/epoch%d' % (ck, prog['epochs_done']), is_trainable=True)
        print('  resumed %s from epoch %d' % (name, prog['epochs_done']), flush=True)
    else:
        model = get_peft_model(base, cfg)
        prog = dict(epochs_done=0, steps=0, losses=[])
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    per_step = TRAIN_BS * TRAIN_ACCUM
    total = MAX_STEPS or (math.ceil(len(exs) / per_step) * EPOCHS)
    warm = max(1, int(0.05 * total))

    def lr_at(s):
        if s < warm:
            return LR * (s + 1) / warm
        return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    scaler = torch.amp.GradScaler('cuda')
    pad = tok.pad_token_id
    t0, step, truncated, tokens_seen = time.time(), prog['steps'], False, 0
    run_loss, run_n = [], 0
    dev = torch.device('cuda:0')
    for epoch in range(prog['epochs_done'], EPOCHS):
        order = list(range(len(exs)))
        random.Random(SEED + epoch).shuffle(order)
        micro = 0
        for b in range(0, len(order), TRAIN_BS):
            idx = order[b:b + TRAIN_BS]
            L = max(len(exs[i][0]) for i in idx)
            ids = torch.tensor([exs[i][0] + [pad] * (L - len(exs[i][0])) for i in idx], device=dev)
            lab = torch.tensor([exs[i][1] + [-100] * (L - len(exs[i][1])) for i in idx], device=dev)
            att = torch.tensor([[1] * len(exs[i][0]) + [0] * (L - len(exs[i][0])) for i in idx], device=dev)
            with torch.autocast('cuda', dtype=torch.float16):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            scaler.scale(loss / TRAIN_ACCUM).backward()
            run_loss.append(float(loss.detach()))
            tokens_seen += int(att.sum())
            micro += 1
            if micro % TRAIN_ACCUM == 0 or b + TRAIN_BS >= len(order):
                for g in opt.param_groups:
                    g['lr'] = lr_at(step)
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0:
                    ml = sum(run_loss[-TRAIN_ACCUM * 5:]) / len(run_loss[-TRAIN_ACCUM * 5:])
                    prog['losses'].append([step, round(ml, 4)])
                    print('  [%s] epoch %d step %d/%d loss %.4f %.0fs' % (name, epoch + 1, step, total, ml, time.time() - t0), flush=True)
                if (MAX_STEPS and step >= MAX_STEPS) or time.time() - t0 > max_sec:
                    truncated = True
                    break
        if truncated:
            break
        prog['epochs_done'], prog['steps'] = epoch + 1, step
        model.save_pretrained('%s/epoch%d' % (ck, epoch + 1))
        json.dump(prog, open(ck + '/progress.json', 'w'))
    final = '%s/%s' % (OUT, out_name)
    model.save_pretrained(final)
    peak = round(torch.cuda.max_memory_allocated(0) / 2 ** 30, 2)
    res = dict(examples=len(exs), steps=step, truncated=truncated, seconds=round(time.time() - t0), tokens=tokens_seen, peak_gpu_gb=peak,
               first_loss=prog['losses'][0][1] if prog['losses'] else None, last_loss=prog['losses'][-1][1] if prog['losses'] else None,
               loss_curve=prog['losses'][-40:], adapter=final)
    del model, base, opt
    free_gpu()
    res['summary'] = '%s: trained on %d examples, %d steps%s, loss %s -> %s, peak %.1f GB, %ds' % (
        name, len(exs), step, ' (stopped early)' if truncated else '', res['first_loss'], res['last_loss'], peak, res['seconds'])
    return res


@stage('S4')
def s4():
    release_teacher(purge=True)
    return _train('lora_0.6b', ID_SMALL, False, S4_MAX_SEC, 'lora_0.6b')


@stage('S5')
def s5():
    release_teacher(purge=True)
    return _train('lora_4b', ID_BIG, True, S5_MAX_SEC, 'lora_4b')


def _eval_config(cfg, model_id, adapter, items, deadline):
    p = '%s/%s.json' % (EVD, cfg)
    if os.path.exists(p):
        return json.load(open(p))
    tok = get_tok(model_id)
    model = load_causal(model_id, device_map={'': 0})
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        try:
            model = model.merge_and_unload()
        except BaseException as e:
            print('  merge failed (%r), evaluating unmerged' % e, flush=True)
    model.eval()
    prompts = [render_chat(tok, build_prompt(i['original'], i['missing'], i['rules'])) for i in items]
    order = sorted(range(len(items)), key=lambda k: -len(prompts[k]))      # similar lengths together = less padding
    rows = [None] * len(items)
    secs = [0.0]

    def cb(i, texts, ntok):
        for j, t in enumerate(texts):
            k = order[i + j]
            it = items[k]
            c = check_output(t, it['original'], it['missing'], it['others'], it['rules'])
            rows[k] = dict(id=it['id'], kind=it['kind'], output=clean_output(t), tokens=ntok[j], check=c)
    t0 = time.time()
    generate_texts(model, tok, [prompts[k] for k in order], EVAL_MAX_NEW, False, EVAL_BS, deadline, cb, 'S6 ' + cfg)
    secs = time.time() - t0
    del model
    free_gpu()
    done = [r for r in rows if r is not None]
    res = dict(config=cfg, model=model_id, adapter=adapter, n_done=len(done), seconds=secs, sec_per_example=(secs / len(done) if done else None),
               rows=[r if r is not None else None for r in rows])
    json.dump(res, open(p, 'w'))
    return res


@stage('S6')
def s6():
    valid = [i for i in jl_read(DATA + '/s2_valid.jsonl') if i['split'] == 'test']
    items = pick_eval(valid, EVAL_N, HELDOUT_KIND, SEED)
    if not items:
        raise RuntimeError('no valid test items from S2')
    cfgs = [('A', ID_BIG, None), ('B', ID_SMALL, None), ('C', ID_SMALL, OUT + '/lora_0.6b'), ('D', ID_BIG, OUT + '/lora_4b')]
    deadline = time.time() + S6_MAX_SEC
    results, stats, skipped = {}, {}, []
    for cfg, mid, ad in cfgs:
        if ad and not os.path.isdir(ad):
            skipped.append(cfg + ' (adapter missing)')
            continue
        results[cfg] = _eval_config(cfg, mid, ad, items, deadline)
        # keep only items every finished config has, so comparisons are paired
    ok_idx = [k for k in range(len(items)) if all(r['rows'][k] is not None for r in results.values())]
    for cfg, r in results.items():
        rows = [r['rows'][k] for k in ok_idx]
        stats[cfg] = summarize_rows(rows, HELDOUT_KIND)
        stats[cfg]['sec_per_example'] = r['sec_per_example']
    diffs, verdicts = {}, {}
    for cfg in ('C', 'D'):
        if cfg in results and 'A' in results:
            a = [results['A']['rows'][k]['check']['passed'] for k in ok_idx]
            x = [results[cfg]['rows'][k]['check']['passed'] for k in ok_idx]
            diffs[cfg + '-A'] = bootstrap_diff(a, x, BOOT_N, SEED)
            verdicts[cfg] = verdict(stats['A'], stats[cfg])
    ex = {cfg: [dict(id=r['rows'][k]['id'], kind=r['rows'][k]['kind'], passed=r['rows'][k]['check']['passed'], why={a: b for a, b in r['rows'][k]['check']['reasons'].items() if not r['rows'][k]['check']['rules'][a]},
                     output=r['rows'][k]['output']) for k in ok_idx[:3]] for cfg, r in results.items()}
    line = '; '.join('%s %.0f%%' % (c, 100 * s['overall']) for c, s in stats.items() if s['overall'] is not None)
    return dict(n_items=len(items), n_compared=len(ok_idx), stats=stats, diffs=diffs, verdicts=verdicts, skipped=skipped, examples=ex,
                summary='eval on %d examples: pass rates %s; verdicts %s' % (len(ok_idx), line, {k: v[0] for k, v in verdicts.items()}))


@stage('S7')
def s7():
    from huggingface_hub import snapshot_download
    if not os.path.isdir(LLAMA + '/.git'):
        rc, txt = sh(['git', 'clone', '--depth', '1', '--branch', LLAMA_TAG, LLAMA_URL, LLAMA], 'git_clone', timeout=600)
        if rc != 0:
            rc, txt = sh(['git', 'clone', '--depth', '1', LLAMA_URL, LLAMA], 'git_clone2', timeout=600)
            assert rc == 0, 'git clone failed: ' + txt[-300:]
    sh([sys.executable, '-m', 'pip', 'install', '-q', 'gguf', 'sentencepiece', 'protobuf'], 'pip_s7', timeout=600)
    env = dict(os.environ, PYTHONPATH=LLAMA + '/gguf-py' + os.pathsep + os.environ.get('PYTHONPATH', ''))
    res = {}
    for name, mid in (('lora_0.6b', ID_SMALL), ('lora_4b', ID_BIG)):
        ad = '%s/%s' % (OUT, name)
        if not os.path.isdir(ad):
            res[name] = 'adapter missing'
            continue
        try:
            base = snapshot_download(mid, allow_patterns=['*.json', '*.txt', '*.model', 'merges.txt'])    # config + tokenizer only
            outf = '%s/%s.gguf' % (OUT, name)
            rc, txt = sh([sys.executable, LLAMA + '/convert_lora_to_gguf.py', '--base', base, '--outfile', outf, '--outtype', 'f16', ad],
                         'convert_' + name, timeout=S7_MAX_SEC, env=env)
            res[name] = dict(ok=(rc == 0 and os.path.exists(outf)), size_mb=round(os.path.getsize(outf) / 2 ** 20, 1) if os.path.exists(outf) else None, tail=txt[-300:])
        except BaseException as e:
            res[name] = 'FAILED %r' % e
    return dict(results=res, summary='gguf lora conversion: %s' % {k: (v['ok'] if isinstance(v, dict) else v) for k, v in res.items()})


def _pct(x):
    return 'n/a' if x is None else '%.0f%%' % (100 * x)


@stage('S8')
def s8():
    allr = {}
    for sname in ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7'):
        if os.path.exists('%s/%s.json' % (ST, sname)):
            allr[sname] = jload(sname)
    caps = dict(smoke=SMOKE, n_scenarios=N_SCENARIOS, eval_n=EVAL_N, teacher=TEACHER_ID, epochs=EPOCHS, max_steps=MAX_STEPS, lr=LR, lora_r=LORA_R,
                s2_max_min=S2_MAX_SEC / 60, s3_max_min=S3_MAX_SEC / 60, s4_max_min=S4_MAX_SEC / 60, s5_max_min=S5_MAX_SEC / 60, s6_max_min=S6_MAX_SEC / 60)
    allr['caps'] = caps
    jdump(allr, OUT + '/results.json')
    md = ['# Fact-fix experiment results', '',
          'Question: can a small LoRA add-on make a model insert ONE missing fact into a finished text, changing as little as possible?', '']
    if 'S3' in allr:
        s3r = allr['S3']
        md += ['Training data: %d usable teacher repairs (first-try pass rate %s). %s' % (
            s3r['kept'], _pct(s3r['first_try_rate']), 'WARNING: fewer than %d examples, treat results with care.' % MIN_TRAIN if s3r['too_few'] else 'Enough examples.'), '']
    if 'S6' in allr:
        s6r = allr['S6']
        names = {'A': '4B plain', 'B': '0.6B plain', 'C': '0.6B + LoRA', 'D': '4B + LoRA'}
        md += ['## Pass rates on %d unseen test examples (held-out kind: %s)' % (s6r['n_compared'], HELDOUT_KIND), '',
               '| config | overall | held-out kind | seen kinds | mean tokens | sec/example |', '|---|---|---|---|---|---|']
        for c, s in s6r['stats'].items():
            md.append('| %s %s | %s | %s (n=%d) | %s (n=%d) | %.0f | %s |' % (c, names[c], _pct(s['overall']), _pct(s['heldout']['rate']), s['heldout']['n'], _pct(s['seen']['rate']),
                                                                         s['seen']['n'], s['mean_tokens'] or 0, '%.1f' % s['sec_per_example'] if s['sec_per_example'] else 'n/a'))
        md += ['', 'sec/example is measured with batched generation on a T4, so it is only a rough guide.', '', '## Pass rate per rule', '',
               '| config | ' + ' | '.join(RULE_NAMES) + ' |', '|---|' + '---|' * len(RULE_NAMES)]
        for c, s in s6r['stats'].items():
            md.append('| %s | ' % c + ' | '.join(_pct(s['rules'][k]) for k in RULE_NAMES) + ' |')
        md += ['', '## Difference versus plain 4B (paired bootstrap, 95% interval)', '']
        for k, v in s6r['diffs'].items():
            md.append('- %s: %s' % (k, 'n/a' if v is None else '%+.1f points (95%% interval %+.1f to %+.1f)' % (100 * v[0], 100 * v[1], 100 * v[2])))
        md += ['', '## Verdicts', '']
        for c, (word, why) in s6r['verdicts'].items():
            md.append('- VERDICT %s (%s vs plain 4B): **%s**' % ({'C': 'lora_0.6b', 'D': 'lora_4b'}[c], c, word))
            md += ['  - ' + w for w in why]
        if s6r['skipped']:
            md += ['', 'Skipped: %s' % s6r['skipped']]
    else:
        md += ['Evaluation (S6) did not finish, see state/S6.error.txt.']
    if 'S7' in allr:
        md += ['', 'GGUF LoRA conversion (S7, optional): %s' % allr['S7']['summary']]
    md += ['', 'Stages finished: %s' % sorted(k for k in allr if k.startswith('S')), 'Settings: %s' % caps]
    open(OUT + '/results.md', 'w').write('\n'.join(md) + '\n')
    os.makedirs(OUT + '/data', exist_ok=True)
    for f in ('scenarios.jsonl', 's2_valid.jsonl', 's3_train.jsonl', 's3_attempts.jsonl'):
        if os.path.exists(DATA + '/' + f):
            shutil.copy(DATA + '/' + f, OUT + '/data/' + f)
    if os.path.exists(ST + '/summary.txt'):
        shutil.copy(ST + '/summary.txt', OUT + '/summary.txt')
    shutil.copytree(LOGS, OUT + '/logs', dirs_exist_ok=True)
    need = ('S1', 'S2', 'S3', 'S4', 'S5', 'S6')
    missing = [s for s in need if s not in allr]
    assert os.path.abspath(WORK).startswith(os.path.abspath(W)) and os.path.abspath(WORK) != os.path.abspath(W)
    if missing:
        raise RuntimeError('packaged partial results; stages not finished: %s (intermediates kept for resume)' % missing)
    shutil.rmtree(WORK, ignore_errors=True)       # regenerable intermediates only (downloads, checkpoints, llama.cpp clone)
    return dict(summary='packaged results.md + results.json + adapters into out/; work/ deleted')


# ---------------------------------------------------------------- main
def main():
    if PREFLIGHT and not SMOKE:
        # 1) smoke pass in <BASE>/smoke with a small teacher: catches library/API mistakes in ~30 min instead of hours
        configure(True, teacher=SMOKE_TEACHER, w=BASE + '/smoke')
        print('ATLAS JOB: preflight smoke pass', flush=True)
        run_stages()
        bad = [n for n, _ in STAGES if n not in ('S7', 'S8') and preflight_crash('%s/%s.error.txt' % (ST, n))]
        _C.clear()
        free_gpu()
        shutil.rmtree(BASE + '/smoke/work', ignore_errors=True)
        shutil.rmtree(HF, ignore_errors=True)              # smoke downloads (small teacher etc.); the real run fetches what it needs
        if bad:
            print('ATLAS JOB: preflight FAILED in %s -> real run NOT started (see %s/smoke/state/*.error.txt)' % (bad, BASE), flush=True)
            return
        print('ATLAS JOB: preflight passed -> real run', flush=True)
        configure(False)
    run_stages()


def preflight_crash(path):
    """A smoke-stage error that is a real code crash. 'No training data' only means the small smoke teacher wrote poorly: not a reason
    to block the real run (the 8B teacher writes the real data)."""
    if not os.path.exists(path):
        return False
    return 'no training data' not in open(path).read()


def run_stages():
    print('ATLAS JOB: start factfix%s' % (' (smoke)' if SMOKE else ''), flush=True)
    setup_dirs()
    for name, fn in STAGES:
        p = '%s/%s.json' % (ST, name)
        if os.path.exists(p):
            say(name, 'skipped (state exists)')
            continue
        t0 = time.time()
        try:
            r = fn()
            r['seconds_total'] = round(time.time() - t0)
            jdump(r, p)
            say(name, '%s [%ds]' % (r.get('summary', 'done'), time.time() - t0))
        except BaseException as e:
            tb = traceback.format_exc()
            with open('%s/%s.error.txt' % (ST, name), 'w') as f:
                f.write(tb)
            say(name, 'FAILED %r (traceback in state/%s.error.txt)' % (e, name))
            print(tb[-2500:], flush=True)
            if name == 'S0':
                print('ATLAS JOB: S0 failed, stopping (fix environment first)', flush=True)
                break
        finally:
            if name == 'S3':
                release_teacher(purge=False)
            free_gpu()
    print('ATLAS JOB: done factfix', flush=True)


if (__name__ == '__main__' or os.environ.get('KAGGLE_KERNEL_RUN_TYPE')) and not os.environ.get('ATLAS_NO_RUN'):
    main()
