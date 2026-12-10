# Atlas Kaggle job: MoE smoke test. Dense Qwen3-0.6B -> equivalent Qwen3-MoE (llama.cpp format), quality when only some experts run.
# One cell, resumable: each stage writes /kaggle/working/state/<stage>.json and is skipped if it exists. Summary lines: "ATLAS SMOKE <stage>: ...".
import os, sys, json, time, math, re, shutil, subprocess, traceback, random
print('ATLAS JOB: start moe_smoke', flush=True)
W = os.environ.get('ATLAS_W', '/kaggle/working')
ST, WORK, OUT = W + '/state', W + '/work', W + '/out'
LOGS, PROF, HF, GG = WORK + '/logs', WORK + '/prof', WORK + '/hf', WORK + '/gguf'
for _d in (ST, WORK, OUT, LOGS, PROF, HF, GG):
    os.makedirs(_d, exist_ok=True)
NCPU = os.cpu_count() or 4
MODEL_ID, SEQ, BS = 'Qwen/Qwen3-0.6B', 512, 4
LLAMA = WORK + '/llama.cpp'
BIN = LLAMA + '/build/bin'
LLAMA_TAG, LLAMA_URL = 'b12977', 'https://github.com/ggml-org/llama.cpp'
EXPERTS, KINDS, FR = (6, 12, 24), ('random', 'coact', 'contrib'), (0.25, 0.5, 0.75, 1.0)
ROUTER_STD = 2e-3   # target std of the (scaled) router logits, see S7
NSUB = 20           # first NSUB sequences of each holdout set = the part llama-perplexity sees (interleaved text)
STAGES = []


def say(stage, msg):
    line = 'ATLAS SMOKE %s: %s' % (stage, msg)
    print(line, flush=True)
    with open(ST + '/summary.txt', 'a') as f:
        f.write(line + '\n')


def jdump(o, p):
    with open(p, 'w') as f:
        json.dump(o, f, indent=1, default=str)


def jload(name):
    with open('%s/%s.json' % (ST, name)) as f:
        return json.load(f)


def stage(name):
    def deco(fn):
        STAGES.append((name, fn))
        return fn
    return deco


def sh(cmd, log, cwd=None, timeout=3600, merge=True):
    """Run a command; stdout(+stderr if merge) goes to work/logs/<log>.log. Returns (returncode, text). merge=False: text is stdout only."""
    cmd = [str(c) for c in cmd]
    lp = '%s/%s.log' % (LOGS, log)
    with open(lp, 'w') as f:
        if merge:
            p = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
            txt = ''
        else:
            p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=f, timeout=timeout)
            txt = p.stdout.decode('utf8', 'replace')
    if merge:
        txt = open(lp, errors='replace').read()
    return p.returncode, txt


import torch
import torch.nn.functional as F

_C = {}


def dense_dir():
    if 'dd' not in _C:
        from huggingface_hub import snapshot_download
        _C['dd'] = snapshot_download(MODEL_ID)
    return _C['dd']


def get_tok():
    if 'tok' not in _C:
        from transformers import AutoTokenizer
        t = AutoTokenizer.from_pretrained(dense_dir())
        t.model_max_length = 10 ** 9
        _C['tok'] = t
    return _C['tok']


def kbud(E, frac):
    return max(1, int(math.floor(frac * E + 0.5)))   # round half up (python round() is banker's)


# ---------------------------------------------------------------- simulation machinery (S5/S6/S7)
class Sim:
    active = False
    cfg = None


SIM = Sim()


def install_sim(model):
    """Monkeypatch every layer's mlp.forward; behaves exactly like the original unless SIM.active."""
    for li, layer in enumerate(model.model.layers):
        mlp = layer.mlp
        orig = mlp.forward

        def fwd(x, _mlp=mlp, _orig=orig, _li=li):
            if not SIM.active:
                return _orig(x)
            return sim_mlp(_mlp, _li, x)
        mlp.forward = fwd


def get_model():
    if 'm' not in _C:
        from transformers import AutoModelForCausalLM
        try:
            m = AutoModelForCausalLM.from_pretrained(dense_dir(), torch_dtype=torch.float16)
        except TypeError:
            m = AutoModelForCausalLM.from_pretrained(dense_dir(), dtype=torch.float16)
        m = m.to('cuda:0').eval()
        for p in m.parameters():
            p.requires_grad_(False)
        install_sim(m)
        _C['m'] = m
    return _C['m']


def prep(E, part, sel, k, router=None, seed=0):
    """part: LongTensor [L,E,width]. sel: oracle|router|random. router: [L,E,H] float32 (unscaled trained weights)."""
    m = get_model()
    dev = 'cuda:0'
    perms, wds = [], []
    for li, layer in enumerate(m.model.layers):
        perm = part[li].reshape(-1).to(dev)
        wd = layer.mlp.down_proj.weight                         # [H, I]
        wds.append(wd[:, perm].t().reshape(E, -1, wd.shape[0]).contiguous())   # [E,width,H]
        perms.append(perm)
    gen = torch.Generator(device=dev)
    gen.manual_seed(1234 + seed)
    return dict(E=E, sel=sel, k=k, router=None if router is None else router.to(dev).float(), _perm=perms, _wd=wds, _gen=gen)


def sim_mlp(mlp, li, x):
    c = SIM.cfg
    E, k = c['E'], c['k']
    shp = x.shape
    x2 = x.reshape(-1, shp[-1])
    act = F.silu(mlp.gate_proj(x2)) * mlp.up_proj(x2)                       # [T,I] full activations
    ap = act[:, c['_perm'][li]].view(x2.shape[0], E, -1).transpose(0, 1)    # [E,T,width]
    Fe = torch.bmm(ap, c['_wd'][li])                                        # [E,T,H] expert outputs F_e
    if k >= E:
        return Fe.sum(0, dtype=torch.float32).to(x.dtype).view(shp)
    if c['sel'] == 'oracle':
        score = Fe.float().norm(dim=-1)
    elif c['sel'] == 'router':
        score = (x2.float() @ c['router'][li].t()).t()
    else:
        score = torch.rand(E, x2.shape[0], device=x.device, generator=c['_gen'])
    mask = torch.zeros(E, x2.shape[0], device=x.device, dtype=Fe.dtype)
    mask.scatter_(0, score.topk(k, dim=0).indices, 1.0)
    return (Fe * mask.unsqueeze(-1)).sum(0, dtype=torch.float32).to(x.dtype).view(shp)


def hold():
    if 'hold' not in _C:
        t = torch.load(WORK + '/tokens.pt')
        _C['hold'] = {'prose': t['hold_prose'], 'code': t['hold_code']}
    return _C['hold']


def seq_metrics(ld, lm, ids):
    """ld/lm: logits [B,S,V] (dense / moe). Per-sequence sums over the S-1 predicted positions."""
    tgt = ids[:, 1:]
    ld = ld[:, :-1].float().log_softmax(-1)
    lm = lm[:, :-1].float().log_softmax(-1)
    nll = -lm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(1)
    dnll = -ld.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(1)
    kl = (ld.exp() * (ld - lm)).sum(-1).sum(1)
    ag = (ld.argmax(-1) == lm.argmax(-1)).float().sum(1)
    return nll.double().cpu(), dnll.double().cpu(), kl.double().cpu(), ag.double().cpu()


def summarize(res):
    cnt = SEQ - 1
    out = {}
    allv = {key: torch.cat([res[n][key] for n in res]) for key in ('nll', 'dnll', 'kl', 'ag')}
    for n in list(res) + ['all']:
        r = allv if n == 'all' else res[n]
        out['ppl_' + n] = math.exp(r['nll'].sum().item() / (len(r['nll']) * cnt))
        out['kl_' + n] = r['kl'].sum().item() / (len(r['kl']) * cnt)
        out['top1_' + n] = r['ag'].sum().item() / (len(r['ag']) * cnt)
    out['dense_ppl_all'] = math.exp(allv['dnll'].sum().item() / (len(allv['dnll']) * cnt))
    sub = torch.cat([res[n]['nll'][:NSUB] for n in res])
    out['ppl_sub'] = math.exp(sub.sum().item() / (len(sub) * cnt))
    return out


@torch.no_grad()
def run_cfg(cfg):
    """cfg=None: dense only. Runs dense and MoE-simulation in lockstep on the holdout; returns ppl/KL/top1."""
    m = get_model()
    res = {}
    for name, ids in hold().items():
        acc = {key: [] for key in ('nll', 'dnll', 'kl', 'ag')}
        for b in range(0, ids.shape[0], BS):
            x = ids[b:b + BS].to('cuda:0')
            SIM.active = False
            ld = m(input_ids=x, use_cache=False).logits
            if cfg is None:
                lm = ld
            else:
                SIM.cfg, SIM.active = cfg, True
                try:
                    lm = m(input_ids=x, use_cache=False).logits
                finally:
                    SIM.active = False
            for key, v in zip(('nll', 'dnll', 'kl', 'ag'), seq_metrics(ld, lm, x)):
                acc[key].append(v)
            del ld, lm
        res[name] = {key: torch.cat(v) for key, v in acc.items()}
    return summarize(res)


@torch.no_grad()
def hf_eval(model):
    """Plain perplexity of any HF causal LM on the holdout (used for the exported MoE checkpoints)."""
    res = {}
    for name, ids in hold().items():
        nl = []
        for b in range(0, ids.shape[0], BS):
            x = ids[b:b + BS].to('cuda:0')
            lg = model(input_ids=x, use_cache=False).logits[:, :-1].float()
            ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction='none').view(x.shape[0], -1)
            nl.append(ce.sum(1).double().cpu())
            del lg
        res[name] = torch.cat(nl)
    cnt = SEQ - 1
    allnll = torch.cat(list(res.values()))
    out = {'ppl_' + n: math.exp(v.sum().item() / (len(v) * cnt)) for n, v in res.items()}
    out['ppl_all'] = math.exp(allnll.sum().item() / (len(allnll) * cnt))
    sub = torch.cat([v[:NSUB] for v in res.values()])
    out['ppl_sub'] = math.exp(sub.sum().item() / (len(sub) * cnt))
    return out


def rel(a, b):
    return abs(a / b - 1.0)


# ---------------------------------------------------------------- S0
@stage('S0')
def s0():
    import transformers
    info = dict(torch=torch.__version__, transformers=transformers.__version__, python=sys.version.split()[0],
                cuda=torch.cuda.is_available(), ngpu=torch.cuda.device_count(), cpu_count=NCPU)
    assert info['cuda'] and info['ngpu'] >= 1, 'no GPU: turn on GPU T4 in the notebook settings'
    gpus = []
    for i in range(info['ngpu']):
        p = torch.cuda.get_device_properties(i)
        gpus.append(dict(name=p.name, mem_gb=round(p.total_memory / 2 ** 30, 1), cc='%d.%d' % (p.major, p.minor)))
    info['gpus'] = gpus
    info['fp16_ok'] = all(torch.cuda.get_device_properties(i).major >= 6 for i in range(info['ngpu']))
    info['bf16_native'] = any(torch.cuda.get_device_properties(i).major >= 8 for i in range(info['ngpu']))
    du = shutil.disk_usage(W)
    info['disk_free_gb'] = round(du.free / 2 ** 30, 1)
    try:
        from transformers import Qwen3MoeForCausalLM, Qwen3MoeConfig  # noqa
        info['qwen3moe'] = True
    except ImportError:
        sh([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers'], 'pip_transformers')
        raise RuntimeError('transformers had no Qwen3MoE (needs >=4.51); upgraded it. RESTART the session (Run > Restart) and run this cell again.')
    import datasets, safetensors  # noqa
    info['summary'] = 'GPUs=%s torch=%s transformers=%s fp16=%s bf16_native=%s disk_free=%sGB cpus=%d' % (
        [g['name'] + ' ' + str(g['mem_gb']) + 'GB' for g in gpus], info['torch'], info['transformers'], info['fp16_ok'], info['bf16_native'], info['disk_free_gb'], NCPU)
    return info


# ---------------------------------------------------------------- S1
@stage('S1')
def s1():
    t0 = time.time()
    used = LLAMA_TAG
    if not os.path.isdir(LLAMA + '/.git'):
        shutil.rmtree(LLAMA, ignore_errors=True)
        rc, _ = sh(['git', 'clone', '--depth', '1', '--branch', LLAMA_TAG, LLAMA_URL, LLAMA], 'git_clone')
        if rc != 0:
            shutil.rmtree(LLAMA, ignore_errors=True)
            used = 'default-branch (tag %s not found)' % LLAMA_TAG
            rc, _ = sh(['git', 'clone', '--depth', '1', LLAMA_URL, LLAMA], 'git_clone2')
        assert rc == 0, 'git clone failed, see work/logs/git_clone2.log'
    if not shutil.which('cmake'):
        sh([sys.executable, '-m', 'pip', 'install', '-q', 'cmake'], 'pip_cmake')
    rc, txt = sh(['cmake', '-S', LLAMA, '-B', LLAMA + '/build', '-DCMAKE_BUILD_TYPE=Release', '-DGGML_CUDA=OFF', '-DLLAMA_CURL=OFF',
                  '-DLLAMA_BUILD_TESTS=OFF'], 'cmake_configure')
    assert rc == 0, 'cmake configure failed:\n' + txt[-1500:]
    rc, txt = sh(['cmake', '--build', LLAMA + '/build', '--config', 'Release', '-j', NCPU, '--target', 'llama-perplexity', 'llama-quantize', 'llama-bench'],
                 'cmake_build', timeout=3300)
    assert rc == 0, 'cmake build failed:\n' + txt[-2500:]
    for b in ('llama-perplexity', 'llama-quantize', 'llama-bench'):
        assert os.path.exists('%s/%s' % (BIN, b)), 'missing binary ' + b
    rc, txt = sh([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', LLAMA + '/gguf-py'], 'pip_gguf')
    assert rc == 0, 'pip gguf-py failed:\n' + txt[-1500:]
    sh([sys.executable, '-m', 'pip', 'install', '-q', 'sentencepiece', 'protobuf', 'pyyaml', 'tqdm'], 'pip_conv_reqs')   # NOT the repo requirements file: it pins torch
    conv = LLAMA + '/convert_hf_to_gguf.py'
    assert os.path.exists(conv)
    import glob    # newer llama.cpp splits the converter into several files: search all of them
    sup = any('Qwen3MoeForCausalLM' in open(f, errors='replace').read() for f in glob.glob(LLAMA + '/**/*.py', recursive=True) if 'test' not in f)
    rev = sh(['git', '-C', LLAMA, 'rev-parse', '--short', 'HEAD'], 'git_rev')[1].strip()
    sec = round(time.time() - t0)
    return dict(tag_used=used, rev=rev, convert_supports_qwen3moe=sup, seconds_build=sec, summary='llama.cpp %s rev %s built in %ds; convert supports Qwen3MoeForCausalLM: %s' % (used, rev, sec, sup))


# ---------------------------------------------------------------- S2
@stage('S2')
def s2():
    import sysconfig
    from datasets import load_dataset
    tok = get_tok()
    ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1')   # newer datasets needs the full repo id

    def ptoks(split, nchar):
        return tok(''.join(ds[split]['text'])[:nchar], add_special_tokens=False)['input_ids']

    def ctoks(files, target):
        out = []
        for p in files:
            try:
                t = open(p, encoding='utf8', errors='ignore').read()
            except OSError:
                continue
            out += tok(t, add_special_tokens=False)['input_ids']
            if len(out) >= target:
                break
        assert len(out) >= target, 'not enough code tokens: %d < %d' % (len(out), target)
        return out[:target]

    std = sysconfig.get_paths()['stdlib']
    skip = {'test', 'tests', 'site-packages', '__pycache__', 'idlelib', 'lib2to3', 'turtledemo', 'ensurepip', 'dist-packages'}
    files = []
    for root, dirs, fs in os.walk(std):
        dirs[:] = sorted(d for d in dirs if d not in skip and not d.startswith('.'))
        for f in sorted(fs):
            p = os.path.join(root, f)
            if f.endswith('.py') and 3000 <= os.path.getsize(p) <= 150000:
                files.append(p)
    assert len(files) >= 40, 'too few stdlib .py files under ' + std
    random.Random(0).shuffle(files)
    nh = max(10, len(files) // 5)
    hold_files, prof_files = files[:nh], files[nh:]       # split BY FILE
    nseq = 39                                             # 39*512 = 19968 tokens per holdout half
    pt = ptoks('train', 500000)[:75 * 1024]
    pc = ctoks(prof_files, 75 * 1024)
    prof = torch.tensor(pt + pc)
    prof = prof[:(len(prof) // SEQ) * SEQ].view(-1, SEQ)
    hp = torch.tensor(ptoks('test', 150000)[:nseq * SEQ])
    hc = torch.tensor(ctoks(hold_files, nseq * SEQ))
    assert len(hp) == nseq * SEQ, 'not enough wikitext test tokens'
    hp, hc = hp.view(nseq, SEQ), hc.view(nseq, SEQ)
    torch.save(dict(profile=prof, hold_prose=hp, hold_code=hc), WORK + '/tokens.pt')
    parts = []
    for i in range(nseq):    # interleaved so that the first chunks seen by llama-perplexity contain both prose and code
        parts += [tok.decode(hp[i].tolist()), tok.decode(hc[i].tolist())]
    open(WORK + '/holdout.txt', 'w', encoding='utf8').write('\n\n'.join(parts))
    return dict(profile_tokens=prof.numel(), holdout_tokens_each=hp.numel(), code_files_total=len(files), code_files_holdout=nh, stdlib=std,
                summary='profile %d tok (half prose, half code); holdout %d+%d tok; %d stdlib files (%d held out)' % (prof.numel(), hp.numel(), hc.numel(), len(files), nh))


# ---------------------------------------------------------------- S3
@stage('S3')
def s3():
    m = get_model()
    layers = m.model.layers
    L, I = len(layers), layers[0].mlp.gate_proj.weight.shape[0]
    assert I == 3072, 'unexpected intermediate size %d' % I
    prof = torch.load(WORK + '/tokens.pt')['profile']
    N = prof.shape[0]
    T = N * SEQ
    g = torch.Generator().manual_seed(0)
    sel = torch.zeros(T, dtype=torch.bool)
    sel[torch.randperm(T, generator=g)[:min(20000, T)]] = True
    sel = sel.to('cuda:0')
    wn = [ly.mlp.down_proj.weight.float().norm(dim=0) for ly in layers]     # ||W_down[:, j]||_2, [I]
    s_abs = torch.zeros(L, I, device='cuda:0')
    s_con = torch.zeros(L, I, device='cuda:0')
    xs, acts = [[] for _ in range(L)], [[] for _ in range(L)]
    off = [0]

    def mk(li):
        def hook(mod, args):
            x = args[0].reshape(-1, args[0].shape[-1])
            a = F.silu(mod.gate_proj(x)) * mod.up_proj(x)                    # [tok,I]
            af = a.abs().float()
            s_abs[li] += af.sum(0)
            s_con[li] += (af * wn[li]).sum(0)
            msk = sel[off[0]:off[0] + x.shape[0]]
            xs[li].append(x[msk].cpu())
            acts[li].append(a[msk].cpu())
        return hook
    hs = [ly.mlp.register_forward_pre_hook(mk(li)) for li, ly in enumerate(layers)]
    try:
        with torch.no_grad():
            for b in range(0, N, 8):          # 8 sequences of 512 tokens per chunk
                x = prof[b:b + 8].to('cuda:0')
                off[0] = b * SEQ
                m(input_ids=x, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    torch.save(dict(mean_abs=(s_abs / T).cpu(), contrib=(s_con / T).cpu(), wd_norm=torch.stack(wn).cpu()), PROF + '/stats.pt')
    for li in range(L):
        torch.save(dict(x=torch.cat(xs[li]), act=torch.cat(acts[li])), '%s/layer%d.pt' % (PROF, li))
        xs[li], acts[li] = None, None
    ma = (s_abs / T).cpu()
    dead = float((ma < 1e-3).float().mean())
    return dict(layers=L, tokens=T, sampled_rows=int(sel.sum().item()), frac_neurons_mean_abs_lt_1e3=dead, mean_abs_per_layer=[round(float(v), 4) for v in ma.mean(1)],
                summary='%d layers, %d tokens profiled, %d rows sampled/layer, weak neurons(<1e-3)=%.1f%%' % (L, T, int(sel.sum().item()), 100 * dead))


# ---------------------------------------------------------------- S4
def balanced_assign(d, cap):
    """d [N,E] distances. Equal-capacity assignment: in rounds, every unassigned neuron proposes its nearest non-full cluster;
    each cluster accepts its closest proposers up to remaining capacity. Terminates (each round fills >=1 slot)."""
    N, E = d.shape
    dev = d.device
    assign = torch.full((N,), -1, dtype=torch.long, device=dev)
    remaining = torch.full((E,), cap, dtype=torch.long, device=dev)
    for _ in range(N + 5):
        un = (assign < 0).nonzero().squeeze(1)
        if un.numel() == 0:
            break
        du = d[un].clone()
        du[:, remaining <= 0] = float('inf')
        bd, best = du.min(1)
        o1 = torch.argsort(bd)
        order = o1[torch.argsort(best[o1], stable=True)]
        bs = best[order]
        counts = torch.bincount(bs, minlength=E)
        starts = torch.cumsum(counts, 0) - counts
        rank = torch.arange(len(order), device=dev) - starts[bs]
        ok = rank < remaining[bs]
        assign[un[order[ok]]] = bs[ok]
        remaining -= torch.bincount(bs[ok], minlength=E)
    assert (assign >= 0).all() and bool((remaining == 0).all()), 'balanced assignment failed'
    return assign


def balanced_kmeans(Fm, E, iters, seed):
    N = Fm.shape[0]
    cap = N // E
    g = torch.Generator().manual_seed(seed)
    C = Fm[torch.randperm(N, generator=g)[:E].to(Fm.device)].clone()
    f2 = (Fm * Fm).sum(1, keepdim=True)
    for _ in range(iters):
        d = f2 - 2 * Fm @ C.t() + (C * C).sum(1)[None]
        a = balanced_assign(d, cap)
        C = torch.zeros_like(C).index_add_(0, a, Fm) / cap
    return a


def to_idx(a, E):
    return torch.stack([(a == e).nonzero().squeeze(1).sort()[0] for e in range(E)]).cpu()


@stage('S4')
def s4():
    st = torch.load(PROF + '/stats.pt')
    L = st['mean_abs'].shape[0]
    I = st['mean_abs'].shape[1]
    parts = {'%d_%s' % (E, k): [] for E in EXPERTS for k in KINDS}
    t0 = time.time()
    for li in range(L):
        act = torch.load('%s/layer%d.pt' % (PROF, li))['act'].to('cuda:0').abs().float()    # [rows,I]
        col = act.t().contiguous()                                                          # [I,rows]  neuron features = |act| columns
        fco = col / col.norm(dim=1, keepdim=True).clamp_min(1e-8)                           # coact: L2-normalised
        # contrib: |act| * ||W_down col||. NOT column-normalised (normalising would cancel the scalar and equal coact);
        # a global scale keeps magnitudes ~1 so high-contribution neurons stay far from low ones in plain Euclidean k-means.
        fcn = col * st['wd_norm'][li].to('cuda:0')[:, None]
        fcn = fcn / fcn.norm(dim=1).mean().clamp_min(1e-8)
        for E in EXPERTS:
            gen = torch.Generator().manual_seed(100 + li * 31 + E)
            parts['%d_random' % E].append(torch.randperm(I, generator=gen).view(E, I // E).sort(1)[0])
            parts['%d_coact' % E].append(to_idx(balanced_kmeans(fco, E, 15, 7 + li), E))
            parts['%d_contrib' % E].append(to_idx(balanced_kmeans(fcn, E, 15, 11 + li), E))
        del act, col, fco, fcn
        print('  S4 layer %d/%d done (%.0fs)' % (li + 1, L, time.time() - t0), flush=True)
    out = {k: torch.stack(v) for k, v in parts.items()}          # [L,E,width]
    for k, v in out.items():
        E = int(k.split('_')[0])
        assert v.shape == (L, E, I // E) and all(len(set(v[li].reshape(-1).tolist())) == I for li in range(L)), 'partition ' + k + ' is not a partition'
    torch.save(out, WORK + '/parts.pt')
    return dict(keys=list(out), shape_example=list(out['12_coact'].shape), seconds=round(time.time() - t0), summary='partitions saved: %s (each checked to cover all %d neurons exactly once)' % (list(out), I))


# ---------------------------------------------------------------- S5
def row(E, kind, sel, fr, k, r):
    d = dict(E=E, part=kind, sel=sel, frac=fr, k=k)
    d.update({a: round(b, 5) for a, b in r.items()})
    return d


@stage('S5')
def s5():
    parts = torch.load(WORK + '/parts.pt')
    dense = run_cfg(None)
    assert dense['ppl_all'] < 200, 'dense fp16 perplexity looks broken: %s' % dense
    rows = []
    t0 = time.time()
    for E in EXPERTS:
        for kind in KINDS:
            for fr in FR:
                k = kbud(E, fr)
                r = run_cfg(prep(E, parts['%d_%s' % (E, kind)], 'oracle', k))
                rows.append(row(E, kind, 'oracle', fr, k, r))
                if fr == 1.0:
                    assert rel(r['ppl_all'], dense['ppl_all']) < 0.005, 'k=E must equal dense: E=%d %s moe %.4f dense %.4f' % (E, kind, r['ppl_all'], dense['ppl_all'])
                print('  S5 E=%d %s oracle %d%%: ppl %.3f KL %.4f (%.0fs)' % (E, kind, fr * 100, r['ppl_all'], r['kl_all'], time.time() - t0), flush=True)
        for fr in FR[:3]:
            k = kbud(E, fr)
            r = run_cfg(prep(E, parts['%d_coact' % E], 'random', k, seed=E))
            rows.append(row(E, 'coact', 'randomsel', fr, k, r))
    best = {}
    for E in EXPERTS:
        c = [r for r in rows if r['E'] == E and r['sel'] == 'oracle' and r['frac'] == 0.25]
        best[E] = min(c, key=lambda r: r['kl_all'])['part']
    ex = [r for r in rows if r['E'] == 12 and r['frac'] == 0.25]
    s = '; '.join('%s/%s ppl %.1f KL %.3f' % (r['part'], r['sel'], r['ppl_all'], r['kl_all']) for r in ex)
    return dict(dense=dense, rows=rows, best_part_by_kl_at_25=best, summary='dense ppl %.2f (prose %.2f code %.2f). E=12 at 25%%: %s. best partition %s' % (
        dense['ppl_all'], dense['ppl_prose'], dense['ppl_code'], s, best))


# ---------------------------------------------------------------- S6
def train_router(x, norms, E, steps=300):
    """x [n,H] float32, norms [n,E] = ||F_e|| per token. Soft target = fraction of budgets (25/50/75%) in which the expert is in the oracle top-k
    (BCE with logits). No bias (Qwen3MoE's gate has none). Returns raw weight [E,H] in original x units and held-out recall per budget."""
    n, H = x.shape
    ntr = int(n * 0.8)
    ranks = norms.argsort(1, descending=True).argsort(1)
    y = sum((ranks < kbud(E, fr)).float() for fr in FR[:3]) / 3.0
    sc = x.std().item() + 1e-8
    xs = x / sc
    w = torch.zeros(E, H, device=x.device, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.02)
    for _ in range(steps):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(xs[:ntr] @ w.t(), y[:ntr]).backward()
        opt.step()
    rec = {}
    with torch.no_grad():
        lg = xs[ntr:] @ w.t()
        for fr in FR[:3]:
            k = kbud(E, fr)
            pm = torch.zeros_like(lg).scatter_(1, lg.topk(k, 1).indices, 1.0)
            om = (ranks[ntr:] < k).float()
            rec[fr] = ((pm * om).sum(1) / k).mean().item()
    return (w.detach() / sc), rec


@stage('S6')
def s6():
    s5r = jload('S5')
    parts = torch.load(WORK + '/parts.pt')
    m = get_model()
    L = len(m.model.layers)
    routers, recalls, bestp = {}, {}, {}
    t0 = time.time()
    for E in (6, 12, 24):
        kind = s5r['best_part_by_kl_at_25'][str(E)]
        bestp[E] = kind
        part = parts['%d_%s' % (E, kind)]
        ws, rc = [], {fr: [] for fr in FR[:3]}
        for li in range(L):
            d = torch.load('%s/layer%d.pt' % (PROF, li))
            x, act = d['x'].to('cuda:0').float(), d['act'].to('cuda:0')
            perm = part[li].reshape(-1).to('cuda:0')
            wd = m.model.layers[li].mlp.down_proj.weight[:, perm].t().reshape(E, -1, x.shape[1]).contiguous()
            nrm = []
            with torch.no_grad():
                for c in range(0, x.shape[0], 4096):
                    ap = act[c:c + 4096][:, perm].view(-1, E, act.shape[1] // E).transpose(0, 1)
                    nrm.append(torch.bmm(ap, wd).float().norm(dim=-1).t())
            w, r = train_router(x, torch.cat(nrm), E)
            ws.append(w.cpu())
            for fr in r:
                rc[fr].append(r[fr])
        routers[E] = torch.stack(ws)
        recalls[E] = {str(fr): round(sum(v) / len(v), 4) for fr, v in rc.items()}
        print('  S6 E=%d (%s) recall %s (%.0fs)' % (E, kind, recalls[E], time.time() - t0), flush=True)
    torch.save(dict(routers=routers, best_part=bestp), WORK + '/routers.pt')
    rows = []
    for E in (6, 12, 24):
        for fr in FR[:3]:
            k = kbud(E, fr)
            r = run_cfg(prep(E, parts['%d_%s' % (E, bestp[E])], 'router', k, router=routers[E]))
            rows.append(row(E, bestp[E], 'router', fr, k, r))
    s = '; '.join('E=%d %d%%: recall %.2f (random %.2f) ppl %.1f KL %.3f' % (r['E'], r['frac'] * 100, recalls[r['E']][str(r['frac'])], r['frac'], r['ppl_all'], r['kl_all'])
                  for r in rows if r['frac'] == 0.25 or r['E'] == 12)
    return dict(best_part=bestp, recall=recalls, rows=rows, summary=s)


# ---------------------------------------------------------------- S7
def variants():
    out = []
    for E in (12, 6):
        for k in (E, kbud(E, 0.25), kbud(E, 0.5)):
            out.append((E, k, 'moe_E%d_k%d' % (E, k)))
    return out


@stage('S7')
def s7():
    from safetensors.torch import save_file
    from transformers import Qwen3MoeForCausalLM, Qwen3MoeConfig
    m = get_model()
    rt = torch.load(WORK + '/routers.pt')
    parts = torch.load(WORK + '/parts.pt')
    tok = get_tok()
    raw = json.load(open(dense_dir() + '/config.json'))
    tie = bool(raw.get('tie_word_embeddings', False))
    H = raw['hidden_size']
    L = len(m.model.layers)
    dsd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    assert 'model.embed_tokens.weight' in dsd and 'model.layers.0.mlp.gate_proj.weight' in dsd
    xrows = [torch.load('%s/layer%d.pt' % (PROF, li))['x'][:4000].to('cuda:0').float() for li in range(L)]
    results = []
    for E, k, name in variants():
        kind = rt['best_part'][E]
        part = parts['%d_%s' % (E, kind)]
        Wr = rt['routers'][E]                                    # [L,E,H] fp32, trained
        d = '%s/%s' % (HF, name)
        os.makedirs(d, exist_ok=True)
        sd = {}
        for key, v in dsd.items():
            if '.mlp.' in key or (key == 'lm_head.weight' and tie):
                continue
            sd[key] = v.clone().contiguous()
        sub, f16bad, agree, scales = [], [], [], []
        for li in range(L):
            pre = 'model.layers.%d.mlp.' % li
            Wg, Wu, Wd = [dsd[pre + n + '_proj.weight'] for n in ('gate', 'up', 'down')]
            for e in range(E):
                idx = part[li, e]
                sd[pre + 'experts.%d.gate_proj.weight' % e] = Wg[idx, :].clone().contiguous()
                sd[pre + 'experts.%d.up_proj.weight' % e] = Wu[idx, :].clone().contiguous()
                # x k: HF/llama.cpp router weights (softmax over the k selected, renormalised) come out ~1/k each, so the k restores weight ~1 = exact skipping.
                sd[pre + 'experts.%d.down_proj.weight' % e] = (Wd[:, idx].float() * k).half().contiguous()
            if k >= E:
                R = torch.zeros(E, H)    # all logits equal -> softmax exactly 1/E
            else:
                # Router trick: softmax(s*logits) over the selected k is ~uniform (each ~1/k) when s*logits is tiny, while top-k ORDER is unchanged
                # (s>0 per layer). s is chosen so the within-token spread of the logits (std over experts) is ROUTER_STD.
                xr = xrows[li]
                lg = xr @ Wr[li].to('cuda:0').t()
                lc = lg - lg.mean(1, keepdim=True)
                s = ROUTER_STD / lc.pow(2).mean().sqrt().item()
                R = (Wr[li] * s)
                R16 = R.to('cuda:0').half().float()
                a = lg.topk(k, 1).indices
                b = (xr @ R16.t()).topk(k, 1).indices
                agree.append((torch.zeros(lg.shape[0], E, device='cuda:0').scatter_(1, a, 1) * torch.zeros(lg.shape[0], E, device='cuda:0').scatter_(1, b, 1)).sum(1).mean().item() / k)
                f16bad.append(float((R.abs() < 6.1e-5).float().mean()))
                scales.append(s)
            sd[pre + 'gate.weight'] = R.float().contiguous()
        save_file(sd, d + '/model.safetensors', metadata={'format': 'pt'})
        cfg = dict(raw)
        cfg.update(model_type='qwen3_moe', architectures=['Qwen3MoeForCausalLM'], num_experts=E, num_experts_per_tok=k, moe_intermediate_size=3072 // E,
                   norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[], output_router_logits=False, router_aux_loss_coef=0.001, intermediate_size=3072, torch_dtype='float16')
        if 'dtype' in cfg:
            cfg['dtype'] = 'float16'
        c2 = Qwen3MoeConfig.from_dict(dict(cfg))           # validates the field names; the raw dict is what we write (keeps rope settings identical to dense)
        assert c2.num_experts == E and c2.num_experts_per_tok == k and c2.moe_intermediate_size == 3072 // E and c2.norm_topk_prob
        jdump(cfg, d + '/config.json')
        tok.save_pretrained(d)
        for fn in os.listdir(dense_dir()):    # make sure the converter sees exactly the dense tokenizer files
            if fn.startswith('tokenizer') or fn in ('vocab.json', 'merges.txt', 'generation_config.json'):
                shutil.copy(os.path.join(dense_dir(), fn), os.path.join(d, fn))
        # --- verify: load with transformers' own Qwen3MoeForCausalLM, compare with the simulation
        mdl, info = Qwen3MoeForCausalLM.from_pretrained(d, torch_dtype=torch.float32, output_loading_info=True)
        g = (lambda key: list(info.get(key, []))) if isinstance(info, dict) else (lambda key: list(getattr(info, key, [])))
        missing, unexpected = [x for x in g('missing_keys') if not (tie and x == 'lm_head.weight')], g('unexpected_keys')
        keys_ok = not missing and not unexpected
        if not keys_ok:
            say('S7', 'FAIL KEYS %s: missing=%s unexpected=%s' % (name, missing[:8], unexpected[:8]))
        hfm = hf_eval(mdl.to('cuda:0').eval())
        del mdl
        torch.cuda.empty_cache()
        simr = run_cfg(prep(E, part, 'router', k, router=Wr))
        ref = rel(hfm['ppl_all'], simr['ppl_all'])
        okm = rel(hfm['ppl_prose'], simr['ppl_prose']) < 0.01 and rel(hfm['ppl_code'], simr['ppl_code']) < 0.01
        if k >= E:
            okm = okm and rel(hfm['ppl_all'], simr['dense_ppl_all']) < 0.01
        if not okm:
            say('S7', 'FAIL MISMATCH %s: HF ppl %.4f vs simulation %.4f (rel %.4f)' % (name, hfm['ppl_all'], simr['ppl_all'], ref))
        results.append(dict(name=name, E=E, k=k, part=kind, keys_ok=keys_ok, missing=missing[:20], unexpected=unexpected[:20], hf=hfm, sim=simr, rel_diff_all=ref, match_ok=okm,
                            router_scale_mean=(sum(scales) / len(scales) if scales else None), router_frac_f16_subnormal=(sum(f16bad) / len(f16bad) if f16bad else None),
                            router_topk_agreement_after_f16=(sum(agree) / len(agree) if agree else None)))
        print('  S7 %s done' % name, flush=True)
    s = '; '.join('%s HF %.2f sim %.2f %s' % (r['name'], r['hf']['ppl_all'], r['sim']['ppl_all'], 'OK' if (r['match_ok'] and r['keys_ok']) else 'FAIL') for r in results)
    return dict(variants=results, dense_ppl=results[0]['sim']['dense_ppl_all'], summary='dense %.2f | %s' % (results[0]['sim']['dense_ppl_all'], s))


# ---------------------------------------------------------------- S8
def model_list():
    return [('dense', dense_dir())] + [(n, '%s/%s' % (HF, n)) for _, _, n in variants()]


@stage('S8')
def s8():
    t0 = time.time()
    res, fb, sizes = {}, {}, {}
    q = BIN + '/llama-quantize'
    for name, d in model_list():
        f16 = '%s/%s.f16.gguf' % (GG, name)
        if not os.path.exists(f16):
            rc, txt = sh([sys.executable, LLAMA + '/convert_hf_to_gguf.py', d, '--outfile', f16, '--outtype', 'f16'], 'convert_' + name, cwd=LLAMA, timeout=1800)
            if rc != 0 or not os.path.exists(f16):
                res[name] = 'convert FAILED: ' + txt[-600:]
                say('S8', 'FAIL convert %s: %s' % (name, txt[-300:].replace('\n', ' | ')))
                continue
        sizes[name + '.f16'] = os.path.getsize(f16)
        for qt in ('Q8_0', 'Q4_K_M'):
            out = '%s/%s.%s.gguf' % (GG, name, qt)
            if not os.path.exists(out):
                rc, txt = sh([q, f16, out, qt, NCPU], 'quant_%s_%s' % (name, qt), timeout=1200)
                if rc != 0:
                    say('S8', 'FAIL quantize %s %s' % (name, qt))
                    continue
                fb['%s.%s' % (name, qt)] = [ln.strip()[:200] for ln in txt.splitlines() if 'fallback' in ln.lower()][:20]
            if os.path.exists(out):
                sizes['%s.%s' % (name, qt)] = os.path.getsize(out)
        res[name] = 'ok'
    bad = [k for k, v in res.items() if v != 'ok']
    nfb = sum(len(v) for v in fb.values())
    return dict(status=res, sizes_mb={k: round(v / 2 ** 20, 1) for k, v in sizes.items()}, quant_fallbacks=fb, seconds=round(time.time() - t0),
                summary='converted+quantized %d/%d models (failed: %s); tensors with fallback quant: %d; Q4_K_M sizes MB: %s' % (
                    len(res) - len(bad), len(res), bad, nfb, {k.split('.')[0]: round(v / 2 ** 20) for k, v in sizes.items() if k.endswith('Q4_K_M')}))


# ---------------------------------------------------------------- S9
def ppl_run(gguf, tag, chunks, extra=(), timeout=900):
    cmd = [BIN + '/llama-perplexity', '-m', gguf, '-f', WORK + '/holdout.txt', '-c', SEQ, '-b', SEQ, '--chunks', chunks, '-t', NCPU, '-ngl', 0] + list(extra)
    rc, txt = sh(cmd, 'ppl_' + tag, timeout=timeout)
    mt = re.search(r'Final estimate: PPL = ([0-9.]+)', txt)
    kl = re.search(r'Mean\s+KLD:\s+([0-9.eE+-]+)', txt)
    return dict(rc=rc, ppl=float(mt.group(1)) if mt else None, mean_kld=float(kl.group(1)) if kl else None, tail=None if mt else txt[-400:])


@stage('S9')
def s9():
    t0 = time.time()
    s7r = {v['name']: v for v in jload('S7')['variants']}
    ppl, kld, bench = {}, {}, {}
    names = ['dense'] + [n for _, _, n in variants()]
    for n in names:
        f = '%s/%s.f16.gguf' % (GG, n)
        if not os.path.exists(f) or time.time() - t0 > 1500:
            ppl[n] = None
            continue
        ppl[n] = ppl_run(f, n, 40)           # 40 chunks x 512 = first 20 prose + 20 code sequences = HF 'ppl_sub'
        print('  S9 ppl %s: %s' % (n, ppl[n]), flush=True)
    dense_l = (ppl.get('dense') or {}).get('ppl')
    cmp = {}
    for n in names[1:]:
        r = ppl.get(n)
        if r and r['ppl'] and dense_l:
            cmp[n] = dict(llama_ppl=r['ppl'], llama_ratio_vs_dense=r['ppl'] / dense_l, hf_ppl_sub=s7r[n]['hf']['ppl_sub'], k=s7r[n]['k'], E=s7r[n]['E'])
    for n in names[1:]:
        if n in cmp:
            cmp[n]['hf_ratio_vs_dense'] = cmp[n]['hf_ppl_sub'] / (s7r['moe_E12_k12']['hf']['ppl_sub'])   # k=E variant == dense in HF
    ok_equiv = {n: (rel(cmp[n]['llama_ppl'], dense_l) < 0.01) for n in cmp if cmp[n]['k'] == cmp[n]['E']}
    # KL against the dense f16 (small: the base logits file is ~300 KB per token)
    base = WORK + '/base.kld'
    try:
        if os.path.exists('%s/dense.f16.gguf' % GG):
            r = ppl_run('%s/dense.f16.gguf' % GG, 'kl_base', 8, ['--kl-divergence-base', base])
            if os.path.exists(base):
                for n in [n for E, k, n in variants() if E == 12]:
                    kld[n] = ppl_run('%s/%s.f16.gguf' % (GG, n), 'kl_' + n, 8, ['--kl-divergence-base', base, '--kl-divergence']).get('mean_kld')
    except BaseException as e:
        kld['error'] = repr(e)
    finally:
        if os.path.exists(base):
            os.remove(base)
    for n in names:
        f = '%s/%s.Q4_K_M.gguf' % (GG, n)
        if not os.path.exists(f):
            continue
        try:
            rc, txt = sh([BIN + '/llama-bench', '-m', f, '-p', 64, '-n', 64, '-r', 2, '-t', NCPU, '-ngl', 0, '-o', 'json'], 'bench_' + n, timeout=900, merge=False)
            js = json.loads(txt[txt.index('['):txt.rindex(']') + 1])
            b = {}
            for e in js:
                if e.get('n_gen', 0) == 0:
                    b['pp64_tps'] = e.get('avg_ts')
                elif e.get('n_prompt', 0) == 0:
                    b['tg64_tps'] = e.get('avg_ts')
            bench[n] = b
        except BaseException as e:
            bench[n] = {'error': repr(e)}
    s = '; '.join('%s llama %.2f (x%.3f dense) HF-sub %.2f' % (n, c['llama_ppl'], c['llama_ratio_vs_dense'], c['hf_ppl_sub']) for n, c in cmp.items())
    return dict(ppl=ppl, compare=cmp, k_eq_E_matches_dense=ok_equiv, kld_vs_dense_f16=kld, bench_q4km_cpu=bench, seconds=round(time.time() - t0),
                summary='llama.cpp dense ppl %s; k=E matches dense: %s; %s; KLD %s; tg64 %s' % (dense_l, ok_equiv, s, kld, {n: b.get('tg64_tps') for n, b in bench.items()}))


# ---------------------------------------------------------------- S10
def md_table(rows, cols):
    o = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for r in rows:
        o.append('| ' + ' | '.join(('%.4g' % r.get(c) if isinstance(r.get(c), float) else str(r.get(c, ''))) for c in cols) + ' |')
    return '\n'.join(o)


@stage('S10')
def s10():
    names = ['dense'] + [n for E, k, n in variants() if E == 12]
    copied = {}
    for n in names:
        src = '%s/%s.Q4_K_M.gguf' % (GG, n)
        if os.path.exists(src):
            shutil.copy(src, '%s/%s.Q4_K_M.gguf' % (OUT, n))
            copied[n] = round(os.path.getsize(src) / 2 ** 20, 1)
    if os.path.exists(WORK + '/holdout.txt'):
        shutil.copy(WORK + '/holdout.txt', OUT + '/holdout.txt')
    allr = {}
    for sname in ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9'):
        if os.path.exists('%s/%s.json' % (ST, sname)):
            allr[sname] = jload(sname)
    jdump(allr, OUT + '/results.json')
    md = ['# MoE smoke test results (dense Qwen3-0.6B -> Qwen3-MoE)', '']
    if 'S5' in allr:
        d = allr['S5']['dense']
        md += ['Dense fp16 holdout: ppl all %.3f (prose %.3f, code %.3f)' % (d['ppl_all'], d['ppl_prose'], d['ppl_code']), '', '## Oracle / random selection (S5) and trained routers (S6)', '']
        rows = allr['S5']['rows'] + (allr['S6']['rows'] if 'S6' in allr else [])
        md.append(md_table(sorted(rows, key=lambda r: (r['E'], r['sel'], r['part'], r['frac'])), ['E', 'part', 'sel', 'frac', 'k', 'ppl_prose', 'ppl_code', 'kl_prose', 'kl_code', 'top1_all']))
    if 'S6' in allr:
        md += ['', 'Router recall of oracle experts: %s' % allr['S6']['recall']]
    if 'S7' in allr:
        md += ['', '## Exported checkpoints: HF vs simulation (S7)', '', md_table([dict(name=v['name'], hf=v['hf']['ppl_all'], sim=v['sim']['ppl_all'], rel=v['rel_diff_all'], keys_ok=v['keys_ok'], match=v['match_ok'],
                                                                                     f16_agree=v['router_topk_agreement_after_f16']) for v in allr['S7']['variants']], ['name', 'hf', 'sim', 'rel', 'keys_ok', 'match', 'f16_agree'])]
    if 'S9' in allr:
        md += ['', '## llama.cpp (S9)', '', md_table([dict(name=n, **c) for n, c in allr['S9']['compare'].items()], ['name', 'k', 'E', 'llama_ppl', 'llama_ratio_vs_dense', 'hf_ppl_sub', 'hf_ratio_vs_dense']),
               '', 'k=E matches dense: %s' % allr['S9']['k_eq_E_matches_dense'], 'KLD vs dense f16: %s' % allr['S9']['kld_vs_dense_f16'], 'Bench (Kaggle CPU, indicative): %s' % allr['S9']['bench_q4km_cpu']]
    if 'S8' in allr:
        md += ['', 'GGUF sizes (MB): %s' % allr['S8']['sizes_mb'], 'Quant fallbacks: %s' % allr['S8']['quant_fallbacks']]
    open(OUT + '/results.md', 'w').write('\n'.join(md) + '\n')
    shutil.copytree(LOGS, OUT + '/logs', dirs_exist_ok=True)
    big = [k for k, v in copied.items() if v > 1000]
    missing = [s for s in ('S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9') if s not in allr]
    assert os.path.abspath(WORK).startswith(os.path.abspath(W)) and os.path.abspath(WORK) != os.path.abspath(W)
    if missing:   # keep intermediates so a rerun can resume the failed stages; S10 state is not written either
        raise RuntimeError('packaged partial results; stages not finished: %s (intermediates kept for resume)' % missing)
    shutil.rmtree(WORK, ignore_errors=True)     # regenerable intermediates (HF checkpoints, f16 GGUFs, profiling data); Kaggle only
    return dict(copied_mb=copied, over_1gb=big, summary='packaged %s into out/ (results.json, results.md); intermediates deleted' % copied)


# ---------------------------------------------------------------- main
def main():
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
            open('%s/%s.error.txt' % (ST, name), 'w').write(tb)
            say(name, 'FAILED %r (traceback in state/%s.error.txt)' % (e, name))
            print(tb[-2500:], flush=True)
            if name == 'S0':
                print('ATLAS JOB: S0 failed, stopping (fix environment first)', flush=True)
                break
        finally:
            _C.pop('hold', None)
            try:
                torch.cuda.empty_cache()
            except BaseException:
                pass
    print('ATLAS JOB: done moe_smoke', flush=True)


main()
