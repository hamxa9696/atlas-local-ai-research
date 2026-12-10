"""Speed + answer check of Qwen3-30B-A3B with 8 / 6 / 4 experts per word (llama-server --override-kv).
Same card split as the exams: -dev Vulkan1 -ngl 8 --no-op-offload -t 4. Writes bench/moe_topk.json and .md."""
import json, os, subprocess, sys, time, urllib.request

MODEL = "models/qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf"
PORT = 8791
PROMPTS = {
    "code": "Write a Python function normalize_phone(raw, default_country='US') that strips spaces, dashes and brackets, "
            "adds +1 for 10-digit US numbers and returns None for anything else. Code only. /no_think",
    "writing": "Write a 90-word LinkedIn post announcing that Cedarline cut onboarding time from 14 days to 5 days with a new checklist. "
               "Keep the numbers exact. One hashtag. /no_think",
    "json": "Turn this into JSON with keys name, company, email, deal_value (number): 'Sara Khan from Maple & Ash, sara@mapleash.co, "
            "deal worth $12,500'. Output JSON only. /no_think",
}

def post(path, body, timeout=900):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path), json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

def ready():
    try:
        return json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=5)).get("status") == "ok"
    except Exception:
        return False

results = []
for k in [int(x) for x in (sys.argv[1:] or ["8", "6", "4"])]:
    args = [os.path.abspath("engine/vulkan/llama-server.exe"), "-m", MODEL, "-dev", "Vulkan1", "-ngl", "8", "--no-op-offload", "-t", "4", "-tb", "4",
            "-c", "4096", "-np", "1", "-fa", "on", "--port", str(PORT), "--override-kv", "qwen3moe.expert_used_count=int:%d" % k]
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while not ready():
        if p.poll() is not None or time.time() - t0 > 600:
            results.append(dict(k=k, error="server did not start")); break
        time.sleep(3)
    else:
        post("/completion", {"prompt": "Hello", "n_predict": 8, "temperature": 0})      # warm-up: page experts in
        for name, text in PROMPTS.items():
            for rep in range(2):
                r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": 220, "temperature": 0})
                t = r.get("timings", {})
                results.append(dict(k=k, task=name, rep=rep, write_tps=round(t.get("predicted_per_second", 0), 2),
                                    read_tps=round(t.get("prompt_per_second", 0), 2), words=t.get("predicted_n"),
                                    answer=r["choices"][0]["message"]["content"]))
                print(json.dumps({k2: v for k2, v in results[-1].items() if k2 != "answer"}), flush=True)
    p.terminate(); p.wait(30)
    time.sleep(5)

json.dump(results, open("bench/moe_topk.json", "w"), indent=1)
L = ["# Qwen3-30B-A3B: experts per word vs speed", "", "| experts | task | writing tok/s (2 runs) | reading tok/s |", "|---|---|---|---|"]
for k in sorted({r["k"] for r in results}, reverse=True):
    for name in PROMPTS:
        rs = [r for r in results if r["k"] == k and r.get("task") == name]
        if rs:
            L.append("| %d | %s | %s | %s |" % (k, name, " / ".join(str(r["write_tps"]) for r in rs), " / ".join(str(r["read_tps"]) for r in rs)))
L += ["", "## Answers (second run)", ""]
for r in results:
    if r.get("rep") == 1:
        L += ["### %d experts, %s" % (r["k"], r["task"]), "", "```", r["answer"].strip(), "```", ""]
open("bench/moe_topk.md", "w", encoding="utf-8").write("\n".join(L))
print("DONE")
