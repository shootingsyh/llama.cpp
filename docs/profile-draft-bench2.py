#!/usr/bin/env python3
# usage: bench2.py <label> <target_prompt_tokens> <gen_tokens>
import hashlib, json, sys, urllib.request, os
BASE = "http://127.0.0.1:18081"; label = sys.argv[1]
target = int(sys.argv[2]); gen = int(sys.argv[3]); H = os.path.expanduser("~")
def post(path, payload, timeout=1800):
    req = urllib.request.Request(BASE+path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())
def completion(prompt, n):
    return post("/completion", {"prompt": prompt, "n_predict": n, "temperature": 0.0,
                                "seed": 42, "cache_prompt": False, "ignore_eos": True})
def report(tag, resp):
    t = resp.get("timings") or {}
    out = {"label": label, "tag": tag,
           "hash": hashlib.sha256(resp["content"].encode()).hexdigest()[:16],
           "prompt_n": t.get("prompt_n"),
           "prompt_ms": round(t["prompt_ms"], 1) if t.get("prompt_ms") else None,
           "predicted_n": t.get("predicted_n"),
           "predicted_ms": round(t["predicted_ms"], 1) if t.get("predicted_ms") else None,
           "decode_tok_s": round(t["predicted_n"]/(t["predicted_ms"]/1000.0), 1) if t.get("predicted_ms") else None,
           "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted")}
    if t.get("draft_n"):
        out["acceptance"] = round(t["draft_n_accepted"]/t["draft_n"], 4)
        rounds = t["draft_n"]/2.0; out["rounds_est"] = rounds
        out["ms_per_round"] = round(t["predicted_ms"]/rounds, 2)
        out["mean_len"] = round(t["predicted_n"]/rounds, 3)
    print(json.dumps(out), flush=True)
def make_prompt(text, offset, target):
    prompt = text[offset:offset+int(target*3.6)]
    for _ in range(6):
        n = len(post("/tokenize", {"content": prompt})["tokens"])
        if abs(n-target)/target < 0.003: break
        prompt = text[offset:offset+int(len(prompt)*target/n)]
    return prompt
text = open(f"{H}/hidden-mtp/r2/heldout/eng_code.txt", encoding="utf-8", errors="ignore").read()
completion("Write a short paragraph about the sea.", 128)
report("short128", completion("The capital of France is", 128))
report(f"eng_{target}", completion(make_prompt(text, 500000, target), gen))
