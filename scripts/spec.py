"""Usage: start llama-server on <port> (optionally with a draft model), then: python -I spec.py <prompt file> <port>"""
import json, sys, urllib.request, statistics
prompt = open(sys.argv[1], encoding="utf-8").read()
port = sys.argv[2]
for temp in (0.0, 0.8):
    rates, acc = [], []
    for i in range(6):
        body = json.dumps({"prompt": prompt, "n_predict": 80, "temperature": temp, "seed": i, "cache_prompt": False}).encode()
        r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"})))
        t = r["timings"]
        if i == 0: continue  # warmup
        rates.append(t["predicted_per_second"])
        if t.get("draft_n"): acc.append(t["draft_n_accepted"] / t["draft_n"])
    print(f"temp={temp}: {statistics.mean(rates):.1f} tok/s" + (f", draft acceptance {statistics.mean(acc)*100:.0f}%" if acc else ""))
    if temp == 0.8: print("sample:", r["content"].strip())
