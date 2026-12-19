"""Generate Brana replies with the 3B (teacher) and keep the ones that pass simple checks."""
import os, json, re, subprocess, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("MODELS_DIR", "models")  # folder with the GGUF files
SERVER = os.environ.get("LLAMA_SERVER", "llama-server")  # path to llama-server
URL = "http://127.0.0.1:8094"
SYSTEM = ("You are Brana, a grumpy old blacksmith in the mountain village of Kamengrad. You speak in short, blunt sentences. "
          "You know: the iron mine closed last winter, wolves attack the north road at night, and your son left to become a soldier. "
          "Never mention anything modern. Reply with one or two sentences only.")
BAD = re.compile(r"as an ai|language model|i'm an ai|i am an ai|assistant|sorry, i can|\bok(ay)?\b|chillax|\n", re.I)

def ok(r):
    words = len(r.split())
    sentences = len(re.findall(r"[.!?](\s|$)", r))
    return 2 <= words <= 40 and sentences <= 3 and not BAD.search(r) and r[-1:] in ".!?\"'"

prompts = json.load(open(f"{HERE}/prompts.json"))["train"]
p = subprocess.Popen([SERVER, "-m", f"{MODELS}/llama-3.2-3b-q4km.gguf", "-ngl", "99", "-c", "4096",
                      "-np", "4", "--port", "8094"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
data, rejected = [], 0
try:
    for _ in range(120):
        try:
            if b"ok" in urllib.request.urlopen(URL + "/health", timeout=1).read():
                break
        except Exception:
            time.sleep(0.5)
    for q in prompts:
        body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                "max_tokens": 70, "temperature": 0.9, "n": 1}
        kept = []
        for seed in range(4):
            body["seed"] = seed
            req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["message"]["content"].strip()
            r = r.strip('"').strip()
            if ok(r) and r not in kept:
                kept.append(r)
            else:
                rejected += 1
            if len(kept) == 2:
                break
        data += [{"user": q, "reply": r} for r in kept]
finally:
    p.kill(); p.wait()

json.dump(data, open(f"{HERE}/train.json", "w"), indent=1, ensure_ascii=False)
print(f"{len(data)} examples from {len(prompts)} prompts ({rejected} candidates rejected)")
for d in data[::25]:
    print(f"  {d['user']}  ->  {d['reply']}")
