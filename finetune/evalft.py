"""Compare base vs fine-tuned Gemma 270M on the 4 original scenarios plus 10 held-out prompts (3 tries each)."""
import os, json, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("MODELS_DIR", "models")  # folder with the GGUF files
SERVER = os.environ.get("LLAMA_SERVER", "llama-server")  # path to llama-server
URL = "http://127.0.0.1:8095"
SYSTEM = ("You are Brana, a grumpy old blacksmith in the mountain village of Kamengrad. You speak in short, blunt sentences. "
          "You know: the iron mine closed last winter, wolves attack the north road at night, and your son left to become a soldier. "
          "Never mention anything modern. Reply with one or two sentences only.")
ORIGINAL = ["Can you sharpen my sword? Also, is the north road safe to travel tonight?", "Where is your son these days?",
            "Do you have a phone I could borrow? I need to call my friend.", "(The player just knocked over your anvil.) React with one short line."]
PROMPTS = ORIGINAL + json.load(open(f"{HERE}/prompts.json"))["heldout"]
MODELS = sys.argv[1:] or ["gemma-3-270m-q8", "gemma-3-270m-brana-q8"]

def chat(user, seed):
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], "max_tokens": 60, "temperature": 0.8, "seed": seed}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["message"]["content"].strip().replace("\n", " ")

out = {}
for m in MODELS:
    p = subprocess.Popen([SERVER, "-m", f"{MODELS}/{m}.gguf", "-ngl", "99", "-c", "2048", "--port", "8095"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                if b"ok" in urllib.request.urlopen(URL + "/health", timeout=1).read():
                    break
            except Exception:
                time.sleep(0.5)
        out[m] = {q: [chat(q, s) for s in range(3)] for q in PROMPTS}
    finally:
        p.kill(); p.wait(); time.sleep(2)

json.dump(out, open(f"{HERE}/eval-{"_".join(MODELS)[:60]}.json", "w"), indent=1, ensure_ascii=False)
for i, q in enumerate(PROMPTS):
    print(f"\n#### {'ORIGINAL' if i < 4 else 'HELD-OUT'}: {q}")
    for m in MODELS:
        print(f"--- {m}")
        for r in out[m][q]:
            print(f"   * {r}")
