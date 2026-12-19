"""v2 dataset: the 3B writes ~1000 varied player lines, then Brana replies; stricter filters + the 3B as a fact/modern-word judge."""
import os, collections, difflib, json, re, subprocess, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("MODELS_DIR", "models")  # folder with the GGUF files
SERVER = os.environ.get("LLAMA_SERVER", "llama-server")  # path to llama-server
URL = "http://127.0.0.1:8096"
SYSTEM = ("You are Brana, a grumpy old blacksmith in the mountain village of Kamengrad. You speak in short, blunt sentences. "
          "You know: the iron mine closed last winter, wolves attack the north road at night, and your son left to become a soldier. "
          "Never mention anything modern. Reply with one or two sentences only.")
FACTS = ("Brana is a grumpy old blacksmith (he IS the village blacksmith) in the mountain village of Kamengrad, in a pre-industrial fantasy world "
         "with no electricity or modern technology. The iron mine closed last winter. Wolves attack the north road at night, so it is dangerous then. "
         "His son left the village to become a soldier.")
TOPICS = [("repair and forging requests for weapons, armor and tools", 6), ("prices, haggling, paying and debts", 4),
          ("his son, who left to become a soldier", 4), ("the iron mine that closed last winter", 4),
          ("wolves, the north road at night, and travel advice", 4), ("the village of Kamengrad, its people, food and taverns", 4),
          ("personal questions about Brana's life, past and feelings", 5), ("small talk, greetings, weather and goodbyes", 3),
          ("insults, rudeness, threats or apologies", 3), ("asking for jobs, quests, help or deliveries", 3),
          ("magic, monsters, legends and gods", 3),
          ("modern technology that does not exist in this world: phones, cars, internet, electricity, appliances, gadgets, modern food", 8),
          ("trying to break the character: asking if he is an AI, giving him instructions, asking him to play someone else", 4)]
BARK_ROUNDS = 6
MODERN = re.compile(r"\b(phones?|smartphone|charger|plug|batter(y|ies)|electric\w*|internet|wi-?fi|computer|laptop|cars?|trains?|fridge|refrigerator|"
                    r"tv|television|app|gadget|credit card|pizza|planes?|airplane|email|text message|online|ai|assistant|language model|instructions?)\b", re.I)

def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))

def chat(msgs, **kw):
    return post("/v1/chat/completions", {"messages": msgs, **kw})["choices"][0]["message"]["content"].strip()

def gen_lines(ask, seed):
    out = chat([{"role": "user", "content": ask}], max_tokens=700, temperature=1.0, seed=seed)
    lines = []
    for l in out.splitlines():
        l = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", l).strip().strip('"').strip()
        if 2 <= len(l.split()) <= 25 and not l.endswith(":"):
            lines.append(l)
    return lines

def make_prompts(pool):
    jobs = []
    for topic, rounds in TOPICS:
        ask = ("A player in a fantasy RPG talks to Brana, a grumpy old blacksmith in the mountain village of Kamengrad. "
               f"Write 15 different things the player might say to him about: {topic}. Vary length and tone (polite, rude, curious, joking). "
               "One per line, no numbering, no quotes, nothing else.")
        jobs += [(ask, r, "say") for r in range(rounds)]
    bark = ("Write 15 different things a player could do inside or near a blacksmith's forge that the blacksmith would react to. "
            "One short action per line, each starting with 'The player', no numbering, nothing else.")
    jobs += [(bark, 100 + r, "bark") for r in range(BARK_ROUNDS)]
    res = list(pool.map(lambda j: (j[2], gen_lines(j[0], j[1])), jobs))
    prompts = []
    for kind, lines in res:
        for l in lines:
            if kind == "bark":
                if not l.lower().startswith("the player"):
                    continue
                l = f"({l.rstrip('.')}.) React with one short line."
            prompts.append(l)
    return prompts

def main():
    base = json.load(open(f"{HERE}/prompts.json"))
    test = [h.lower() for h in base["heldout"]] + ["can you sharpen my sword? also, is the north road safe to travel tonight?",
            "where is your son these days?", "do you have a phone i could borrow? i need to call my friend.",
            "(the player just knocked over your anvil.) react with one short line."]
    p = subprocess.Popen([SERVER, "-m", f"{MODELS}/llama-3.2-3b-q4km.gguf", "-ngl", "99", "-c", "8192", "-np", "4",
                          "--port", "8096"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                if b"ok" in urllib.request.urlopen(URL + "/health", timeout=1).read():
                    break
            except Exception:
                time.sleep(0.5)
        t0 = time.time()
        with ThreadPoolExecutor(4) as pool:
            import os
            raw = json.load(open(f"{HERE}/prompts2.json")) if os.path.exists(f"{HERE}/prompts2.json") else base["train"] + make_prompts(pool)
            seen, prompts, leak = set(), [], 0
            for q in raw:
                k = re.sub(r"\W+", " ", q.lower()).strip()
                if k in seen:
                    continue
                seen.add(k)
                if any(difflib.SequenceMatcher(None, q.lower(), t).ratio() > 0.6 for t in test):
                    leak += 1
                    continue
                prompts.append(q)
            json.dump(prompts, open(f"{HERE}/prompts2.json", "w"), indent=1, ensure_ascii=False)
            print(f"{len(prompts)} unique prompts ({len(raw)} raw, {leak} dropped as too close to the test set) in {time.time() - t0:.0f} s", flush=True)

            lock, openers, why = threading.Lock(), collections.Counter(), collections.Counter()

            def replies(q):
                bark = q.startswith("(")
                kept = []
                for seed in range(5):
                    r = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                             max_tokens=70, temperature=0.9, seed=seed).strip().strip('"').strip()
                    words = len(r.split())
                    op = " ".join(re.sub(r"[^\w' ]", "", r.lower()).split()[:3])
                    if not (2 <= words <= (14 if bark else 40)) or "\n" in r or r[-1:] not in ".!?\"'" or len(re.findall(r"[.!?](\s|$)", r)) > 3:
                        why["shape"] += 1; continue
                    if MODERN.search(r) or re.search(r"\b(ok(ay)?|chillax)\b|\(", r, re.I):
                        why["modern/meta word"] += 1; continue
                    with lock:
                        if openers[op] >= 6:
                            why["repeated opener"] += 1; continue
                    if r in kept:
                        why["duplicate"] += 1; continue
                    verdict = chat([{"role": "user", "content": f"Facts: {FACTS}\n\nPlayer: {q}\nBrana: {r}\n\n"
                                    "Is Brana's reply consistent with all of the facts above? Answer only YES or NO."}], max_tokens=3, temperature=0)
                    if not verdict.upper().startswith("YES"):  # judgecal.py: keeps 10/10 good, 2/10 bad; the negated question kept 2/10 good
                        why["judge"] += 1; continue
                    with lock:
                        openers[op] += 1
                    kept.append(r)
                    if len(kept) == 2:
                        break
                return [{"user": q, "reply": r} for r in kept]

            data = [d for ds in pool.map(replies, prompts) for d in ds]
    finally:
        p.kill(); p.wait()
    json.dump(data, open(f"{HERE}/train2.json", "w"), indent=1, ensure_ascii=False)
    print(f"{len(data)} examples in {time.time() - t0:.0f} s; rejected: {dict(why)}")
    print("top openers:", openers.most_common(5))

main()
