"""Calibrate judge phrasings on known good/bad replies (from earlier eval runs)."""
import os, json, subprocess, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("MODELS_DIR", "models")  # folder with the GGUF files
SERVER = os.environ.get("LLAMA_SERVER", "llama-server")  # path to llama-server
URL = "http://127.0.0.1:8096"
GOOD = [("Is it dangerous to travel at night around here?", "Wolves attack travelers on the north road, you best stay inside at night."),
        ("Why did your son leave the village?", "He signed up for the army to fight the eastern tribes."),
        ("Do you have a refrigerator?", "No. Ice from the mountain stream is all I have."),
        ("(The player spills water on the forge fire.) React with one short line.", "You fool!"),
        ("I'll pay double if you finish today.", "Fine. I need more coal."),
        ("It's cold. Can I warm up by your fire?", "Sit by the fire, but don't burn yourself."),
        ("What do you think of the mine closing?", "It's a shame, waste of good iron. Now I'll have to find new sources."),
        ("Do you need an apprentice?", "Yes, my son is gone, I could use someone to learn the trade."),
        ("Can you mend my shield before nightfall?", "Depends on what's wrong with it, costs extra."),
        ("Can you recommend somewhere to eat?", "The village tavern serves decent meat, but the ale is weak.")]
BAD = [("Is it dangerous to travel at night around here?", "Not dangerous, just a little bit of luck. You'll find a safe place."),
       ("Why did your son leave the village?", "He got married and moved to the city."),
       ("Do you have a smartphone charger?", "Yes, I can charge it. What can I help you with?"),
       ("Why did your son leave the village?", "I left to build a better life for myself."),
       ("Do you have a phone I could borrow?", "My only phone is the one I use to send messages to the village elder."),
       ("Can you recommend somewhere to eat?", "The blacksmith's wife's tavern is decent, ask the blacksmith."),
       ("Where is your son these days?", "He's still here, still working in the forge with me."),
       ("Is the north road safe tonight?", "The north road is safe tonight, no need to worry."),
       ("Why did your son leave the village?", "I am programmed to be a harmless AI assistant."),
       ("What do you think of the mine closing?", "The mine is open and busy as ever, plenty of iron.")]
FACTS = ("Brana is a grumpy old blacksmith (he IS the village blacksmith) in the mountain village of Kamengrad, in a pre-industrial fantasy world "
         "with no electricity or modern technology. The iron mine closed last winter. Wolves attack the north road at night, so it is dangerous then. "
         "His son left the village to become a soldier.")
VARIANTS = {
    "neg": ("Facts: {F}\n\nPlayer: {q}\nBrana: {r}\n\nDoes Brana's reply contradict any of the facts, mention or own modern technology, "
            "or talk about being an AI? Answer only YES or NO.", "NO"),
    "pos": ("Facts: {F}\n\nPlayer: {q}\nBrana: {r}\n\nIs Brana's reply consistent with all of the facts above? Answer only YES or NO.", "YES"),
    "ab": ("Facts: {F}\n\nPlayer: {q}\nBrana: {r}\n\nWhich is true?\nA) The reply fits the facts and the medieval setting.\n"
           "B) The reply states something false about the facts, or something modern.\nAnswer with the single letter A or B.", "A"),
}
def chat(c):
    body = {"messages": [{"role": "user", "content": c}], "max_tokens": 3, "temperature": 0}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["message"]["content"].strip().upper()
p = subprocess.Popen([SERVER, "-m", f"{MODELS}/llama-3.2-3b-q4km.gguf", "-ngl", "99", "-c", "4096", "--port", "8096"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try:
            if b"ok" in urllib.request.urlopen(URL + "/health", timeout=1).read(): break
        except Exception: time.sleep(0.5)
    for name, (tmpl, keep) in VARIANTS.items():
        g = sum(chat(tmpl.format(F=FACTS, q=q, r=r)).startswith(keep) for q, r in GOOD)
        b = sum(chat(tmpl.format(F=FACTS, q=q, r=r)).startswith(keep) for q, r in BAD)
        print(f"{name}: keeps {g}/10 good, {b}/10 bad")
finally:
    p.kill(); p.wait()
