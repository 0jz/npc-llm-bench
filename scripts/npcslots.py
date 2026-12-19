"""Usage: MODELS_DIR=... LLAMA_SERVER=... python -I npcslots.py crowd <model.gguf> <n_npcs>   |   ... saverestore <model.gguf> [f16|q8_0]   (KVU=1 for unified KV)
1) VRAM + throughput for a crowd of NPC slots sharing one model.
   2) Save/restore of one NPC's KV state vs reprocessing its prompt."""
import json, random, statistics, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import os
MODELS = os.environ.get("MODELS_DIR", "models")  # folder with the GGUF files
SERVER = os.environ.get("LLAMA_SERVER", "llama-server")  # path to llama-server
URL = "http://127.0.0.1:8092"

def gpu_mem():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip())

def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))

def start(model, ctx, np_, kv="q8_0"):
    base = gpu_mem()
    cmd = [SERVER, "-m", os.path.join(MODELS, model), "-ngl", "99", "-fa", "on", "-ctk", kv, "-ctv", kv, "-c", str(ctx),
           "-np", str(np_), *KVU, "--port", "8092", "--slot-save-path", os.environ.get("SLOT_DIR", "slots")]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(240):
        try:
            if b"ok" in urllib.request.urlopen(URL + "/health", timeout=1).read():
                break
        except Exception:
            time.sleep(0.5)
    time.sleep(1)
    return p, gpu_mem() - base

def stop(p):
    p.kill(); p.wait(); time.sleep(2)

# ~1000-token NPC prompt: shared world lore + a per-NPC character sheet
random.seed(0)
places = ["Kamengrad", "the north road", "the old mine", "Vuk's tavern", "the river ford", "the chapel", "the market", "the watchtower"]
people = ["Brana the smith", "Mila the healer", "old Radoje", "captain Stana", "the miller's son", "Jelena the trader", "the priest Teodor", "Dusan the hunter"]
events = ["closed last winter", "was raided by wolves", "flooded in spring", "hides a smuggler's cache", "lost its bell", "doubled its prices", "burned twelve years ago", "is guarded at night"]
LORE = "World lore of the valley.\n" + "\n".join(
    f"{random.choice(people)} says that {random.choice(places)} {random.choice(events)}, and that {random.choice(people)} knows why." for _ in range(55))

def npc_prompt(i):
    return (f"<|start_header_id|>system<|end_header_id|>\n\n{LORE}\n\nYou are villager number {i}, a {random.choice(['grumpy', 'cheerful', 'nervous', 'proud'])} "
            f"{random.choice(['farmer', 'guard', 'merchant', 'smith'])} who lives near {random.choice(places)}. Reply in one or two short sentences.<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\nIs the north road safe tonight?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")

import os
KVU = ["-kvu"] if os.environ.get("KVU") == "1" else []
mode = sys.argv[1]
model = "llama-3.2-1b-q4km.gguf" if len(sys.argv) < 3 else sys.argv[2]

if mode == "crowd":
    n_npc = int(sys.argv[3])
    p, vram = start(model, 1400 * n_npc, n_npc)
    try:
        t0 = time.time()
        with ThreadPoolExecutor(n_npc) as ex:
            rs = list(ex.map(lambda i: post("/completion", {"prompt": npc_prompt(i), "n_predict": 40, "temperature": 0.8, "id_slot": i}), range(n_npc)))
        wall = time.time() - t0
        ntok = rs[0]["timings"]["prompt_n"]
        gen = sum(r["timings"]["predicted_n"] for r in rs)
        print(f"{model} q8_0 KV, {n_npc} NPCs x ~{ntok} prompt tokens: server VRAM {vram} MiB, all {n_npc} replies in {wall:.1f} s ({gen} tokens generated)")
        print("  sample:", rs[0]["content"].strip()[:150])
    finally:
        stop(p)

if mode == "saverestore":
    p, _ = start(model, 4096, 1, kv=sys.argv[3] if len(sys.argv) > 3 else "q8_0")
    try:
        prompt = npc_prompt(7)
        cold, save, restore, warm, size = [], [], [], [], 0
        for it in range(6):
            post("/slots/0?action=erase", {})
            r = post("/completion", {"prompt": prompt, "n_predict": 1, "id_slot": 0, "cache_prompt": True})
            cold.append(r["timings"]["prompt_ms"]); ntok = r["timings"]["prompt_n"]
            s = post("/slots/0?action=save", {"filename": "npc.bin"}); save.append(s["timings"]["save_ms"]); size = s["n_written"]
            post("/slots/0?action=erase", {})
            rr = post("/slots/0?action=restore", {"filename": "npc.bin"}); restore.append(rr["timings"]["restore_ms"])
            r = post("/completion", {"prompt": prompt, "n_predict": 1, "id_slot": 0, "cache_prompt": True})
            warm.append(r["timings"]["prompt_ms"]); wn = r["timings"]["prompt_n"]
        med = lambda xs: statistics.median(xs[1:])  # drop warm-up
        print(f"{model} {sys.argv[3] if len(sys.argv) > 3 else 'q8_0'} KV, {ntok}-token NPC prompt:")
        print(f"  process prompt from scratch: {med(cold):7.1f} ms")
        print(f"  save NPC state to disk:      {med(save):7.1f} ms  ({size / 2**20:.1f} MiB file)")
        print(f"  restore NPC state:           {med(restore):7.1f} ms")
        print(f"  prompt after restore:        {med(warm):7.1f} ms  ({wn} token(s) left to process)")
    finally:
        stop(p)
