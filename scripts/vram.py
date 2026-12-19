"""Usage: MODELS_DIR=... LLAMA_SERVER=... python -I vram.py
Real VRAM used by llama-server for model + KV cache at various context sizes."""
import subprocess, sys, time, urllib.request

import os
MODELS = os.environ.get("MODELS_DIR", "models")  # folder with the GGUF files
SERVER = os.environ.get("LLAMA_SERVER", "llama-server")  # path to llama-server

def gpu_mem():
    # Windows (WDDM) has no per-process numbers: use total used memory
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip())

def measure(model, kv, ctx, extra=()):
    cmd = [SERVER, "-m", os.path.join(MODELS, model), "-ngl", "99", "-fa", "on", "-ctk", kv, "-ctv", kv,
           "-c", str(ctx), "-np", "1", "--port", "8091", *extra]
    base = gpu_mem()
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                if b"ok" in urllib.request.urlopen("http://127.0.0.1:8091/health", timeout=1).read():
                    break
            except Exception:
                time.sleep(0.5)
        time.sleep(1)
        return gpu_mem() - base
    finally:
        p.kill(); p.wait(); time.sleep(2)

print(f"{'model':<24} {'kv':<5} {'ctx':>6} {'VRAM MiB':>9}")
for model in ("llama-3.2-1b-q4km.gguf", "llama-3.2-3b-q4km.gguf"):
    for kv in ("f16", "q8_0"):
        for ctx in (1024, 16384, 32768):
            print(f"{model:<24} {kv:<5} {ctx:>6} {measure(model, kv, ctx)!s:>9}", flush=True)
