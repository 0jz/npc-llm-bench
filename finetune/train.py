"""LoRA fine-tune Gemma 3 270M on the Brana dialogue (FP32, loss on the reply tokens only), then merge and save."""
import os, json, random, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("MODELS_DIR", "models")  # folder with the GGUF files
SERVER = os.environ.get("LLAMA_SERVER", "llama-server")  # path to llama-server
import sys
# usage: train.py [base_model] [out_dir] [end_of_turn_text] [batch] [grad_accum]
BASE = sys.argv[1] if len(sys.argv) > 1 else "unsloth/gemma-3-270m-it"  # ungated copy of google/gemma-3-270m-it
OUT = sys.argv[2] if len(sys.argv) > 2 else "merged"
EOT = sys.argv[3] if len(sys.argv) > 3 else "<end_of_turn>\n"
MICRO = int(sys.argv[4]) if len(sys.argv) > 4 else 8
ACCUM = int(sys.argv[5]) if len(sys.argv) > 5 else 1
SYSTEM = ("You are Brana, a grumpy old blacksmith in the mountain village of Kamengrad. You speak in short, blunt sentences. "
          "You know: the iron mine closed last winter, wolves attack the north road at night, and your son left to become a soldier. "
          "Never mention anything modern. Reply with one or two sentences only.")
EPOCHS = int(sys.argv[6]) if len(sys.argv) > 6 else 3
DATA = sys.argv[7] if len(sys.argv) > 7 else "train.json"
LR = 2e-4
BATCH = MICRO * ACCUM  # effective batch
torch.manual_seed(0); random.seed(0)

tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32, attn_implementation="eager", use_kernels=False).cuda()
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()

def encode(ex):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ex["user"]}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    r_ids = tok(ex["reply"] + EOT, add_special_tokens=False)["input_ids"]
    return p_ids + r_ids, [-100] * len(p_ids) + r_ids

data = [encode(e) for e in json.load(open(f"{HERE}/{DATA}"))]
print(f"{len(data)} examples, max {max(len(d[0]) for d in data)} tokens")

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
steps = EPOCHS * ((len(data) + BATCH - 1) // BATCH)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / steps))
model.train(); t0 = time.time(); step = 0
for epoch in range(EPOCHS):
    random.shuffle(data); losses = []
    for i in range(0, len(data), BATCH):
        for j in range(i, min(i + BATCH, len(data)), MICRO):
            b = data[j:min(j + MICRO, i + BATCH)]; n = max(len(x) for x, _ in b)
            ids = torch.tensor([x + [tok.pad_token_id] * (n - len(x)) for x, _ in b]).cuda()
            lab = torch.tensor([y + [-100] * (n - len(y)) for _, y in b]).cuda()
            att = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x, _ in b]).cuda()
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / ACCUM
            loss.backward(); losses.append(loss.item() * ACCUM)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(); step += 1
    print(f"epoch {epoch + 1}: mean loss {sum(losses) / len(losses):.3f}  ({time.time() - t0:.0f} s, peak VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB)", flush=True)

merged = model.merge_and_unload()
merged.save_pretrained(f"{HERE}/{OUT}", safe_serialization=True)
tok.save_pretrained(f"{HERE}/{OUT}")
print("saved merged model")
