# Local LLM NPCs on an 8 GB GPU: measurements

How far can a small local language model go as a game NPC on an older consumer card? These are measurements on a **GTX 1070 Ti (8 GB, Pascal)** with llama.cpp (release b13494, CUDA backend), Llama 3.2 1B and 3B Instruct (Q4_K_M), Windows 10. Every number here was measured with the GPU otherwise idle. A running game will lower them.

Related: [pascal-mmvq-tuning](https://github.com/0jz/pascal-mmvq-tuning), a llama.cpp kernel fix found during these tests that makes 6-8 parallel NPCs up to 27% faster on Pascal GPUs.

## 1. Speed and quality: 1B vs 3B

Same NPC prompt ([`prompts/brana.txt`](prompts/brana.txt), a grumpy blacksmith asked about sharpening a sword and wolves on the road), temperature 0.8, three tries each.

| | 1B | 3B |
|---|---|---|
| VRAM (weights) | 763 MiB | 1.87 GiB |
| Generation | 149 tok/s (6.7 ms/token) | 68 tok/s (14.6 ms/token) |
| Prompt processing (512 tokens) | 4,279 tok/s | 1,537 tok/s |
| Time to first token (100-token prompt) | 48 ms | ~105 ms |
| Usable replies | 1 of 3 | 3 of 3 |

1B replies (one usable, one confused, one nonsense):
- "Fine sharpening job will cost you a copper piece. The north road is clear, but wolves are prowling, just like them."
- "I sharpened yours last winter, but I don't care. The north road is treacherous, no good. Wolves are hunting travelers."
- "I sharpen, you sharpen. Night road's wolves, I warned you."

3B replies (all in character, all use the lore):
- "I can sharpen your sword, but don't expect it to be done by dawn. The north road? Not a chance, you'll be lucky to make it out alive at night, those wolves have been getting bolder."
- "Sword's been sitting there since last full moon, it needs some work. Wolves have been seen on the road at dusk, don't go out there tonight."
- "Sharpening is my business, I do it by day. Wolves on the north road at night? You'd best be traveling with a group, or stay home."

Frame budget: one 3B token costs 14.6 ms of GPU time, almost a whole 60 fps frame (16.6 ms). Capped at 3 ms of GPU time per frame, the 1B gives about 27 tok/s and the 3B about 12 tok/s, both faster than people read.

## 2. Speculative decoding (1B drafts for 3B): slower

| setup | greedy | temp 0.8 | draft acceptance |
|---|---|---|---|
| 3B alone | 62.4 tok/s | 57.4 tok/s | - |
| 3B + 1B draft, 3 tokens | 38.1 | 32.7 | 37% / 25% |
| 3B + 1B draft, 6 tokens | 27.5 | 23.0 | 25% / 16% |

The 1B costs 46% of a 3B step, and creative NPC lines are hard to guess. A draft model needs to cost around 10% of the target to pay off, so a ~200M-parameter draft model is the next thing to try.

## 3. Batching: many NPCs per decode step

`llama-batched-bench`, 100-token prompt and 40 generated tokens per NPC. "Gen" is total generated tokens per second across all NPCs.

| NPCs | 1B gen tok/s | 3B gen tok/s | 3B wall time for all lines |
|---|---|---|---|
| 1 | 147 | 68 | 0.74 s |
| 4 | 404 | 187 | 1.14 s |
| 8 | 525 | 244 | 1.85 s |
| 16 | 905 | 475 | 2.38 s |
| 32 | 1,116 | 560 | 4.40 s |

Decoding is limited by memory bandwidth, so 16 NPCs cost about 3x the wall time of one, not 16x. The dip at 8 NPCs comes from llama.cpp's kernel choice on Pascal; see [pascal-mmvq-tuning](https://github.com/0jz/pascal-mmvq-tuning).

## 4. VRAM per NPC

Measured as total GPU memory with llama-server running at 1k-32k context ([`scripts/vram.py`](scripts/vram.py)). Each NPC's conversation memory is its share of the KV cache.

| model | fixed (weights + buffers) | per token, f16 KV | per token, q8_0 KV |
|---|---|---|---|
| 1B Q4_K_M | ~930 MiB | 35.7 KB | 17.7 KB |
| 3B Q4_K_M | ~2,170 MiB | 111.5 KB | 62.3 KB |

So an NPC with 1,000 tokens of context costs about 17 MiB (1B, q8_0 KV) or 61 MiB (3B, q8_0 KV). NPCs share the model, so the per-NPC cost is only this cache.

## 5. A real crowd on one shared 1B model

Each NPC gets a ~1,300-token prompt (shared world lore plus its own character sheet) and writes one 40-token reply. All NPCs run at once with q8_0 KV ([`scripts/npcslots.py`](scripts/npcslots.py)).

| NPCs | VRAM | all replies, KV per slot | all replies, unified KV (`-kvu`) |
|---|---|---|---|
| 16 | 1.35 GB | 6.9 s | 18.1 s |
| 32 | 1.76 GB | 13.5 s | 60.0 s |
| 64 | 2.57 GB | 27.1 s | 214.3 s |

- Each extra NPC costs about 26 MiB at this context size. A 2 GB budget fits about 45 NPCs at 1,300 tokens each, or about 64 at 1,000.
- **Avoid the unified KV cache for crowds.** In this test it saved no VRAM, and time grew with roughly the square of the crowd size: 8x slower at 64 NPCs. The likely cause is that attention scans the whole shared cache for every sequence, but I have not confirmed that in the code.
- These times include processing every NPC's 1,300-token prompt from scratch, which section 6 avoids.

## 6. Parking NPCs: save and restore KV state

llama-server's `--slot-save-path` saves one slot's KV state to a file and restores it later. Same 1,300-token NPC prompt, median of 5 runs.

| model / KV | process prompt from scratch | restore + continue | state file | speed-up |
|---|---|---|---|---|
| 1B / q8_0 | 346 ms | 46 + 9 = 55 ms | 21.7 MiB | 6.3x |
| 1B / f16 | 337 ms | 63 + 8 = 71 ms | 40.8 MiB | 4.7x |
| 3B / q8_0 | 966 ms | 95 + 18 = 113 ms | 75.8 MiB | 8.5x |

Saving takes 35-90 ms. The restores probably read from the OS file cache, since the file had just been written. A cold read from an SSD would add some time.

The state files are large because each one repeats the same ~1,200 tokens of shared lore. Storing the shared prefix once and saving only the NPC-specific part is the next optimization (not tested yet).

## 7. Fine-tuning on one NPC (LoRA, distilled from the 3B)

The 3B wrote replies as Brana for 151 player lines (2 kept per line after a length/character filter, 296 examples). LoRA (r=16, all attention and MLP projections, 3 epochs, FP32) was trained on the same GTX 1070 Ti, then merged and converted to GGUF. Evaluation: the 4 original situations plus 10 held-out prompts not in training, 3 samples each at temperature 0.8.

A reply counts as usable if it is in character, consistent with the lore and usable as written. Ratings are subjective; every reply is in `finetune/eval-*.json` so you can re-rate them.

| model | 4 original (12) | 10 held-out (30) | train time | peak VRAM |
|---|---|---|---|---|
| Gemma 3 270M, untuned | 0 | 5 | | |
| Gemma 3 270M, tuned | 7 | 7 | 14.4 min | 6.3 GB |
| Llama 3.2 1B, untuned | 10 | 17 | | |
| Llama 3.2 1B, tuned v1 (296 examples, 3 epochs, Q4_K_M) | 9 | 23 | 8.6 min | 6.0 GB |
| Llama 3.2 1B, tuned v2 (1,872 examples, 2 epochs, Q4_K_M) | 8 | **27** | 36 min | 6.0 GB |
| Llama 3.2 3B, untuned | 12 | 29 | | |

- The tuned 270M learns the voice (no more "I am programmed to be a harmless AI assistant", no empty replies) but not the facts: it says night travel is "not dangerous" and gets the son wrong. Usable for barks only.
- The tuned 1B closes about half of the gap to the 3B: 27 -> 32 of 42 vs 41. Replies are shorter, lore questions improve, it no longer forgets it is the blacksmith.
- It regressed on modern objects ("I've got a hammer, not a phone book"): it copied modern words from the teacher's refusals instead of the rule.
- Both tuned models picked up the teacher's tic "Don't be ridiculous" (about 1 reply in 7). 296 examples from one teacher are too few and too uniform; final loss 0.72 on the 1B suggests 3 epochs was already memorizing.


### v2: more data, stricter filters, a calibrated judge

`distill2.py` has the 3B write about 1,000 player lines across 13 topics plus barks (a third of them modern objects or attempts to break character), drops any line too close to the 14 test prompts, then keeps 2 of up to 5 teacher replies per line. A reply is dropped if it contains a modern word (even in a refusal), reuses a 3-word opener more than 6 times, or fails a fact check by the 3B. Result: 1,872 examples from 936 lines.

The fact check needed calibration (`judgecal.py`, 10 known-good and 10 known-bad replies). Asked "does this reply contradict the facts?", the 3B kept only 2/10 good replies and rejected almost the whole dataset. Asked "is this reply consistent with the facts?", it kept 10/10 good and 2/10 bad.

- Held-out prompts: 23 -> 27 of 30, close to the 3B's 29. The "Don't be ridiculous" tic is gone (0 of 42 replies, was 6). Final loss 1.27 vs 0.72, so less memorization.
- The direct phone question got worse ("I've got a few rusty old ones lying around."). The test-set filter removed every training line close to "Can I borrow your phone?", so the plainest form of the question was never trained. A few dozen direct "do you have a [modern thing]" lines with objects not in the test set should fix it.
- Totals over 42 replies: untuned 1B 27, v1 32, v2 35, 3B 41. Replies are in `finetune/eval-1b-v1-vs-v2.json`.

## What this suggests for a game

1. Load one small model once (the 1B takes ~0.93 GB) and let every NPC share it.
2. Keep only nearby NPCs resident, at about 17 MiB per 1,000 tokens with q8_0 KV. Park the others on disk or in RAM, and restore one in about 55 ms as the player approaches.
3. Give each slot its own KV cache. Don't use the unified cache for crowds.
4. Generate 6-8 NPC lines per batch, or 8 candidates for one NPC and keep the best.
5. A 1B is fast but unreliable untuned. Fine-tuning it on one NPC type, distilled from the 3B, gets close to the 3B on new questions with ~1,900 examples (section 7); use the 3B where a wrong fact breaks a quest.
6. Sub-1B models are only worth it fine-tuned, for barks, and on the CPU (Gemma 270M: 68 tok/s on an i7-8700K).

## Repository

| path | contents |
|---|---|
| `prompts/brana.txt` | NPC prompt used for the quality comparison |
| `scripts/vram.py` | VRAM vs context size (section 4) |
| `scripts/npcslots.py` | crowd test (5) and save/restore timing (6) |
| `scripts/spec.py` | speculative decoding timing (2) |
| `finetune/distill.py` | 3B writes training replies from `prompts.json` -> `train.json` (7) |
| `finetune/train.py` | LoRA fine-tune and merge: `train.py <hf_model> <out_dir> <end_of_turn> <batch> <grad_accum> [epochs] [data.json]`, e.g. `unsloth/Llama-3.2-1B-Instruct merged-1b "<\|eot_id\|>" 4 2` (needs torch, transformers, peft) |
| `finetune/evalft.py` | compares GGUF models on 14 prompts: `evalft.py <model> <model> ...` (names without .gguf) |
| `finetune/distill2.py` | v2 dataset: 3B writes player lines and replies, filters, judge -> `prompts2.json`, `train2.json` |
| `finetune/judgecal.py` | judge phrasing calibration on known good/bad replies |
| `finetune/eval-*.json` | every reply from section 7 |

Set `LLAMA_SERVER` (path to llama-server) and `MODELS_DIR` (folder with the GGUF files) before running. The scripts read VRAM with `nvidia-smi`.
