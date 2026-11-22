import argparse, pickle, torch
from transformers import Wav2Vec2ForCTC
from asr_common import *

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="checkpoints/run1/best.pt")
p.add_argument("--split", default="dev", choices=["dev", "test"])
p.add_argument("--batch_sec", type=float, default=50)
a = p.parse_args()

rows = read_split(a.split)
audio = [load_audio(r["file"]) for r in rows]
lens = [len(x) for x in audio]
model = Wav2Vec2ForCTC.from_pretrained(
    "facebook/wav2vec2-xls-r-300m", vocab_size=len(VOCAB), pad_token_id=PAD_ID)
model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
model = model.cuda().eval()

def out_len(n, cfg):
    for k, s in zip(cfg.conv_kernel, cfg.conv_stride):
        n = (n - k) // s + 1
    return n

max_samples = int(a.batch_sec * 16000)
batches, cur, cur_max = [], [], 0
for i in sorted(range(len(lens)), key=lambda i: lens[i]):
    new_max = max(cur_max, lens[i])
    if cur and new_max * (len(cur) + 1) > max_samples:
        batches.append(cur)
        cur, new_max = [], lens[i]
    cur.append(i)
    cur_max = new_max
if cur:
    batches.append(cur)

logp = [None] * len(rows)
with torch.no_grad():
    for b in batches:
        x, mask, _ = collate([(audio[i], [0]) for i in b])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_values=x.cuda(), attention_mask=mask.cuda()).logits
        lp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
        for j, i in enumerate(b):
            logp[i] = lp[j, : out_len(lens[i], model.config)]

out = f"outputs/logp_{a.split}.pkl"
pickle.dump({"files": [r["file"] for r in rows], "logp": logp}, open(out, "wb"))
print("saved", out, len(logp), "utterances")
