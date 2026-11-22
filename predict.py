import argparse, csv, datetime, os, zipfile
import jiwer, torch
from transformers import Wav2Vec2ForCTC
from asr_common import *

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="checkpoints/run1/best.pt")
p.add_argument("--split", default="test", choices=["test", "dev"])
p.add_argument("--out_dir", default="submissions")
p.add_argument("--group", default="01")
p.add_argument("--batch_sec", type=float, default=50)
a = p.parse_args()

rows = read_split(a.split)
print(f"loading {len(rows)} clips...", flush=True)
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

hyps = [""] * len(rows)
with torch.no_grad():
    for bi, b in enumerate(batches):
        x, mask, _ = collate([(audio[i], [0]) for i in b])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_values=x.cuda(), attention_mask=mask.cuda()).logits
        ids = logits.argmax(-1).cpu().tolist()
        for j, i in enumerate(b):
            hyps[i] = decode(ids[j][: out_len(lens[i], model.config)])
        if (bi + 1) % 20 == 0:
            print(f"  {bi + 1}/{len(batches)} batches", flush=True)

os.makedirs(a.out_dir, exist_ok=True)
stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
csv_path = os.path.join(a.out_dir, f"{stamp}_{os.path.basename(os.path.dirname(a.ckpt))}_{a.split}.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["file", "transcript"])
    w.writerows(zip([r["file"] for r in rows], hyps))
print("empty hypotheses:", sum(1 for h in hyps if not h.strip()))
print("saved", csv_path)

if a.split == "dev":   # sanity check against the known dev labels
    refs = [normalize(r["transcript"]) for r in rows]
    print(f"dev WER {jiwer.wer(refs, hyps):.4f}  CER {jiwer.cer(refs, hyps):.4f}")
else:
    zip_path = os.path.join(a.out_dir, f"{datetime.date.today()}-group{a.group}.zip")
    with zipfile.ZipFile(zip_path, "w") as z:
        z.write(csv_path, arcname=os.path.basename(csv_path))
    print("saved", zip_path)
