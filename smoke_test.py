import torch
from transformers import Wav2Vec2ForCTC
from asr_common import *

# 1. every character in train/dev must be in the vocabulary
for split in ["train", "dev"]:
    n_unk = sum(ids.count(UNK_ID) for ids in (encode(r["transcript"]) for r in read_split(split)))
    print(split, "unknown characters:", n_unk)

# 2. a few clips
ds = ASRDataset("train", limit=16)
print("example:", ds.text[0])
print("ids    :", ds.labels[0][:20])

# 3. model, one training step
model = Wav2Vec2ForCTC.from_pretrained(
    "facebook/wav2vec2-xls-r-300m",
    vocab_size=len(VOCAB), pad_token_id=PAD_ID,
    ctc_loss_reduction="mean", ctc_zero_infinity=True,
    mask_time_prob=0.05, layerdrop=0.0,
).cuda()
for p in model.wav2vec2.feature_extractor.parameters():
    p.requires_grad = False
model.gradient_checkpointing_enable()
model.train()

x, mask, y = next(iter(torch.utils.data.DataLoader(ds, batch_size=4, collate_fn=collate)))
with torch.autocast("cuda", dtype=torch.float16):
    out = model(input_values=x.cuda(), attention_mask=mask.cuda(), labels=y.cuda())
out.loss.backward()
print("loss:", out.loss.item())
print("peak GPU memory: %.1f GB" % (torch.cuda.max_memory_allocated() / 1e9))
