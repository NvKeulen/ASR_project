from asr_common import normalize, read_split
import csv
train_vocab = set(w for r in read_split("train") for w in normalize(r["transcript"]).split())
rows = list(csv.DictReader(open("checkpoints/run1/dev_epoch27.csv", encoding="utf-8")))
ref = [w for r in rows for w in r["reference"].split()]
hyp = [w for r in rows for w in r["hypothesis"].split()]
oov = sum(w not in train_vocab for w in ref)
hoov = sum(w not in train_vocab for w in hyp)
print("train vocabulary size:", len(train_vocab))
print(f"dev reference words not in train vocab: {oov}/{len(ref)} = {oov/len(ref):.3f}")
print(f"model output words not in train vocab: {hoov}/{len(hyp)} = {hoov/len(hyp):.3f}")
