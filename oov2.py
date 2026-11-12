import csv, jiwer
from asr_common import normalize, read_split
vocab = set(w for r in read_split("train") for w in normalize(r["transcript"]).split())
rows = list(csv.DictReader(open("checkpoints/run1/dev_epoch27.csv", encoding="utf-8")))
out = jiwer.process_words([r["reference"] for r in rows], [r["hypothesis"] for r in rows])
st = {"in train vocab": [0, 0], "not in train vocab": [0, 0]}
for words, chunks in zip(out.references, out.alignments):
    for c in chunks:
        for k in range(c.ref_start_idx, c.ref_end_idx):
            key = "in train vocab" if words[k] in vocab else "not in train vocab"
            st[key][1] += 1
            st[key][0] += (c.type == "equal")
for k, (ok, n) in st.items():
    print(f"{k}: {ok}/{n} correct = {ok / n:.3f}")
