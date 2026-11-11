import csv, json, unicodedata

G = "/work/courses/T/S/89/5150/general/data/geo_ASR_challenge_2026"

def normalize(text):
    text = unicodedata.normalize("NFC", text).lower()
    text = text.replace("\ufb01", "fi")        # fi ligature
    text = text.replace("«", "").replace("»", "")
    return " ".join(text.split())               # single spaces, no edges

train = list(csv.DictReader(open(f"{G}/geo/train.csv", encoding="utf-8")))
chars = sorted(set("".join(normalize(r["transcript"]) for r in train)) - {" "})
print(len(chars), "characters:", "".join(chars))

vocab = {c: i for i, c in enumerate(chars)}
vocab["|"] = len(vocab)        # word boundary (replaces the space)
vocab["[UNK]"] = len(vocab)
vocab["[PAD]"] = len(vocab)    # also used as the CTC blank
json.dump(vocab, open("vocab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("vocab size:", len(vocab))
