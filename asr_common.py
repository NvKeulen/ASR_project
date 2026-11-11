import csv, json, os, unicodedata
import numpy as np, soundfile as sf, torch

G = "/work/courses/T/S/89/5150/general/data/geo_ASR_challenge_2026"
VOCAB = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vocab.json"), encoding="utf-8"))
ID2CH = {i: c for c, i in VOCAB.items()}
PAD_ID, UNK_ID = VOCAB["[PAD]"], VOCAB["[UNK]"]   # PAD doubles as the CTC blank

def normalize(text):
    text = unicodedata.normalize("NFC", text).lower()
    text = text.replace("\ufb01", "fi").replace("«", "").replace("»", "")
    return " ".join(text.split())

def encode(text):
    return [VOCAB.get(c, UNK_ID) for c in normalize(text).replace(" ", "|")]

def decode(ids):
    """Greedy CTC decoding: collapse repeats, then drop blanks."""
    out, prev = [], None
    for i in ids:
        if i != prev and i != PAD_ID:
            out.append(ID2CH[int(i)])
        prev = i
    return " ".join("".join(out).replace("|", " ").replace("[UNK]", "").split())

def read_split(split):
    return list(csv.DictReader(open(f"{G}/geo/{split}.csv", encoding="utf-8")))

def load_audio(rel_path):
    a, sr = sf.read(f"{G}/{rel_path}", dtype="float32")
    assert sr == 16000, sr
    if a.ndim > 1:
        a = a.mean(axis=1)
    return (a - a.mean()) / np.sqrt(a.var() + 1e-7)   # per-clip normalization

class ASRDataset(torch.utils.data.Dataset):
    def __init__(self, split, limit=None):
        rows = read_split(split)[:limit]
        self.files = [r["file"] for r in rows]
        self.audio = [load_audio(f) for f in self.files]   # preloaded into RAM
        self.text = [normalize(r["transcript"]) for r in rows]
        self.labels = [encode(r["transcript"]) for r in rows]
    def __len__(self):
        return len(self.files)
    def __getitem__(self, i):
        return self.audio[i], self.labels[i]

def collate(batch):
    audios, labels = zip(*batch)
    n, m = max(len(a) for a in audios), max(len(l) for l in labels)
    x = torch.zeros(len(batch), n)
    mask = torch.zeros(len(batch), n, dtype=torch.long)
    y = torch.full((len(batch), m), -100, dtype=torch.long)
    for i, (a, l) in enumerate(zip(audios, labels)):
        x[i, :len(a)] = torch.from_numpy(a)
        mask[i, :len(a)] = 1
        y[i, :len(l)] = torch.tensor(l, dtype=torch.long)
    return x, mask, y
