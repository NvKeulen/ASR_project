import csv, unicodedata, wave
from collections import Counter

G = "/work/courses/T/S/89/5150/general/data/geo_ASR_challenge_2026"

for split in ["train", "dev"]:
    rows = list(csv.DictReader(open(f"{G}/geo/{split}.csv", encoding="utf-8")))
    texts = [r["transcript"] for r in rows]
    nfc = [unicodedata.normalize("NFC", t) for t in texts]
    print(f"\n=== {split}: {len(rows)} rows ===")
    print("empty transcripts:", sum(1 for t in texts if not t.strip()))
    print("changed by NFC normalization:", sum(1 for a, b in zip(texts, nfc) if a != b))
    print("duplicate transcripts:", len(texts) - len(set(texts)))
    chars = Counter("".join(nfc))
    print("characters (char, unicode code, count):")
    for ch, n in sorted(chars.items(), key=lambda x: -x[1]):
        print(f"  {ch!r}  U+{ord(ch):04X}  {n}")

print("\n=== wav headers (first 3 train clips) ===")
for i in range(3):
    with wave.open(f"{G}/geo/clips/train_{i}.wav") as w:
        print(f"train_{i}: {w.getframerate()} Hz, {w.getnchannels()} channel(s), "
              f"{8 * w.getsampwidth()} bit, {w.getnframes() / w.getframerate():.2f} s")
