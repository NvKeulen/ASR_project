import csv, sys, argparse
from collections import Counter

def align(r, h):
    """Minimum edit alignment of two sequences -> list of (op, ref_item, hyp_item)."""
    n, m = len(r), len(h)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1,
                          d[i-1][j-1] + (r[i-1] != h[j-1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i-1][j-1] + (r[i-1] != h[j-1]):
            ops.append(("eq" if r[i-1] == h[j-1] else "sub", r[i-1], h[j-1])); i -= 1; j -= 1
        elif i > 0 and d[i][j] == d[i-1][j] + 1:
            ops.append(("del", r[i-1], None)); i -= 1
        else:
            ops.append(("ins", None, h[j-1])); j -= 1
    return ops[::-1]

def counts(ops):
    c = Counter(o[0] for o in ops)
    return c["sub"], c["del"], c["ins"], c["eq"] + c["sub"] + c["del"]   # S, D, I, N(ref)

def show(ch):
    return "∅" if ch is None else ("␣" if ch == " " else ch)

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--worst", type=int, default=30)
a = ap.parse_args()

rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
W = [0, 0, 0, 0]; C = [0, 0, 0, 0]
conf, dels, inss = Counter(), Counter(), Counter()
ref_count, correct = Counter(), Counter()
dia_out = {}
bucket = {}
per_utt = []
empty = 0
DIA = "ĉĝĥĵŝŭ"

for r in rows:
    ref, hyp = r["reference"], r["hypothesis"]
    empty += (hyp.strip() == "")
    wo = align(ref.split(), hyp.split())
    co = align(list(ref), list(hyp))
    ws, wd, wi, wn = counts(wo); cs, cd, ci, cn = counts(co)
    for k, v in enumerate((ws, wd, wi, wn)): W[k] += v
    for k, v in enumerate((cs, cd, ci, cn)): C[k] += v
    for op, x, y in co:
        if x is not None:
            ref_count[x] += 1
            if op == "eq": correct[x] += 1
        if op == "sub": conf[(x, y)] += 1
        if op == "del": dels[x] += 1
        if op == "ins": inss[y] += 1
        if x is not None and x in DIA and op != "eq":
            dia_out.setdefault(x, Counter())[show(y)] += 1
    n_words = max(1, wn)
    b = "1-4" if wn <= 4 else "5-8" if wn <= 8 else "9-12" if wn <= 12 else "13+"
    e = bucket.setdefault(b, [0, 0]); e[0] += ws + wd + wi; e[1] += wn
    per_utt.append(((ws + wd + wi) / n_words, ws + wd + wi, r["file"], ref, hyp))

def rate(x): return x[0] + x[1] + x[2]
print(f"file: {a.csv}   utterances: {len(rows)}   empty hypotheses: {empty}")
print(f"\nWER {rate(W) / W[3]:.4f}   (S {W[0]}, D {W[1]}, I {W[2]}, N {W[3]})")
print(f"CER {rate(C) / C[3]:.4f}   (S {C[0]}, D {C[1]}, I {C[2]}, N {C[3]})")

print("\nMost frequent character substitutions (ref -> hyp):")
for (x, y), n in conf.most_common(20):
    print(f"  {show(x)} -> {show(y)}   {n}")
print("Most frequent deleted chars :", ", ".join(f"{show(k)} {v}" for k, v in dels.most_common(8)))
print("Most frequent inserted chars:", ", ".join(f"{show(k)} {v}" for k, v in inss.most_common(8)))

print("\nDiacritic letters (in reference / correct / most common wrong output):")
for ch in DIA:
    n = ref_count[ch]
    if n:
        wrong = ", ".join(f"{k} {v}" for k, v in dia_out.get(ch, Counter()).most_common(3))
        print(f"  {ch}   {n:5d}   {100 * correct[ch] / n:5.1f}%   {wrong}")

print("\nWER by reference length (words):")
for b in ["1-4", "5-8", "9-12", "13+"]:
    if b in bucket:
        print(f"  {b:5s} {bucket[b][0] / bucket[b][1]:.3f}   ({bucket[b][1]} ref words)")

print(f"\nWorst {a.worst} utterances (utterance WER):")
for w, errs, f, ref, hyp in sorted(per_utt, key=lambda t: (-t[0], -t[1]))[:a.worst]:
    print(f"  {f}   WER {w:.2f}\n    REF: {ref}\n    HYP: {hyp}")
