import argparse, math, os
from collections import Counter, defaultdict

def build_arpa(sents, N, path):
    """Interpolated Kneser-Ney n-gram LM written as an ARPA file (one discount per order)."""
    raw = [None] + [Counter() for _ in range(N)]
    for s in sents:
        t = ["<s>"] + s + ["</s>"]
        for k in range(1, N + 1):
            for i in range(len(t) - k + 1):
                raw[k][tuple(t[i:i + k])] += 1
    # adjusted counts: highest order raw, lower orders = number of distinct left contexts
    adj = [None] * (N + 1)
    adj[N] = dict(raw[N])
    for k in range(N - 1, 0, -1):
        lext = Counter(g[1:] for g in adj[k + 1])
        adj[k] = {g: (raw[k][g] if g[0] == "<s>" else max(1, lext[g])) for g in raw[k]}
    START = ("<s>",)
    D = [None] * (N + 1)
    for k in range(1, N + 1):
        vals = [c for g, c in adj[k].items() if g != START]
        n1 = sum(1 for c in vals if c == 1)
        n2 = sum(1 for c in vals if c == 2)
        D[k] = n1 / (n1 + 2 * n2) if n1 + 2 * n2 > 0 else 0.5
    tot, typ, gamma = [None] * (N + 1), [None] * (N + 1), [None] * (N + 1)
    for k in range(1, N + 1):
        tot[k], typ[k] = defaultdict(float), defaultdict(int)
        for g, c in adj[k].items():
            if g == START:
                continue
            tot[k][g[:-1]] += c
            typ[k][g[:-1]] += 1
        gamma[k] = {h: D[k] * typ[k][h] / tot[k][h] for h in tot[k]}
    V = len(adj[1])          # unigram types without <s>, plus <unk>
    prob = [None] * (N + 1)
    prob[1] = {g: max(c - D[1], 0) / tot[1][()] + gamma[1][()] / V
               for g, c in adj[1].items() if g != START}
    unk_p = gamma[1][()] / V
    for k in range(2, N + 1):
        prob[k] = {}
        for g, c in adj[k].items():
            h = g[:-1]
            prob[k][g] = max(c - D[k], 0) / tot[k][h] + gamma[k][h] * prob[k - 1][g[1:]]
    lg = math.log10
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\\data\\\n")
        f.write(f"ngram 1={len(adj[1]) + 1}\n")
        for k in range(2, N + 1):
            f.write(f"ngram {k}={len(adj[k])}\n")
        for k in range(1, N + 1):
            f.write(f"\n\\{k}-grams:\n")
            if k == 1:
                f.write(f"{lg(unk_p):.6f}\t<unk>\t0\n")
            for g in sorted(adj[k]):
                p = "-99" if g == START else f"{lg(prob[k][g]):.6f}"
                line = f"{p}\t{' '.join(g)}"
                if k < N:
                    line += f"\t{lg(gamma[k + 1][g]) if g in gamma[k + 1] else 0.0:.6f}"
                f.write(line + "\n")
        f.write("\n\\end\\\n")
    vocab = [g[0] for g in adj[1] if g != START] + ["<unk>"]
    return vocab, D

if __name__ == "__main__":
    from asr_common import normalize, read_split
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--with_dev", action="store_true")   # final system: train+dev text
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    splits = ["train"] + (["dev"] if a.with_dev else [])
    sents = [normalize(r["transcript"]).split() for s in splits for r in read_split(s)]
    sents = [s for s in sents if s]
    out = a.out or f"outputs/lm_{'traindev' if a.with_dev else 'train'}_{a.order}gram.arpa"
    vocab, D = build_arpa(sents, a.order, out)
    print(f"{len(sents)} sentences, {len(vocab)} unigram types incl. <unk>, discounts {D[1:]}")
    print("saved", out)
    import kenlm
    lm = kenlm.Model(out)
    print("kenlm loaded the file, order", lm.order)
    if not a.with_dev:
        dev = [normalize(r["transcript"]) for r in read_split("dev")]
        n_tok = sum(len(s.split()) + 1 for s in dev)
        total = sum(lm.score(s, bos=True, eos=True) for s in dev)
        print(f"dev perplexity: {10 ** (-total / n_tok):.1f}")
