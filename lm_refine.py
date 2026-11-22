import argparse, csv, pickle
from itertools import product
from multiprocessing import get_context
import jiwer
from pyctcdecode import build_ctcdecoder
from asr_common import ID2CH, VOCAB, PAD_ID, normalize, read_split

def labels():
    out = []
    for i in range(len(VOCAB)):
        ch = ID2CH[i]
        out.append("" if i == PAD_ID else " " if ch == "|" else "⁇" if ch == "[UNK]" else ch)
    return out

def run(logp, lm, alpha, beta, unk, beam, procs):
    dec = build_ctcdecoder(labels(), kenlm_model_path=lm, alpha=alpha, beta=beta,
                           unk_score_offset=unk)
    with get_context("fork").Pool(processes=procs) as pool:
        hyps = dec.decode_batch(pool, logp, beam_width=beam)
    return [h.strip() for h in hyps]

ap = argparse.ArgumentParser()
ap.add_argument("--lm", required=True)
ap.add_argument("--alphas", default="0.3,0.4,0.5")
ap.add_argument("--betas", default="2,3,4")
ap.add_argument("--unks", default="-15,-25")
ap.add_argument("--beam", type=int, default=64)
ap.add_argument("--procs", type=int, default=6)
ap.add_argument("--csv", default="outputs/dev_lm_best.csv")
a = ap.parse_args()
fl = lambda s: [float(x) for x in s.split(",")]

logp = pickle.load(open("outputs/logp_dev.pkl", "rb"))["logp"]
rows = read_split("dev")
refs = [normalize(r["transcript"]) for r in rows]
best = None
for alpha, beta, unk in product(fl(a.alphas), fl(a.betas), fl(a.unks)):
    hyps = run(logp, a.lm, alpha, beta, unk, a.beam, a.procs)
    w, c = jiwer.wer(refs, hyps), jiwer.cer(refs, hyps)
    print(f"alpha {alpha:4.2f}  beta {beta:4.1f}  unk {unk:6.1f}   WER {w:.4f}  CER {c:.4f}", flush=True)
    if best is None or w < best[0]:
        best = (w, c, alpha, beta, unk, hyps)
w, c, alpha, beta, unk, hyps = best
print(f"\nBEST: alpha {alpha}  beta {beta}  unk {unk}   WER {w:.4f}  CER {c:.4f}")
with open(a.csv, "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f)
    wr.writerow(["file", "reference", "hypothesis"])
    wr.writerows(zip([r["file"] for r in rows], refs, hyps))
print("saved", a.csv)
