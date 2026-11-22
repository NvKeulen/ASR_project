import argparse, csv, datetime, os, pickle, zipfile
from itertools import product
from multiprocessing import get_context
import jiwer
from pyctcdecode import build_ctcdecoder
from asr_common import ID2CH, VOCAB, PAD_ID, normalize, read_split, decode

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

def score(refs, hyps):
    return jiwer.wer(refs, hyps), jiwer.cer(refs, hyps)

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["tune", "submit"])
ap.add_argument("--lm", required=True)
ap.add_argument("--logp", default=None)
ap.add_argument("--alpha", type=float)
ap.add_argument("--beta", type=float)
ap.add_argument("--unk", type=float, default=-6.0)
ap.add_argument("--beam", type=int, default=64)
ap.add_argument("--procs", type=int, default=6)
ap.add_argument("--out_dir", default="submissions")
ap.add_argument("--group", default="01")
ap.add_argument("--tag", default="lm")
a = ap.parse_args()

if a.mode == "tune":
    D = pickle.load(open(a.logp or "outputs/logp_dev.pkl", "rb"))
    logp = D["logp"]
    refs = [normalize(r["transcript"]) for r in read_split("dev")]
    greedy = [decode(lp.argmax(-1).tolist()) for lp in logp]
    w, c = score(refs, greedy)
    print(f"greedy, no LM: WER {w:.4f} CER {c:.4f}   (must match the model's dev score)", flush=True)
    results = []
    def trial(alpha, beta, unk):
        hyps = run(logp, a.lm, alpha, beta, unk, a.beam, a.procs)
        w, c = score(refs, hyps)
        results.append((w, c, alpha, beta, unk))
        print(f"alpha {alpha:4.2f}  beta {beta:4.1f}  unk {unk:6.1f}   WER {w:.4f}  CER {c:.4f}", flush=True)
    for alpha, beta in product([0.2, 0.4, 0.6, 0.8, 1.0], [0.0, 1.0, 2.0]):
        trial(alpha, beta, -6.0)
    _, _, ba, bb, _ = min(results)
    for unk in [-3.0, -10.0, -15.0]:
        trial(ba, bb, unk)
    w, c, ba, bb, bu = min(results)
    print(f"\nBEST: alpha {ba}  beta {bb}  unk {bu}   WER {w:.4f}  CER {c:.4f}")
else:
    if a.alpha is None or a.beta is None:
        ap.error("submit needs --alpha and --beta")
    D = pickle.load(open(a.logp or "outputs/logp_test.pkl", "rb"))
    assert D["files"] == [r["file"] for r in read_split("test")], "file order differs from test.csv"
    hyps = run(D["logp"], a.lm, a.alpha, a.beta, a.unk, a.beam, a.procs)
    os.makedirs(a.out_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    csv_path = os.path.join(a.out_dir, f"{stamp}_{a.tag}_test.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "transcript"])
        w.writerows(zip(D["files"], hyps))
    print("empty hypotheses:", sum(1 for h in hyps if not h.strip()))
    zip_path = os.path.join(a.out_dir, f"{datetime.date.today()}-group{a.group}.zip")
    with zipfile.ZipFile(zip_path, "w") as z:
        z.write(csv_path, arcname=os.path.basename(csv_path))
    print("saved", csv_path, "and", zip_path)
