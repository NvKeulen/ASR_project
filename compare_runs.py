import csv, sys
runs = sys.argv[1:] or ["run1", "run2_aug", "run3_speed"]
print(f"{'run':12s} epochs  best_ep  best_WER  best_CER  last_WER  last_train_loss")
for r in runs:
    rows = [(int(a), float(b), float(c), float(d))
            for a, b, c, d in csv.reader(open(f"checkpoints/{r}/log.csv"))]
    ep, loss, wer, cer = min(rows, key=lambda t: t[2])
    print(f"{r:12s} {len(rows):6d}  {ep:7d}  {wer:8.4f}  {cer:8.4f}  {rows[-1][2]:8.4f}  {rows[-1][1]:.4f}")
