"""Score a labelled folder of clips: python evaluate.py <folder with fight/ and noFight/> [--threshold T]"""
import argparse
import glob
import os

from model import THRESHOLD, score_video

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("folder")
ap.add_argument("--threshold", type=float, default=THRESHOLD)
args = ap.parse_args()

counts, skipped = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}, 0
for label in ("fight", "noFight"):
    clips = sorted(glob.glob(os.path.join(args.folder, label, "*")))
    if not clips:
        raise SystemExit(f"No clips in {os.path.join(args.folder, label)}")
    for path in clips:
        try:
            score = score_video(path)
        except OSError:  # Thumbs.db, .DS_Store, broken files: skip, don't abort the run
            print(f"skipped  {os.path.basename(path)}: cannot open as video")
            skipped += 1
            continue
        flagged = score is not None and score >= args.threshold
        key = ("t" if flagged == (label == "fight") else "f") + ("p" if flagged else "n")
        counts[key] += 1
        print(f"{label:8} {'FIGHT ' if flagged else 'normal'} {'-' if score is None else f'{score:.3f}'}  {os.path.basename(path)}")

tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
if tp + fp + fn + tn == 0:
    raise SystemExit("No readable clips found.")
print(f"\nclips {tp + fp + fn + tn}  skipped {skipped}  threshold {args.threshold}")
print(f"accuracy {(tp + tn) / (tp + fp + fn + tn):.1%}  precision {tp / max(tp + fp, 1):.1%}  recall {tp / max(tp + fn, 1):.1%}")
print(f"confusion: fights caught {tp}, fights missed {fn}, false alarms {fp}, correct normals {tn}")
