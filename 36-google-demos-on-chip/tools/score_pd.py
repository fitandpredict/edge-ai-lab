"""Score Google's person classifier on episode 33's test frames, in episode 33's own terms.

  python tools/score_pd.py results/google_pd_*.jsonl [--thr 0.5]

"Noticed right" = said person when the YOLO11x reference labels have at least one person, and no person when
they have none (labels: 33-chip-spots-people/code/stock/labels.json). The model has no boxes, so box recall
doesn't exist for it: that is the point of the comparison, not a gap in the test.
"""
import argparse
import json
import os
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS = Path(os.environ.get("STOCK", ROOT.parent / "33-chip-spots-people" / "stock")) / "labels.json"


def score(path, labels, thr):
    recs = [json.loads(l) for l in open(path)]
    right = fa = miss = 0
    for r in recs:
        gt = bool(labels[r["frame"]])
        said = r["person"] >= thr
        right += gt == said
        fa += said and not gt
        miss += gt and not said
    n = len(recs)
    return {"run": Path(path).stem, "frames": n, "thr": thr,
            "noticed_right": f"{right}/{n} ({100 * right / n:.0f}%)", "false_alarm_frames": fa,
            "missed_frames": miss, "median_invoke_ms": round(statistics.median(r["invoke_ms"] for r in recs), 2),
            "median_prep_ms": round(statistics.median(r["prep_ms"] for r in recs), 2),
            "median_conv_ms": round(statistics.median(r["conv_ms"] for r in recs), 2),
            "median_dc_ms": round(statistics.median(r["dc_ms"] for r in recs), 2)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    labels = json.loads(LABELS.read_text())
    for p in a.runs:
        print(json.dumps(score(p, labels, a.thr)))
