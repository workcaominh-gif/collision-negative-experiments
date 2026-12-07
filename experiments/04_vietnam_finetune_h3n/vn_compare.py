"""Which model and warning threshold for the app (18/11/2026): the same Vietnamese val + test clips scored by each model
(vn_finetune.score_clips, the training run's own scoring), then for thresholds 0.5..0.95 and a persistence rule
("warn only when k windows in a row are at or above the threshold", k = 1, 2, 3; a window every 0.25 s on normal
driving, every frame on events):

  events   share of crash / near-miss clips warned before the impact, warned >= 1.5 s and >= 2.5 s ahead, median lead
  normal   share of normal 10 s clips that would raise a warning, and warnings per hour of normal driving

  python vn_compare.py --vn VN_DIR --vn-cache /content/vn224 --models phone=PATH,h3n=PATH,vn_h3n=PATH --out OUT.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/content")
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)
PERSIST = (1, 2, 3)


def first_alarm(times, risks, thr, k):
    """Index of the first window that completes a run of k windows at or above thr, else None."""
    run = 0
    for i, r in enumerate(risks):
        run = run + 1 if r >= thr else 0
        if run >= k:
            return i
    return None


def alarms(risks, thr, k):
    """Number of separate warnings (a new one after the score drops below thr) once k in a row are reached."""
    n, run, on = 0, 0, False
    for r in risks:
        run = run + 1 if r >= thr else 0
        if run >= k and not on:
            n += 1; on = True
        if r < thr:
            on = False
    return n


def evaluate(scores, clips):
    by_id = {c["id"]: c for c in clips}
    rows = []
    for thr in THRESHOLDS:
        for k in PERSIST:
            row = dict(threshold=thr, persist=k)
            for cls in ("crash", "near_miss"):
                leads, warned = [], 0
                ids = [i for i, c in by_id.items() if c["cls"] == cls and i in scores]
                for i in ids:
                    t, r = scores[i]
                    t, r = np.asarray(t), np.asarray(r)
                    before = t <= 0                                  # times: seconds relative to the impact
                    j = first_alarm(t[before], r[before], thr, k)
                    lead = float(-t[before][j]) if j is not None else None
                    warned += lead is not None
                    leads.append(lead if lead is not None else 0.0)
                n = max(1, len(ids))
                row[f"{cls}_n"] = len(ids)
                row[f"{cls}_warned"] = round(warned / n, 3)
                row[f"{cls}_ge1.5s"] = round(sum(x >= 1.5 for x in leads) / n, 3)
                row[f"{cls}_ge2.5s"] = round(sum(x >= 2.5 for x in leads) / n, 3)
                row[f"{cls}_median_lead"] = round(float(np.median(leads)), 2) if leads else None
            normal = [i for i, c in by_id.items() if c["cls"] == "normal" and i in scores]
            fa = [alarms(scores[i][1], thr, k) for i in normal]
            seconds = sum((max(scores[i][0]) - min(scores[i][0]) + 2.0) for i in normal)  # + the first window's 2 s
            row["normal_n"] = len(normal)
            row["normal_clips_warned"] = round(sum(x > 0 for x in fa) / max(1, len(normal)), 3)
            row["warnings_per_hour"] = round(sum(fa) / max(seconds, 1) * 3600, 1)
            rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vn", required=True); p.add_argument("--vn-cache", default="/content/vn224")
    p.add_argument("--models", required=True); p.add_argument("--out", required=True)
    p.add_argument("--parts", default="val,test"); p.add_argument("--code-dir", default="/content")
    a = p.parse_args()
    import torch
    import vn_finetune as V
    S = V._student(a.code_dir)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = V.read_manifest(a.vn)
    clips = V.with_labels(V.attach(S.load_cache(a.vn_cache, "vn"), manifest), "positive")
    clips = [c for c in clips if c["part"] in a.parts.split(",")]
    print("clips:", {k: sum(c["cls"] == k for c in clips) for k in ("crash", "near_miss", "normal")}, flush=True)
    report = {}
    for spec in a.models.split(","):
        name, path = spec.split("=", 1)
        model = V.load_checkpoint(S, path, a.code_dir, dev)
        scores = V.score_clips(S, model, clips, dev)
        del model; torch.cuda.empty_cache()
        report[name] = dict(checkpoint=path, rows=evaluate(scores, clips))
        Path(a.out).write_text(json.dumps(report, indent=1))
        print(f"{name}: scored {len(scores)} clips", flush=True)
    cols = ["threshold", "persist", "crash_warned", "crash_ge2.5s", "crash_median_lead", "near_miss_warned",
            "near_miss_ge2.5s", "near_miss_median_lead", "normal_clips_warned", "warnings_per_hour"]
    for name, rep in report.items():
        print(f"\n== {name} ({rep['checkpoint']})")
        print(" | ".join(cols))
        for r in rep["rows"]:
            print(" | ".join(str(r.get(c)) for c in cols))


if __name__ == "__main__":
    main()
