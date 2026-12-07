"""Zero-shot check of the FCW models on other platforms (17/11/2026): motorbikes and forklifts.
No training: BADAS-Open (teacher) and our students score clips they have never seen, and we measure whether the crash /
near-miss clips score above normal operation, how early, and how often normal clips would raise a warning.

Data (downloaded on the Colab runtime, nothing over the user's hotspot):
  cyclecrash  CycleCrash (WACV 2025) clips filmed from the rider's own bicycle / motorcycle; Ego Accident = 1 -> crash
              with its Time of Collision, anything else -> no ego crash. YouTube sections via yt-dlp.
  motor       MOTOR (IIIT Hyderabad, CC BY-NC, test use only): front and helmet clips in dense Indian traffic; "near
              collision" clips -> event (no event time: clip-level), all other manoeuvres -> normal riding.
  nvidia      NVIDIA PhysicalAI SDG-Warehouse (synthetic, OpenMDW): forklift-human near-miss -> event, box pickup ->
              normal; fixed ceiling / eye-level cameras (no camera on the forklift), clip-level.

  python xdomain.py fetch  --set cyclecrash|motor|nvidia --root /content/xd [--limit N]
  python xdomain.py score  --set ... --root /content/xd --students name=path,...   # resumable, per-clip JSON
  python xdomain.py report --root /content/xd                                      # tables per set and model
"""

import argparse
import csv
import glob
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/content")
STRIDE = 2            # score a window every 2 frames at 8 fps (0.25 s)
THRESHOLDS = (0.5, 0.7, 0.9)
CUTS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _hms(t):
    """CycleCrash time 'h:mm:ss:ff' -> seconds (ff read as 1/30 s; at most one frame-second off)."""
    p = [float(x) for x in t.strip().split(":")]
    while len(p) < 4:
        p.insert(0, 0.0)
    return p[0] * 3600 + p[1] * 60 + p[2] + p[3] / 30.0


# ----------------------------------------------------------------------------- fetch


def fetch_cyclecrash(a):
    root = Path(a.root) / "cyclecrash"; (root / "video").mkdir(parents=True, exist_ok=True)
    csv_path = root / "dataset.csv"
    if not csv_path.exists():
        subprocess.run(["wget", "-q", "-O", str(csv_path), "https://raw.githubusercontent.com/DeSinister/CycleCrash/main/dataset.csv"], check=True)
    rows = list(csv.DictReader(open(csv_path)))
    rider = [r for r in rows if any(k in r["Camera Position"] for k in ("Cycle Cam", "Cycle cam", "Motorcycle Cam", "Motocycle Cam"))
             and "Back" not in r["Camera Position"]]
    clips = []
    for r in rider:
        try:
            start, end = _hms(r["Start Time"]), _hms(r["End Time"])
        except ValueError:
            continue
        crash = r["Ego Accident"].strip() == "1"
        try:
            toc = _hms(r["Time of Collision"])   # "N.A." on clips without a collision
        except ValueError:
            if crash:
                continue                          # a crash without its time cannot be scored for lead time
            toc = end
        lo = max(0.0, (toc if crash else end) - 8.0)          # 8 s of history: 2 s window + up to 6 s of lead time
        hi = (toc + 0.3) if crash else end
        clips.append(dict(id=f"cc{r['Id']}", url=r["Link"].split("&")[0], lo=lo, hi=hi, crash=crash,
                          event=(toc - lo) if crash else None, camera=r["Camera Position"], obj=r["Object Involved"]))
    if a.limit:
        clips = clips[:a.limit]
    log(f"CycleCrash rider-camera clips: {len(clips)} ({sum(c['crash'] for c in clips)} ego crashes)")
    ok = 0
    for c in clips:
        out = root / "video" / f"{c['id']}.mp4"
        if not out.exists():
            cmd = ["yt-dlp", "-q", "--no-warnings", "-f", "bv*[height<=480][ext=mp4]/b[height<=480]/bv*+ba/b",
                   "--download-sections", f"*{c['lo']:.2f}-{c['hi']:.2f}", "--force-keyframes-at-cuts",
                   "--remux-video", "mp4", "-o", str(out), c["url"]]
            subprocess.run(cmd, capture_output=True, timeout=180)
        c["path"] = str(out) if out.exists() else None
        ok += c["path"] is not None
    json.dump(clips, open(root / "clips.json", "w"), indent=1)
    log(f"downloaded {ok} of {len(clips)}")


def fetch_motor(a):
    from huggingface_hub import hf_hub_download, list_repo_files
    root = Path(a.root) / "motor"; root.mkdir(parents=True, exist_ok=True)
    repo = "varunpaturkar/MOTOR"
    ann = list(csv.DictReader(open(hf_hub_download(repo, "annotations.csv", repo_type="dataset", local_dir=root))))
    files = [f for f in list_repo_files(repo, repo_type="dataset") if f.endswith(".mp4") and ("/front/" in f or "/helmet/" in f)]
    by_clip = {}
    for f in files:
        by_clip.setdefault(Path(f).stem, []).append(f)
    rng = random.Random(0)
    near = [r for r in ann if r["Event"].strip() == "near collision"]
    rest = [r for r in ann if r["Event"].strip() not in ("near collision", "", "High")]
    rng.shuffle(rest)
    pick = near + rest[: max(0, (a.limit or 200) - len(near))]
    clips = []
    for r in pick:
        for f in by_clip.get(r["Clip ID"], []):
            local = hf_hub_download(repo, f, repo_type="dataset", local_dir=root)
            view = "front" if "/front/" in f else "helmet"
            clips.append(dict(id=f"{r['Clip ID']}_{view}", path=local, crash=r["Event"].strip() == "near collision", event=None,
                              view=view, manoeuvre=r["Event"].strip(), density=r["Traffic Density"]))
    json.dump(clips, open(root / "clips.json", "w"), indent=1)
    log(f"MOTOR clips: {len(clips)} videos ({sum(c['crash'] for c in clips)} near-collision), "
        f"annotated clips without a video: {sum(1 for r in pick if r['Clip ID'] not in by_clip)}")


def fetch_nvidia(a):
    """One RGB shard per scenario; clips sampled evenly over camera groups; videos extracted from the WebDataset tar."""
    import tarfile
    from huggingface_hub import hf_hub_download, list_repo_files
    root = Path(a.root) / "nvidia"; root.mkdir(parents=True, exist_ok=True)
    repo = "nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes"
    files = list_repo_files(repo, repo_type="dataset")
    clips = []
    for scen, crash in (("forklift_human_nearmiss", True), ("warehouse_box_pickup", False)):
        shards = sorted(f for f in files if f.startswith(f"rgb/{scen}/") and f.endswith(".tar"))
        if not shards:
            shards = sorted(f for f in files if f.startswith("rgb/") and scen.split("_")[1] in f and f.endswith(".tar"))
        log(f"{scen}: {len(shards)} shards, taking {shards[:1]}")
        tar = hf_hub_download(repo, shards[0], repo_type="dataset", local_dir=root)
        out = root / scen; out.mkdir(exist_ok=True)
        with tarfile.open(tar) as t:
            members = [m for m in t.getmembers() if m.name.endswith(".mp4")]
            rng = random.Random(0); rng.shuffle(members)
            for m in members[: a.limit or 150]:
                m.name = Path(m.name).name if "/" not in m.name else m.name.replace("/", "__")
                t.extract(m, out)
                clips.append(dict(id=f"{scen[:8]}_{Path(m.name).stem}", path=str(out / m.name), crash=crash, event=None,
                                  camera=("ceiling" if "ceil" in m.name.lower() or "cctv" in m.name.lower() else
                                          "eye" if "eye" in m.name.lower() else "other"), scenario=scen))
        os.remove(tar)  # keep the disk small; the sampled clips are extracted
    json.dump(clips, open(root / "clips.json", "w"), indent=1)
    log(f"NVIDIA clips: {len(clips)} ({sum(c['crash'] for c in clips)} near-miss); cameras: "
        f"{ {k: sum(c['camera'] == k for c in clips) for k in ('ceiling', 'eye', 'other')} }")


# ----------------------------------------------------------------------------- score


def _frames(path):
    """8 fps frames as BADAS-Open reads them (resize default) and as the student cache does (INTER_AREA)."""
    import cv2
    cap = cv2.VideoCapture(path)
    total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = []
    for i in range(int(round(total / fps * 8.0))):
        f = int(round(i * fps / 8.0))
        if f >= total:
            break
        idx.append(f)
    t_out, s_out, at, k = [], [], 0, 0
    while k < len(idx):
        ok, frame = cap.read()
        if not ok:
            break
        while k < len(idx) and idx[k] == at:
            t_out.append(cv2.cvtColor(cv2.resize(frame, (224, 224)), cv2.COLOR_BGR2RGB))
            s_out.append(cv2.cvtColor(cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)); k += 1
        at += 1
    cap.release()
    empty = np.empty((0, 224, 224, 3), np.uint8)
    return (np.stack(t_out) if t_out else empty), (np.stack(s_out) if s_out else empty)


def score(a):
    import torch
    import fcw_student as S
    from extra_kd import BatchedTeacher
    root = Path(a.root) / a.set
    clips = [c for c in json.load(open(root / "clips.json")) if c.get("path")]
    out_file = root / "scores.json"
    done = json.load(open(out_file)) if out_file.exists() else {}
    dev = torch.device("cuda")
    students = {}
    for spec in a.students.split(","):
        name, path = spec.split("=")
        m = S.Student(None, code_dir="/content"); m.load_state_dict(torch.load(path, map_location="cpu")); students[name] = m.to(dev).eval()
    T = BatchedTeacher(batch=16)
    started = time.time()
    todo = [c for c in clips if c["id"] not in done]
    log(f"{a.set}: {len(todo)} clips to score ({len(done)} done), models: teacher + {list(students)}")
    for k, c in enumerate(todo):
        tf, sf = _frames(c["path"])
        if len(tf) < 16:
            done[c["id"]] = None; continue
        ends = list(range(15, len(tf), STRIDE))
        if ends[-1] != len(tf) - 1:
            ends.append(len(tf) - 1)
        rec = dict(t=[(e - (len(tf) - 1)) / 8.0 for e in ends])   # seconds before the clip's last frame
        tv = T.score(tf, ends); rec["teacher"] = [tv.get(e) for e in ends]
        x = torch.from_numpy(sf).to(dev)
        for name, m in students.items():
            vals = []
            with torch.no_grad(), torch.autocast("cuda"):
                for s in range(0, len(ends), 32):
                    part = ends[s:s + 32]
                    w = torch.stack([x[[max(0, e - 15 + j) for j in range(16)]] for e in part])
                    vals += torch.sigmoid(m(S.prep(w)).float()).cpu().tolist()
            rec[name] = vals
        done[c["id"]] = rec
        if (k + 1) % 20 == 0 or k + 1 == len(todo):
            json.dump(done, open(out_file, "w"))
            rate = (k + 1) / (time.time() - started)
            log(f"{k + 1}/{len(todo)} clips, {rate:.2f}/s, {(len(todo) - k - 1) / rate / 60:.0f} min left")
        if time.time() - started > a.minutes * 60:
            json.dump(done, open(out_file, "w")); log(f"{a.minutes}-minute cap: run again to resume"); return
    json.dump(done, open(out_file, "w"))


# ----------------------------------------------------------------------------- report


def _ap(y, s):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s)) if 0 < sum(y) < len(y) else float("nan")


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < sum(y) < len(y) else float("nan")


def report_set(name, clips, scores, group=None):
    """Clip-level (peak risk over the clip, or before the event for timed crashes) AP / AUC, warning rates on event
    clips, false-alarm rates on normal clips, and for timed crashes the median lead time and AP at fixed cuts."""
    rows = []
    keyed = [(c, scores.get(c["id"])) for c in clips if scores.get(c["id"])]
    models = [k for k in keyed[0][1] if k != "t"] if keyed else []
    for m in models:
        y, peak, lead, at_cut = [], [], {thr: [] for thr in THRESHOLDS}, {cut: [] for cut in CUTS}
        neg_last = []
        for c, r in keyed:
            t = np.asarray(r["t"]); v = np.asarray([np.nan if x is None else x for x in r[m]], float)
            v_ok = np.nan_to_num(v, nan=0.0)
            if c.get("event") is not None:
                # timed crash: the section runs lo..hi (hi = collision + 0.3 s), event = collision - lo; a window ending
                # t seconds before the last frame ends (hi - lo) + t after the start, so it is this long before impact:
                to_collision = c["event"] - ((c["hi"] - c["lo"]) + t)
                before = to_collision >= 0
                y.append(1); peak.append(float(v_ok[before].max()) if before.any() else 0.0)
                for thr in THRESHOLDS:
                    hit = np.nonzero((v_ok >= thr) & before)[0]
                    lead[thr].append(float(to_collision[hit[0]]) if len(hit) else 0.0)
                for cut in CUTS:
                    j = np.argmin(np.abs(to_collision - cut)); at_cut[cut].append(float(v_ok[j]) if abs(to_collision[j] - cut) < 0.3 else np.nan)
            else:
                y.append(1 if c["crash"] else 0); peak.append(float(v_ok.max()))
                if not c["crash"]:
                    neg_last.append(v_ok)
        y, peak = np.asarray(y), np.asarray(peak)
        row = dict(set=name, group=group or "all", model=m, n_event=int(y.sum()), n_normal=int((y == 0).sum()),
                   AP_clip=round(_ap(y, peak), 3), AUC_clip=round(_auc(y, peak), 3))
        for thr in THRESHOLDS:
            row[f"warned@{thr}"] = round(float((peak[y == 1] >= thr).mean()), 3) if (y == 1).any() else None
            row[f"FA_clip@{thr}"] = round(float((peak[y == 0] >= thr).mean()), 3) if (y == 0).any() else None
            if lead[thr]:
                row[f"lead@{thr}"] = round(float(np.median(lead[thr])), 2)
        if any(at_cut[CUTS[0]]):
            neg_peaks = peak[y == 0]
            for cut in CUTS:
                pos = np.asarray([x for x in at_cut[cut] if np.isfinite(x)])
                if len(pos) and len(neg_peaks):
                    row[f"AP@{cut}s"] = round(_ap(np.r_[np.ones(len(pos)), np.zeros(len(neg_peaks))], np.r_[pos, neg_peaks]), 3)
        rows.append(row)
    return rows


def report(a):
    out = []
    for name in ("cyclecrash", "motor", "nvidia"):
        root = Path(a.root) / name
        if not (root / "scores.json").exists():
            continue
        clips, scores = json.load(open(root / "clips.json")), json.load(open(root / "scores.json"))
        out += report_set(name, clips, scores)
        key = {"motor": "view", "nvidia": "camera"}.get(name)
        if key:
            for g in sorted({c.get(key) for c in clips}):
                out += report_set(name, [c for c in clips if c.get(key) == g], scores, group=f"{key}={g}")
        if name == "motor":  # false alarms by manoeuvre: which riding situations set the model off
            for g in sorted({c["manoeuvre"] for c in clips if not c["crash"]}):
                sub = [c for c in clips if c["manoeuvre"] == g or c["crash"]]
                out += report_set(name, sub, scores, group=f"manoeuvre={g}")
    Path(a.root, "report.json").write_text(json.dumps(out, indent=1))
    cols = ["set", "group", "model", "n_event", "n_normal", "AP_clip", "AUC_clip", "warned@0.9", "FA_clip@0.5", "FA_clip@0.7",
            "FA_clip@0.9", "lead@0.7", "lead@0.9", "AP@1.0s", "AP@2.0s", "AP@3.0s"]
    print(" | ".join(cols))
    for r in out:
        print(" | ".join(str(r.get(c, "")) for c in cols))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["fetch", "score", "report"])
    p.add_argument("--set", choices=["cyclecrash", "motor", "nvidia"])
    p.add_argument("--root", default="/content/xd")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--students", default="")
    p.add_argument("--minutes", type=float, default=50)
    a = p.parse_args()
    if a.cmd == "fetch":
        {"cyclecrash": fetch_cyclecrash, "motor": fetch_motor, "nvidia": fetch_nvidia}[a.set](a)
    elif a.cmd == "score":
        score(a)
    else:
        report(a)
